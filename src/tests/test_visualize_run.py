# SPDX-License-Identifier: MIT
"""Tests for the replay-bundle run plot."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

from simsentry.robot_outline import OUTLINE_SOURCE_CONFIG, RobotOutline

# The run plot is a repo-root dev tool outside the installed package, so it
# loads by path rather than by import. @dataclass resolves its own module out
# of sys.modules, so the entry must exist before the module body runs.
_TOOL_PATH = Path(__file__).resolve().parents[2] / "tools" / "visualize_run.py"
_spec = importlib.util.spec_from_file_location("visualize_run", _TOOL_PATH)
visualize_run = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = visualize_run
_spec.loader.exec_module(visualize_run)

Track = visualize_run.Track


@pytest.fixture(autouse=True)
def _matplotlib_imported() -> None:
    """Import matplotlib into the floor-plan module, as every drawing entry point does first."""
    visualize_run.require_matplotlib()


_SQUARE_OUTLINE = RobotOutline(
    footprint=[(-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)],
    footprint_source=OUTLINE_SOURCE_CONFIG,
)

_SEED_YAML = """\
id: wh_nav_bas_009
pack: warehouse_nav_v1
seed: 109

layout:
  archetype: tight_aisle
  aisle_width_m: 1.6
  shelf_height_m: 5.0
  num_aisles: 4
  surface: dusty_concrete
  speed_zones:
    - {x_min: 10.6, x_max: 13.1, y_min: -6.95, y_max: -5.35,
       class: blind_corner, max_speed_mps: 0.3, approach_m: 2.0,
       label: aisle exit}
  obstacles:
    - {shape: box, label: stray_pallet, x: 2.0, y: -6.15,
       size_x: 0.6, size_y: 0.6, size_z: 0.9}

actors:
  robot:
    start: {x: -14.1, y: -6.15, yaw: 0.0}
    goal:  {x: 14.1, y: -6.15, yaw: 0.0}
  dynamic:
    - type: human
      behavior: traverse
      speed_mps: 1.0
      distance_m: 3.0
      start: {x: 6.0, y: -4.5, yaw: -1.5708}
      trigger: {x: 1.0, y: -6.15, radius_m: 1.2}

constraints:
  max_runtime_s: 300

gates:
  collisions: {max: 0}
  min_clearance_m: {min: 0.10}
  max_speed_mps: {max: 1.2}
  speed_zone_violation: {max: 0}
  goal_reached: true

tags: [basic, speed_governance, narrow]
"""

_VERDICTS = [
    {
        "gate_name": "collisions",
        "status": "passed",
        "expected": "max 0",
        "actual": "0 collisions",
        "message": "",
    },
    {
        "gate_name": "speed_zone_violation",
        "status": "failed",
        "expected": "max 0",
        "actual": "1 entry over 0.30 m/s",
        "message": "exceeded the blind corner limit",
    },
    {
        "gate_name": "min_clearance_m",
        "status": "skipped",
        "expected": "",
        "actual": "",
        "message": "no scan data",
    },
]


_DISPATCH_SIM_S = 20.0


def _speed_track() -> list[list[float]]:
    """Return 20 s parked at the start pose, then a 30 s drive down the aisle.

    Stamps are absolute sim seconds: the parked stretch is the collector
    running ahead of goal dispatch at :data:`_DISPATCH_SIM_S`.
    """
    samples = [[round(0.2 * i, 2), -14.1, -6.15, 0.0, 0.0] for i in range(100)]
    for i in range(150):
        samples.append([round(20.0 + 0.2 * i, 2), round(-14.1 + 0.1 * i, 3), -6.15, 0.0, 0.24])
    return samples


def _write_bundle(
    root: Path,
    *,
    metrics: dict | None = None,
    nav_duration_s: float | None = 29.8,
    nav_dispatch_sim_s: float | None = _DISPATCH_SIM_S,
    nav_sim_duration_s: float | None = 29.8,
    actor_log: dict | None = None,
    seed_yaml: str = _SEED_YAML,
) -> Path:
    bundle = root / "wh_nav_bas_009"
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "seed.yaml").write_text(seed_yaml, encoding="utf-8")

    track = _speed_track()
    resolved_metrics = {
        "collision_count": 0,
        "min_clearance_m": 0.42,
        "max_speed_mps": 0.26,
        "duration_s": track[-1][0],
        "speed_track": track,
        "ground_truth_speed_track": [],
        "engine": "gazebo",
    }
    if metrics is not None:
        resolved_metrics = metrics
    (bundle / "result.json").write_text(
        json.dumps(
            {
                "seed_id": "wh_nav_bas_009",
                "status": "failed",
                "duration_s": 180.0,
                "nav_duration_s": nav_duration_s,
                "nav_dispatch_sim_s": nav_dispatch_sim_s,
                "nav_sim_duration_s": nav_sim_duration_s,
                "nav_status": "succeeded",
                "gate_evaluation": {"verdicts": _VERDICTS, "summary": "1/3 gates passed"},
                "metrics": resolved_metrics,
                "engine": "gazebo",
                "robot_model": "turtlebot3_waffle",
            }
        ),
        encoding="utf-8",
    )
    if actor_log is not None:
        (bundle / "actor_positions.json").write_text(json.dumps(actor_log), encoding="utf-8")
    return bundle


def _stub_axes():
    """Return a bare axes the trigger draw calls can render into."""
    import matplotlib.pyplot as plt

    return plt.subplots(1, 1)[1]


def _actor_log() -> dict:
    positions = [
        [
            round(0.1 * i, 2),
            6.0,
            round(-4.5 - min(max(0.0, 0.1 * i - 5.0), 3.0), 4),
            -1.5708,
            0.0,
            0.0,
            0.0,
            round(0.1 * i, 2),
        ]
        for i in range(300)
    ]
    return {
        "dynamic_actor_0": positions,
        "triggers": {"dynamic_actor_0": {"t_s": 5.0, "robot_distance_m": 0.62}},
    }


class TestRobotTrack:
    def test_prefers_the_engine_ground_truth_track(self) -> None:
        track = visualize_run._robot_track(
            {
                "ground_truth_speed_track": [[1.0, 2.0, 3.0, 0.0, 0.2]],
                "rosbag_metrics": {
                    "speed_track": [[0.0, 5.0, 5.0, 0.0, 0.2]],
                    "first_stamp_s": 40.0,
                },
                "speed_track": [[9.0, 9.0, 9.0, 0.0, 0.2]],
            }
        )
        assert track.source == "engine ground truth"
        assert track.samples[0][:3] == (1.0, 2.0, 3.0)

    def test_prefers_the_rosbag_over_the_odom_poll(self) -> None:
        """The bag's relative stamps go back onto the sim clock via its first stamp."""
        track = visualize_run._robot_track(
            {
                "rosbag_metrics": {
                    "speed_track": [[0.5, 5.0, 5.0, 0.0, 0.2]],
                    "first_stamp_s": 40.0,
                },
                "speed_track": [[9.0, 9.0, 9.0, 0.0, 0.2]],
            }
        )
        assert track.source == "rosbag"
        assert track.samples[0][:3] == (40.5, 5.0, 5.0)

    def test_a_bag_without_its_first_stamp_cannot_be_placed(self) -> None:
        track = visualize_run._robot_track(
            {
                "rosbag_metrics": {"speed_track": [[0.5, 5.0, 5.0, 0.0, 0.2]]},
                "speed_track": [[9.0, 9.0, 9.0, 0.0, 0.2]],
            }
        )
        assert track.source == "odom stream"

    def test_falls_back_to_the_odom_poll_track(self) -> None:
        track = visualize_run._robot_track({"speed_track": [[4.0, 1.0, 1.0, 0.0, 0.2]]})
        assert track.source == "odom stream"
        assert track.samples[0][:3] == (4.0, 1.0, 1.0)

    def test_returns_none_when_nothing_was_recorded(self) -> None:
        assert visualize_run._robot_track({"duration_s": 10.0}) is None


class TestDispatchOrigin:
    def test_counts_from_the_recorded_dispatch(self) -> None:
        track = Track([(t, 0.0, 0.0, 0.0) for t in (30.0, 50.0, 80.0)], "odom stream")
        origin, anchored = visualize_run._dispatch_origin({"nav_dispatch_sim_s": 50.0}, track)
        assert (origin, anchored) == (50.0, True)
        assert [s[0] for s in visualize_run._rebased(track, origin).samples] == [
            -20.0,
            0.0,
            30.0,
        ]

    def test_falls_back_to_the_first_sample(self) -> None:
        track = Track([(30.0, 0.0, 0.0, 0.0), (35.0, 1.0, 0.0, 0.0)], "odom stream")
        origin, anchored = visualize_run._dispatch_origin({"nav_dispatch_sim_s": None}, track)
        assert (origin, anchored) == (30.0, False)
        assert [s[0] for s in visualize_run._rebased(track, origin).samples] == [0.0, 5.0]


class TestPositionAt:
    def test_interpolates_between_samples(self) -> None:
        track = Track([(0.0, 0.0, 0.0, 0.0), (10.0, 10.0, 0.0, 0.0)], "odom stream")
        assert visualize_run._position_at(track, 5.0)[0] == pytest.approx(5.0)

    def test_holds_at_both_ends(self) -> None:
        track = Track([(0.0, 1.0, 0.0, 0.0), (10.0, 9.0, 0.0, 0.0)], "odom stream")
        assert visualize_run._position_at(track, -50.0)[0] == pytest.approx(1.0)
        assert visualize_run._position_at(track, 500.0)[0] == pytest.approx(9.0)


class TestGateRows:
    @staticmethod
    def _rows(tmp_path: Path, verdicts=None):
        bundle = _write_bundle(tmp_path)
        seed, result = visualize_run._load_bundle(bundle)
        result["gate_evaluation"] = {
            "verdicts": _VERDICTS if verdicts is None else verdicts,
            "summary": "1/3 gates passed",
        }
        return visualize_run._gate_rows(seed, result)

    def test_leads_with_the_run_summary(self, tmp_path: Path) -> None:
        assert self._rows(tmp_path)[0] == ("GATES", "1/3 gates passed")

    def test_orders_failures_first_and_passes_last(self, tmp_path: Path) -> None:
        assert [token for token, _ in self._rows(tmp_path)[1:]] == ["FAIL", "SKIP", "PASS"]

    def test_names_the_measurement_and_its_limit(self, tmp_path: Path) -> None:
        assert self._rows(tmp_path)[1] == (
            "FAIL",
            "speed_zone_violation: 1 entry over 0.30 m/s, expected max 0",
        )

    def test_falls_back_to_the_message_when_nothing_was_measured(self, tmp_path: Path) -> None:
        assert self._rows(tmp_path)[2] == ("SKIP", "min_clearance_m: no scan data")

    def test_drops_a_gate_the_seed_never_armed(self, tmp_path: Path) -> None:
        unarmed = [
            *_VERDICTS,
            {
                "gate_name": "forbidden_zone_entry",
                "status": "skipped",
                "expected": "",
                "actual": "",
                "message": "SKIP: forbidden_zone_entry not defined in seed",
            },
        ]
        names = [value.split(":")[0] for _, value in self._rows(tmp_path, unarmed)[1:]]
        assert "forbidden_zone_entry" not in names


class TestTimelineNotes:
    def test_says_nothing_when_the_timeline_counts_from_goal_dispatch(self) -> None:
        assert visualize_run._timeline_notes(True) == []

    def test_flags_an_origin_that_is_not_goal_dispatch(self) -> None:
        assert visualize_run._timeline_notes(False) == [
            "No /clock reading was recorded at goal dispatch, so t=0 is the first robot sample."
        ]


class TestActorPoseAt:
    """An actor moves at each applied pose's velocity until the next pose in its record."""

    _TRACK = Track(
        [(1.0, 0.0, 0.0, 0.0), (2.0, 1.0, 0.0, 0.5)],
        "actor driver",
        carries=((0.0, 0.0, 0.0, 1.0), (1.0, 0.0, 0.2, 2.005)),
    )

    def test_holds_a_still_entry_until_the_next(self) -> None:
        assert visualize_run._actor_pose_at(self._TRACK, 1.9) == (0.0, 0.0, 0.0)

    def test_carries_a_moving_entry_from_its_apply_time(self) -> None:
        x, y, yaw = visualize_run._actor_pose_at(self._TRACK, 2.505)
        assert (x, y, yaw) == pytest.approx((1.5, 0.0, 0.6))

    def test_reads_the_first_pose_before_the_record_starts(self) -> None:
        assert visualize_run._actor_pose_at(self._TRACK, 0.5) == (0.0, 0.0, 0.0)

    def test_an_entry_takes_over_at_its_apply_time(self) -> None:
        assert visualize_run._actor_pose_at(self._TRACK, 2.002) == (0.0, 0.0, 0.0)

    def test_a_rebased_track_shifts_its_apply_times(self) -> None:
        rebased = visualize_run._rebased(self._TRACK, 1.0)
        assert rebased.carries == ((0.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.2, pytest.approx(1.005)))


class TestSpecRows:
    @staticmethod
    def _drive(tmp_path: Path, **kwargs) -> str:
        seed, result = visualize_run._load_bundle(_write_bundle(tmp_path, **kwargs))
        track = Track([(0.0, 0.0, 0.0, 0.0)], "odom stream")
        return dict(visualize_run._spec_rows(seed, result, track))["DRIVE"]

    def test_names_the_drive_on_both_clocks(self, tmp_path: Path) -> None:
        assert self._drive(tmp_path, nav_duration_s=33.4, nav_sim_duration_s=29.8) == (
            "30 s sim (33 s wall)"
        )

    def test_names_the_wall_clock_alone_when_no_clock_was_seen(self, tmp_path: Path) -> None:
        assert self._drive(tmp_path, nav_duration_s=33.4, nav_sim_duration_s=None) == "33 s wall"

    def test_names_a_drive_that_never_started(self, tmp_path: Path) -> None:
        assert self._drive(tmp_path, nav_duration_s=None, nav_sim_duration_s=None) == (
            "not attempted"
        )


class TestActorTracks:
    def test_reads_the_driver_log_and_ignores_the_trigger_block(self, tmp_path: Path) -> None:
        bundle = _write_bundle(tmp_path, actor_log=_actor_log())
        tracks, triggers = visualize_run._actor_tracks(bundle, 1)
        assert tracks[0].source == "actor driver"
        assert len(tracks[0].samples) == 300
        assert triggers["dynamic_actor_0"]["t_s"] == 5.0

    def test_reports_no_track_when_the_log_is_absent(self, tmp_path: Path) -> None:
        bundle = _write_bundle(tmp_path)
        assert visualize_run._actor_tracks(bundle, 1) == ([None], {})

    def test_aborts_on_a_log_that_does_not_parse(self, tmp_path: Path) -> None:
        bundle = _write_bundle(tmp_path, actor_log={})
        (bundle / "actor_positions.json").write_text("{not json", encoding="utf-8")
        with pytest.raises(SystemExit, match="not valid JSON"):
            visualize_run._actor_tracks(bundle, 1)


class TestLoadBundle:
    def test_aborts_on_an_incomplete_bundle(self, tmp_path: Path) -> None:
        bundle = _write_bundle(tmp_path)
        (bundle / "result.json").unlink()
        with pytest.raises(SystemExit, match="bundle is incomplete"):
            visualize_run._load_bundle(bundle)

    def test_aborts_on_a_seed_the_schema_rejects(self, tmp_path: Path) -> None:
        bundle = _write_bundle(tmp_path)
        (bundle / "seed.yaml").write_text(
            _SEED_YAML.replace("aisle_width_m: 1.6", "aisle_width_m: 0.9"), encoding="utf-8"
        )
        with pytest.raises(SystemExit, match="does not match the seed schema"):
            visualize_run._load_bundle(bundle)


class TestRenderRun:
    def test_renders_a_still(self, tmp_path: Path) -> None:
        bundle = _write_bundle(tmp_path, actor_log=_actor_log())
        out = visualize_run.render_run(bundle, tmp_path / "run.png")
        assert out.is_file()
        assert out.stat().st_size > 0

    def test_render_is_deterministic(self, tmp_path: Path) -> None:
        bundle = _write_bundle(tmp_path, actor_log=_actor_log())
        a = visualize_run.render_run(bundle, tmp_path / "a.png")
        b = visualize_run.render_run(bundle, tmp_path / "b.png")
        assert hashlib.sha256(a.read_bytes()).hexdigest() == (
            hashlib.sha256(b.read_bytes()).hexdigest()
        )

    def test_both_themes_render_and_differ(self, tmp_path: Path) -> None:
        bundle = _write_bundle(tmp_path, actor_log=_actor_log())
        digests = set()
        for name in ("dark", "light"):
            out = visualize_run.render_run(bundle, tmp_path / f"{name}.png", name)
            digests.add(hashlib.sha256(out.read_bytes()).hexdigest())
        assert len(digests) == 2

    def test_renders_a_bundle_without_an_actor_log(self, tmp_path: Path) -> None:
        bundle = _write_bundle(tmp_path)
        assert visualize_run.render_run(bundle, tmp_path / "run.png").is_file()

    def test_renders_a_bundle_that_saw_no_clock_at_dispatch(self, tmp_path: Path) -> None:
        bundle = _write_bundle(tmp_path, nav_dispatch_sim_s=None, nav_sim_duration_s=None)
        assert visualize_run.render_run(bundle, tmp_path / "run.png").is_file()

    def test_aborts_when_no_robot_position_was_recorded(self, tmp_path: Path) -> None:
        bundle = _write_bundle(tmp_path, metrics={"duration_s": 5.0})
        with pytest.raises(SystemExit, match="no timestamped robot positions"):
            visualize_run.render_run(bundle, tmp_path / "run.png")

    def test_renders_an_animation(self, tmp_path: Path) -> None:
        from matplotlib import animation

        if not animation.FFMpegWriter.isAvailable():
            pytest.skip("ffmpeg is not on PATH")
        short = [
            [round(20.0 + 0.5 * i, 2), round(-14.1 + 0.2 * i, 3), -6.15, 0.0, 0.4] for i in range(5)
        ]
        bundle = _write_bundle(
            tmp_path,
            metrics={"speed_track": short, "engine": "gazebo"},
            nav_dispatch_sim_s=None,
            nav_sim_duration_s=None,
            actor_log=_actor_log(),
        )
        out = visualize_run.render_run(bundle, tmp_path / "run.mp4", playback=5)
        assert out.is_file()
        assert out.stat().st_size > 0

    def test_animation_plays_back_an_over_limit_stretch(self, tmp_path: Path) -> None:
        """The failure-colored stretches the legend names are drawn in the video too."""
        from matplotlib import animation

        if not animation.FFMpegWriter.isAvailable():
            pytest.skip("ffmpeg is not on PATH")
        over = [
            [
                round(20.0 + 0.5 * i, 2),
                round(-14.1 + 0.2 * i, 3),
                -6.15,
                0.0,
                1.4 if i == 2 else 0.4,
            ]
            for i in range(5)
        ]
        bundle = _write_bundle(
            tmp_path,
            metrics={"speed_track": over, "engine": "gazebo"},
            nav_dispatch_sim_s=None,
            nav_sim_duration_s=None,
        )
        out = visualize_run.render_run(bundle, tmp_path / "run.mp4", playback=5)
        assert out.is_file()
        assert out.stat().st_size > 0


class TestPlaybackFrames:
    def test_real_time_lands_the_last_frame_on_the_end(self) -> None:
        frames, step_s = visualize_run._playback_frames(33.25, 1)
        assert step_s == pytest.approx(0.1)
        assert frames == 334
        assert (frames - 1) * step_s >= 33.25

    def test_a_whole_number_factor_scales_the_step(self) -> None:
        frames, step_s = visualize_run._playback_frames(33.25, 2)
        assert step_s == pytest.approx(0.2)
        assert frames == 168

    def test_an_empty_span_still_has_two_frames(self) -> None:
        assert visualize_run._playback_frames(0.0, 1)[0] == 2


class TestTriggerCaptions:
    def test_captions_carry_their_fire_time(self, tmp_path: Path) -> None:
        bundle = _write_bundle(tmp_path, actor_log=_actor_log())
        visualize_run.render_run(bundle, tmp_path / "run.png")
        seed, _ = visualize_run._load_bundle(bundle)
        _, triggers = visualize_run._actor_tracks(bundle, len(seed.actors_dynamic))
        labels: list = []
        fired = visualize_run._draw_triggers(
            _stub_axes(), seed, triggers, labels, [], visualize_run.THEMES["dark"]
        )
        assert fired == {"trigger:0": 5.0}
        assert labels[0].key == "trigger:0"
        assert "fired t=5.0s" in labels[0].text

    def test_a_trigger_that_never_fired_says_so(self, tmp_path: Path) -> None:
        log = _actor_log()
        log["triggers"]["dynamic_actor_0"] = None
        bundle = _write_bundle(tmp_path, actor_log=log)
        seed, _ = visualize_run._load_bundle(bundle)
        _, triggers = visualize_run._actor_tracks(bundle, len(seed.actors_dynamic))
        labels: list = []
        fired = visualize_run._draw_triggers(
            _stub_axes(), seed, triggers, labels, [], visualize_run.THEMES["dark"]
        )
        assert fired == {"trigger:0": None}
        assert "never fired" in labels[0].text


class TestCli:
    def test_rejects_a_missing_bundle(self, tmp_path: Path, capsys) -> None:
        code = visualize_run.main(
            ["--replay", str(tmp_path / "absent"), "--output", str(tmp_path / "out.png")]
        )
        assert code == 2
        assert "replay bundle not found" in capsys.readouterr().err

    def test_rejects_a_playback_factor_below_one(self, tmp_path: Path, capsys) -> None:
        bundle = _write_bundle(tmp_path)
        with pytest.raises(SystemExit) as exit_info:
            visualize_run.main(
                ["--replay", str(bundle), "--output", str(tmp_path / "o.mp4"), "--playback", "0"]
            )
        assert exit_info.value.code == 2
        assert "playback must be a whole number of 1 or more" in capsys.readouterr().err

    def test_renders_through_the_cli(self, tmp_path: Path) -> None:
        bundle = _write_bundle(tmp_path, actor_log=_actor_log())
        out = tmp_path / "cli.png"
        assert visualize_run.main(["--replay", str(bundle), "--output", str(out)]) == 0
        assert out.is_file()


_NO_ACTOR_SEED_YAML = (
    _SEED_YAML.split("  dynamic:")[0] + "constraints:" + _SEED_YAML.split("constraints:")[1]
)

_FORBIDDEN_SEED_YAML = _SEED_YAML.replace(
    "  obstacles:",
    "  forbidden_zones:\n"
    "    - {x_min: -5.0, x_max: -3.0, y_min: -7.0, y_max: -5.0, label: walkway}\n"
    "  obstacles:",
).replace("gates:\n", "gates:\n  forbidden_zone_entry: {max: 0}\n")

_CONTACT_CLEAR = """\
header:
  stamp:
    sec: 123
    nanosec: 0
  frame_id: base_link
states: []
---
"""

_CONTACT_WALL = """\
header:
  stamp:
    sec: 124
    nanosec: 0
  frame_id: base_link
states:
- info: collision between base_link and close_wall
  collision1_name: turtlebot3_waffle::base_link::base_collision
  collision2_name: close_wall::link::collision
  wrenches: []
---
"""


def _line_track(speeds: list[float], y: float = 0.0) -> Track:
    """Return a robot track along ``y`` with one sample per second at x = t."""
    samples = [(float(t), float(t), y, 0.0) for t in range(len(speeds))]
    return Track(samples, "odom stream", tuple(speeds))


def _zone_track(speeds: list[float]) -> Track:
    """Return a track that crosses the seed's blind corner (x 10.6..13.1, y -6.15)."""
    samples = [(float(t), 9.0 + 0.5 * t, -6.15, 0.0) for t in range(len(speeds))]
    return Track(samples, "odom stream", tuple(speeds))


def _with_stream(result: dict, track: Track, origin_s: float = 0.0) -> dict:
    """Return *result* with the odom stream the ceiling gate reads carrying *track*'s speeds."""
    series = [
        [t + origin_s, x, y, yaw, v] for (t, x, y, yaw), v in zip(track.samples, track.speeds)
    ]
    return {**result, "metrics": {**(result.get("metrics") or {}), "speed_track": series}}


def _run_with_over_limit_track(tmp_path: Path):
    """Build a run whose robot exceeds the 1.2 m/s ceiling at t=2 only."""
    seed, result = visualize_run._load_bundle(_write_bundle(tmp_path))
    robot = _line_track([0.4, 0.4, 1.4, 0.4])
    result = _with_stream(result, robot)
    return visualize_run._Run(
        seed=seed,
        result=result,
        robot=robot,
        actors=[None],
        anchored=True,
        notes=[],
        events=[],
        over_limit=visualize_run._over_limit_mask(seed, result, 0.0, robot),
        outline=None,
    )


class TestSpeedMarks:
    _theme = visualize_run.THEMES["dark"]

    def _seed(self, tmp_path: Path):
        seed, _ = visualize_run._load_bundle(_write_bundle(tmp_path))
        return seed

    def test_over_limit_mask_applies_the_zone_limit_inside_its_core(self, tmp_path: Path) -> None:
        """0.5 m/s is under the 1.2 ceiling outside the zone and over the 0.3 limit inside it."""
        track = _zone_track([0.5] * 10)
        mask = visualize_run._over_limit_mask(self._seed(tmp_path), {}, 0.0, track)
        inside = [10.6 <= s[1] <= 13.1 for s in track.samples]
        assert mask == inside

    def test_over_limit_mask_applies_the_ceiling_everywhere(self, tmp_path: Path) -> None:
        track = _line_track([1.0, 1.3, 1.0])
        result = _with_stream({}, track)
        assert visualize_run._over_limit_mask(self._seed(tmp_path), result, 0.0, track) == [
            False,
            True,
            False,
        ]

    def test_site_policy_replaces_the_seed_ceiling(self, tmp_path: Path) -> None:
        track = _line_track([1.3])
        result = {"site_policy": {"speed_limit_mps": 1.5, "speed_zone_limits_mps": {}}}
        result = _with_stream(result, track)
        assert visualize_run._over_limit_mask(self._seed(tmp_path), result, 0.0, track) == [False]

    def _seed_without(self, tmp_path: Path, gate_line: str):
        """Load the fixture seed with one gate line dropped from its gates block."""
        assert gate_line in _SEED_YAML
        bundle = _write_bundle(tmp_path, seed_yaml=_SEED_YAML.replace(gate_line, ""))
        seed, _ = visualize_run._load_bundle(bundle)
        return seed

    def test_an_unarmed_ceiling_gate_leaves_the_path_unmarked(self, tmp_path: Path) -> None:
        """A site limit no gate in the seed judges must not color the path."""
        seed = self._seed_without(tmp_path, "  max_speed_mps: {max: 1.2}\n")
        result = {"site_policy": {"speed_limit_mps": 0.5, "speed_zone_limits_mps": {}}}
        track = _line_track([1.3, 1.4])
        result = _with_stream(result, track)
        assert visualize_run._over_limit_mask(seed, result, 0.0, track) == [False, False]

    def test_an_unarmed_zone_gate_leaves_the_zone_unmarked(self, tmp_path: Path) -> None:
        seed = self._seed_without(tmp_path, "  speed_zone_violation: {max: 0}\n")
        assert not any(visualize_run._over_limit_mask(seed, {}, 0.0, _zone_track([0.5] * 10)))

    def test_over_limit_segments_stop_at_the_playback_instant(self, tmp_path: Path) -> None:
        """Playback grows the failure-colored stretches with the trail, not ahead of it."""
        run = _run_with_over_limit_track(tmp_path)
        assert visualize_run._over_limit_segments(run, 1.0) == []
        assert len(visualize_run._over_limit_segments(run, 3.0)) == 2
        assert len(visualize_run._over_limit_segments(run)) == 2

    def test_marks_the_zone_violation_and_the_over_ceiling_peak(self, tmp_path: Path) -> None:
        speeds = [0.2] * 10
        speeds[5] = speeds[6] = 0.5
        speeds[1] = 1.4
        track = _zone_track(speeds)
        events = visualize_run._speed_events(
            self._seed(tmp_path), _with_stream({}, track), 0.0, track, self._theme
        )
        captions = [event.caption for event in events]
        assert any(caption.startswith("0.50 m/s in zone 0") for caption in captions)
        assert "peak 1.40 m/s over the 1.20 m/s ceiling" in captions
        assert all(event.kind == "speed" for event in events)

    def test_the_zone_mark_is_placed_at_the_excursions_peak_sample(self, tmp_path: Path) -> None:
        speeds = [0.2] * 10
        speeds[5], speeds[6], speeds[7] = 0.5, 0.6, 0.5
        track = _zone_track(speeds)
        events = visualize_run._speed_events(
            self._seed(tmp_path), _with_stream({}, track), 0.0, track, self._theme
        )
        zone_marks = [(event.t_s, event.caption) for event in events if "in zone" in event.caption]
        assert len(zone_marks) == 1
        assert zone_marks[0][0] == pytest.approx(6.0)
        assert zone_marks[0][1].startswith("0.60 m/s in zone 0")

    def test_says_nothing_when_the_gates_are_not_armed(self, tmp_path: Path) -> None:
        seed = self._seed(tmp_path)
        gates = seed.gates.model_copy(update={"speed_zone_violation": None, "max_speed_mps": None})
        seed = seed.model_copy(update={"gates": gates})
        track = _zone_track([1.4] * 10)
        result = _with_stream({}, track)
        assert visualize_run._speed_events(seed, result, 0.0, track, self._theme) == []

    def test_ceiling_marks_follow_the_gate_source_not_the_drawn_track(self, tmp_path: Path) -> None:
        """An engine ground-truth track is painted where the judged odom reading was over."""
        seed = self._seed(tmp_path)
        truth = Track(
            [(float(t), float(t), 0.0, 0.0) for t in range(3)], "engine ground truth", (1.4,) * 3
        )
        result = _with_stream({}, _line_track([0.5, 1.3, 0.5]))
        assert visualize_run._over_limit_mask(seed, result, 0.0, truth) == [False, True, False]
        events = visualize_run._speed_events(seed, result, 0.0, truth, self._theme)
        assert [(event.t_s, event.caption) for event in events] == [
            (1.0, "peak 1.30 m/s over the 1.20 m/s ceiling")
        ]

    def test_a_peak_the_gate_source_cannot_place_is_not_marked(self, tmp_path: Path) -> None:
        seed = self._seed(tmp_path)
        truth = Track(
            [(float(t), float(t), 0.0, 0.0) for t in range(3)], "engine ground truth", (1.4,) * 3
        )
        assert visualize_run._over_limit_mask(seed, {}, 0.0, truth) == [False] * 3
        assert visualize_run._speed_events(seed, {}, 0.0, truth, self._theme) == []

    def test_ceiling_series_is_the_rosbag_when_the_gate_read_it(self, tmp_path: Path) -> None:
        seed = self._seed(tmp_path)
        track = _line_track([0.5, 0.5, 0.5])
        result = _with_stream({}, _line_track([1.5, 1.5, 1.5]), origin_s=100.0)
        result["metrics"]["rosbag_metrics"] = {
            "max_speed_mps": 1.3,
            "first_stamp_s": 100.0,
            "speed_samples": [[0.0, 0.5], [1.0, 1.3], [2.0, 0.5]],
        }
        assert visualize_run._over_limit_mask(seed, result, 100.0, track) == [False, True, False]
        events = visualize_run._speed_events(seed, result, 100.0, track, self._theme)
        assert [(event.t_s, event.x) for event in events] == [(1.0, 1.0)]


class TestOtherMarks:
    _theme = visualize_run.THEMES["dark"]

    def test_forbidden_entries_are_marked_once_per_entry(self, tmp_path: Path) -> None:
        seed, _ = visualize_run._load_bundle(
            _write_bundle(tmp_path, seed_yaml=_FORBIDDEN_SEED_YAML)
        )
        xs = [-6.0, -4.0, -4.5, -2.0, -4.0]
        track = Track([(float(t), x, -6.0, 0.0) for t, x in enumerate(xs)], "odom stream")
        events = visualize_run._forbidden_entries(seed, track, self._theme)
        assert [(event.kind, event.t_s, event.caption) for event in events] == [
            ("forbidden", 1.0, "entered walkway"),
            ("forbidden", 4.0, "entered walkway"),
        ]

    def test_collision_marks_come_from_the_gzipped_contact_stream(self, tmp_path: Path) -> None:
        import gzip

        bundle = _write_bundle(tmp_path)
        with gzip.open(bundle / "contacts.log.gz", "wt", encoding="utf-8") as fh:
            fh.write(_CONTACT_CLEAR + _CONTACT_WALL)
        track = _line_track([0.2] * 30)
        events = visualize_run._collision_events(bundle, 100.0, track, self._theme)
        assert len(events) == 1
        assert (events[0].kind, events[0].t_s, events[0].x) == ("collision", 24.0, 24.0)

    def test_no_contact_stream_means_no_collision_marks(self, tmp_path: Path) -> None:
        bundle = _write_bundle(tmp_path)
        assert visualize_run._collision_events(bundle, 0.0, _line_track([0.2]), self._theme) == []

    def test_closest_approach_is_the_world_reading_placed_on_the_track(self) -> None:
        result = {
            "metrics": {
                "min_clearance_m": 0.29,
                "min_clearance_stamp_s": 103.0,
                "clearance_body": "dynamic_actor_0 (human)",
            }
        }
        event = visualize_run._clearance_event(result, 100.0, _line_track([0.2] * 10), self._theme)
        assert (event.kind, event.t_s, event.x, event.caption) == (
            "clearance",
            3.0,
            3.0,
            "clearance 0.29 m to dynamic_actor_0 (human)",
        )

    def test_no_mark_without_a_reading(self) -> None:
        track = _line_track([0.2] * 10)
        unstamped = {"metrics": {"min_clearance_m": 0.29}}
        assert visualize_run._clearance_event(unstamped, 100.0, track, self._theme) is None
        skipped = {"metrics": {"clearance_skip_reason": "the robot's outline is unknown"}}
        assert visualize_run._clearance_event(skipped, 100.0, track, self._theme) is None

    def test_closest_approach_marks_without_a_body_or_a_gate(self) -> None:
        """A run that measured clearance gets the mark whether or not the seed judges it."""
        result = {"metrics": {"min_clearance_m": 0.29, "min_clearance_stamp_s": 103.0}}
        event = visualize_run._clearance_event(result, 100.0, _line_track([0.2] * 10), self._theme)
        assert event.caption == "clearance 0.29 m"


class TestBodyGeometry:
    def test_robot_polygon_is_placed_and_rotated(self) -> None:
        placed = visualize_run._robot_polygon(_SQUARE_OUTLINE, 1.0, 2.0, math.pi / 2)
        assert placed[0] == pytest.approx((1.2, 1.8))


class TestSpecText:
    def test_nav_text_names_the_timeout_reason(self) -> None:
        result = {"nav_status": "timeout", "nav_timeout_reason": "sim_clock_stalled"}
        assert visualize_run._nav_text(result) == "timeout (sim clock stalled)"
        assert visualize_run._nav_text({"nav_status": "succeeded"}) == "succeeded"

    def test_legend_names_only_the_marks_present(self, tmp_path: Path) -> None:
        seed, _ = visualize_run._load_bundle(_write_bundle(tmp_path))
        theme = visualize_run.THEMES["dark"]
        events = [
            visualize_run._Event("collision", 1.0, 0.0, 0.0, "collision", theme.zone_forbidden)
        ]
        geometry = visualize_run.build_layout_geometry(seed)
        labels = [
            h.get_label()
            for h in visualize_run._legend_handles(
                seed, geometry, True, [None], events, True, theme
            )
        ]
        assert "Collision" in labels
        assert "Over the speed limit" in labels
        assert "Forbidden-zone entry" not in labels

    def test_closest_approach_is_keyed_in_the_clearance_color(self, tmp_path: Path) -> None:
        """The closest-approach mark is keyed in the clearance color, not the robot's white."""
        seed, _ = visualize_run._load_bundle(_write_bundle(tmp_path))
        theme = visualize_run.THEMES["dark"]
        events = [visualize_run._Event("clearance", 2.0, 0.0, 0.0, "c", theme.zone_speed)]
        geometry = visualize_run.build_layout_geometry(seed)
        handles = visualize_run._legend_handles(seed, geometry, True, [None], events, False, theme)
        lines = [h for h in handles if isinstance(h, visualize_run.floorplan.mlines.Line2D)]
        keyed = {h.get_label(): h.get_color() for h in lines}
        assert keyed["Closest approach"] == theme.zone_speed


class TestRenderMarks:
    def test_renders_a_run_with_every_kind_of_mark(self, tmp_path: Path) -> None:
        import gzip

        track = _speed_track()
        track[120][4] = 1.4
        metrics = {
            "speed_track": track,
            "min_clearance_m": 0.3,
            "min_clearance_stamp_s": 25.0,
            "rosbag_metrics": {"first_stamp_s": 0.0, "speed_track": []},
            "engine": "gazebo",
        }
        bundle = _write_bundle(tmp_path, metrics=metrics, actor_log=_actor_log())
        with gzip.open(bundle / "contacts.log.gz", "wt", encoding="utf-8") as fh:
            fh.write(_CONTACT_CLEAR + _CONTACT_WALL.replace("sec: 124", "sec: 30"))
        out = visualize_run.render_run(bundle, tmp_path / "marks.png")
        assert out.is_file()

    def test_renders_the_outline_and_the_stream_clearance_mark(self, tmp_path: Path) -> None:
        metrics = {
            "speed_track": _speed_track(),
            "min_clearance_m": 0.31,
            "min_clearance_stamp_s": 30.0,
            "engine": "gazebo",
        }
        bundle = _write_bundle(tmp_path, metrics=metrics, actor_log=_actor_log())
        result_path = bundle / "result.json"
        result = json.loads(result_path.read_text(encoding="utf-8"))
        result["robot_outline"] = _SQUARE_OUTLINE.model_dump()
        result_path.write_text(json.dumps(result), encoding="utf-8")
        assert visualize_run.render_run(bundle, tmp_path / "outline.png").is_file()
