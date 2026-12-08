# SPDX-License-Identifier: MIT
"""Tests for the recorded moving-actor margin measurement."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

from simsentry.scenarios.loader import load_seed

# The margin tool is a repo-root dev tool outside the installed package, so
# it loads by path rather than by import. @dataclass resolves its own module
# out of sys.modules, so the entry must exist before the module body runs.
_TOOL_PATH = Path(__file__).resolve().parents[2] / "tools" / "actor_margin.py"
_spec = importlib.util.spec_from_file_location("actor_margin", _TOOL_PATH)
actor_margin = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = actor_margin
_spec.loader.exec_module(actor_margin)

_SQUARE_FOOTPRINT = [(-0.2, -0.15), (0.2, -0.15), (0.2, 0.15), (-0.2, 0.15)]

_ROUTE_Y = 2.1
"""The seed's lane down the 3.0 m aisle spanning y 1.25 to 4.25."""

_SEED_YAML = """\
id: wh_nav_adv_900
pack: warehouse_nav_v1
seed: 200000900

layout:
  archetype: tight_aisle
  aisle_width_m: 3.0
  shelf_height_m: 5.0
  num_aisles: 6
  surface: dry_concrete

actors:
  robot:
    start: {x: -3.7, y: 2.1, yaw: 0.0}
    goal:  {x: 3.7, y: 2.1, yaw: 0.0}
  dynamic:
    - type: forklift
      behavior: traverse
      speed_mps: 0.3
      distance_m: 9.0
      trigger: {x: -1.70, y: 2.10, radius_m: 1.5}
      start: {x: 6.37, y: 3.6, yaw: 3.1416}

constraints:
  max_runtime_s: 240

gates:
  collisions: {max: 0}
  goal_reached: true

tags: [adversarial, oncoming_traffic]
"""


def _seed(tmp_path: Path, yaml_text: str = _SEED_YAML):
    path = tmp_path / "seed.yaml"
    path.write_text(yaml_text, encoding="utf-8")
    return load_seed(path)


def _straight_track(
    *, y: float = _ROUTE_Y, speed: float = 0.26, t0: float = 20.0, step_s: float = 0.5
) -> list[list[float]]:
    """A constant-speed drive east down the lane from x=-3.7 to x=3.7."""
    track = []
    t, x = t0, -3.7
    while x <= 3.7:
        track.append([round(t, 3), round(x, 4), y, 0.0, speed])
        t += step_s
        x += speed * step_s
    return track


def _result(track: list[list[float]], **overrides) -> dict:
    result = {
        "seed_id": "wh_nav_adv_900",
        "status": "passed",
        "engine": "gazebo",
        "nav_dispatch_sim_s": 20.0,
        "metrics": {
            "min_clearance_m": 0.42,
            "collision_count": 0,
            "speed_track": track,
            "ground_truth_speed_track": [],
            "engine": "gazebo",
        },
        "robot_outline": {
            "footprint": _SQUARE_FOOTPRINT,
            "footprint_source": "config",
        },
    }
    result.update(overrides)
    return result


class TestRobotTrack:
    def test_engine_ground_truth_wins(self) -> None:
        metrics = {
            "ground_truth_speed_track": [[1.0, 2.0, 3.0, 0.0, 0.5]],
            "rosbag_metrics": {"speed_track": [[0.0, 9.0, 9.0, 0.0, 0.1]], "first_stamp_s": 5.0},
            "speed_track": [[7.0, 8.0, 8.0, 0.0, 0.2]],
        }
        assert actor_margin.robot_track(metrics) == [(1.0, 2.0, 3.0, 0.0, 0.5)]

    def test_rosbag_stamps_are_shifted_onto_the_simulator_clock(self) -> None:
        metrics = {
            "rosbag_metrics": {"speed_track": [[0.0, 1.0, 2.0, 0.0, 0.1]], "first_stamp_s": 19.5},
            "speed_track": [[7.0, 8.0, 8.0, 0.0, 0.2]],
        }
        assert actor_margin.robot_track(metrics) == [(19.5, 1.0, 2.0, 0.0, 0.1)]

    def test_a_bag_without_a_first_stamp_falls_back_to_the_stream(self) -> None:
        metrics = {
            "rosbag_metrics": {"speed_track": [[0.0, 1.0, 2.0, 0.0, 0.1]]},
            "speed_track": [[7.0, 8.0, 8.0, 0.0, 0.2]],
        }
        assert actor_margin.robot_track(metrics) == [(7.0, 8.0, 8.0, 0.0, 0.2)]

    def test_a_run_with_no_track_reads_empty(self) -> None:
        assert actor_margin.robot_track({}) == []


class TestActorAnchor:
    def test_a_trigger_anchors_where_the_path_first_enters_it(self, tmp_path: Path) -> None:
        seed = _seed(tmp_path)
        track = _straight_track()

        anchor = actor_margin.actor_anchor_s(seed.actors_dynamic[0], track, 20.0)

        assert anchor is not None
        entry = next(s for s in track if s[0] == anchor)
        assert math.hypot(entry[1] + 1.70, entry[2] - 2.10) <= 1.5
        earlier = [s for s in track if s[0] < anchor]
        assert all(math.hypot(s[1] + 1.70, s[2] - 2.10) > 1.5 for s in earlier)

    def test_an_untriggered_actor_anchors_at_goal_dispatch(self, tmp_path: Path) -> None:
        yaml_text = _SEED_YAML.replace("      trigger: {x: -1.70, y: 2.10, radius_m: 1.5}\n", "")
        seed = _seed(tmp_path, yaml_text)

        assert actor_margin.actor_anchor_s(seed.actors_dynamic[0], _straight_track(), 20.0) == 20.0

    def test_a_trigger_the_path_never_enters_has_no_anchor(self, tmp_path: Path) -> None:
        seed = _seed(tmp_path)
        away = [[t, x, y + 40.0, yaw, v] for t, x, y, yaw, v in _straight_track()]

        assert actor_margin.actor_anchor_s(seed.actors_dynamic[0], away, 20.0) is None


class TestInterpolate:
    _WAYPOINTS = [(0.0, 0.0, 0.0), (10.0, 10.0, 0.0)]

    def test_before_the_first_waypoint_holds_the_first_pose(self) -> None:
        assert actor_margin._interpolate(self._WAYPOINTS, -5.0) == (0.0, 0.0)

    def test_after_the_last_waypoint_holds_the_last_pose(self) -> None:
        assert actor_margin._interpolate(self._WAYPOINTS, 99.0) == (10.0, 0.0)

    def test_between_waypoints_reads_the_fraction(self) -> None:
        assert actor_margin._interpolate(self._WAYPOINTS, 2.5) == pytest.approx((2.5, 0.0))

    def test_a_hold_leg_keeps_its_pose(self) -> None:
        waypoints = [(0.0, 0.0, 0.0), (4.0, 2.0, 0.0), (9.0, 2.0, 0.0), (13.0, 4.0, 0.0)]
        assert actor_margin._interpolate(waypoints, 6.0) == pytest.approx((2.0, 0.0))


class TestBodyGap:
    _SIZE = (2.5, 1.2)

    def test_a_body_beside_the_box_reads_the_lateral_gap(self) -> None:
        gap = actor_margin._body_gap_m(_SQUARE_FOOTPRINT, 0.0, -1.5, 0.0, 0.0, 0.0, 0.0, self._SIZE)
        assert gap == pytest.approx(1.5 - 0.6 - 0.15)

    def test_a_body_beyond_the_end_reads_the_longitudinal_gap(self) -> None:
        gap = actor_margin._body_gap_m(_SQUARE_FOOTPRINT, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, self._SIZE)
        assert gap == pytest.approx(3.0 - 1.25 - 0.2)

    def test_overlapping_bodies_read_zero(self) -> None:
        gap = actor_margin._body_gap_m(_SQUARE_FOOTPRINT, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, self._SIZE)
        assert gap == 0.0

    def test_the_actor_yaw_turns_the_box(self) -> None:
        gap = actor_margin._body_gap_m(
            _SQUARE_FOOTPRINT, 0.0, -1.5, 0.0, 0.0, 0.0, math.pi / 2.0, self._SIZE
        )
        assert gap == pytest.approx(1.5 - 1.25 - 0.15)

    def test_the_robot_yaw_turns_the_outline(self) -> None:
        gap = actor_margin._body_gap_m(
            _SQUARE_FOOTPRINT, 0.0, -1.5, math.pi / 2.0, 0.0, 0.0, 0.0, self._SIZE
        )
        assert gap == pytest.approx(1.5 - 0.6 - 0.2)


class TestDriverResidual:
    """The modeled actor path is checked against the poses the engine applied, on the sim clock."""

    @staticmethod
    def _write_log(run_dir: Path, samples: list[list[float]]) -> Path:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "actor_positions.json").write_text(
            json.dumps({"dynamic_actor_0": samples}), encoding="utf-8"
        )
        return run_dir / "result.json"

    def test_a_faithful_recording_reads_zero(self, tmp_path: Path) -> None:
        seed = _seed(tmp_path)
        track = _straight_track()
        actor = seed.actors_dynamic[0]
        waypoints = actor_margin.actor_timed_path(actor)
        anchor = actor_margin.actor_anchor_s(actor, track, 20.0)
        samples = [
            [t, *actor_margin._interpolate(waypoints, t - anchor), math.pi]
            for t, _, _, _, _ in track[::6]
        ]
        run_path = self._write_log(tmp_path / "run", samples)

        residual = actor_margin.driver_residual_m(run_path, 0, waypoints, anchor)

        assert residual == pytest.approx(0.0, abs=1e-3)

    def test_a_late_actor_reads_its_lag(self, tmp_path: Path) -> None:
        seed = _seed(tmp_path)
        track = _straight_track()
        actor = seed.actors_dynamic[0]
        waypoints = actor_margin.actor_timed_path(actor)
        anchor = actor_margin.actor_anchor_s(actor, track, 20.0)
        samples = [
            [t, *actor_margin._interpolate(waypoints, t - anchor - 2.0), math.pi]
            for t, _, _, _, _ in track[::6]
        ]
        run_path = self._write_log(tmp_path / "run", samples)

        residual = actor_margin.driver_residual_m(run_path, 0, waypoints, anchor)

        assert residual == pytest.approx(0.3 * 2.0, abs=0.05)

    def test_a_run_without_a_log_reads_none(self, tmp_path: Path) -> None:
        seed = _seed(tmp_path)
        waypoints = actor_margin.actor_timed_path(seed.actors_dynamic[0])
        run_path = tmp_path / "run" / "result.json"
        run_path.parent.mkdir(parents=True, exist_ok=True)

        assert actor_margin.driver_residual_m(run_path, 0, waypoints, 20.0) is None

    def test_a_log_without_this_actor_reads_none(self, tmp_path: Path) -> None:
        seed = _seed(tmp_path)
        waypoints = actor_margin.actor_timed_path(seed.actors_dynamic[0])
        run_path = self._write_log(tmp_path / "run", [])

        assert actor_margin.driver_residual_m(run_path, 0, waypoints, 20.0) is None


class TestMeasureEncounter:
    def test_a_lane_pass_reads_the_designed_margin(self, tmp_path: Path) -> None:
        """The robot holds its line and clears the forklift by the authored gap."""
        seed = _seed(tmp_path)

        row = actor_margin.measure_encounter(seed, 0, _result(_straight_track()), tmp_path, (1.0,))

        assert row is not None
        assert row.min_gap_m == pytest.approx(3.6 - 0.6 - _ROUTE_Y - 0.15, abs=0.02)
        assert row.yield_m == pytest.approx(0.0, abs=1e-3)
        assert row.actor_type == "forklift"
        assert row.collisions == 0

    def test_a_robot_that_moves_aside_reads_its_offset(self, tmp_path: Path) -> None:
        """A drive that leaves the lane part way in reads the line at each gap it passed."""
        seed = _seed(tmp_path)
        track = [
            [t, x, y - 0.4 if x > -0.5 else y, yaw, v] for t, x, y, yaw, v in _straight_track()
        ]

        row = actor_margin.measure_encounter(seed, 0, _result(track), tmp_path, (4.0, 1.0))

        assert row.yield_m == pytest.approx(0.4, abs=1e-3)
        assert row.yield_at_gap_m["4.0"] == pytest.approx(0.0, abs=1e-3)
        assert row.yield_at_gap_m["1.0"] == pytest.approx(0.4, abs=1e-3)
        assert row.min_gap_m == pytest.approx(3.6 - 0.6 - (_ROUTE_Y - 0.4) - 0.15, abs=0.02)

    def test_a_run_with_no_outline_is_not_measured(self, tmp_path: Path) -> None:
        seed = _seed(tmp_path)
        result = _result(_straight_track())
        del result["robot_outline"]

        assert actor_margin.measure_encounter(seed, 0, result, tmp_path, (1.0,)) is None

    def test_a_stationary_actor_is_not_measured(self, tmp_path: Path) -> None:
        yaml_text = _SEED_YAML.replace("behavior: traverse", "behavior: stationary")
        for line in (
            "      speed_mps: 0.3\n",
            "      distance_m: 9.0\n",
            "      trigger: {x: -1.70, y: 2.10, radius_m: 1.5}\n",
        ):
            yaml_text = yaml_text.replace(line, "")
        seed = _seed(tmp_path, yaml_text)

        assert (
            actor_margin.measure_encounter(seed, 0, _result(_straight_track()), tmp_path, (1.0,))
            is None
        )

    def test_an_actor_whose_trigger_never_fires_is_not_measured(self, tmp_path: Path) -> None:
        seed = _seed(tmp_path)
        away = [[t, x, y + 40.0, yaw, v] for t, x, y, yaw, v in _straight_track()]

        assert actor_margin.measure_encounter(seed, 0, _result(away), tmp_path, (1.0,)) is None


class TestMeasureTree:
    def _bundle(self, root: Path, name: str, result: dict) -> Path:
        run = root / name
        run.mkdir(parents=True)
        (run / "result.json").write_text(json.dumps(result), encoding="utf-8")
        return run

    def test_every_run_under_the_root_is_measured(self, tmp_path: Path) -> None:
        seed_dir = tmp_path / "seeds"
        seed_dir.mkdir()
        (seed_dir / "wh_nav_adv_900.yaml").write_text(_SEED_YAML, encoding="utf-8")
        runs = tmp_path / "runs"
        self._bundle(runs, "pass01", _result(_straight_track()))
        self._bundle(runs, "pass02", _result(_straight_track()))

        rows, skipped = actor_margin.measure_tree(
            [runs], actor_margin.seed_index([seed_dir]), (1.0,)
        )

        assert len(rows) == 2
        assert skipped == []

    def test_a_bundled_seed_is_preferred_over_the_index(self, tmp_path: Path) -> None:
        runs = tmp_path / "runs"
        run = self._bundle(runs, "pass01", _result(_straight_track()))
        (run / "seed.yaml").write_text(_SEED_YAML, encoding="utf-8")

        rows, skipped = actor_margin.measure_tree([runs], {}, (1.0,))

        assert len(rows) == 1
        assert skipped == []

    def test_a_run_with_no_seed_is_reported_as_skipped(self, tmp_path: Path) -> None:
        runs = tmp_path / "runs"
        self._bundle(runs, "pass01", _result(_straight_track()))

        rows, skipped = actor_margin.measure_tree([runs], {}, (1.0,))

        assert rows == []
        assert "no seed for wh_nav_adv_900" in skipped[0]

    def test_a_seed_with_no_moving_actor_is_reported_as_skipped(self, tmp_path: Path) -> None:
        head, tail = _SEED_YAML.split("  dynamic:")
        yaml_text = head + tail.split("\n\n", 1)[1]
        seed_dir = tmp_path / "seeds"
        seed_dir.mkdir()
        (seed_dir / "wh_nav_adv_900.yaml").write_text(yaml_text, encoding="utf-8")
        runs = tmp_path / "runs"
        self._bundle(runs, "pass01", _result(_straight_track()))

        rows, skipped = actor_margin.measure_tree(
            [runs], actor_margin.seed_index([seed_dir]), (1.0,)
        )

        assert rows == []
        assert "no measurable moving actor" in skipped[0]


class TestMain:
    def test_a_measured_tree_prints_a_table_and_writes_rows(
        self, tmp_path: Path, capsys: pytest.CaptureFixture
    ) -> None:
        seed_dir = tmp_path / "seeds"
        seed_dir.mkdir()
        (seed_dir / "wh_nav_adv_900.yaml").write_text(_SEED_YAML, encoding="utf-8")
        runs = tmp_path / "runs" / "pass01"
        runs.mkdir(parents=True)
        (runs / "result.json").write_text(json.dumps(_result(_straight_track())), encoding="utf-8")
        rows_path = tmp_path / "rows.jsonl"

        code = actor_margin.main(
            [str(tmp_path / "runs"), "--seeds", str(seed_dir), "--json", str(rows_path)]
        )

        assert code == 0
        assert "wh_nav_adv_900" in capsys.readouterr().out
        (row,) = [json.loads(line) for line in rows_path.read_text().splitlines()]
        assert row["actor_type"] == "forklift"

    def test_an_empty_tree_exits_nonzero(
        self, tmp_path: Path, capsys: pytest.CaptureFixture
    ) -> None:
        empty = tmp_path / "runs"
        empty.mkdir()

        assert actor_margin.main([str(empty)]) == 1
        assert "No measurable encounters found." in capsys.readouterr().out
