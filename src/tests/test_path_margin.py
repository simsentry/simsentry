# SPDX-License-Identifier: MIT
"""Tests for the recorded-path margin measurement."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from simsentry.scenarios.loader import load_seed

# The margin tool is a repo-root dev tool outside the installed package, so
# it loads by path rather than by import. @dataclass resolves its own module
# out of sys.modules, so the entry must exist before the module body runs.
_TOOL_PATH = Path(__file__).resolve().parents[2] / "tools" / "path_margin.py"
_spec = importlib.util.spec_from_file_location("path_margin", _TOOL_PATH)
path_margin = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = path_margin
_spec.loader.exec_module(path_margin)

_SQUARE_FOOTPRINT = [(-0.2, -0.1), (0.2, -0.1), (0.2, 0.1), (-0.2, 0.1)]

_AISLE_Y = -6.75
"""A line down the 1.6 m aisle 0.2 m off the south rack face, clear of the stray pallet."""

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
    - type: forklift
      behavior: stationary
      start: {x: -6.0, y: -4.5, yaw: 0.0}

constraints:
  max_runtime_s: 300

gates:
  collisions: {max: 0}
  min_clearance_m: {min: 0.10}
  goal_reached: true

tags: [basic, narrow]
"""


def _seed(tmp_path: Path, yaml_text: str = _SEED_YAML):
    path = tmp_path / "seed.yaml"
    path.write_text(yaml_text, encoding="utf-8")
    return load_seed(path)


def _result(track: list[list[float]], **overrides) -> dict:
    result = {
        "seed_id": "wh_nav_bas_009",
        "status": "passed",
        "engine": "gazebo",
        "metrics": {
            "min_clearance_m": 0.42,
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


class TestDistanceToPolygon:
    _UNIT_SQUARE = np.array([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])

    def test_point_beside_an_edge_reads_the_perpendicular_gap(self) -> None:
        d = path_margin._distance_to_polygon(np.array([(1.5, 0.5)]), self._UNIT_SQUARE)
        assert d == pytest.approx([0.5])

    def test_point_beyond_a_corner_reads_the_diagonal(self) -> None:
        d = path_margin._distance_to_polygon(np.array([(2.0, 2.0)]), self._UNIT_SQUARE)
        assert d == pytest.approx([math.hypot(1.0, 1.0)])

    def test_point_inside_reads_zero(self) -> None:
        d = path_margin._distance_to_polygon(np.array([(0.5, 0.5)]), self._UNIT_SQUARE)
        assert d == pytest.approx([0.0])

    def test_clockwise_winding_reads_the_same(self) -> None:
        reversed_square = self._UNIT_SQUARE[::-1].copy()
        points = np.array([(1.5, 0.5), (0.5, 0.5)])
        assert path_margin._distance_to_polygon(points, reversed_square) == pytest.approx(
            path_margin._distance_to_polygon(points, self._UNIT_SQUARE)
        )

    def test_leading_dimensions_are_preserved(self) -> None:
        points = np.zeros((3, 4, 2))
        assert path_margin._distance_to_polygon(points, self._UNIT_SQUARE).shape == (3, 4)


class TestSeparation:
    _BOX = np.array([(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)])
    _FOOTPRINT = np.array(_SQUARE_FOOTPRINT)

    def test_broadside_gap_subtracts_the_half_width(self) -> None:
        gap = path_margin._separation(
            self._FOOTPRINT, np.array([(1.0, 3.0)]), np.array([0.0]), self._BOX
        )
        assert gap == pytest.approx([0.9])

    def test_rotating_the_body_presents_its_long_side(self) -> None:
        gap = path_margin._separation(
            self._FOOTPRINT, np.array([(1.0, 3.0)]), np.array([math.pi / 2]), self._BOX
        )
        assert gap == pytest.approx([0.8])

    def test_a_corner_is_the_closest_feature_on_a_diagonal_approach(self) -> None:
        gap = path_margin._separation(
            self._FOOTPRINT, np.array([(3.0, 3.0)]), np.array([math.pi / 4]), self._BOX
        )
        assert gap == pytest.approx([math.hypot(1.0, 1.0) - 0.2], abs=1e-9)

    def test_overlap_reads_zero(self) -> None:
        gap = path_margin._separation(
            self._FOOTPRINT, np.array([(1.0, 1.0)]), np.array([0.0]), self._BOX
        )
        assert gap == pytest.approx([0.0])


class TestStaticBodies:
    def test_a_stationary_actor_is_a_static_face(self, tmp_path: Path) -> None:
        bodies, moving = path_margin.static_bodies(_seed(tmp_path))
        assert "forklift_1" in {b.name for b in bodies}

    def test_a_moving_actor_is_counted_and_left_out(self, tmp_path: Path) -> None:
        bodies, moving = path_margin.static_bodies(_seed(tmp_path))
        assert moving == 1
        assert not any(b.name.startswith("human") for b in bodies)

    def test_a_seed_obstacle_is_a_static_face(self, tmp_path: Path) -> None:
        bodies, _ = path_margin.static_bodies(_seed(tmp_path))
        assert any(b.name.startswith("obstacle@") for b in bodies)

    def test_a_stationary_forklift_carries_its_declared_extent(self, tmp_path: Path) -> None:
        bodies, _ = path_margin.static_bodies(_seed(tmp_path))
        forklift = next(b for b in bodies if b.name == "forklift_1")
        xs = [x for x, _ in forklift.vertices]
        assert max(xs) - min(xs) == pytest.approx(2.5)


class TestRobotTrack:
    def test_prefers_the_engine_ground_truth_track(self) -> None:
        samples, source = path_margin.robot_track(
            {
                "ground_truth_speed_track": [[1.0, 2.0, 3.0, 0.4, 0.2]],
                "rosbag_metrics": {
                    "speed_track": [[0.0, 9.0, 9.0, 0.0, 0.0]],
                    "first_stamp_s": 5.0,
                },
                "speed_track": [[0.0, 8.0, 8.0, 0.0, 0.0]],
            }
        )
        assert source == "engine ground truth"
        assert samples.tolist() == [[1.0, 2.0, 3.0, 0.4]]

    def test_falls_back_to_the_rosbag_and_anchors_its_stamps(self) -> None:
        samples, source = path_margin.robot_track(
            {
                "ground_truth_speed_track": [],
                "rosbag_metrics": {
                    "speed_track": [[1.0, 2.0, 3.0, 0.0, 0.2]],
                    "first_stamp_s": 5.0,
                },
                "speed_track": [[0.0, 8.0, 8.0, 0.0, 0.0]],
            }
        )
        assert source == "rosbag"
        assert samples[0, 0] == pytest.approx(6.0)

    def test_falls_back_to_the_odom_stream(self) -> None:
        samples, source = path_margin.robot_track({"speed_track": [[1.0, 2.0, 3.0, 0.0, 0.2]]})
        assert source == "odom stream"

    def test_no_recorded_path_reads_none(self) -> None:
        assert path_margin.robot_track({"speed_track": [], "rosbag_metrics": {}}) is None


class TestHeadingChange:
    def test_a_straight_run_reads_no_turn(self) -> None:
        samples = np.array([[t / 10.0, t / 10.0, 0.0, 0.0] for t in range(100)])
        assert path_margin._heading_change_deg(samples, 50) == pytest.approx(0.0)

    def test_a_turn_inside_the_window_is_reported(self) -> None:
        samples = np.array([[t / 10.0, 0.0, 0.0, min(t, 50) * 0.02] for t in range(100)])
        assert path_margin._heading_change_deg(samples, 50) == pytest.approx(
            math.degrees(0.2), abs=1e-6
        )

    def test_the_change_wraps_across_the_branch_cut(self) -> None:
        samples = np.array(
            [[t / 10.0, 0.0, 0.0, math.pi - 0.1 if t < 50 else -math.pi + 0.1] for t in range(100)]
        )
        assert path_margin._heading_change_deg(samples, 50) == pytest.approx(
            math.degrees(0.2), abs=1e-6
        )


class TestMeasureRun:
    def _aisle_track(self, y: float, count: int = 60) -> list[list[float]]:
        return [[round(0.5 * i, 2), round(-8.0 + 0.2 * i, 3), y, 0.0, 0.24] for i in range(count)]

    def test_the_margin_matches_the_gap_to_the_rack_face(self, tmp_path: Path) -> None:
        seed = _seed(tmp_path)
        bodies, _ = path_margin.static_bodies(seed)
        assert any(b.name.startswith("shelf@") for b in bodies)
        row = path_margin.measure_run(
            seed,
            _result(self._aisle_track(_AISLE_Y)),
            tmp_path / "result.json",
            (0.10,),
            (0.50,),
        )
        assert row is not None
        assert row.nearest.startswith("shelf@")
        assert row.min_margin_m == pytest.approx(0.1, abs=1e-3)

    def test_the_standoff_exceeds_the_margin_by_the_body(self, tmp_path: Path) -> None:
        row = path_margin.measure_run(
            _seed(tmp_path), _result(self._aisle_track(_AISLE_Y)), tmp_path, (0.10,), (0.50,)
        )
        assert row.min_standoff_m - row.min_margin_m == pytest.approx(0.1, abs=0.02)

    def test_a_run_that_stays_clear_reads_the_near_field_ceiling(self, tmp_path: Path) -> None:
        seed = _seed(tmp_path)
        clear = [[round(0.5 * i, 2), -14.0, round(-6.15 + 0.0 * i, 3), 0.0, 0.0] for i in range(5)]
        row = path_margin.measure_run(seed, _result(clear), tmp_path, (0.10,), (0.50,))
        assert row.min_margin_m == pytest.approx(path_margin.NEAR_FIELD_M)

    def test_path_length_below_a_threshold_is_reported(self, tmp_path: Path) -> None:
        row = path_margin.measure_run(
            _seed(tmp_path), _result(self._aisle_track(_AISLE_Y)), tmp_path, (0.60,), (0.50,)
        )
        assert row.margin_below_m["0.60"] > 0.0
        assert row.path_length_m == pytest.approx(11.8, abs=0.1)

    def test_the_gate_reading_is_carried_beside_the_measurement(self, tmp_path: Path) -> None:
        row = path_margin.measure_run(
            _seed(tmp_path), _result(self._aisle_track(_AISLE_Y)), tmp_path, (0.10,), (0.50,)
        )
        assert row.gate_min_clearance_m == pytest.approx(0.42)

    def test_a_moving_actor_is_reported_on_the_row(self, tmp_path: Path) -> None:
        row = path_margin.measure_run(
            _seed(tmp_path), _result(self._aisle_track(_AISLE_Y)), tmp_path, (0.10,), (0.50,)
        )
        assert row.moving_actors == 1

    def test_a_run_without_an_outline_is_not_measured(self, tmp_path: Path) -> None:
        result = _result(self._aisle_track(_AISLE_Y))
        del result["robot_outline"]
        assert path_margin.measure_run(_seed(tmp_path), result, tmp_path, (0.10,), (0.50,)) is None

    def test_a_run_without_a_path_is_not_measured(self, tmp_path: Path) -> None:
        result = _result([])
        assert path_margin.measure_run(_seed(tmp_path), result, tmp_path, (0.10,), (0.50,)) is None


class TestMeasureTree:
    def _bundle(self, root: Path, *, with_seed: bool, track: list[list[float]]) -> Path:
        bundle = root / "pass01" / "replays" / "wh_nav_bas_009"
        bundle.mkdir(parents=True, exist_ok=True)
        if with_seed:
            (bundle / "seed.yaml").write_text(_SEED_YAML, encoding="utf-8")
        (bundle / "result.json").write_text(json.dumps(_result(track)), encoding="utf-8")
        return bundle

    def _track(self) -> list[list[float]]:
        return [
            [round(0.5 * i, 2), round(-8.0 + 0.2 * i, 3), _AISLE_Y, 0.0, 0.24] for i in range(60)
        ]

    def test_a_bundled_seed_is_used_when_present(self, tmp_path: Path) -> None:
        self._bundle(tmp_path, with_seed=True, track=self._track())
        rows, skipped = path_margin.measure_tree([tmp_path], {}, (0.10,), (0.50,))
        assert len(rows) == 1
        assert skipped == []

    def test_an_unbundled_seed_is_taken_from_the_index(self, tmp_path: Path) -> None:
        seed_dir = tmp_path / "seeds"
        seed_dir.mkdir()
        (seed_dir / "wh_nav_bas_009.yaml").write_text(_SEED_YAML, encoding="utf-8")
        runs = tmp_path / "runs"
        self._bundle(runs, with_seed=False, track=self._track())
        index = path_margin.seed_index([seed_dir])
        rows, skipped = path_margin.measure_tree([runs], index, (0.10,), (0.50,))
        assert len(rows) == 1

    def test_a_run_with_no_seed_anywhere_is_skipped_by_name(self, tmp_path: Path) -> None:
        self._bundle(tmp_path, with_seed=False, track=self._track())
        rows, skipped = path_margin.measure_tree([tmp_path], {}, (0.10,), (0.50,))
        assert rows == []
        assert "no seed for wh_nav_bas_009" in skipped[0]

    def test_an_unreadable_result_is_skipped_by_name(self, tmp_path: Path) -> None:
        bundle = self._bundle(tmp_path, with_seed=True, track=self._track())
        (bundle / "result.json").write_text("{not json", encoding="utf-8")
        rows, skipped = path_margin.measure_tree([tmp_path], {}, (0.10,), (0.50,))
        assert rows == []
        assert "unreadable" in skipped[0]


class TestMain:
    def _tree(self, tmp_path: Path) -> Path:
        bundle = tmp_path / "runs" / "pass01" / "replays" / "wh_nav_bas_009"
        bundle.mkdir(parents=True)
        (bundle / "seed.yaml").write_text(_SEED_YAML, encoding="utf-8")
        track = [
            [round(0.5 * i, 2), round(-8.0 + 0.2 * i, 3), _AISLE_Y, 0.0, 0.24] for i in range(60)
        ]
        (bundle / "result.json").write_text(json.dumps(_result(track)), encoding="utf-8")
        return tmp_path / "runs"

    def test_a_threshold_above_the_ceiling_is_rejected(self, tmp_path: Path, capsys) -> None:
        assert path_margin.main([str(self._tree(tmp_path)), "--below", "0.9"]) == 1
        assert "Thresholds must stay at or below" in capsys.readouterr().out

    def test_an_empty_tree_reports_no_runs(self, tmp_path: Path, capsys) -> None:
        assert path_margin.main([str(tmp_path)]) == 1
        assert "No measurable runs found." in capsys.readouterr().out

    def test_the_table_names_the_seed_and_engine(self, tmp_path: Path, capsys) -> None:
        assert path_margin.main([str(self._tree(tmp_path))]) == 0
        out = capsys.readouterr().out
        assert "wh_nav_bas_009" in out
        assert "gazebo" in out

    def test_the_json_dump_holds_one_row_per_run(self, tmp_path: Path) -> None:
        out = tmp_path / "rows.jsonl"
        assert path_margin.main([str(self._tree(tmp_path)), "--json", str(out)]) == 0
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 1
        assert rows[0]["seed_id"] == "wh_nav_bas_009"

    def test_a_run_clear_of_every_face_reads_the_ceiling_in_the_table(
        self, tmp_path: Path, capsys
    ) -> None:
        bundle = tmp_path / "runs" / "pass01" / "replays" / "wh_nav_bas_009"
        bundle.mkdir(parents=True)
        (bundle / "seed.yaml").write_text(_SEED_YAML, encoding="utf-8")
        track = [[round(0.5 * i, 2), -14.0, -6.15, 0.0, 0.0] for i in range(5)]
        (bundle / "result.json").write_text(json.dumps(_result(track)), encoding="utf-8")
        assert path_margin.main([str(tmp_path / "runs")]) == 0
        assert ">0.60" in capsys.readouterr().out
