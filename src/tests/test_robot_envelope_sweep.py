# SPDX-License-Identifier: MIT
"""Tests for the robot-envelope sweep tool."""

from __future__ import annotations

import importlib.util
import sys
import textwrap
from pathlib import Path

# The sweep is a repo-root dev tool outside the installed package, so it loads
# by path rather than by import. @dataclass resolves its own module out of
# sys.modules, so the entry must exist before the module body runs.
_TOOL_PATH = Path(__file__).resolve().parents[2] / "tools" / "robot_envelope_sweep.py"
_spec = importlib.util.spec_from_file_location("robot_envelope_sweep", _TOOL_PATH)
robot_envelope_sweep = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = robot_envelope_sweep
_spec.loader.exec_module(robot_envelope_sweep)

_SEED_YAML = textwrap.dedent("""\
    id: wh_nav_bas_917
    pack: warehouse_nav_v1
    seed: 100000004
    layout:
      archetype: tight_aisle
      aisle_width_m: 1.7
      shelf_height_m: 2.0
      num_aisles: 6
    actors:
      robot:
        start: {x: -9.4, y: 10.5, yaw: 0.0}
        goal:  {x: 9.4, y: -10.5, yaw: 0.0}
    constraints:
      max_runtime_s: 600
    gates:
      goal_reached: true
    tags: [basic]
""")


def _write_seed(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "wh_nav_bas_917.yaml"
    path.write_text(_SEED_YAML, encoding="utf-8")
    return path


class TestSweepSeed:
    def test_measures_the_route_and_the_widest_radius(self, tmp_path: Path) -> None:
        path = _write_seed(tmp_path / "seeds")

        sweep = robot_envelope_sweep.sweep_seed(path, (0.35, 0.9))

        assert sweep.seed_id == "wh_nav_bas_917"
        assert sweep.archetype == "tight_aisle"
        assert sweep.reference_route_m > 0.0
        assert sweep.route_gap_m is not None
        assert sweep.widest_radius_m is not None
        # A radius past the widest the layout admits has no route to measure.
        assert sweep.ratios[0.35] is not None
        assert 0.35 < sweep.widest_radius_m < 0.9
        assert sweep.ratios[0.9] is None

    def test_directory_expands_to_its_seeds(self, tmp_path: Path) -> None:
        seeds_dir = tmp_path / "seeds"
        _write_seed(seeds_dir)

        assert robot_envelope_sweep._seed_paths([seeds_dir]) == [seeds_dir / "wh_nav_bas_917.yaml"]


class TestMain:
    def test_prints_a_row_per_seed(self, tmp_path: Path, capsys) -> None:
        seeds_dir = tmp_path / "seeds"
        _write_seed(seeds_dir)

        exit_code = robot_envelope_sweep.main([str(seeds_dir), "--radius", "0.35"])

        out = capsys.readouterr().out
        assert exit_code == 0
        assert "wh_nav_bas_917" in out
        assert "widest" in out
        assert "turtlebot3_waffle" in out

    def test_no_seeds_is_an_error(self, tmp_path: Path, capsys) -> None:
        empty = tmp_path / "empty"
        empty.mkdir()

        assert robot_envelope_sweep.main([str(empty)]) == 1
        assert "No seed files found." in capsys.readouterr().out
