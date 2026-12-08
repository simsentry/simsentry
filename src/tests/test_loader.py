# SPDX-License-Identifier: MIT
"""Tests for simsentry.scenarios.loader.

All fixtures use in-memory YAML strings written to ``tmp_path`` so tests
do not depend on external files.
"""

from __future__ import annotations

import json
import math
import textwrap
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from simsentry.scenarios.loader import (
    BUILTIN_SEEDS_DIR,
    LIMITS_SEEDS_DIR,
    ActorTrigger,
    Constraints,
    DynamicActor,
    ForbiddenZone,
    GateConfig,
    GateMaxInt,
    GateMaxNumber,
    GateMinNumber,
    LayoutConfig,
    Lidar2DConfig,
    PathPoint,
    Pose,
    RobotConfig,
    ScenarioSeed,
    SchemaValidationError,
    SeedLoadError,
    SuiteCollisionError,
    check_unique_seed_ids,
    load_seed,
    load_suite,
    load_suites,
    reset_schema,
    set_schema_path,
    validate_seed_yaml,
)


import simsentry.scenarios.loader as _loader_mod

# Derive the schema path from the loader module's location. The schema file
# lives in a "schema" directory beside loader.py.
SCHEMA_PATH = (
    Path(_loader_mod.__file__).resolve().parent / "schema" / "scenario_seed_v1.schema.json"
)


@pytest.fixture(autouse=True)
def _point_schema() -> None:
    """Point the loader at the repo-bundled schema and reset after each test.

    Uses the public ``set_schema_path`` / ``reset_schema`` API so tests
    do not depend on module-private internals.
    """
    reset_schema()
    set_schema_path(SCHEMA_PATH)
    yield
    reset_schema()


MINIMAL_SEED_YAML = textwrap.dedent("""\
    id: wh_nav_bas_001
    pack: warehouse_nav_v1
    seed: 100000001
    layout:
      archetype: wide_industrial
      aisle_width_m: 3.0
      shelf_height_m: 2.0
      num_aisles: 4
    actors:
      robot:
        start: {x: 0.0, y: 0.0, yaw: 0.0}
        goal:  {x: 12.0, y: 0.0, yaw: 0.0}
    constraints:
      max_runtime_s: 60
    gates:
      goal_reached: true
    tags: [basic, wide, free_tier]
""")

ADVANCED_SEED_YAML = textwrap.dedent("""\
    id: wh_nav_adv_003
    pack: warehouse_nav_v1
    seed: 839205714
    layout:
      archetype: mixed_flow
      aisle_width_m: 1.8
      shelf_height_m: 3.0
      num_aisles: 8
      surface: wet_concrete
      lighting_lux: 150
      forbidden_zones:
        - x_min: 18.0
          x_max: 20.0
          y_min: 8.0
          y_max: 10.0
          label: charging_bay
        - x_min: 10.0
          x_max: 12.0
          y_min: -2.0
          y_max: 0.0
          label: pedestrian_corridor
    actors:
      robot:
        start: {x: 2.0, y: -4.5, yaw: 0.0}
        goal:  {x: 22.0, y: 10.0, yaw: 3.14}
      dynamic:
        - type: human
          behavior: traverse
          distance_m: 6.0
          speed_mps: 1.3
          start: {x: 6.0, y: 2.0, yaw: -1.5708}
        - type: forklift
          behavior: traverse_with_pause
          enter_m: 2.0
          exit_m: 6.0
          hold_s: 5.0
          speed_mps: 0.5
          start: {x: 14.0, y: 2.0, yaw: -1.57}
        - type: human
          behavior: traverse
          distance_m: 18.0
          speed_mps: 1.0
          start: {x: 20.0, y: 2.0, yaw: 3.14159}
    sensors:
      lidar_2d:
        fov: 270
        range: 15.0
        rate_hz: 15
    constraints:
      max_runtime_s: 180
    gates:
      collisions: {max: 0}
      forbidden_zone_entry: {max: 0}
      min_clearance_m: {min: 0.30}
      goal_reached: true
      max_speed_mps: {max: 1.2}
    tags: [adversarial, wet, mixed_flow, human_crossing, forklift, multi_actor, forbidden_zone, pro]
""")

SECOND_BASIC_SEED_YAML = textwrap.dedent("""\
    id: wh_nav_bas_002
    pack: warehouse_nav_v1
    seed: 100000002
    layout:
      archetype: tight_aisle
      aisle_width_m: 1.6
      shelf_height_m: 2.0
      num_aisles: 3
    actors:
      robot:
        start: {x: 0.0, y: 0.0, yaw: 0.0}
        goal:  {x: 8.0, y: 0.0, yaw: 0.0}
    constraints:
      max_runtime_s: 90
    gates:
      collisions: {max: 0}
      goal_reached: true
      min_clearance_m: {min: 0.05}
    tags: [basic, tight, stress_test, free_tier]
""")


def _write(tmp_path: Path, name: str, content: str) -> Path:
    p = tmp_path / name
    p.write_text(content, encoding="utf-8")
    return p


class TestLoadSeedValid:
    """Loading well-formed seed YAML files."""

    def test_minimal_seed_fields(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "bas_001.yaml", MINIMAL_SEED_YAML)
        seed = load_seed(path)

        assert isinstance(seed, ScenarioSeed)
        assert seed.id == "wh_nav_bas_001"
        assert seed.pack == "warehouse_nav_v1"
        assert seed.seed == 100000001
        assert seed.tags == ["basic", "wide", "free_tier"]

    def test_minimal_seed_layout_defaults(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "bas_001.yaml", MINIMAL_SEED_YAML)
        seed = load_seed(path)

        assert seed.layout.archetype == "wide_industrial"
        assert seed.layout.aisle_width_m == 3.0
        assert seed.layout.surface == "dry_concrete"  # default
        assert seed.layout.lighting_lux is None
        assert seed.layout.forbidden_zones is None
        assert seed.layout.shelf_length_m is None
        assert seed.layout.shelf_depth_m is None

    def test_minimal_seed_robot(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "bas_001.yaml", MINIMAL_SEED_YAML)
        seed = load_seed(path)

        assert seed.actors_robot.start == Pose(x=0.0, y=0.0, yaw=0.0)
        assert seed.actors_robot.goal == Pose(x=12.0, y=0.0, yaw=0.0)
        assert not hasattr(seed.actors_robot, "model")

    def test_minimal_seed_no_dynamic_actors(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "bas_001.yaml", MINIMAL_SEED_YAML)
        seed = load_seed(path)
        assert seed.actors_dynamic == []

    def test_minimal_seed_constraints(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "bas_001.yaml", MINIMAL_SEED_YAML)
        seed = load_seed(path)
        assert seed.constraints.max_runtime_s == 60

    def test_minimal_seed_gates(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "bas_001.yaml", MINIMAL_SEED_YAML)
        seed = load_seed(path)
        assert seed.gates.goal_reached is True
        assert seed.gates.collisions is None

    def test_advanced_seed_dynamic_actors(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "adv_003.yaml", ADVANCED_SEED_YAML)
        seed = load_seed(path)

        assert len(seed.actors_dynamic) == 3
        human = seed.actors_dynamic[0]
        assert human.type == "human"
        assert human.behavior == "traverse"
        assert human.distance_m == 6.0
        assert human.speed_mps == 1.3

        forklift = seed.actors_dynamic[1]
        assert forklift.type == "forklift"
        assert forklift.behavior == "traverse_with_pause"
        assert forklift.enter_m == 2.0
        assert forklift.exit_m == 6.0
        assert forklift.hold_s == 5.0
        assert forklift.start.yaw == pytest.approx(-1.57)

        third = seed.actors_dynamic[2]
        assert third.type == "human"
        assert third.behavior == "traverse"
        assert third.speed_mps == 1.0
        assert third.distance_m == 18.0

    def test_advanced_seed_sensors(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "adv_003.yaml", ADVANCED_SEED_YAML)
        seed = load_seed(path)

        assert seed.sensors is not None
        assert seed.sensors.lidar_2d is not None
        assert seed.sensors.lidar_2d.fov == 270
        assert seed.sensors.lidar_2d.rate_hz == 15

    def test_advanced_seed_all_gates(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "adv_003.yaml", ADVANCED_SEED_YAML)
        seed = load_seed(path)

        assert seed.gates.collisions is not None
        assert seed.gates.collisions.max == 0
        assert seed.gates.forbidden_zone_entry is not None
        assert seed.gates.min_clearance_m is not None
        assert seed.gates.min_clearance_m.min == pytest.approx(0.30)
        assert seed.gates.max_speed_mps is not None
        assert seed.gates.max_speed_mps.max == pytest.approx(1.2)

    def test_advanced_seed_forbidden_zones(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "adv_003.yaml", ADVANCED_SEED_YAML)
        seed = load_seed(path)

        assert seed.layout.forbidden_zones is not None
        assert len(seed.layout.forbidden_zones) == 2
        zone_a = seed.layout.forbidden_zones[0]
        assert zone_a.label == "charging_bay"
        assert zone_a.x_min == 18.0
        zone_b = seed.layout.forbidden_zones[1]
        assert zone_b.label == "pedestrian_corridor"
        assert zone_b.x_min == 10.0

    def test_yml_extension_accepted(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "bas.yml", MINIMAL_SEED_YAML)
        seed = load_seed(path)
        assert seed.id == "wh_nav_bas_001"

    def test_sensors_none_when_omitted(self, tmp_path: Path) -> None:
        """Minimal seed has no ``sensors`` block; model field should be None."""
        path = _write(tmp_path, "bas_001.yaml", MINIMAL_SEED_YAML)
        seed = load_seed(path)
        assert seed.sensors is None

    def test_lidar_range_field_round_trips(self, tmp_path: Path) -> None:
        """``range`` is a Python builtin name; ensure it round-trips."""
        path = _write(tmp_path, "adv_003.yaml", ADVANCED_SEED_YAML)
        seed = load_seed(path)
        assert seed.sensors is not None
        assert seed.sensors.lidar_2d is not None
        assert seed.sensors.lidar_2d.range == pytest.approx(15.0)

    def test_shelf_length_and_depth_round_trip(self, tmp_path: Path) -> None:
        """shelf_length_m / shelf_depth_m validate and flow into LayoutConfig."""
        yaml_text = textwrap.dedent("""\
            id: wh_nav_bas_050
            pack: warehouse_nav_v1
            seed: 42
            layout:
              archetype: tight_aisle
              aisle_width_m: 1.7
              shelf_height_m: 2.0
              num_aisles: 5
              shelf_length_m: 6.0
              shelf_depth_m: 1.2
            actors:
              robot:
                start: {x: -3.0, y: 0.7, yaw: 0.0}
                goal:  {x:  3.0, y: 0.7, yaw: 0.0}
            constraints:
              max_runtime_s: 180
            gates:
              goal_reached: true
            tags: [basic]
        """)
        path = _write(tmp_path, "bas_050.yaml", yaml_text)
        seed = load_seed(path)
        assert seed.layout.shelf_length_m == pytest.approx(6.0)
        assert seed.layout.shelf_depth_m == pytest.approx(1.2)

    def test_shelf_length_below_schema_minimum_rejected(self, tmp_path: Path) -> None:
        """shelf_length_m=1.5 violates schema lower bound (2.7)."""
        yaml_text = textwrap.dedent("""\
            id: wh_nav_bas_051
            pack: warehouse_nav_v1
            seed: 43
            layout:
              archetype: tight_aisle
              aisle_width_m: 1.7
              shelf_height_m: 2.0
              num_aisles: 3
              shelf_length_m: 1.5
            actors:
              robot:
                start: {x: -3.0, y: 0.7, yaw: 0.0}
                goal:  {x:  3.0, y: 0.7, yaw: 0.0}
            constraints:
              max_runtime_s: 120
            gates:
              goal_reached: true
            tags: [basic]
        """)
        path = _write(tmp_path, "bas_051.yaml", yaml_text)
        with pytest.raises(SchemaValidationError):
            load_seed(path)


class TestLoadSeedErrors:
    """Error handling for malformed or missing files."""

    def test_missing_file_raises_seed_load_error(self, tmp_path: Path) -> None:
        with pytest.raises(SeedLoadError, match="does not exist"):
            load_seed(tmp_path / "nope.yaml")

    def test_malformed_yaml_raises_seed_load_error(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "bad.yaml", ":\n  - :\n  bad: [")
        with pytest.raises(SeedLoadError, match="YAML parse error"):
            load_seed(path)

    def test_non_mapping_yaml_raises_seed_load_error(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "list.yaml", "- one\n- two\n")
        with pytest.raises(SeedLoadError, match="expected a YAML mapping"):
            load_seed(path)

    def test_empty_file_raises_seed_load_error(self, tmp_path: Path) -> None:
        """An empty file parses as YAML ``None``, not a mapping."""
        path = _write(tmp_path, "empty.yaml", "")
        with pytest.raises(SeedLoadError, match="expected a YAML mapping"):
            load_seed(path)

    def test_yaml_only_comment_raises_seed_load_error(self, tmp_path: Path) -> None:
        """A YAML file with only comments also parses as None."""
        path = _write(tmp_path, "comment_only.yaml", "# nothing here\n")
        with pytest.raises(SeedLoadError, match="expected a YAML mapping"):
            load_seed(path)

    def test_missing_required_field_raises_schema_error(self, tmp_path: Path) -> None:
        """Remove the 'actors' key (a required field)."""
        data = yaml.safe_load(MINIMAL_SEED_YAML)
        del data["actors"]
        path = _write(tmp_path, "no_actors.yaml", yaml.dump(data))
        with pytest.raises(SchemaValidationError) as exc_info:
            load_seed(path)
        assert len(exc_info.value.errors) > 0
        assert exc_info.value.path == path

    def test_bad_id_pattern_raises_schema_error(self, tmp_path: Path) -> None:
        """IDs must match ``^wh_nav_[a-z]{3}_\\d{3}$``; uppercase fails."""
        data = yaml.safe_load(MINIMAL_SEED_YAML)
        data["id"] = "INVALID_ID"
        path = _write(tmp_path, "bad_id.yaml", yaml.dump(data))
        with pytest.raises(SchemaValidationError):
            load_seed(path)

    def test_stray_robot_model_rejected(self, tmp_path: Path) -> None:
        """A stray actors.robot.model is rejected. The robot under test is
        selected in simsentry.yaml / --robot, not the seed."""
        data = yaml.safe_load(MINIMAL_SEED_YAML)
        data["actors"]["robot"]["model"] = "turtlebot3_burger"
        path = _write(tmp_path, "stray_model.yaml", yaml.dump(data))
        with pytest.raises(SchemaValidationError):
            load_seed(path)

    def test_aisle_width_out_of_range_raises_schema_error(self, tmp_path: Path) -> None:
        """Schema enforces ``aisle_width_m`` maximum of 6.0."""
        data = yaml.safe_load(MINIMAL_SEED_YAML)
        data["layout"]["aisle_width_m"] = 99.0
        path = _write(tmp_path, "wide.yaml", yaml.dump(data))
        with pytest.raises(SchemaValidationError):
            load_seed(path)

    def test_empty_tags_raises_schema_error(self, tmp_path: Path) -> None:
        """Schema enforces ``tags`` ``minItems: 1``."""
        data = yaml.safe_load(MINIMAL_SEED_YAML)
        data["tags"] = []
        path = _write(tmp_path, "no_tags.yaml", yaml.dump(data))
        with pytest.raises(SchemaValidationError):
            load_seed(path)

    def test_unknown_surface_raises_schema_error(self, tmp_path: Path) -> None:
        """Surface must be one of the schema enum values."""
        data = yaml.safe_load(MINIMAL_SEED_YAML)
        data["layout"]["surface"] = "ice_rink"
        path = _write(tmp_path, "icy.yaml", yaml.dump(data))
        with pytest.raises(SchemaValidationError):
            load_seed(path)

    def test_seed_load_error_attributes(self, tmp_path: Path) -> None:
        """Verify ``SeedLoadError`` exposes ``path`` and ``reason``."""
        target = tmp_path / "missing.yaml"
        with pytest.raises(SeedLoadError) as exc_info:
            load_seed(target)
        assert exc_info.value.path == target
        assert "does not exist" in exc_info.value.reason


def _seed_with_actor(actor_fields: dict) -> str:
    """Build a seed YAML string with one dynamic actor overriding defaults."""
    lines = [f"      {k}: {v}" for k, v in actor_fields.items()]
    actor_block = "\n".join(lines)
    return (
        textwrap.dedent("""\
        id: wh_nav_adv_099
        pack: warehouse_nav_v1
        seed: 123
        layout:
          archetype: tight_aisle
          aisle_width_m: 1.7
          shelf_height_m: 2.0
          num_aisles: 3
        actors:
          robot:
            start: {x: 0.0, y: 0.0, yaw: 0.0}
            goal:  {x: 5.0, y: 0.0, yaw: 0.0}
          dynamic:
            - type: human
    """)
        + actor_block
        + "\n"
        + textwrap.dedent("""\
              start: {x: 0.0, y: 2.0, yaw: -1.5708}
        constraints:
          max_runtime_s: 60
        gates:
          collisions: {max: 0}
          goal_reached: true
        tags: [adv]
    """)
    )


class TestDynamicActorBehaviorValidation:
    """The schema and the model both enforce which fields each behavior needs."""

    def test_traverse_requires_distance_m(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            "bad.yaml",
            _seed_with_actor(
                {
                    "behavior": "traverse",
                    "speed_mps": 1.0,
                }
            ),
        )
        with pytest.raises(SchemaValidationError):
            load_seed(path)

    def test_traverse_requires_speed_mps(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            "bad.yaml",
            _seed_with_actor(
                {
                    "behavior": "traverse",
                    "distance_m": 4.0,
                }
            ),
        )
        with pytest.raises(SchemaValidationError):
            load_seed(path)

    def test_traverse_rejects_enter_m(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            "bad.yaml",
            _seed_with_actor(
                {
                    "behavior": "traverse",
                    "speed_mps": 1.0,
                    "distance_m": 4.0,
                    "enter_m": 2.0,
                }
            ),
        )
        with pytest.raises(SchemaValidationError):
            load_seed(path)

    def test_traverse_with_pause_requires_enter_m(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            "bad.yaml",
            _seed_with_actor(
                {
                    "behavior": "traverse_with_pause",
                    "speed_mps": 1.0,
                    "hold_s": 3.0,
                }
            ),
        )
        with pytest.raises(SchemaValidationError):
            load_seed(path)

    def test_traverse_with_pause_requires_hold_s(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            "bad.yaml",
            _seed_with_actor(
                {
                    "behavior": "traverse_with_pause",
                    "speed_mps": 1.0,
                    "enter_m": 2.0,
                }
            ),
        )
        with pytest.raises(SchemaValidationError):
            load_seed(path)

    def test_traverse_with_pause_rejects_distance_m(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            "bad.yaml",
            _seed_with_actor(
                {
                    "behavior": "traverse_with_pause",
                    "speed_mps": 1.0,
                    "enter_m": 2.0,
                    "hold_s": 3.0,
                    "distance_m": 4.0,
                }
            ),
        )
        with pytest.raises(SchemaValidationError):
            load_seed(path)

    def test_stationary_rejects_speed_mps(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            "bad.yaml",
            _seed_with_actor(
                {
                    "behavior": "stationary",
                    "speed_mps": 1.0,
                }
            ),
        )
        with pytest.raises(SchemaValidationError):
            load_seed(path)

    def test_stationary_minimal_ok(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            "ok.yaml",
            _seed_with_actor(
                {
                    "behavior": "stationary",
                }
            ),
        )
        seed = load_seed(path)
        actor = seed.actors_dynamic[0]
        assert actor.behavior == "stationary"
        assert actor.speed_mps is None

    def test_unknown_behavior_rejected(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            "bad.yaml",
            _seed_with_actor(
                {
                    "behavior": "inattentive_cross",
                    "speed_mps": 1.0,
                    "distance_m": 4.0,
                }
            ),
        )
        with pytest.raises(SchemaValidationError):
            load_seed(path)

    def test_extra_field_rejected(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            "bad.yaml",
            _seed_with_actor(
                {
                    "behavior": "traverse",
                    "speed_mps": 1.0,
                    "distance_m": 4.0,
                    "cross_at_m": 2.0,
                }
            ),
        )
        with pytest.raises(SchemaValidationError):
            load_seed(path)

    def test_traverse_with_pause_exit_m_optional(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            "ok.yaml",
            _seed_with_actor(
                {
                    "behavior": "traverse_with_pause",
                    "speed_mps": 1.0,
                    "enter_m": 2.0,
                    "hold_s": 3.0,
                }
            ),
        )
        seed = load_seed(path)
        actor = seed.actors_dynamic[0]
        assert actor.exit_m is None
        assert actor.enter_m == 2.0


class TestDynamicActorModelValidation:
    """Direct ``DynamicActor`` construction exercises the Pydantic layer.

    On the load path the JSON Schema rejects these first, so the model's
    per-behavior validator and numeric bounds are only reachable by
    constructing the model directly.
    """

    _START = Pose(x=0.0, y=0.0, yaw=0.0)

    def test_traverse_requires_speed_and_distance(self) -> None:
        with pytest.raises(ValidationError):
            DynamicActor(type="human", behavior="traverse", start=self._START)

    def test_traverse_rejects_exit_m(self) -> None:
        with pytest.raises(ValidationError, match="exit_m"):
            DynamicActor(
                type="human",
                behavior="traverse",
                start=self._START,
                speed_mps=1.0,
                distance_m=4.0,
                exit_m=2.0,
            )

    def test_traverse_with_pause_requires_enter_and_hold(self) -> None:
        with pytest.raises(ValidationError):
            DynamicActor(
                type="human",
                behavior="traverse_with_pause",
                start=self._START,
                speed_mps=1.0,
            )

    def test_traverse_with_pause_rejects_distance_m(self) -> None:
        with pytest.raises(ValidationError, match="distance_m"):
            DynamicActor(
                type="human",
                behavior="traverse_with_pause",
                start=self._START,
                speed_mps=1.0,
                enter_m=2.0,
                hold_s=3.0,
                distance_m=4.0,
            )

    def test_stationary_rejects_speed_mps(self) -> None:
        with pytest.raises(ValidationError, match="speed_mps"):
            DynamicActor(
                type="human",
                behavior="stationary",
                start=self._START,
                speed_mps=1.0,
            )

    def test_valid_traverse_constructs(self) -> None:
        actor = DynamicActor(
            type="human",
            behavior="traverse",
            start=self._START,
            speed_mps=1.0,
            distance_m=4.0,
        )
        assert actor.distance_m == 4.0

    def test_zero_speed_rejected(self) -> None:
        with pytest.raises(ValidationError):
            DynamicActor(
                type="human",
                behavior="traverse",
                start=self._START,
                speed_mps=0.0,
                distance_m=4.0,
            )

    def test_negative_distance_rejected(self) -> None:
        with pytest.raises(ValidationError):
            DynamicActor(
                type="human",
                behavior="traverse",
                start=self._START,
                speed_mps=1.0,
                distance_m=-1.0,
            )

    def test_zero_enter_m_rejected(self) -> None:
        with pytest.raises(ValidationError):
            DynamicActor(
                type="human",
                behavior="traverse_with_pause",
                start=self._START,
                speed_mps=1.0,
                enter_m=0.0,
                hold_s=3.0,
            )

    def test_negative_delay_s_rejected(self) -> None:
        with pytest.raises(ValidationError):
            DynamicActor(
                type="human",
                behavior="traverse",
                start=self._START,
                speed_mps=1.0,
                distance_m=4.0,
                delay_s=-1.0,
            )

    def test_zero_delay_s_allowed(self) -> None:
        actor = DynamicActor(
            type="human",
            behavior="traverse",
            start=self._START,
            speed_mps=1.0,
            distance_m=4.0,
            delay_s=0.0,
        )
        assert actor.delay_s == 0.0


class TestValidateSeedYaml:
    """Direct schema validation function."""

    def test_valid_data_returns_empty_list(self) -> None:
        data = yaml.safe_load(MINIMAL_SEED_YAML)
        assert validate_seed_yaml(data) == []

    def test_invalid_data_returns_error_strings(self) -> None:
        errs = validate_seed_yaml({"id": 123})  # wrong type, missing fields
        assert len(errs) > 0
        assert all(isinstance(e, str) for e in errs)

    def test_advanced_seed_validates(self) -> None:
        """Full-featured seed should produce zero validation errors."""
        data = yaml.safe_load(ADVANCED_SEED_YAML)
        assert validate_seed_yaml(data) == []

    def test_additional_property_rejected(self) -> None:
        """Schema uses ``additionalProperties: false`` at root level."""
        data = yaml.safe_load(MINIMAL_SEED_YAML)
        data["extra_key"] = "should_not_be_here"
        errs = validate_seed_yaml(data)
        assert len(errs) > 0
        assert any("extra_key" in e for e in errs)


class TestForbiddenZoneGateRequiresZones:
    """A forbidden_zone_entry gate without zones can never fire and is rejected."""

    def test_schema_rejects_gate_without_zones(self) -> None:
        data = yaml.safe_load(MINIMAL_SEED_YAML)
        data["gates"]["forbidden_zone_entry"] = {"max": 0}
        errs = validate_seed_yaml(data)
        assert len(errs) > 0
        assert any("forbidden_zones" in e for e in errs)

    def test_schema_accepts_gate_with_zones(self) -> None:
        data = yaml.safe_load(ADVANCED_SEED_YAML)
        assert data["gates"]["forbidden_zone_entry"] == {"max": 0}
        assert validate_seed_yaml(data) == []

    def test_model_rejects_gate_without_zones(self) -> None:
        data = yaml.safe_load(MINIMAL_SEED_YAML)
        data["gates"]["forbidden_zone_entry"] = {"max": 0}
        with pytest.raises(ValidationError, match="forbidden_zone_entry"):
            ScenarioSeed.from_raw(data)

    def test_zones_without_gate_still_load(self) -> None:
        data = yaml.safe_load(ADVANCED_SEED_YAML)
        del data["gates"]["forbidden_zone_entry"]
        assert validate_seed_yaml(data) == []
        seed = ScenarioSeed.from_raw(data)
        assert seed.gates.forbidden_zone_entry is None
        assert len(seed.layout.forbidden_zones) == 2

    def test_load_seed_rejects_gate_without_zones(self, tmp_path: Path) -> None:
        data = yaml.safe_load(MINIMAL_SEED_YAML)
        data["gates"]["forbidden_zone_entry"] = {"max": 0}
        path = tmp_path / "wh_nav_bas_001.yaml"
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        with pytest.raises(SchemaValidationError):
            load_seed(path)


class TestOuterRowsAgainstWalls:
    """outer_rows_against_walls is a tight_aisle key and is rejected elsewhere."""

    @staticmethod
    def _seed(archetype: str, aisle_width_m: float) -> dict:
        data = yaml.safe_load(MINIMAL_SEED_YAML)
        data["layout"]["archetype"] = archetype
        data["layout"]["aisle_width_m"] = aisle_width_m
        data["layout"]["outer_rows_against_walls"] = True
        return data

    def test_defaults_to_false(self) -> None:
        seed = ScenarioSeed.from_raw(yaml.safe_load(MINIMAL_SEED_YAML))
        assert seed.layout.outer_rows_against_walls is False

    def test_tight_aisle_loads(self) -> None:
        data = self._seed("tight_aisle", 1.6)
        assert validate_seed_yaml(data) == []
        assert ScenarioSeed.from_raw(data).layout.outer_rows_against_walls is True

    @pytest.mark.parametrize(
        "archetype,aisle_width_m", [("mixed_flow", 2.7), ("wide_industrial", 3.6)]
    )
    def test_schema_rejects_other_archetypes(self, archetype: str, aisle_width_m: float) -> None:
        errs = validate_seed_yaml(self._seed(archetype, aisle_width_m))
        assert any("tight_aisle" in e for e in errs)

    @pytest.mark.parametrize(
        "archetype,aisle_width_m", [("mixed_flow", 2.7), ("wide_industrial", 3.6)]
    )
    def test_model_rejects_other_archetypes(self, archetype: str, aisle_width_m: float) -> None:
        with pytest.raises(ValidationError, match="outer_rows_against_walls"):
            ScenarioSeed.from_raw(self._seed(archetype, aisle_width_m))

    def test_false_loads_on_any_archetype(self) -> None:
        data = yaml.safe_load(MINIMAL_SEED_YAML)
        data["layout"]["outer_rows_against_walls"] = False
        assert validate_seed_yaml(data) == []
        assert ScenarioSeed.from_raw(data).layout.outer_rows_against_walls is False


class TestMovingActorRequiresNoCollision:
    """A seed with a moving actor must set collisions {max: 0}, in the schema and the model."""

    @pytest.mark.parametrize(
        ("collisions", "error"),
        [
            (None, "gates: 'collisions' is a required property"),
            ({"max": 1}, "gates.collisions.max: 0 was expected"),
        ],
    )
    def test_schema_rejects_a_moving_actor_without_max_zero(self, collisions, error) -> None:
        data = yaml.safe_load(ADVANCED_SEED_YAML)
        if collisions is None:
            del data["gates"]["collisions"]
        else:
            data["gates"]["collisions"] = collisions
        assert validate_seed_yaml(data) == [error]

    @pytest.mark.parametrize("collisions", [None, {"max": 1}])
    def test_model_rejects_a_moving_actor_without_max_zero(self, collisions) -> None:
        data = yaml.safe_load(ADVANCED_SEED_YAML)
        if collisions is None:
            del data["gates"]["collisions"]
        else:
            data["gates"]["collisions"] = collisions
        with pytest.raises(ValidationError, match="moving actor requires gates.collisions"):
            ScenarioSeed.from_raw(data)

    def test_load_seed_rejects_a_moving_actor_without_the_gate(self, tmp_path: Path) -> None:
        data = yaml.safe_load(ADVANCED_SEED_YAML)
        del data["gates"]["collisions"]
        path = tmp_path / "wh_nav_adv_001.yaml"
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        with pytest.raises(SchemaValidationError):
            load_seed(path)

    def test_stationary_actors_need_no_collision_gate(self) -> None:
        data = yaml.safe_load(ADVANCED_SEED_YAML)
        del data["gates"]["collisions"]
        data["actors"]["dynamic"] = [
            {
                "type": "forklift",
                "behavior": "stationary",
                "start": {"x": 6.0, "y": 2.0, "yaw": 0.0},
            }
        ]
        assert validate_seed_yaml(data) == []
        assert ScenarioSeed.from_raw(data).gates.collisions is None

    def test_max_zero_with_a_moving_actor_loads(self) -> None:
        data = yaml.safe_load(ADVANCED_SEED_YAML)
        assert validate_seed_yaml(data) == []
        assert ScenarioSeed.from_raw(data).gates.collisions.max == 0


class TestLoadSuite:
    """Loading directories of seed files with optional filtering."""

    def _populate(self, d: Path) -> None:
        """Write three seeds into *d*."""
        _write(d, "wh_nav_bas_001.yaml", MINIMAL_SEED_YAML)
        _write(d, "wh_nav_bas_002.yaml", SECOND_BASIC_SEED_YAML)
        _write(d, "wh_nav_adv_003.yaml", ADVANCED_SEED_YAML)

    def test_loads_all_seeds_sorted(self, tmp_path: Path) -> None:
        self._populate(tmp_path)
        seeds = load_suite(tmp_path).seeds

        assert len(seeds) == 3
        ids = [s.id for s in seeds]
        assert ids == sorted(ids)

    def test_filter_by_single_tag(self, tmp_path: Path) -> None:
        self._populate(tmp_path)
        seeds = load_suite(tmp_path, tags=["adversarial"]).seeds

        assert len(seeds) == 1
        assert seeds[0].id == "wh_nav_adv_003"

    def test_filter_by_multiple_tags_any_match(self, tmp_path: Path) -> None:
        self._populate(tmp_path)
        seeds = load_suite(tmp_path, tags=["stress_test", "adversarial"]).seeds

        ids = {s.id for s in seeds}
        assert ids == {"wh_nav_bas_002", "wh_nav_adv_003"}

    def test_filter_by_pack(self, tmp_path: Path) -> None:
        self._populate(tmp_path)
        seeds = load_suite(tmp_path, pack="warehouse_nav_v1").seeds
        assert len(seeds) == 3  # all belong to this pack

    def test_filter_by_nonexistent_pack_returns_empty(self, tmp_path: Path) -> None:
        self._populate(tmp_path)
        seeds = load_suite(tmp_path, pack="outdoor_yard_v1").seeds
        assert seeds == []

    def test_filter_by_tag_no_match_returns_empty(self, tmp_path: Path) -> None:
        self._populate(tmp_path)
        seeds = load_suite(tmp_path, tags=["nonexistent_tag"]).seeds
        assert seeds == []

    def test_combined_tag_and_pack_filter(self, tmp_path: Path) -> None:
        self._populate(tmp_path)
        seeds = load_suite(tmp_path, tags=["basic"], pack="warehouse_nav_v1").seeds
        ids = {s.id for s in seeds}
        assert ids == {"wh_nav_bas_001", "wh_nav_bas_002"}

    def test_combined_filter_excludes_different_seeds(self, tmp_path: Path) -> None:
        """Pack filter AND tag filter each exclude different seeds.

        With pack="warehouse_nav_v1" all three pass the pack filter.
        With tags=["wet"] only wh_nav_adv_003 passes the tag filter.
        The intersection should be a single seed.
        """
        self._populate(tmp_path)
        seeds = load_suite(tmp_path, tags=["wet"], pack="warehouse_nav_v1").seeds
        assert len(seeds) == 1
        assert seeds[0].id == "wh_nav_adv_003"

    def test_empty_directory_returns_empty(self, tmp_path: Path) -> None:
        seeds = load_suite(tmp_path).seeds
        assert seeds == []

    def test_non_yaml_files_skipped(self, tmp_path: Path) -> None:
        self._populate(tmp_path)
        (tmp_path / "README.md").write_text("# docs", encoding="utf-8")
        (tmp_path / "notes.txt").write_text("some notes", encoding="utf-8")
        seeds = load_suite(tmp_path).seeds
        assert len(seeds) == 3  # only YAML files

    def test_a_file_that_does_not_parse_is_left_out_and_named(self, tmp_path: Path) -> None:
        self._populate(tmp_path)
        _write(tmp_path, "broken.yaml", ":\n  bad: [")
        load = load_suite(tmp_path)
        assert len(load.seeds) == 3
        (item,) = load.left_out
        assert item.path == tmp_path / "broken.yaml"
        assert item.seed_id == "broken"
        assert "YAML parse error" in item.error

    def test_a_file_that_fails_the_schema_is_left_out_with_its_id(self, tmp_path: Path) -> None:
        self._populate(tmp_path)
        _write(tmp_path, "invalid_seed.yaml", "id: BAD\npack: nope\n")
        load = load_suite(tmp_path)
        assert len(load.seeds) == 3
        (item,) = load.left_out
        assert item.seed_id == "BAD"
        assert "failed schema validation" in item.error

    def test_a_file_that_fails_the_model_is_left_out(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write(tmp_path, "wh_nav_bas_001.yaml", MINIMAL_SEED_YAML)

        def _refuse(data: dict) -> ScenarioSeed:
            return ScenarioSeed.model_validate({})

        monkeypatch.setattr(ScenarioSeed, "from_raw", staticmethod(_refuse))
        load = load_suite(tmp_path)
        assert load.seeds == []
        (item,) = load.left_out
        assert item.seed_id == "wh_nav_bas_001"
        assert item.error.startswith(f"Failed to load seed '{tmp_path / 'wh_nav_bas_001.yaml'}': ")
        assert "the seed does not validate: id: Field required" in item.error

    def test_a_filter_never_hides_a_file_that_did_not_load(self, tmp_path: Path) -> None:
        self._populate(tmp_path)
        _write(tmp_path, "broken.yaml", ":\n  bad: [")
        load = load_suite(tmp_path, tags=["nonexistent_tag"])
        assert load.seeds == []
        assert [item.seed_id for item in load.left_out] == ["broken"]

    def test_nonexistent_directory_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_suite(tmp_path / "ghost_dir")

    def test_duplicate_ids_both_loaded(self, tmp_path: Path) -> None:
        """Two files with the same seed id are both returned.

        ``load_suite`` does not deduplicate. Uniqueness is the
        author's responsibility. Verify we get both so downstream
        consumers can detect the conflict.
        """
        _write(tmp_path, "a_copy.yaml", MINIMAL_SEED_YAML)
        _write(tmp_path, "b_copy.yaml", MINIMAL_SEED_YAML)
        seeds = load_suite(tmp_path).seeds
        assert len(seeds) == 2
        assert seeds[0].id == seeds[1].id


class TestCheckUniqueSeedIds:
    def test_unique_ids_pass(self, tmp_path: Path) -> None:
        check_unique_seed_ids([("wh_nav_bas_001", tmp_path), ("wh_nav_bas_002", tmp_path)])

    def test_the_lowest_repeated_id_names_both_dirs(self, tmp_path: Path) -> None:
        dir_a = tmp_path / "a"
        dir_b = tmp_path / "b"
        sources = [
            ("wh_nav_bas_001", dir_a),
            ("wh_nav_bas_002", dir_a),
            ("wh_nav_bas_002", dir_b),
            ("wh_nav_bas_001", dir_b),
        ]

        with pytest.raises(SuiteCollisionError) as exc_info:
            check_unique_seed_ids(sources)

        err = exc_info.value
        assert (err.seed_id, err.first_dir, err.second_dir) == ("wh_nav_bas_001", dir_a, dir_b)


class TestLoadSuites:
    """Cross-directory loading with duplicate-id detection."""

    def test_merges_distinct_suites(self, tmp_path: Path) -> None:
        dir_a = tmp_path / "a"
        dir_b = tmp_path / "b"
        dir_a.mkdir()
        dir_b.mkdir()
        _write(dir_a, "wh_nav_bas_001.yaml", MINIMAL_SEED_YAML)
        _write(dir_a, "wh_nav_bas_002.yaml", SECOND_BASIC_SEED_YAML)
        _write(dir_b, "wh_nav_adv_003.yaml", ADVANCED_SEED_YAML)

        seeds = load_suites([dir_a, dir_b]).seeds

        ids = [s.id for s in seeds]
        assert ids == ["wh_nav_adv_003", "wh_nav_bas_001", "wh_nav_bas_002"]

    def test_collision_raises(self, tmp_path: Path) -> None:
        dir_a = tmp_path / "a"
        dir_b = tmp_path / "b"
        dir_a.mkdir()
        dir_b.mkdir()
        _write(dir_a, "wh_nav_bas_001.yaml", MINIMAL_SEED_YAML)
        _write(dir_b, "wh_nav_bas_001.yaml", MINIMAL_SEED_YAML)

        with pytest.raises(SuiteCollisionError) as exc_info:
            load_suites([dir_a, dir_b])

        err = exc_info.value
        assert err.seed_id == "wh_nav_bas_001"
        assert err.first_dir == dir_a
        assert err.second_dir == dir_b
        assert "Seed id collision" in str(err)

    def test_one_id_in_two_files_of_one_dir_raises(self, tmp_path: Path) -> None:
        _write(tmp_path, "a_copy.yaml", MINIMAL_SEED_YAML)
        _write(tmp_path, "b_copy.yaml", MINIMAL_SEED_YAML)

        with pytest.raises(SuiteCollisionError) as exc_info:
            load_suites([tmp_path])

        assert exc_info.value.first_dir == exc_info.value.second_dir == tmp_path

    def test_every_directorys_left_out_files_are_listed(self, tmp_path: Path) -> None:
        dir_a = tmp_path / "a"
        dir_b = tmp_path / "b"
        dir_a.mkdir()
        dir_b.mkdir()
        _write(dir_a, "wh_nav_bas_001.yaml", MINIMAL_SEED_YAML)
        _write(dir_a, "broken.yaml", ":\n  bad: [")
        _write(dir_b, "invalid_seed.yaml", "id: BAD\npack: nope\n")
        load = load_suites([dir_a, dir_b])
        assert [s.id for s in load.seeds] == ["wh_nav_bas_001"]
        assert [item.path for item in load.left_out] == [
            dir_a / "broken.yaml",
            dir_b / "invalid_seed.yaml",
        ]

    def test_single_dir_matches_load_suite(self, tmp_path: Path) -> None:
        _write(tmp_path, "wh_nav_bas_001.yaml", MINIMAL_SEED_YAML)
        _write(tmp_path, "wh_nav_bas_002.yaml", SECOND_BASIC_SEED_YAML)

        single = load_suite(tmp_path).seeds
        multi = load_suites([tmp_path]).seeds

        assert [s.id for s in single] == [s.id for s in multi]

    def test_tag_filter_applied_per_dir(self, tmp_path: Path) -> None:
        dir_a = tmp_path / "a"
        dir_b = tmp_path / "b"
        dir_a.mkdir()
        dir_b.mkdir()
        _write(dir_a, "wh_nav_bas_001.yaml", MINIMAL_SEED_YAML)
        _write(dir_a, "wh_nav_bas_002.yaml", SECOND_BASIC_SEED_YAML)
        _write(dir_b, "wh_nav_adv_003.yaml", ADVANCED_SEED_YAML)

        seeds = load_suites([dir_a, dir_b], tags=["adversarial"]).seeds

        assert len(seeds) == 1
        assert seeds[0].id == "wh_nav_adv_003"


class TestScenarioSeedFromRaw:
    """Construction from raw dicts."""

    def test_round_trip_minimal(self) -> None:
        data = yaml.safe_load(MINIMAL_SEED_YAML)
        seed = ScenarioSeed.from_raw(data)
        assert seed.id == data["id"]
        assert seed.actors_dynamic == []
        assert seed.sensors is None

    def test_round_trip_advanced(self) -> None:
        data = yaml.safe_load(ADVANCED_SEED_YAML)
        seed = ScenarioSeed.from_raw(data)
        assert len(seed.actors_dynamic) == 3
        assert seed.sensors is not None
        assert seed.layout.surface == "wet_concrete"

    def test_from_raw_sensors_lidar_fields(self) -> None:
        """Verify explicit SensorConfig construction populates all fields."""
        data = yaml.safe_load(ADVANCED_SEED_YAML)
        seed = ScenarioSeed.from_raw(data)
        lidar = seed.sensors.lidar_2d
        assert lidar is not None
        assert lidar.fov == 270
        assert lidar.range == pytest.approx(15.0)
        assert lidar.rate_hz == 15

    def test_from_raw_missing_actors_raises(self) -> None:
        """``from_raw`` expects an ``actors`` key with at least ``robot``."""
        data = yaml.safe_load(MINIMAL_SEED_YAML)
        del data["actors"]
        with pytest.raises(KeyError):
            ScenarioSeed.from_raw(data)


class TestSchemaPathManagement:
    """Public API for schema discovery."""

    def test_set_schema_path_changes_validation(self, tmp_path: Path) -> None:
        """After pointing to a permissive schema, previously invalid
        data should now validate."""
        # Write a trivially permissive schema.
        permissive = {"type": "object"}
        schema_file = tmp_path / "permissive.json"
        schema_file.write_text(json.dumps(permissive), encoding="utf-8")

        reset_schema()
        set_schema_path(schema_file)

        # Data that would fail the real schema now passes.
        assert validate_seed_yaml({"anything": "goes"}) == []

    def test_reset_clears_override(self, tmp_path: Path) -> None:
        """After ``reset_schema`` the override stack is empty.

        We verify indirectly: set a permissive schema, reset, then
        set the real schema. Validation should work normally again.
        """
        permissive_file = tmp_path / "permissive.json"
        permissive_file.write_text('{"type": "object"}', encoding="utf-8")

        reset_schema()
        set_schema_path(permissive_file)
        # Sanity: permissive schema accepts anything.
        assert validate_seed_yaml({"bad": True}) == []

        # Reset and re-point to the real schema.
        reset_schema()
        set_schema_path(SCHEMA_PATH)

        # Now the real schema should reject bad data.
        errs = validate_seed_yaml({"bad": True})
        assert len(errs) > 0

    def test_last_override_wins(self, tmp_path: Path) -> None:
        """Multiple calls to ``set_schema_path``. Last one wins."""
        strict_schema = {
            "type": "object",
            "required": ["must_have"],
            "additionalProperties": False,
        }
        strict_file = tmp_path / "strict.json"
        strict_file.write_text(json.dumps(strict_schema), encoding="utf-8")

        permissive_file = tmp_path / "permissive.json"
        permissive_file.write_text('{"type": "object"}', encoding="utf-8")

        reset_schema()
        set_schema_path(strict_file)
        set_schema_path(permissive_file)  # last wins

        assert validate_seed_yaml({"anything": "goes"}) == []


_STARTER_SEEDS = sorted(BUILTIN_SEEDS_DIR.glob("*.yaml"))
_LIMITS_SEEDS = sorted(LIMITS_SEEDS_DIR.glob("*.yaml"))
_SHIPPED_SEEDS = _STARTER_SEEDS + _LIMITS_SEEDS


def test_shipped_seed_library_present() -> None:
    """Both free suites ship their seed libraries where the loader expects them."""
    assert _STARTER_SEEDS, f"no seeds found under {BUILTIN_SEEDS_DIR}"
    assert len(_STARTER_SEEDS) == 18
    assert _LIMITS_SEEDS, f"no seeds found under {LIMITS_SEEDS_DIR}"
    assert len(_LIMITS_SEEDS) == 1


def test_shipped_seed_ids_disjoint() -> None:
    """Starter and limits merge cleanly; no id collides across the suites."""
    seeds = load_suites([BUILTIN_SEEDS_DIR, LIMITS_SEEDS_DIR]).seeds
    assert len(seeds) == 19


def _assert_inflated_zones_leave_the_route_free(seed, tmp_path: Path) -> None:
    """Assert the seed's start, goal and plausible route keep the robot clear of its zones.

    The keepout mask marks each zone core, and the costmap's inflation keeps
    the robot's center one body radius out of it. Each point keeps the
    reference robot's planning radius from every zone core, and the rendered
    mask leaves it free, so a rasterizing or origin change is caught too.
    """
    import numpy as np

    from simsentry.costmap_filters import render_filter_masks
    from simsentry.robot_profile import resolve_robot_profile
    from simsentry.tools.visualize_seed import build_layout_geometry
    from simsentry.worlds.generator import params_from_seed
    from simsentry.worlds.map_generator import _FREE, _world_to_pixel
    from simsentry.worlds.route_model import aabb_distance_to, plan_route, planning_radius_m

    outline = resolve_robot_profile("turtlebot3_waffle").outline
    clearance = planning_radius_m(outline.bounding_radius_m())
    masks = render_filter_masks(seed, params_from_seed(seed), tmp_path)
    assert masks.keepout is not None

    meta = yaml.safe_load(masks.keepout.read_text(encoding="utf-8"))
    raw = (masks.keepout.parent / meta["image"]).read_bytes()
    _, dims, _, pixels = raw.split(b"\n", 3)
    width, height = (int(v) for v in dims.split())
    grid = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width)
    origin_x, origin_y = meta["origin"][0], meta["origin"][1]
    resolution = meta["resolution"]

    geometry = build_layout_geometry(seed)
    start, goal = seed.actors_robot.start, seed.actors_robot.goal
    route = plan_route(
        geometry.width_x,
        geometry.depth_y,
        geometry.obstacles,
        (start.x, start.y),
        (goal.x, goal.y),
        extra_boxes=seed.layout.forbidden_zones,
    )
    assert route is not None, f"{seed.id}: no zone-avoiding route to the goal"

    for x, y in [(start.x, start.y), (goal.x, goal.y), *route]:
        cell = grid[_world_to_pixel(x, y, origin_x, origin_y, resolution, height)]
        assert cell == _FREE, f"{seed.id}: the keepout mask covers ({x:.2f}, {y:.2f})"
        for zone in seed.layout.forbidden_zones:
            gap = aabb_distance_to(zone, x, y)
            assert gap >= clearance, f"{seed.id}: ({x:.2f}, {y:.2f}) is {gap:.2f} m from a zone"


@pytest.mark.parametrize("seed_path", _SHIPPED_SEEDS, ids=lambda p: p.stem)
class TestShippedSeedLibrary:
    """Every committed free seed validates and is geometrically in-bounds.

    A structural edit (bad enum, out-of-bounds pose, malformed zone) is
    caught here rather than shipping silently, without needing a full
    Gazebo run.
    """

    def test_loads_clean(self, seed_path: Path) -> None:
        seed = load_seed(seed_path)
        assert seed.id == seed_path.stem

    def test_geometry_in_bounds(self, seed_path: Path) -> None:
        from simsentry.tools.visualize_seed import (
            build_layout_geometry,
            validate_seed,
        )

        seed = load_seed(seed_path)
        fails = [
            w for w in validate_seed(seed, build_layout_geometry(seed)) if w.severity == "FAIL"
        ]
        assert not fails, f"{seed_path.stem}: {[w.message for w in fails]}"

    def test_inflated_zones_leave_the_route_free(self, seed_path: Path, tmp_path: Path) -> None:
        seed = load_seed(seed_path)
        if not seed.layout.forbidden_zones:
            pytest.skip("no forbidden zones")
        _assert_inflated_zones_leave_the_route_free(seed, tmp_path)

    def test_budget_covers_its_route(self, seed_path: Path) -> None:
        from simsentry.tools.visualize_seed import (
            build_layout_geometry,
            measure_route_budget,
        )

        seed = load_seed(seed_path)
        priced = measure_route_budget(seed, build_layout_geometry(seed))
        assert priced is not None, f"{seed_path.stem}: no route to the goal"
        assert priced.priced_s <= seed.constraints.max_runtime_s, (
            f"{seed_path.stem}: {priced.priced_s:.0f} s of route against a "
            f"{seed.constraints.max_runtime_s} s budget"
        )

    def test_default_camera_sees_the_robot(self, seed_path: Path) -> None:
        from simsentry.worlds.generator import (
            GUI_CAMERA_ROBOT_SIGHT_Z,
            _build_archetype_world,
            _sightline_clear,
            _world_occluders,
            gui_camera_framing,
            params_from_seed,
        )

        params = params_from_seed(load_seed(seed_path))
        world = _build_archetype_world(params).find("world")
        eye, target = gui_camera_framing(params, world)
        occluders = _world_occluders(world)
        robot = (params.route_start[0], params.route_start[1], GUI_CAMERA_ROBOT_SIGHT_Z)
        assert _sightline_clear(eye, robot, occluders), f"{seed_path.stem}: racking hides the robot"
        assert target[2] == pytest.approx(0.3)

    def test_default_camera_stands_off_from_the_robot(self, seed_path: Path) -> None:
        from simsentry.worlds.generator import (
            GUI_CAMERA_MIN_STANDOFF_M,
            gui_camera_framing,
            params_from_seed,
        )

        params = params_from_seed(load_seed(seed_path))
        eye, _ = gui_camera_framing(params)
        # Measured on the ground plane. A camera directly above the robot is
        # meters away in 3-D but still shows nothing but floor.
        standoff_m = math.dist(eye[:2], params.route_start)
        assert standoff_m >= GUI_CAMERA_MIN_STANDOFF_M, (
            f"{seed_path.stem}: {standoff_m:.2f} m of ground standoff against a "
            f"{GUI_CAMERA_MIN_STANDOFF_M} m minimum"
        )


def _valid_seed_kwargs() -> dict:
    """Keyword arguments for a fully valid ScenarioSeed construction."""
    return dict(
        id="wh_nav_bas_001",
        pack="warehouse_nav_v1",
        seed=42,
        layout=LayoutConfig(
            archetype="tight_aisle",
            aisle_width_m=1.7,
            shelf_height_m=2.0,
            num_aisles=4,
        ),
        actors_robot=RobotConfig(
            start=Pose(x=0.0, y=0.0, yaw=0.0),
            goal=Pose(x=5.0, y=0.0, yaw=0.0),
        ),
        constraints=Constraints(max_runtime_s=60),
        gates=GateConfig(goal_reached=True),
        tags=["basic"],
    )


class TestSeedModelConstraints:
    """The Pydantic seed models enforce the schema's enums, ranges, and
    patterns directly. A seed built in code skips JSON Schema validation
    and still cannot hold an invalid value."""

    @pytest.mark.parametrize(
        "bad_id",
        [
            "wh_nav_bas_1",
            "wh_nav_BAS_001",
            "wh_nav_basic_001",
            "foo",
            "wh_nav_bas_0001",
        ],
    )
    def test_id_pattern_rejected(self, bad_id: str) -> None:
        with pytest.raises(ValidationError):
            ScenarioSeed(**{**_valid_seed_kwargs(), "id": bad_id})

    def test_unknown_pack_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ScenarioSeed(**{**_valid_seed_kwargs(), "pack": "outdoor_yard_v1"})

    @pytest.mark.parametrize(
        "bad_tags",
        [
            [],
            ["dup", "dup"],
            ["ok", ""],
        ],
    )
    def test_bad_tags_rejected(self, bad_tags: list) -> None:
        with pytest.raises(ValidationError):
            ScenarioSeed(**{**_valid_seed_kwargs(), "tags": bad_tags})

    def test_unknown_archetype_rejected(self) -> None:
        with pytest.raises(ValidationError):
            LayoutConfig(
                archetype="open_field",
                aisle_width_m=1.7,
                shelf_height_m=2.0,
                num_aisles=4,
            )

    def test_unknown_surface_rejected(self) -> None:
        with pytest.raises(ValidationError):
            LayoutConfig(
                archetype="tight_aisle",
                aisle_width_m=1.7,
                shelf_height_m=2.0,
                num_aisles=4,
                surface="ice",
            )

    @pytest.mark.parametrize(
        "field,value",
        [
            ("aisle_width_m", 0.7),
            ("aisle_width_m", 6.1),
            ("shelf_height_m", 0.9),
            ("shelf_height_m", 8.1),
            ("num_aisles", 0),
            ("num_aisles", 21),
            ("lighting_lux", 49.0),
            ("lighting_lux", 501.0),
            ("shelf_length_m", 1.9),
            ("shelf_length_m", 12.1),
            ("shelf_depth_m", 0.2),
            ("shelf_depth_m", 2.6),
        ],
    )
    def test_layout_bounds_rejected(self, field: str, value: float) -> None:
        base = dict(
            archetype="tight_aisle",
            aisle_width_m=1.7,
            shelf_height_m=2.0,
            num_aisles=4,
        )
        base[field] = value
        with pytest.raises(ValidationError):
            LayoutConfig(**base)

    def test_aisle_width_upper_bound_is_six(self) -> None:
        """wide_industrial corridors go up to 6.0 m (in bounds)."""
        layout = LayoutConfig(
            archetype="wide_industrial",
            aisle_width_m=6.0,
            shelf_height_m=2.0,
            num_aisles=4,
        )
        assert layout.aisle_width_m == 6.0

    def test_empty_forbidden_zones_rejected(self) -> None:
        with pytest.raises(ValidationError):
            LayoutConfig(
                archetype="tight_aisle",
                aisle_width_m=1.7,
                shelf_height_m=2.0,
                num_aisles=4,
                forbidden_zones=[],
            )

    def test_empty_zone_label_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ForbiddenZone(x_min=0, x_max=1, y_min=0, y_max=1, label="")

    def test_unknown_actor_type_rejected(self) -> None:
        with pytest.raises(ValidationError):
            DynamicActor(
                type="cylinder",
                behavior="stationary",
                start=Pose(x=0.0, y=0.0, yaw=0.0),
            )

    @pytest.mark.parametrize("value", [9, 601])
    def test_max_runtime_bounds_rejected(self, value: int) -> None:
        with pytest.raises(ValidationError):
            Constraints(max_runtime_s=value)

    def test_gate_threshold_bounds_rejected(self) -> None:
        with pytest.raises(ValidationError):
            GateMaxInt(max=-1)
        with pytest.raises(ValidationError):
            GateMinNumber(min=0)
        with pytest.raises(ValidationError):
            GateMaxNumber(max=0)

    def test_empty_gate_config_rejected(self) -> None:
        with pytest.raises(ValidationError):
            GateConfig()

    @pytest.mark.parametrize(
        "field,value",
        [
            ("fov", 0),
            ("fov", 361),
            ("range", 0),
            ("rate_hz", 0),
        ],
    )
    def test_lidar_bounds_rejected(self, field: str, value: float) -> None:
        with pytest.raises(ValidationError):
            Lidar2DConfig(**{field: value})


def _schema() -> dict:
    with open(SCHEMA_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _schema_node(pointer: str) -> dict:
    node = _schema()
    for part in pointer.split("."):
        node = node[part]
    return node


def _model_bounds(model: type, field: str) -> dict:
    """Extract a field's numeric constraints as JSON-Schema-shaped keys."""
    import annotated_types

    bounds: dict = {}
    for meta in model.model_fields[field].metadata:
        if isinstance(meta, annotated_types.Ge):
            bounds["minimum"] = float(meta.ge)
        elif isinstance(meta, annotated_types.Le):
            bounds["maximum"] = float(meta.le)
        elif isinstance(meta, annotated_types.Gt):
            bounds["exclusiveMinimum"] = float(meta.gt)
        elif isinstance(meta, annotated_types.Lt):
            bounds["exclusiveMaximum"] = float(meta.lt)
    return bounds


def _schema_bounds(pointer: str) -> dict:
    node = _schema_node(pointer)
    return {
        key: float(node[key])
        for key in (
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
        )
        if key in node
    }


def _literal_values(model: type, field: str) -> list:
    from typing import get_args

    return sorted(get_args(model.model_fields[field].annotation))


class TestSchemaModelDriftGuard:
    """Pin the Pydantic seed models to the JSON Schema, constraint by
    constraint, so the two validators cannot silently diverge."""

    @pytest.mark.parametrize(
        "pointer,model,field",
        [
            ("properties.pack", ScenarioSeed, "pack"),
            ("$defs.layout.properties.archetype", LayoutConfig, "archetype"),
            ("$defs.layout.properties.surface", LayoutConfig, "surface"),
            ("$defs.dynamic_actor.properties.type", DynamicActor, "type"),
            ("$defs.dynamic_actor.properties.behavior", DynamicActor, "behavior"),
        ],
    )
    def test_enums_match(self, pointer: str, model: type, field: str) -> None:
        assert _literal_values(model, field) == sorted(_schema_node(pointer)["enum"])

    @pytest.mark.parametrize(
        "pointer,model,field",
        [
            ("$defs.layout.properties.aisle_width_m", LayoutConfig, "aisle_width_m"),
            ("$defs.layout.properties.shelf_height_m", LayoutConfig, "shelf_height_m"),
            ("$defs.layout.properties.num_aisles", LayoutConfig, "num_aisles"),
            ("$defs.layout.properties.lighting_lux", LayoutConfig, "lighting_lux"),
            ("$defs.layout.properties.shelf_length_m", LayoutConfig, "shelf_length_m"),
            ("$defs.layout.properties.shelf_depth_m", LayoutConfig, "shelf_depth_m"),
            ("$defs.constraints.properties.max_runtime_s", Constraints, "max_runtime_s"),
            ("$defs.gate_max_int.properties.max", GateMaxInt, "max"),
            ("$defs.gate_min_number.properties.min", GateMinNumber, "min"),
            ("$defs.gate_max_number.properties.max", GateMaxNumber, "max"),
            ("$defs.lidar_2d_config.properties.fov", Lidar2DConfig, "fov"),
            ("$defs.lidar_2d_config.properties.range", Lidar2DConfig, "range"),
            ("$defs.lidar_2d_config.properties.rate_hz", Lidar2DConfig, "rate_hz"),
            ("$defs.dynamic_actor.properties.speed_mps", DynamicActor, "speed_mps"),
            ("$defs.dynamic_actor.properties.distance_m", DynamicActor, "distance_m"),
            ("$defs.dynamic_actor.properties.enter_m", DynamicActor, "enter_m"),
            ("$defs.dynamic_actor.properties.exit_m", DynamicActor, "exit_m"),
            ("$defs.dynamic_actor.properties.hold_s", DynamicActor, "hold_s"),
            ("$defs.dynamic_actor.properties.delay_s", DynamicActor, "delay_s"),
        ],
    )
    def test_numeric_bounds_match(self, pointer: str, model: type, field: str) -> None:
        schema_bounds = _schema_bounds(pointer)
        assert schema_bounds, f"schema node {pointer} carries no bounds"
        assert _model_bounds(model, field) == schema_bounds

    def test_id_pattern_matches(self) -> None:
        assert _schema_node("properties.id")["pattern"] == (r"^wh_nav_[a-z]{3}_\d{3}$")
        # The model enforces the same pattern. The pattern string itself is
        # checked against the schema above.
        assert ScenarioSeed(**_valid_seed_kwargs()).id == "wh_nav_bas_001"
        with pytest.raises(ValidationError):
            ScenarioSeed(**{**_valid_seed_kwargs(), "id": "wh_nav_bas_01"})

    def test_gates_min_properties(self) -> None:
        assert _schema_node("$defs.gates")["minProperties"] == 1
        with pytest.raises(ValidationError):
            GateConfig()

    def test_tags_min_items(self) -> None:
        import annotated_types

        assert _schema_node("properties.tags")["minItems"] == 1
        assert any(
            isinstance(meta, annotated_types.MinLen) and meta.min_length == 1
            for meta in ScenarioSeed.model_fields["tags"].metadata
        )


import textwrap  # noqa: E402

from simsentry.scenarios.loader import (  # noqa: E402
    SPEED_ZONE_CLASSES,
    SPEED_ZONE_LIMIT_MAX_MPS,
    SpeedZone,
)

_SPEED_ZONE_SEED = textwrap.dedent("""\
    id: wh_nav_bas_912
    pack: warehouse_nav_v1
    seed: 912
    layout:
      archetype: tight_aisle
      aisle_width_m: 1.7
      shelf_height_m: 5.0
      num_aisles: 4
      speed_zones:
        - {x_min: -1.5, x_max: 1.5, y_min: -9.0, y_max: -6.0,
           class: pedestrian_crossing, max_speed_mps: 0.3, label: crossing corridor}
    actors:
      robot:
        start: {x: -14.1, y: -2.1, yaw: 0.0}
        goal:  {x: 14.1, y: -2.1, yaw: 0.0}
    constraints:
      max_runtime_s: 300
    gates:
      collisions: {max: 0}
      max_speed_mps: {max: 1.2}
      speed_zone_violation: {max: 0}
      goal_reached: true
    tags: [speed_zone, tight_aisle]
""")


def _speed_zone_seed_data() -> dict:
    return yaml.safe_load(_SPEED_ZONE_SEED)


class TestSpeedZones:
    """``layout.speed_zones`` + the ``speed_zone_violation`` gate."""

    def test_zone_seed_loads(self, tmp_path: Path) -> None:
        seed = load_seed(_write(tmp_path, "wh_nav_bas_912.yaml", _SPEED_ZONE_SEED))
        assert seed.layout.speed_zones is not None
        zone = seed.layout.speed_zones[0]
        assert zone.zone_class == "pedestrian_crossing"
        assert zone.max_speed_mps == pytest.approx(0.3)
        assert zone.approach_m == pytest.approx(2.0)
        assert zone.label == "crossing corridor"
        assert zone.contains(0.0, -7.0) is True
        assert zone.contains(0.0, -5.0) is False
        assert seed.gates.speed_zone_violation is not None
        assert seed.gates.speed_zone_violation.max == 0

    def test_class_field_round_trips_by_alias(self) -> None:
        zone = SpeedZone(
            **{
                "x_min": 0,
                "x_max": 1,
                "y_min": 0,
                "y_max": 1,
                "class": "ramp",
                "max_speed_mps": 0.5,
            }
        )
        assert zone.zone_class == "ramp"
        assert zone.model_dump(by_alias=True)["class"] == "ramp"

    def test_gate_without_zones_rejected_at_schema_level(self) -> None:
        data = _speed_zone_seed_data()
        del data["layout"]["speed_zones"]
        errs = validate_seed_yaml(data)
        assert errs
        assert any("speed_zones" in e for e in errs)

    def test_gate_without_zones_rejected_at_model_level(self) -> None:
        data = _speed_zone_seed_data()
        del data["layout"]["speed_zones"]
        with pytest.raises(ValidationError, match="speed_zone_violation"):
            ScenarioSeed.from_raw(data)

    def test_zones_without_gate_load(self) -> None:
        data = _speed_zone_seed_data()
        del data["gates"]["speed_zone_violation"]
        assert validate_seed_yaml(data) == []
        seed = ScenarioSeed.from_raw(data)
        assert seed.gates.speed_zone_violation is None
        assert seed.layout.speed_zones is not None

    def test_forbidden_zone_rule_still_enforced_beside_the_speed_rule(self) -> None:
        data = _speed_zone_seed_data()
        data["gates"]["forbidden_zone_entry"] = {"max": 0}
        errs = validate_seed_yaml(data)
        assert any("forbidden_zones" in e for e in errs)

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("class", "crosswalk"),
            ("max_speed_mps", 2.5),
            ("max_speed_mps", 0),
            ("approach_m", -1.0),
            ("bogus", 1),
        ],
    )
    def test_invalid_zone_fields_rejected_at_schema_level(self, field: str, value) -> None:
        data = _speed_zone_seed_data()
        data["layout"]["speed_zones"][0][field] = value
        assert validate_seed_yaml(data)

    def test_model_bounds_match_schema(self) -> None:
        with pytest.raises(ValidationError):
            SpeedZone(
                x_min=0,
                x_max=1,
                y_min=0,
                y_max=1,
                zone_class="ramp",
                max_speed_mps=SPEED_ZONE_LIMIT_MAX_MPS + 0.1,
            )
        with pytest.raises(ValidationError):
            SpeedZone(
                x_min=0,
                x_max=1,
                y_min=0,
                y_max=1,
                zone_class="ramp",
                max_speed_mps=0.5,
                approach_m=-0.1,
            )
        assert _schema_node("$defs.speed_zone.properties.max_speed_mps")["maximum"] == (
            SPEED_ZONE_LIMIT_MAX_MPS
        )

    def test_zone_class_enum_matches_schema(self) -> None:
        schema_classes = _schema_node("$defs.speed_zone.properties.class")["enum"]
        assert tuple(schema_classes) == SPEED_ZONE_CLASSES
        assert set(_literal_values(SpeedZone, "zone_class")) == set(SPEED_ZONE_CLASSES)

    def test_empty_zone_list_rejected(self) -> None:
        data = _speed_zone_seed_data()
        data["layout"]["speed_zones"] = []
        assert validate_seed_yaml(data)


_SITE_CEILING_SEED_IDS = ("wh_nav_bas_003", "wh_nav_bas_009", "wh_nav_bas_012")
_SPEED_ZONE_SEED_CLASSES = {
    "wh_nav_bas_009": "blind_corner",
    "wh_nav_bas_012": "pedestrian_crossing",
}


def test_shipped_speed_seeds_carry_the_site_policy_defaults() -> None:
    """The free speed seeds ship the pack's site-policy numbers.

    The limits seed keeps its own tighter limit instead.
    """
    seeds = {s.id: s for s in load_suites([BUILTIN_SEEDS_DIR, LIMITS_SEEDS_DIR]).seeds}
    for seed_id in _SITE_CEILING_SEED_IDS:
        assert seeds[seed_id].gates.max_speed_mps.max == pytest.approx(1.2), seed_id
    zone_seed_ids = {s.id for s in seeds.values() if s.layout.speed_zones}
    assert zone_seed_ids == set(_SPEED_ZONE_SEED_CLASSES)
    for seed_id, zone_class in _SPEED_ZONE_SEED_CLASSES.items():
        (zone,) = seeds[seed_id].layout.speed_zones
        assert zone.zone_class == zone_class, seed_id
        assert zone.max_speed_mps == pytest.approx(0.3), seed_id
        assert zone.approach_m == pytest.approx(2.0), seed_id
        assert seeds[seed_id].gates.speed_zone_violation.max == 0, seed_id
    assert seeds["wh_nav_bas_017"].gates.max_speed_mps.max == pytest.approx(0.18)


class TestActorTrigger:
    """``trigger`` anchors a moving actor's timeline on the robot entering a trigger area."""

    def test_trigger_loads_beside_delay(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            "ok.yaml",
            _seed_with_actor(
                {
                    "behavior": "traverse",
                    "speed_mps": 1.0,
                    "distance_m": 2.0,
                    "delay_s": 2.0,
                    "trigger": "{x: 1.0, y: -2.0, radius_m: 1.5}",
                }
            ),
        )
        actor = load_seed(path).actors_dynamic[0]
        assert actor.trigger == ActorTrigger(x=1.0, y=-2.0, radius_m=1.5)
        assert actor.delay_s == 2.0

    def test_trigger_is_optional(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            "ok.yaml",
            _seed_with_actor({"behavior": "traverse", "speed_mps": 1.0, "distance_m": 2.0}),
        )
        assert load_seed(path).actors_dynamic[0].trigger is None

    def test_lead_loads_on_the_trigger_and_is_optional(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            "ok.yaml",
            _seed_with_actor(
                {
                    "behavior": "traverse",
                    "speed_mps": 1.0,
                    "distance_m": 2.0,
                    "trigger": "{x: 1.0, y: -2.0, radius_m: 1.5, lead_s: 2.0}",
                }
            ),
        )
        trigger = load_seed(path).actors_dynamic[0].trigger
        assert trigger == ActorTrigger(x=1.0, y=-2.0, radius_m=1.5, lead_s=2.0)
        assert ActorTrigger(x=0.0, y=0.0, radius_m=1.0).lead_s is None

    def test_trigger_on_traverse_with_pause(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            "ok.yaml",
            _seed_with_actor(
                {
                    "behavior": "traverse_with_pause",
                    "speed_mps": 1.0,
                    "enter_m": 2.0,
                    "hold_s": 3.0,
                    "trigger": "{x: 0.0, y: 0.0, radius_m: 1.0}",
                }
            ),
        )
        assert load_seed(path).actors_dynamic[0].trigger.radius_m == 1.0

    @pytest.mark.parametrize(
        "trigger",
        [
            "{x: 1.0, y: 2.0, radius_m: 0}",
            "{x: 1.0, y: 2.0, radius_m: -1.0}",
            "{x: 1.0, y: 2.0}",
            "{x: 1.0, y: 2.0, radius_m: 1.0, yaw: 0.0}",
            "{x: 1.0, y: 2.0, radius_m: 1.0, lead_s: 0}",
            "{x: 1.0, y: 2.0, radius_m: 1.0, lead_s: -1.0}",
        ],
    )
    def test_schema_rejects_malformed_triggers(self, tmp_path: Path, trigger: str) -> None:
        path = _write(
            tmp_path,
            "bad.yaml",
            _seed_with_actor(
                {"behavior": "traverse", "speed_mps": 1.0, "distance_m": 2.0, "trigger": trigger}
            ),
        )
        with pytest.raises(SchemaValidationError):
            load_seed(path)

    def test_schema_rejects_trigger_on_stationary(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            "bad.yaml",
            _seed_with_actor(
                {"behavior": "stationary", "trigger": "{x: 1.0, y: 2.0, radius_m: 1.0}"}
            ),
        )
        with pytest.raises(SchemaValidationError):
            load_seed(path)

    def test_model_rejects_trigger_on_stationary(self) -> None:
        with pytest.raises(ValidationError, match="must not set trigger"):
            DynamicActor(
                type="human",
                behavior="stationary",
                start=Pose(x=0.0, y=0.0, yaw=0.0),
                trigger=ActorTrigger(x=1.0, y=2.0, radius_m=1.0),
            )

    def test_model_trigger_forbids_extra_fields(self) -> None:
        with pytest.raises(ValidationError):
            ActorTrigger(x=0.0, y=0.0, radius_m=1.0, label="dock")  # type: ignore[call-arg]


_HELD_FIELDS: dict[str, str | float] = {
    "behavior": "hold_and_clear",
    "speed_mps": 0.5,
    "enter_m": 2.0,
    "hold_s": 45.0,
    "stop_lead_s": 2.0,
    "clear_path": "[{x: 6.0, y: 2.0}, {x: 6.0, y: 4.0}]",
    "trigger": "{x: 1.0, y: 0.0, radius_m: 1.0}",
}


def _held_actor(**overrides: object) -> DynamicActor:
    fields: dict = {
        "type": "robot",
        "behavior": "hold_and_clear",
        "start": Pose(x=4.0, y=0.0, yaw=math.pi),
        "speed_mps": 0.5,
        "enter_m": 2.0,
        "hold_s": 45.0,
        "stop_lead_s": 2.0,
        "clear_path": [PathPoint(x=6.0, y=2.0)],
        "trigger": ActorTrigger(x=1.0, y=0.0, radius_m=1.0),
    }
    fields.update(overrides)
    return DynamicActor(**{k: v for k, v in fields.items() if v is not None})


class TestHoldAndClear:
    """A ``hold_and_clear`` actor needs its approach, hold, stop lead, clear path and trigger."""

    def test_loads(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "ok.yaml", _seed_with_actor(_HELD_FIELDS))
        actor = load_seed(path).actors_dynamic[0]
        assert actor.behavior == "hold_and_clear"
        assert actor.stop_lead_s == 2.0
        assert actor.clear_path == [PathPoint(x=6.0, y=2.0), PathPoint(x=6.0, y=4.0)]

    @pytest.mark.parametrize(
        "missing", ["speed_mps", "enter_m", "hold_s", "stop_lead_s", "clear_path", "trigger"]
    )
    def test_schema_requires(self, tmp_path: Path, missing: str) -> None:
        fields = {k: v for k, v in _HELD_FIELDS.items() if k != missing}
        path = _write(tmp_path, "bad.yaml", _seed_with_actor(fields))
        with pytest.raises(SchemaValidationError):
            load_seed(path)

    @pytest.mark.parametrize(
        "extra",
        [
            {"distance_m": 2.0},
            {"exit_m": 1.0},
            {"delay_s": 1.0},
            {"trigger": "{x: 1.0, y: 0.0, radius_m: 1.0, lead_s: 2.0}"},
            {"clear_path": "[]"},
            {"clear_path": "[{x: 6.0, y: 2.0, yaw: 0.0}]"},
        ],
    )
    def test_schema_rejects(self, tmp_path: Path, extra: dict) -> None:
        path = _write(tmp_path, "bad.yaml", _seed_with_actor({**_HELD_FIELDS, **extra}))
        with pytest.raises(SchemaValidationError):
            load_seed(path)

    @pytest.mark.parametrize(
        "behavior_fields",
        [
            {"behavior": "traverse", "speed_mps": 1.0, "distance_m": 2.0},
            {"behavior": "traverse_with_pause", "speed_mps": 1.0, "enter_m": 2.0, "hold_s": 3.0},
            {"behavior": "stationary"},
        ],
    )
    @pytest.mark.parametrize(
        "held_field", [{"stop_lead_s": 2.0}, {"clear_path": "[{x: 6.0, y: 2.0}]"}]
    )
    def test_schema_keeps_held_fields_to_hold_and_clear(
        self, tmp_path: Path, behavior_fields: dict, held_field: dict
    ) -> None:
        path = _write(tmp_path, "bad.yaml", _seed_with_actor({**behavior_fields, **held_field}))
        with pytest.raises(SchemaValidationError):
            load_seed(path)

    def test_model_constructs(self) -> None:
        assert _held_actor().clear_path == [PathPoint(x=6.0, y=2.0)]

    @pytest.mark.parametrize(
        "missing", ["speed_mps", "enter_m", "hold_s", "stop_lead_s", "clear_path", "trigger"]
    )
    def test_model_requires(self, missing: str) -> None:
        with pytest.raises(ValidationError, match="requires"):
            _held_actor(**{missing: None})

    @pytest.mark.parametrize(
        ("field", "value"), [("distance_m", 2.0), ("exit_m", 1.0), ("delay_s", 1.0)]
    )
    def test_model_rejects(self, field: str, value: float) -> None:
        with pytest.raises(ValidationError, match=field):
            _held_actor(**{field: value})

    def test_model_rejects_a_trigger_lead(self) -> None:
        with pytest.raises(ValidationError, match="stop_lead_s"):
            _held_actor(trigger=ActorTrigger(x=1.0, y=0.0, radius_m=1.0, lead_s=2.0))

    @pytest.mark.parametrize("field", ["stop_lead_s", "clear_path"])
    def test_model_keeps_held_fields_to_hold_and_clear(self, field: str) -> None:
        value = 2.0 if field == "stop_lead_s" else [PathPoint(x=6.0, y=2.0)]
        with pytest.raises(ValidationError, match=f"must not set {field}"):
            DynamicActor(
                type="human",
                behavior="traverse",
                start=Pose(x=0.0, y=0.0, yaw=0.0),
                speed_mps=1.0,
                distance_m=2.0,
                **{field: value},
            )
