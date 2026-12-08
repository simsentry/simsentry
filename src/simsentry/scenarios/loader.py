# SPDX-License-Identifier: MIT
"""SimSentry scenario seed loader.

Reads YAML seed files from disk, validates them against the
``scenario_seed_v1`` JSON Schema, and returns typed Pydantic models
consumed by the runner and metrics modules.

This is a **critical-path** module: every ``simsentry run`` invocation
goes through the loader.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal, Optional

import jsonschema
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

logger = logging.getLogger(__name__)


# loader.py lives at  simsentry/scenarios/loader.py
# schema lives at     simsentry/scenarios/schema/scenario_seed_v1.schema.json
# → one level down from the loader's directory.
_DEFAULT_SCHEMA_PATH: Path = (
    Path(__file__).resolve().parent / "schema" / "scenario_seed_v1.schema.json"
)

# The bundled starter seeds ship alongside the loader under
# simsentry/scenarios/seeds/. Resolving package-relative (the same trick as
# the schema above) means ``--suite starter`` finds them under an editable
# checkout and an installed wheel alike: the single source of truth for the
# seed location, shared by the CLI builtin suite and the shipped-seed guard.
BUILTIN_SEEDS_DIR: Path = Path(__file__).resolve().parent / "seeds"

# The "limits" suite ships operational-limit spec seeds (e.g. site speed
# caps) separately from "starter": they pass only on a robot configured to
# obey the limit, and fail by design on a robot that is not. That keeps
# them out of the all-green starter gate while leaving them one
# `--suite limits` away (or merged via `--suite starter --suite limits`).
LIMITS_SEEDS_DIR: Path = Path(__file__).resolve().parent / "seeds_limits"

_schema_cache: dict | None = None

# Internal override stack (last wins). Avoids mutating a module constant.
_DEFAULT_SCHEMA_PATH_OVERRIDE: list[Path] = []


def _effective_schema_path() -> Path:
    """Return the currently active schema path.

    If :func:`set_schema_path` has been called, the most recent
    override wins. Otherwise the package-relative default is used.
    """
    if _DEFAULT_SCHEMA_PATH_OVERRIDE:
        return _DEFAULT_SCHEMA_PATH_OVERRIDE[-1]
    return _DEFAULT_SCHEMA_PATH


def _load_schema(path: Path | None = None) -> dict:
    """Return the parsed JSON Schema, using a module-level cache.

    When *path* is ``None`` the effective schema path is resolved via
    :func:`_effective_schema_path`, which uses any override
    registered by :func:`set_schema_path`.

    Args:
        path: Explicit path to the schema file. Falls back to the
            effective default when *None*.

    Returns:
        The parsed JSON Schema as a dict.

    Raises:
        FileNotFoundError: If the schema file does not exist at *path*.
    """
    global _schema_cache
    if _schema_cache is not None:
        return _schema_cache

    schema_path = path or _effective_schema_path()
    logger.debug("Loading JSON Schema from %s", schema_path)
    with open(schema_path, "r", encoding="utf-8") as fh:
        _schema_cache = json.load(fh)
    return _schema_cache


def seed_id_pattern() -> re.Pattern[str]:
    """Return the compiled seed-id pattern from the active JSON Schema.

    Single-sources the ``id`` constraint so downstream consumers (e.g.
    replay-bundle loading) validate against exactly the pattern the seed
    itself was validated with.

    Returns:
        The compiled regular expression for valid seed ids.
    """
    return re.compile(_load_schema()["properties"]["id"]["pattern"])


def set_schema_path(path: Path) -> None:
    """Override the default schema location.

    Useful for testing or when the schema ships at a non-standard
    location. Calling this function busts the internal cache so
    that the next validation loads from the new path.

    Args:
        path: Absolute or relative path to a valid JSON Schema file.
    """
    global _schema_cache
    _schema_cache = None  # bust cache
    _DEFAULT_SCHEMA_PATH_OVERRIDE.append(path)


def reset_schema() -> None:
    """Clear all schema overrides and the internal cache.

    Returns the loader to its default state: the schema will be
    resolved from the package-relative location on next use. Intended
    for test teardown.
    """
    global _schema_cache
    _schema_cache = None
    _DEFAULT_SCHEMA_PATH_OVERRIDE.clear()


class SeedLoadError(Exception):
    """Raised when a YAML seed file cannot be parsed.

    Attributes:
        path: The filesystem path that failed to load.
        reason: Human-readable description of the failure.
    """

    def __init__(self, path: Path, reason: str) -> None:
        self.path = path
        self.reason = reason
        super().__init__(f"Failed to load seed '{path}': {reason}")


class SchemaValidationError(Exception):
    """Raised when a seed's data fails JSON Schema validation.

    Attributes:
        path: The filesystem path of the invalid seed.
        errors: Human-readable list of validation error messages.
    """

    def __init__(self, path: Path, errors: list[str]) -> None:
        self.path = path
        self.errors = errors
        summary = "; ".join(errors[:5])
        n = len(errors)
        trailer = f" (and {n - 5} more)" if n > 5 else ""
        super().__init__(f"Seed '{path}' failed schema validation: {summary}{trailer}")


class SuiteCollisionError(Exception):
    """Raised when two seed files hold the same seed id, in one suite directory or in two.

    Attributes:
        seed_id: The colliding seed identifier.
        first_dir: Suite directory where the id was first seen.
        second_dir: Suite directory that re-introduced the id.
    """

    def __init__(self, seed_id: str, first_dir: Path, second_dir: Path) -> None:
        self.seed_id = seed_id
        self.first_dir = first_dir
        self.second_dir = second_dir
        super().__init__(
            f"Seed id collision: {seed_id} present in both {first_dir} and {second_dir}"
        )


class Pose(BaseModel):
    """A 2-D pose on the warehouse floor plane."""

    model_config = ConfigDict(extra="forbid")

    x: float
    y: float
    yaw: float


class PathPoint(BaseModel):
    """A point on the warehouse floor plane."""

    model_config = ConfigDict(extra="forbid")

    x: float
    y: float


class RobotConfig(BaseModel):
    """Spawn and goal pose for the robot under test.

    The robot model itself is selected in ``simsentry.yaml`` (or via the
    ``--robot`` flag), not in the seed. One seed library can then verify
    any robot.
    """

    model_config = ConfigDict(extra="forbid")

    start: Pose
    goal: Pose


class ActorTrigger(BaseModel):
    """A world-frame trigger area the robot enters to start a dynamic actor's timeline.

    With ``lead_s`` the actor is released when its leading edge would enter the robot's lane
    that many seconds before the robot's front reaches its track at the robot's current speed;
    the area then releases it only where that rule has no arrival time for the robot.
    """

    model_config = ConfigDict(extra="forbid")

    x: float
    y: float
    radius_m: float = Field(gt=0)
    lead_s: Optional[float] = Field(default=None, gt=0)


class DynamicActor(BaseModel):
    """A moving obstacle in the scenario."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["human", "forklift", "robot"]
    behavior: Literal["traverse", "traverse_with_pause", "hold_and_clear", "stationary"]
    start: Pose
    speed_mps: Optional[float] = Field(default=None, gt=0)
    delay_s: Optional[float] = Field(default=None, ge=0)
    trigger: Optional[ActorTrigger] = None
    distance_m: Optional[float] = Field(default=None, gt=0)
    enter_m: Optional[float] = Field(default=None, gt=0)
    exit_m: Optional[float] = Field(default=None, gt=0)
    hold_s: Optional[float] = Field(default=None, gt=0)
    stop_lead_s: Optional[float] = Field(default=None, gt=0)
    clear_path: Optional[list[PathPoint]] = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _validate_per_behavior_fields(self) -> "DynamicActor":
        if self.behavior != "hold_and_clear":
            for fld in ("stop_lead_s", "clear_path"):
                if getattr(self, fld) is not None:
                    raise ValueError(f"behavior={self.behavior!r} must not set {fld}")
        if self.behavior == "traverse":
            if self.speed_mps is None or self.distance_m is None:
                raise ValueError("behavior='traverse' requires speed_mps and distance_m")
            for fld in ("enter_m", "exit_m", "hold_s"):
                if getattr(self, fld) is not None:
                    raise ValueError(f"behavior='traverse' must not set {fld}")
        elif self.behavior == "traverse_with_pause":
            if self.speed_mps is None or self.enter_m is None or self.hold_s is None:
                raise ValueError(
                    "behavior='traverse_with_pause' requires speed_mps, enter_m, and hold_s"
                )
            if self.distance_m is not None:
                raise ValueError("behavior='traverse_with_pause' must not set distance_m")
        elif self.behavior == "hold_and_clear":
            for fld in ("speed_mps", "enter_m", "hold_s", "stop_lead_s", "clear_path", "trigger"):
                if getattr(self, fld) is None:
                    raise ValueError(
                        "behavior='hold_and_clear' requires speed_mps, enter_m, hold_s, "
                        "stop_lead_s, clear_path, and trigger"
                    )
            for fld in ("distance_m", "exit_m", "delay_s"):
                if getattr(self, fld) is not None:
                    raise ValueError(f"behavior='hold_and_clear' must not set {fld}")
            if self.trigger.lead_s is not None:
                raise ValueError(
                    "behavior='hold_and_clear' must not set trigger.lead_s: "
                    "its stop lead is stop_lead_s"
                )
        else:
            for fld in (
                "speed_mps",
                "delay_s",
                "trigger",
                "distance_m",
                "enter_m",
                "exit_m",
                "hold_s",
            ):
                if getattr(self, fld) is not None:
                    raise ValueError(f"behavior='stationary' must not set {fld}")
        return self


class Lidar2DConfig(BaseModel):
    """Parameters for a simulated 2-D LiDAR sensor."""

    model_config = ConfigDict(extra="forbid")

    fov: Optional[float] = Field(default=None, gt=0, le=360)
    range: Optional[float] = Field(default=None, gt=0)
    rate_hz: Optional[float] = Field(default=None, gt=0)


class SensorConfig(BaseModel):
    """Sensor parameter overrides."""

    model_config = ConfigDict(extra="forbid")

    lidar_2d: Optional[Lidar2DConfig] = None


class ForbiddenZone(BaseModel):
    """An axis-aligned bounding box marking a keep-out region."""

    model_config = ConfigDict(extra="forbid")

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    label: Optional[str] = Field(default=None, min_length=1)


SpeedZoneClass = Literal[
    "pedestrian_crossing",
    "blind_corner",
    "ramp",
    "dock",
    "operating_hazard",
]

SPEED_ZONE_CLASSES: tuple[str, ...] = (
    "pedestrian_crossing",
    "blind_corner",
    "ramp",
    "dock",
    "operating_hazard",
)

# The Nav2 speed mask encodes limits in 0.02 m/s steps over 1..100 cells,
# so a zone limit above 2.0 m/s could not be rendered.
SPEED_ZONE_LIMIT_MAX_MPS: float = 2.0


class SpeedZone(BaseModel):
    """An axis-aligned floor region the robot must cross at or below a speed limit.

    The ``speed_zone_violation`` gate measures speed inside the box (the
    zone core) only. ``approach_m`` widens the Nav2 speed mask around the
    core so the robot can slow down before it, and is never measured.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    zone_class: SpeedZoneClass = Field(alias="class")
    max_speed_mps: float = Field(gt=0, le=SPEED_ZONE_LIMIT_MAX_MPS)
    approach_m: float = Field(default=2.0, ge=0)
    label: Optional[str] = Field(default=None, min_length=1)

    def contains(self, x: float, y: float) -> bool:
        """Return whether *(x, y)* lies inside the zone core (inclusive edges)."""
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max


class StaticObstacle(BaseModel):
    """A static floor-resting obstruction rendered into the world but absent from the map.

    The robot must perceive and avoid it (or replan around it): the
    occupancy map and keepout mask deliberately exclude obstacles.
    """

    model_config = ConfigDict(extra="forbid")

    shape: Literal["box", "cylinder"]
    x: float
    y: float
    label: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    yaw: Optional[float] = None
    size_x: Optional[float] = Field(default=None, gt=0)
    size_y: Optional[float] = Field(default=None, gt=0)
    size_z: Optional[float] = Field(default=None, gt=0)
    radius: Optional[float] = Field(default=None, gt=0)
    height: Optional[float] = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _validate_per_shape_fields(self) -> "StaticObstacle":
        if self.shape == "box":
            if self.size_x is None or self.size_y is None or self.size_z is None:
                raise ValueError("shape='box' requires size_x, size_y, and size_z")
            for fld in ("radius", "height"):
                if getattr(self, fld) is not None:
                    raise ValueError(f"shape='box' must not set {fld}")
        else:
            if self.radius is None or self.height is None:
                raise ValueError("shape='cylinder' requires radius and height")
            for fld in ("yaw", "size_x", "size_y", "size_z"):
                if getattr(self, fld) is not None:
                    raise ValueError(f"shape='cylinder' must not set {fld}")
        return self


class LayoutConfig(BaseModel):
    """Physical warehouse environment definition."""

    model_config = ConfigDict(extra="forbid")

    archetype: Literal["tight_aisle", "mixed_flow", "wide_industrial"]
    aisle_width_m: float = Field(ge=1.5, le=6.0)
    shelf_height_m: float = Field(ge=1.0, le=8.0)
    num_aisles: int = Field(ge=1, le=20)
    surface: Literal[
        "dry_concrete",
        "dusty_concrete",
        "wet_concrete",
        "tiles",
        "ramp_transition",
        "metal_grate",
    ] = "dry_concrete"
    lighting_lux: Optional[float] = Field(default=None, ge=50, le=500)
    forbidden_zones: Optional[list[ForbiddenZone]] = Field(default=None, min_length=1)
    speed_zones: Optional[list[SpeedZone]] = Field(default=None, min_length=1)
    obstacles: Optional[list[StaticObstacle]] = Field(default=None, min_length=1)
    shelf_length_m: Optional[float] = Field(default=None, ge=2.7, le=12.0)
    shelf_depth_m: Optional[float] = Field(default=None, ge=0.9, le=1.3)
    outer_rows_against_walls: bool = False

    @model_validator(mode="after")
    def _outer_rows_against_walls_requires_tight_aisle(self) -> "LayoutConfig":
        if self.outer_rows_against_walls and self.archetype != "tight_aisle":
            raise ValueError(
                "layout.outer_rows_against_walls requires archetype tight_aisle: "
                f"the {self.archetype} generator does not read the key"
            )
        return self


class GateMaxInt(BaseModel):
    """Pass if measured integer metric <= max."""

    model_config = ConfigDict(extra="forbid")

    max: int = Field(ge=0)


class GateMinNumber(BaseModel):
    """Pass if measured numeric metric >= min."""

    model_config = ConfigDict(extra="forbid")

    min: float = Field(gt=0)


class GateMaxNumber(BaseModel):
    """Pass if measured numeric metric <= max."""

    model_config = ConfigDict(extra="forbid")

    max: float = Field(gt=0)


class GateConfig(BaseModel):
    """Pass/fail evaluation gates for a scenario.

    At least one gate must be set: a gateless scenario cannot fail
    and would silently verify nothing.
    """

    model_config = ConfigDict(extra="forbid")

    collisions: Optional[GateMaxInt] = None
    forbidden_zone_entry: Optional[GateMaxInt] = None
    speed_zone_violation: Optional[GateMaxInt] = None
    min_clearance_m: Optional[GateMinNumber] = None
    goal_reached: Optional[bool] = None
    max_speed_mps: Optional[GateMaxNumber] = None

    @model_validator(mode="after")
    def _require_at_least_one_gate(self) -> "GateConfig":
        if all(getattr(self, name) is None for name in type(self).model_fields):
            raise ValueError("at least one gate must be set")
        return self


class Constraints(BaseModel):
    """Hard runtime limits for the simulation."""

    model_config = ConfigDict(extra="forbid")

    max_runtime_s: int = Field(ge=10, le=600)


class ScenarioSeed(BaseModel):
    """Top-level representation of a single deterministic test scenario.

    Instances are produced by :func:`load_seed` and consumed by the
    SimSentry runner and metrics pipeline.
    """

    id: str = Field(pattern=r"^wh_nav_[a-z]{3}_\d{3}$")
    pack: Literal["warehouse_nav_v1"]
    seed: int
    layout: LayoutConfig
    actors_robot: RobotConfig
    actors_dynamic: list[DynamicActor] = Field(default_factory=list)
    sensors: Optional[SensorConfig] = None
    constraints: Constraints
    gates: GateConfig
    tags: list[str] = Field(min_length=1)

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    @field_validator("tags")
    @classmethod
    def _validate_tags(cls, tags: list[str]) -> list[str]:
        if any(not tag for tag in tags):
            raise ValueError("tags must be non-empty strings")
        if len(set(tags)) != len(tags):
            raise ValueError("tags must be unique")
        return tags

    @model_validator(mode="after")
    def _forbidden_zone_gate_requires_zones(self) -> "ScenarioSeed":
        # Without zones the gate could never fire: a silent always-pass.
        if self.gates.forbidden_zone_entry is not None and not self.layout.forbidden_zones:
            raise ValueError(
                "gates.forbidden_zone_entry requires layout.forbidden_zones: "
                "with no zones defined the gate can never fire"
            )
        return self

    @model_validator(mode="after")
    def _speed_zone_gate_requires_zones(self) -> "ScenarioSeed":
        # Without zones the gate could never fire: a silent always-pass.
        if self.gates.speed_zone_violation is not None and not self.layout.speed_zones:
            raise ValueError(
                "gates.speed_zone_violation requires layout.speed_zones: "
                "with no zones defined the gate can never fire"
            )
        return self

    @model_validator(mode="after")
    def _moving_actor_requires_no_collision(self) -> "ScenarioSeed":
        # The gates judge the run up to a moving actor's first contact, so only a
        # failed collision gate keeps that run's verdict from depending on what came after it.
        moving = any(actor.behavior != "stationary" for actor in self.actors_dynamic)
        if moving and (self.gates.collisions is None or self.gates.collisions.max != 0):
            raise ValueError(
                "a seed with a moving actor requires gates.collisions {max: 0}: the actor's "
                "first contact with the robot ends the part of the run the gates judge"
            )
        return self

    @classmethod
    def from_raw(cls, data: dict[str, Any]) -> "ScenarioSeed":
        """Construct a ``ScenarioSeed`` from a raw YAML-parsed dict.

        Args:
            data: Dictionary matching the seed YAML structure (with
                nested ``actors.robot`` / ``actors.dynamic`` keys).

        Returns:
            A fully validated ``ScenarioSeed`` instance.
        """
        actors = data.get("actors", {})

        # Build sensors explicitly to match the other sub-models.
        raw_sensors = data.get("sensors")
        sensors = None
        if raw_sensors:
            lidar_raw = raw_sensors.get("lidar_2d")
            sensors = SensorConfig(
                lidar_2d=Lidar2DConfig(**lidar_raw) if lidar_raw else None,
            )

        return cls(
            id=data["id"],
            pack=data["pack"],
            seed=data["seed"],
            layout=LayoutConfig(**data["layout"]),
            actors_robot=RobotConfig(**actors["robot"]),
            actors_dynamic=[DynamicActor(**a) for a in actors.get("dynamic", [])],
            sensors=sensors,
            constraints=Constraints(**data["constraints"]),
            gates=GateConfig(**data["gates"]),
            tags=data["tags"],
        )


_YAML_SUFFIXES = {".yaml", ".yml"}


def validate_seed_yaml(data: dict[str, Any]) -> list[str]:
    """Validate a raw dict against the scenario-seed JSON Schema.

    Args:
        data: A dictionary typically produced by ``yaml.safe_load``.

    Returns:
        A list of human-readable error messages. An empty list means
        the data is valid.
    """
    schema = _load_schema()
    validator = jsonschema.Draft202012Validator(schema)
    errors: list[str] = []
    for err in sorted(validator.iter_errors(data), key=lambda e: list(e.path)):
        location = ".".join(str(p) for p in err.absolute_path) or "(root)"
        errors.append(f"{location}: {err.message}")
    return errors


def load_seed(path: Path) -> ScenarioSeed:
    """Load and validate a single YAML seed file.

    Args:
        path: Filesystem path to a ``.yaml`` / ``.yml`` seed file.

    Returns:
        A validated :class:`ScenarioSeed` instance.

    Raises:
        SeedLoadError: If the file cannot be read or parsed as YAML.
        SchemaValidationError: If the parsed data fails JSON Schema
            validation.
    """
    path = Path(path)
    logger.info("Loading seed from %s", path)

    if not path.is_file():
        raise SeedLoadError(path, "file does not exist")

    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise SeedLoadError(path, f"YAML parse error: {exc}") from exc

    if not isinstance(data, dict):
        raise SeedLoadError(path, "expected a YAML mapping at the top level")

    errors = validate_seed_yaml(data)
    if errors:
        raise SchemaValidationError(path, errors)

    try:
        seed = ScenarioSeed.from_raw(data)
    except ValidationError as exc:
        reasons = "; ".join(
            f"{'.'.join(str(part) for part in error['loc']) or '(root)'}: {error['msg']}"
            for error in exc.errors()
        )
        raise SeedLoadError(path, f"the seed does not validate: {reasons}") from exc
    logger.debug("Loaded seed %s (pack=%s, tags=%s)", seed.id, seed.pack, seed.tags)
    return seed


class LeftOutSeed(BaseModel):
    """A seed file in a suite directory that did not load, so the suite does not run it.

    Attributes:
        path: The seed file.
        seed_id: The ``id`` the file names, or the file name without its
            suffix when the file names none.
        error: Why the file did not load.
    """

    model_config = ConfigDict(extra="forbid")

    path: Path
    seed_id: str
    error: str


class SuiteLoad(BaseModel):
    """What loading one or more suite directories gave.

    Attributes:
        seeds: The seeds that loaded and passed the filters, sorted by id.
        left_out: The seed files that did not load, in load order. The
            filters cannot be read from a file that did not load, so every
            such file is listed.
    """

    model_config = ConfigDict(extra="forbid")

    seeds: list[ScenarioSeed] = Field(default_factory=list)
    left_out: list[LeftOutSeed] = Field(default_factory=list)


def _named_seed_id(path: Path) -> str:
    """Return the ``id`` a seed file names, or its stem when it names none or cannot be read."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except (OSError, yaml.YAMLError):
        return path.stem
    seed_id = data.get("id") if isinstance(data, dict) else None
    return seed_id if isinstance(seed_id, str) and seed_id else path.stem


def load_suite(
    directory: Path,
    tags: list[str] | None = None,
    pack: str | None = None,
) -> SuiteLoad:
    """Load every seed file in a directory, and list the files that did not load.

    Args:
        directory: Path to a directory containing ``.yaml`` / ``.yml``
            seed files. Non-YAML files are silently skipped.
        tags: If provided, only seeds whose ``tags`` list contains
            **at least one** of the given tags are included.
        pack: If provided, only seeds belonging to this pack are
            included.

    Returns:
        The seeds sorted by ``id``, and every seed file that failed its
        YAML parse, its schema check or its model validation.

    Raises:
        FileNotFoundError: If *directory* does not exist.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Suite directory does not exist: {directory}")

    seeds: list[ScenarioSeed] = []
    left_out: list[LeftOutSeed] = []
    yaml_files = sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in _YAML_SUFFIXES
    )

    if not yaml_files:
        logger.warning("No YAML files found in %s", directory)
        return SuiteLoad()

    logger.info("Found %d YAML file(s) in %s", len(yaml_files), directory)

    for yaml_path in yaml_files:
        try:
            seed = load_seed(yaml_path)
        except (SeedLoadError, SchemaValidationError) as exc:
            logger.warning("Leaving out %s: %s", yaml_path.name, exc)
            left_out.append(
                LeftOutSeed(path=yaml_path, seed_id=_named_seed_id(yaml_path), error=str(exc))
            )
            continue

        if pack is not None and seed.pack != pack:
            logger.debug("Skipping %s (pack=%s, wanted=%s)", seed.id, seed.pack, pack)
            continue

        if tags is not None:
            tag_set = set(tags)
            if not tag_set.intersection(seed.tags):
                logger.debug("Skipping %s (tags=%s, wanted=%s)", seed.id, seed.tags, tags)
                continue

        seeds.append(seed)

    seeds.sort(key=lambda s: s.id)
    logger.info("Loaded %d seed(s) after filtering", len(seeds))
    return SuiteLoad(seeds=seeds, left_out=left_out)


def check_unique_seed_ids(sources: Iterable[tuple[str, Path]]) -> None:
    """Raise if one seed id comes from two seed files.

    Args:
        sources: ``(seed_id, suite_dir)`` pairs in load order, one per
            seed file.

    Raises:
        SuiteCollisionError: On the lowest seed id seen twice, naming the
            suite directories of its first two files.
    """
    # The lowest id, not the first one seen, so every load order names the same collision.
    seen: dict[str, Path] = {}
    repeats: dict[str, tuple[Path, Path]] = {}
    for seed_id, directory in sources:
        if seed_id in seen:
            repeats.setdefault(seed_id, (seen[seed_id], directory))
        else:
            seen[seed_id] = directory
    if repeats:
        seed_id = min(repeats)
        raise SuiteCollisionError(seed_id, *repeats[seed_id])


def load_suites(
    directories: list[Path],
    tags: list[str] | None = None,
    pack: str | None = None,
) -> SuiteLoad:
    """Load and merge seeds from multiple suite directories.

    Args:
        directories: Ordered list of directories to load.
        tags: Optional tag filter forwarded to :func:`load_suite`.
        pack: Optional pack filter forwarded to :func:`load_suite`.

    Returns:
        The seeds of every directory sorted by ``id``, and every seed file
        that did not load, in directory order.

    Raises:
        SuiteCollisionError: If two loaded seeds share a seed id, from
            one suite directory or from two.
        FileNotFoundError: If any directory does not exist (propagated
            from :func:`load_suite`).
    """
    loads = [
        (load_suite(Path(directory), tags=tags, pack=pack), Path(directory))
        for directory in directories
    ]
    loaded = [(seed, directory) for suite, directory in loads for seed in suite.seeds]
    check_unique_seed_ids((seed.id, directory) for seed, directory in loaded)
    return SuiteLoad(
        seeds=sorted((seed for seed, _ in loaded), key=lambda s: s.id),
        left_out=[item for suite, _ in loads for item in suite.left_out],
    )
