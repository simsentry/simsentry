# SPDX-License-Identifier: MIT
"""SimSentry project configuration loader.

Reads ``simsentry.yaml`` (or ``.yml``) from the project directory,
validates it against Pydantic models, and returns a typed
:class:`ProjectConfig` consumed by the runner and CLI modules.

Discovery order (CWD only; no upward search, no home dir):

1. Explicit ``--config`` path passed by the user.
2. ``./simsentry.yaml`` in the current working directory.
3. ``./simsentry.yml``  in the current working directory.
4. Built-in defaults (empty :class:`ProjectConfig`).

An empty config file or no config file at all produces identical
behavior to the current hardcoded defaults.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import yaml
from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)

from simsentry.robot_outline import Point, ScanOffset, validate_footprint
from simsentry.scenarios.loader import SPEED_ZONE_LIMIT_MAX_MPS, SpeedZoneClass

logger = logging.getLogger(__name__)


_DISCOVERY_FILENAMES: list[str] = ["simsentry.yaml", "simsentry.yml"]


class ConfigLoadError(Exception):
    """Raised when simsentry.yaml cannot be parsed or validated.

    Attributes:
        path: The filesystem path that failed to load.
        reason: Human-readable description of the failure.
    """

    def __init__(self, path: Path, reason: str) -> None:
        self.path = path
        self.reason = reason
        super().__init__(f"Failed to load config '{path}': {reason}")


class RobotConfig(BaseModel):
    """Robot configuration for the project.

    Attributes:
        model: Robot model name. Use a built-in name
            (``"turtlebot3_waffle"``, ``"turtlebot3_burger"``) or
            ``"custom"`` with ``urdf_path`` / ``sdf_path``.
        urdf_path: Path to a custom plain URDF file (xacro must be
            pre-flattened via ``xacro <file> -o <robot>.urdf``).
            Required when ``model`` is ``"custom"``. Resolved
            relative to the config file's parent directory.
        sdf_path: Path to a custom SDF for Gazebo spawn. Optional
            even when ``model`` is ``"custom"``: if omitted, the
            URDF is converted to SDF automatically.
        contact_exclude_links: Link names (as they appear in the robot
            SDF's ``<link name="...">``) to opt out of contact-sensor
            injection. Useful when a link is expected to scrape
            surfaces in normal operation (e.g. sacrificial skids,
            a gripper that rests on shelves).
            Excluded links never publish to the contacts topic, so
            contact with them will not register as a collision. When
            empty (the default), every collision-bearing link is
            patched.
        isaac_usd_path: USD asset reference for the custom robot's
            Isaac Sim fixture. Three accepted forms:
              * Absolute URL (``omniverse://``, ``omni://``, ``http(s)://``,
                ``file://``): used verbatim.
              * Absolute local filesystem path: used verbatim when the
                file exists on disk.
              * Asset-root suffix beginning with ``/``: joined at
                runtime to the Isaac Sim assets root that the setting
                ``/persistent/isaac/asset_root/default`` names.
            Relative paths are resolved against the config file's
            parent directory. Rejected on built-in models.
        base_frame: The custom robot's base frame on the Isaac path
            (default ``"base_link"``): the leaf name of the
            articulation's chassis prim, which must also be the child
            frame of the ``/odom`` the USD's graph publishes. SimSentry
            reads ground truth from that prim and localizes AMCL against
            that frame. A ``base_footprint`` robot sets this and renames
            nothing. Not read on the Gazebo path, where the URDF and the
            Nav2 params name the frame. Rejected on built-in models,
            whose profiles name their own frame.
        spawn_z_offset: Extra meters added to the Gazebo spawn height on
            top of the one derived from the robot SDF's lowest collision
            extent. Normally unnecessary: a URDF rooted at axle height is
            lifted automatically, STL and OBJ meshes included. Set this
            when a collision mesh is one SimSentry cannot read: the run is
            refused without it, and with it the spawn height leaves that
            mesh out. Not read on Isaac, where the robot is placed at the
            height it comes to rest at.
        drive_preflight: Whether a custom robot on Gazebo gets the drive
            preflight after spawn: it measures the robot's motion with
            nothing commanded, a brief forward ``/cmd_vel`` command that
            must advance ``/odom`` along the robot's heading, and the
            slowest in-place turn the robot makes. It fails the scenario
            early with a named error when the drivetrain moves opposite
            to (or not at all under) its commands. On by default; set
            ``false`` only if the probe misjudges an unusual robot.
            Rejected on built-in models (their drivetrains are
            pre-verified, so no probe runs). The Isaac bridge preflight
            runs the same probe on every robot.
        top_speed_mps: Commanded top speed of the robot under its Nav2
            tune, in m/s. It tells you which speed gates and zones are
            not expected to trip on this robot, and it never changes a gate limit.
            Optional on every model. When unset, the top speed is
            read from the effective Nav2 parameters, then from the robot
            profile. On Isaac, a ``urdf_path`` robot is baked with this
            value as its speed cap. Without it the bake uses its default
            cap, which then counts as the top speed when it is lower.
        footprint: The robot body's plan-view polygon in ``base_link``
            (x forward, y left, meters) as ``[[x, y], ...]``. Optional on
            every model. Replaces the outline SimSentry derives from the
            robot description (the URDF's box, cylinder, sphere and STL or
            OBJ mesh collision shapes, or the USD's collision shapes on Isaac)
            and the built-in profile's outline. Set it when a collision
            mesh is one SimSentry cannot read, which a run refuses without
            it, or when the derived outline is wrong.
        scan_offset: The lidar origin in ``base_link``: ``x``, ``y`` in
            meters and ``yaw`` in radians (the heading of the lidar's zero
            ray). Optional on every model; replaces the derived value the
            same way.
    """

    model: str = "turtlebot3_waffle"
    urdf_path: Optional[Path] = None
    sdf_path: Optional[Path] = None
    contact_exclude_links: list[str] = Field(default_factory=list)
    isaac_usd_path: Optional[str] = None
    base_frame: str = "base_link"
    spawn_z_offset: Optional[float] = Field(default=None, ge=0.0)
    drive_preflight: bool = True
    top_speed_mps: Optional[float] = Field(default=None, gt=0.0)
    footprint: Optional[list[Point]] = None
    scan_offset: Optional[ScanOffset] = None

    model_config = {"extra": "forbid"}

    @field_validator("footprint")
    @classmethod
    def _footprint_is_a_polygon(cls, vertices: Optional[list[Point]]) -> Optional[list[Point]]:
        if vertices is None:
            return None
        try:
            return validate_footprint(vertices)
        except ValueError as exc:
            raise ValueError(f"robot.footprint: {exc}") from exc

    @field_validator("base_frame")
    @classmethod
    def _base_frame_is_a_prim_name(cls, name: str) -> str:
        if not name or "/" in name:
            raise ValueError(
                f"robot.base_frame must be a prim's leaf name (non-empty, no '/'), got {name!r}"
            )
        return name

    @model_validator(mode="after")
    def _byos_fields_require_custom_model(self) -> "RobotConfig":
        if self.model == "custom":
            return self
        byos_fields: dict[str, object] = {
            "isaac_usd_path": self.isaac_usd_path,
            "base_frame": (self.base_frame if self.base_frame != "base_link" else None),
            "drive_preflight": (False if not self.drive_preflight else None),
        }
        set_fields = [k for k, v in byos_fields.items() if v is not None]
        if set_fields:
            raise ValueError(
                f"robot.{set_fields[0]} can only be set when "
                f"robot.model == 'custom' (got model={self.model!r}). "
                f"Fields set that need model 'custom': {sorted(set_fields)}"
            )
        return self


class NavigationConfig(BaseModel):
    """Navigation stack configuration.

    Attributes:
        nav2_params: Path to a custom ``nav2_params.yaml``. When
            ``None``, the run uses Nav2's stock parameters, with the robot
            profile's overlay on top when it has one.
        behavior_tree: Path to a custom behavior tree XML. When
            ``None``, Nav2 uses its default BT.
        keepout_filter: Whether seeds with ``layout.forbidden_zones``
            feed those zones to Nav2 as a keepout costmap-filter mask
            (default ``True``), so the planner treats them as lethal
            instead of relying on cost tuning to route around them. The
            mask marks each zone, and each costmap inflates it with its
            own inflation settings like a wall. Nav2 then keeps the
            robot's believed center off the zone, and the robot's body can
            still reach into it. Set ``False`` to keep the zones out of the
            nav stack. The ``forbidden_zone_entry`` gate still measures
            entries into the zone itself either way, and the result records
            that the zones were not published. No effect on seeds without
            zones.
        speed_filter: Whether seeds with ``layout.speed_zones`` feed
            those zones to Nav2 as a speed costmap-filter mask (default
            ``True``), so the stack slows itself inside them. Set
            ``False`` to keep the zones out of the nav stack, for a
            stack that already enforces its own speed zones. The
            ``speed_zone_violation`` gate still measures either way, and
            the result records that the zones were not published.
            No effect on seeds without speed zones.
    """

    nav2_params: Optional[Path] = None
    behavior_tree: Optional[Path] = None
    keepout_filter: bool = True
    speed_filter: bool = True

    model_config = {"extra": "forbid"}


class SiteConfig(BaseModel):
    """The facility's speed and clearance policy, replacing the limits written in the seeds.

    Values are absolute limits. A field that is set replaces the seed's
    own limit for every seed in the run. It is never combined with the
    seed's value as a minimum or maximum.

    Attributes:
        speed_limit_mps: Run-wide speed limit in m/s. Replaces every
            seed's ``max_speed_mps`` gate value.
        speed_zone_limits_mps: Speed limit per zone class in m/s.
            Replaces the limit of every zone of that class. Zone classes
            not listed keep the seed's value.
        min_clearance_m: Run-wide clearance floor in meters, between the
            robot's body outline and any body in the world. Replaces every
            seed's ``min_clearance_m`` gate value.
    """

    speed_limit_mps: Optional[float] = Field(default=None, gt=0.0, le=SPEED_ZONE_LIMIT_MAX_MPS)
    speed_zone_limits_mps: dict[SpeedZoneClass, float] = Field(default_factory=dict)
    min_clearance_m: Optional[float] = Field(default=None, gt=0.0)

    model_config = {"extra": "forbid"}

    @field_validator("speed_zone_limits_mps")
    @classmethod
    def _zone_limits_in_mask_range(cls, limits: dict[str, float]) -> dict[str, float]:
        for zone_class, limit in limits.items():
            if not 0.0 < limit <= SPEED_ZONE_LIMIT_MAX_MPS:
                raise ValueError(
                    f"site.speed_zone_limits_mps.{zone_class} must be in "
                    f"(0, {SPEED_ZONE_LIMIT_MAX_MPS}] m/s (got {limit})"
                )
        return limits

    def is_empty(self) -> bool:
        """Return ``True`` when the policy sets no limits."""
        return (
            self.speed_limit_mps is None
            and not self.speed_zone_limits_mps
            and self.min_clearance_m is None
        )


class ProjectConfig(BaseModel):
    """Top-level SimSentry project configuration.

    Loaded from ``simsentry.yaml`` (or ``simsentry.yml``) in the
    project directory, or from a path specified via ``--config``.

    Every field has a sensible default. An empty config file or
    no config file at all produces identical behavior to the
    current hardcoded defaults.

    Attributes:
        version: Config format version number. Currently ``1``.
        robot: Robot model and URDF/SDF paths.
        navigation: Nav2 parameters and behavior tree overrides.
        site: The facility's speed and clearance policy. An empty block
            keeps each seed's own limits.
        engine: Simulation engine backend.
        headless: Whether to run simulations without a GUI. ``False``
            opens the simulator window (gzclient on Gazebo, the Isaac
            Sim window on Isaac); it needs a local X display and a
            sequential run (rejected when ``parallel`` exceeds 1).
        timeout: Global timeout override for all seeds (seconds).
        report_dir: Output directory for reports and replay bundles.
        report_format: Report output format.
        parallel: Number of distinct seeds to run concurrently (Gazebo
            across worker processes, Isaac across envs in one SimulationApp).
        reps: Run each scenario this many times and gate on the worst
            result (worst-of-N), which measures how much the stack under
            test varies. Applies to both engines (default 1).
    """

    version: int = 1
    robot: RobotConfig = Field(default_factory=RobotConfig)
    navigation: NavigationConfig = Field(default_factory=NavigationConfig)
    site: SiteConfig = Field(default_factory=SiteConfig)
    engine: str = "gazebo"
    headless: bool = True
    timeout: Optional[int] = None
    report_dir: Path = Path("./output")
    report_format: str = "junit"
    parallel: int = Field(1, ge=1)
    reps: int = Field(1, ge=1)

    model_config = {"extra": "forbid"}

    @field_validator("robot", "navigation", "site", mode="before")
    @classmethod
    def _coerce_none_to_default(cls, v: object) -> object:
        """Allow bare ``robot:``, ``navigation:``, or ``site:`` keys in YAML.

        YAML parses a bare key (no value) as ``None``. Pydantic would
        reject ``None`` for a sub-model field, so we coerce it to an
        empty dict which produces the same defaults as omitting the key.
        """
        return v if v is not None else {}

    # Internal: not serialized. Set by load_config() to the
    # directory containing the config file, for path resolution.
    _config_dir: Path = PrivateAttr(default_factory=lambda: Path.cwd())

    # Internal: not serialized. Set by _load_from_file() to the parsed
    # file's path. ``None`` means the config came from built-in defaults
    # (no file on disk), which the run path treats as a free pass to
    # default the robot under test.
    _source_path: Optional[Path] = PrivateAttr(default=None)

    def has_config_source(self) -> bool:
        """True when this config was parsed from a file, not built-in defaults."""
        return self._source_path is not None

    def resolve_path(self, p: Path | None) -> Path | None:
        """Resolve a path relative to the config file's parent directory.

        Absolute paths are returned as-is. Relative paths are resolved
        against ``_config_dir``. Returns ``None`` if the input is
        ``None``.

        Args:
            p: A path to resolve, or ``None``.

        Returns:
            The resolved :class:`~pathlib.Path`, or ``None``.
        """
        if p is None:
            return None
        if p.is_absolute():
            return p
        return self._config_dir / p


class ProjectConfigTransfer(BaseModel):
    """A project config plus the file location its relative paths resolve against.

    A :class:`ProjectConfig` serialized on its own loses the directory its
    relative paths resolve against and whether it came from a file at all. A
    subprocess restoring it would then resolve a custom robot's paths against
    its own working directory. This model holds both beside the config.

    Attributes:
        config: The project config.
        config_dir: The directory relative config paths resolve against.
        source_path: The config file the config was parsed from, or ``None``
            for built-in defaults.
    """

    model_config = {"extra": "forbid"}

    config: ProjectConfig
    config_dir: Path
    source_path: Optional[Path] = None

    @classmethod
    def of(cls, config: ProjectConfig) -> "ProjectConfigTransfer":
        """Wrap *config* with its path-resolution context."""
        return cls(
            config=config,
            config_dir=config._config_dir,
            source_path=config._source_path,
        )

    def restore(self) -> ProjectConfig:
        """Return the config with its path-resolution context reattached."""
        config = self.config.model_copy(deep=True)
        config._config_dir = self.config_dir
        config._source_path = self.source_path
        return config


def load_config(
    config_path: Path | None = None,
    search_dirs: list[Path] | None = None,
) -> ProjectConfig:
    """Load project configuration with cascading discovery.

    Discovery order (CWD only; no upward search, no home dir):

    1. *config_path* (explicit ``--config`` flag).
    2. ``SIMSENTRY_CONFIG`` environment variable.
    3. ``./simsentry.yaml`` in CWD.
    4. ``./simsentry.yml``  in CWD.
    5. Built-in defaults (empty :class:`ProjectConfig`).

    *search_dirs* replaces the default ``[CWD]`` for testing and also
    suppresses the ``SIMSENTRY_CONFIG`` lookup so discovery tests stay
    hermetic.

    Args:
        config_path: Explicit path to a config file. When provided,
            discovery is skipped entirely.
        search_dirs: Directories to search instead of CWD. Intended
            for testing only.

    Returns:
        A validated :class:`ProjectConfig` instance.

    Raises:
        FileNotFoundError: If *config_path* is given but does not
            exist on disk.
        ConfigLoadError: If the config file cannot be parsed as YAML
            or fails Pydantic validation.
    """
    if config_path is not None:
        config_path = Path(config_path)
        if not config_path.is_file():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        logger.info("Loading config from explicit path: %s", config_path)
        return _load_from_file(config_path)

    # Applied only when --config is absent, so the documented BYOS env
    # convention resolves through the CLI directly (not just ci/run-ci.sh)
    # instead of silently falling back to the default robot. Suppressed when
    # search_dirs is supplied (test mode) to keep discovery tests hermetic.
    if search_dirs is None:
        env_path = os.environ.get("SIMSENTRY_CONFIG")
        if env_path:
            candidate = Path(env_path)
            if not candidate.is_file():
                raise FileNotFoundError(f"SIMSENTRY_CONFIG points to a missing file: {candidate}")
            logger.info("Loading config from SIMSENTRY_CONFIG: %s", candidate)
            return _load_from_file(candidate)

    dirs = search_dirs if search_dirs is not None else [Path.cwd()]

    for search_dir in dirs:
        for filename in _DISCOVERY_FILENAMES:
            candidate = search_dir / filename
            logger.debug("Checking for config at %s", candidate)
            if candidate.is_file():
                logger.info("Discovered config at %s", candidate)
                return _load_from_file(candidate)

    logger.debug("No config file found; using built-in defaults")
    return ProjectConfig()


def _load_from_file(path: Path) -> ProjectConfig:
    """Parse and validate a single config file.

    Args:
        path: Filesystem path to a YAML config file.

    Returns:
        A validated :class:`ProjectConfig` with ``_config_dir`` set
        to the file's parent directory.

    Raises:
        ConfigLoadError: If the file cannot be parsed or validated.
    """
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ConfigLoadError(path, f"YAML parse error: {exc}") from exc

    if data is None:
        logger.warning("Config file %s is empty; using defaults", path)
        cfg = ProjectConfig()
        cfg._config_dir = path.resolve().parent
        cfg._source_path = path.resolve()
        return cfg

    if not isinstance(data, dict):
        raise ConfigLoadError(path, "expected a YAML mapping at the top level")

    try:
        cfg = ProjectConfig(**data)
    except ValidationError as exc:
        raise ConfigLoadError(path, str(exc)) from exc

    cfg._config_dir = path.resolve().parent
    cfg._source_path = path.resolve()
    return cfg
