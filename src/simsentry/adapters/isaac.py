# SPDX-License-Identifier: MIT
"""Engine adapter contract + Isaac Sim Pro discovery hook.

:class:`EngineAdapter` is the engine-agnostic strategy contract the
scenario runner drives: every per-engine decision is a capability read
or a method call on this Protocol. The free package ships
:class:`~simsentry.adapters.gazebo_adapter.GazeboAdapter`; the Isaac
Sim implementation ships in ``simsentry_pro.adapters.isaac`` and is
discovered at call time via :func:`_get_isaac_adapter`.

The Protocol covers the engine-specific slice of the scenario
lifecycle: world generation, dynamic-actor injection, engine launch,
robot spawn, the blocking-call strategy, and the Nav2 knobs that differ
per engine. Engine-specific helpers the runner does not need (reading a
robot prim's USD world transform, for example) live on the concrete
adapter class as non-Protocol methods.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from simsentry.adapters.process_group import exit_status_text

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from simsentry.adapters.drive_preflight import DriveProbeRecord, DriveStateSource, HeldStop
    from simsentry.adapters.physics_thread import PhysicsThreadPriority
    from simsentry.adapters.sim_wait import SimProgress
    from simsentry.owned_processes import OwnedProcess
    from simsentry.robot_outline import LowScan
    from simsentry.scenarios.loader import ScenarioSeed

# The form the robot's lidar publishes. ``laser_scan``: the robot publishes
# ``sensor_msgs/LaserScan`` on ``/scan`` itself. ``point_cloud``: the robot
# publishes ``sensor_msgs/PointCloud2`` on ``/point_cloud`` and the adapter
# derives ``/scan`` from it.
ScanSource = Literal["laser_scan", "point_cloud"]


class ScanBand(BaseModel):
    """The height band the scan converter keeps, measured from the settled robot.

    Attributes:
        min_height_m: The band's lower edge in :attr:`frame`, meters.
        max_height_m: The band's upper edge in :attr:`frame`, meters.
        lidar_height_m: The lidar origin's height above the floor at rest.
        body_top_m: The highest enabled collider corner above the floor at rest.
        chassis_tilt_deg: The chassis's tilt from world up at the measurement.
        lidar_frame: The frame the lidar's cloud is published in.
        frame: The frame the band is applied in and ``/scan`` is published
            in: :attr:`lidar_frame`, or a level frame at the lidar's origin.
    """

    min_height_m: float
    max_height_m: float
    lidar_height_m: float
    body_top_m: float
    chassis_tilt_deg: float
    lidar_frame: str
    frame: str

    model_config = {"extra": "forbid"}


# Combined stdout/stderr of the pointcloud_to_laserscan node the Isaac
# point-cloud path runs, and of the scan merger that assembles one lidar
# revolution per /scan behind it, and the logs of the cloud, the scan and the
# low scan the run publishes from a lidar's sensor output. The free package
# never imports Pro, so the log names are defined on the free side.
SCAN_CONVERTER_LOG_NAME: str = "pointcloud_to_laserscan.log"
SCAN_MERGER_LOG_NAME: str = "scan_merger.log"
POINT_CLOUD_LOG_NAME: str = "point_cloud.log"
LASER_SCAN_LOG_NAME: str = "laser_scan.log"
LOW_LASER_SCAN_LOG_NAME: str = "laser_scan_low.log"

ISAAC_CHILD_LOG_NAME: str = "isaac_child.log"
"""Filename of an Isaac child's output, in its work folder and in the replay bundle."""


class RobotRefusedError(RuntimeError):
    """The robot failed a check the run makes before it drives, so it cannot be judged."""


class EngineExit(BaseModel):
    """How a simulator process that should still be running exited.

    Attributes:
        process: The executable's name, e.g. ``"gzserver"``.
        returncode: The exit status as :attr:`subprocess.Popen.returncode`
            reports it: negative for a signal.
        log_name: File name of the process log in the scenario work directory.
        last_log_line: The log's last non-empty line, or ``None`` when the
            log is missing or empty.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    process: str
    returncode: int
    log_name: str
    last_log_line: str | None = None

    def describe(self, when: str, consequence: str | None = None) -> str:
        """Return sentences naming the process, its exit status and its log's last line.

        Args:
            when: When the exit was noticed, e.g. ``"before Nav2 launch"``.
            consequence: A sentence placed between the exit status and the
                log line, which always comes last.
        """
        sentences = [f"{self.process} exited with {exit_status_text(self.returncode)} {when}."]
        if consequence is not None:
            sentences.append(consequence)
        if self.last_log_line is None:
            sentences.append(f"{self.log_name} is empty or missing.")
        else:
            sentences.append(f"Last line of {self.log_name}: {self.last_log_line}")
        return " ".join(sentences)


@runtime_checkable
class EngineAdapter(Protocol):
    """Engine-agnostic strategy contract the scenario runner drives.

    A concrete adapter owns the lifecycle of one simulator backend
    (Gazebo Classic's ``gzserver``, Isaac Sim's ``SimulationApp``, ...).
    Every per-engine decision is a capability read or a method call on
    this contract, so the runner itself stays engine-agnostic.

    Sensor data (``/odom``, ``/scan``) reaches gate evaluation as ROS 2
    topics, never through this Protocol, so ROS 2 interaction stays
    subprocess-only and no engine's Python sensor API leaks into the
    contract.

    Note:
        ``Protocol`` is structural: any class with matching members
        satisfies it without explicit inheritance. Runtime-checkable so
        tests can ``isinstance(obj, EngineAdapter)``.
    """

    @property
    def engine_name(self) -> "Literal['gazebo', 'isaac']":
        """Engine identity: the source of truth for stamping
        :attr:`~simsentry.runner.ScenarioResult.engine` and
        :attr:`~simsentry.eval.metrics.MetricsSnapshot.engine` post-dispatch.

        The runner accepts ``engine`` as a string parameter only to drive
        :func:`_select_adapter`; once an adapter is bound, the adapter
        owns its own identity. Eager-error paths (before
        :func:`_select_adapter` runs) keep using the runner parameter.
        """

    @property
    def needs_xvfb(self) -> bool:
        """Whether the runner must start a virtual X server (Xvfb)."""

    @property
    def clock_repeats_stamps(self) -> bool:
        """Whether the engine's own ``/clock`` publisher can deliver the same stamp twice."""

    def sim_progress(self) -> "SimProgress | None":
        """Return the engine's own reading of its simulation clock, or ``None`` when it steps in another process."""

    @property
    def sim_waits_past_limit_s(self) -> float:
        """Wall seconds the spawn's own waits on the simulator ran past their limits, 0.0 when none did."""
        ...

    @property
    def uses_ros2_daemon(self) -> bool:
        """Whether the run's ``ros2`` graph queries may start and query the ros2 daemon of its ROS domain."""

    @property
    def renderer_first_frames_s(self) -> float:
        """Seconds the renderer's first frames after the robot entered the stage blocked, 0.0 when none did."""
        ...

    @property
    def needs_robot_state_publisher(self) -> bool:
        """Whether the runner must launch ``robot_state_publisher``."""

    @property
    def record_rosbag(self) -> bool:
        """Whether the Pro rosbag recorder is supported on this engine."""

    @property
    def drive_actors_subprocess(self) -> bool:
        """Whether dynamic actors are driven by a runtime subprocess."""

    @property
    def provides_contact_log(self) -> bool:
        """Whether the adapter writes its own ``contacts.log`` for the
        metrics collector to parse, instead of the collector recording a
        contacts topic stream itself."""

    @property
    def provides_drive_preflight(self) -> bool:
        """Whether the adapter runs its own drive/bridge preflight during
        ``spawn_robot``, so the runner must skip its generic
        drive preflight rather than probe the robot twice."""

    @property
    def drive_probe_record(self) -> "DriveProbeRecord | None":
        """What the adapter's own drive probe measured during ``spawn_robot``.

        ``None`` for an engine whose drive probe the runner runs, and for a
        probe that ended before its idle drift reading. Set even when the
        probe failed, so an errored run still records what was measured."""

    def drive_state_source(self) -> "DriveStateSource | None":
        """Return the chassis and wheel readings the runner's drive probe takes.

        The probe reads them only when a forward command moves nothing, to
        tell a held robot from an unwired drive. ``None`` for an engine that
        runs its own drive probe or offers no such reading."""

    @property
    def provides_ground_truth_speed_track(self) -> bool:
        """Whether the adapter records a world-frame speed track itself.

        ``True`` for engines that can read the chassis pose and velocity
        every simulation step at negligible cost. The metrics collector then
        reads and clears the track when it stops, and the speed-zone gate
        prefers it over the odom stream. ``False`` for engines whose ground
        truth is one subprocess call per sample (Gazebo's ``gz model``).
        Such an engine can publish the track as a topic instead
        (:attr:`ground_truth_odom_topic`)."""

    def drain_ground_truth_speed_track(self) -> "list[tuple[float, float, float, float, float]]":
        """Return and clear the recorded world-frame ``(t, x, y, yaw, speed)`` track.

        ``t`` is sim time in seconds, on the clock the robot's ROS messages
        are stamped with. The call clears the track, so a second call
        returns an empty list, as does an engine that records no track.
        """

    @property
    def odom_is_world_frame(self) -> bool:
        """Whether ``/odom`` is published in the world frame.

        Zone boxes are world-frame, so they can only be checked against
        world-frame positions. ``True`` when the robot's ``/odom`` is
        world-anchored: the metrics collector keeps its samples as the
        world-frame ``speed_track`` both zone gates read. ``False`` when
        the robot's ``/odom`` is anchored and yaw-rotated at its spawn pose,
        or its frame is unknown: no ``speed_track`` is recorded, so the
        zone gates read the engine's own ground-truth track or SKIP."""

    @property
    def ground_truth_odom_topic(self) -> "str | None":
        """The topic the engine publishes the robot's world pose on, when it publishes one.

        A ``nav_msgs/Odometry`` topic in the world frame, which the metrics
        collector records as the ground-truth track both zone gates prefer.
        ``None`` when the engine records its own track or ``/odom`` is
        already the world pose."""

    @property
    def scan_source(self) -> "ScanSource | None":
        """The form the robot's lidar publishes, or ``None`` before it is known.

        Stamped onto :attr:`~simsentry.runner.ScenarioResult.scan_source`
        so what Nav2 saw can be traced to the sensor form that produced
        its ``/scan``. Engines that read the form from the robot
        asset at spawn return ``None`` until then."""

    @property
    def scan_band(self) -> "ScanBand | None":
        """The height band a point-cloud lidar's ``/scan`` was flattened from.

        ``None`` for a robot that publishes ``/scan`` itself, and before the
        band is measured."""

    @property
    def low_scan(self) -> "LowScan | None":
        """The robot's low scan the engine publishes beside ``/scan``, or ``None``."""

    @property
    def physics_thread(self) -> "PhysicsThreadPriority | None":
        """What the run recorded about the simulator's physics thread and the priority SimSentry gave it.

        ``None`` on an engine whose simulator steps inside the run's own
        process, and before the world starts."""

    def __enter__(self) -> "EngineAdapter": ...

    def __exit__(self, exc_type, exc, tb) -> None: ...

    @classmethod
    def generate_world(
        cls,
        seed: "ScenarioSeed",
        work_dir: "Path",
        *,
        timeout_s: int,
    ) -> "Path":
        """Generate the engine's world file and return its path.

        A classmethod so it can run before the engine process starts.
        The Isaac path generates USD in a separate interpreter to keep
        ``usd-core``'s ``pxr`` out of the ``SimulationApp`` process.
        """

    def inject_dynamic_actors(
        self,
        seed: "ScenarioSeed",
        world_path: "Path",
        work_dir: "Path",
    ) -> None:
        """Inject the seed's dynamic actors into the generated world."""

    def arm_dynamic_actors(self, seed: "ScenarioSeed", origin_s: "float | None") -> None:
        """Start the actors' timeline at *origin_s*; no-op when the runner arms the driver itself.

        Args:
            seed: The validated scenario seed.
            origin_s: The goal dispatch's sim time, or ``None`` when the
                run observed no ``/clock`` sample.
        """

    def stop_dynamic_actors(self) -> None:
        """Stop moving the actors and close their record; no-op when the runner owns the driver."""

    def launch_engine(self, world_path: "Path", headless: bool, *, timeout_s: int) -> None:
        """Start the simulator on ``world_path`` and block until ready.

        On return ``os.environ`` is safe for system ROS 2 subprocesses to
        inherit. An adapter that mutates the environment to boot its
        engine restores it before returning: the runner spawns the
        sim-clock monitor immediately after this call, and an
        engine-private ``PYTHONPATH`` or ``LD_LIBRARY_PATH`` kills that
        child at spawn, degrading the navigation deadline to wall-clock
        without failing the run.

        Args:
            world_path: The generated world file to load.
            headless: Whether to run the engine without a GUI.
            timeout_s: Wall-clock seconds the engine has to become
                ready. The runner passes the scenario's remaining
                budget so a slow launch shrinks the navigation window
                instead of overrunning the total budget.
        """

    def engine_exit(self) -> "EngineExit | None":
        """Return how the launched engine process exited, or ``None`` while it runs.

        ``None`` also before launch, after teardown, and for an engine that
        runs inside this process, which cannot exit while the run continues.
        Called on every navigation poll from a worker thread, so it must be
        cheap and thread-safe.
        """

    def read_robot_asset(self, *, wall_deadline: float) -> None:
        """Find the robot's model and read it once, before the spawn places it.

        An adapter whose model is on a server stops the read at
        *wall_deadline*. An adapter whose model is a local file does nothing.

        Args:
            wall_deadline: Absolute ``time.monotonic()`` deadline of the
                scenario's setup budget.

        Raises:
            RobotRefusedError: If the model is not where the robot's
                profile says.
        """

    def spawn_robot(
        self,
        seed: "ScenarioSeed",
        work_dir: "Path",
        *,
        wall_deadline: float | None = None,
        held_stop: "HeldStop",
    ) -> None:
        """Place the robot under test into the running world.

        Args:
            seed: The validated scenario seed.
            work_dir: Scenario work directory.
            wall_deadline: Absolute ``time.monotonic()`` deadline of the
                scenario's setup budget. An adapter that runs its own drive
                probe here (:attr:`provides_drive_preflight`) gives the probe
                this deadline and raises
                :class:`~simsentry.adapters.drive_preflight.DrivePreflightTimeout`
                when it expires before the probe's verdict.
            held_stop: Receives the last zero ``/cmd_vel`` publisher of a
                drive probe the adapter runs here. The caller releases it.

        Raises:
            RobotRefusedError: If the robot fails a placement or drive check,
                so the fault is the robot's and not the engine's.
        """

    def nav2_initial_pose_override(self, seed: "ScenarioSeed") -> "dict | None":
        """Return the seed's start pose for AMCL's ``initial_pose``, or ``None`` for the Nav2 default."""

    def read_robot_pose(self) -> "tuple[float, float, float] | None":
        """Return the robot's ``(x, y, yaw)`` in the seed frame as the engine reports it now.

        Returns:
            The pose, or ``None`` when no reading came.
        """

    def nav2_amcl_base_frame_id(self) -> "str | None":
        """Return AMCL's ``base_frame_id``, or ``None`` for the Nav2 default."""

    def run_blocking(self, fn: "Callable[..., Any]", *args: Any, **kwargs: Any) -> Any:
        """Run ``fn`` to completion and return its result.

        Engines that must step their main thread while a blocking call
        runs (Isaac Sim) override this; engines that run their own loop
        (Gazebo) call ``fn`` directly.
        """

    def owned_processes(self) -> "list[OwnedProcess]":
        """Return the helper processes the adapter started that run during the drive.

        Each one says what its exit costs the run. The engine process itself
        is not listed, because :meth:`engine_exit` reads it.
        """

    def close_run_logs(self) -> None:
        """Write the final lines of the logs the engine keeps in the work folder, and close them.

        Idempotent.
        """


def _get_isaac_adapter():
    """Return the Isaac Sim adapter class from simsentry-pro, or ``None``.

    When the ``simsentry-pro`` package is installed, its
    ``simsentry_pro.adapters.isaac.IsaacAdapter`` class is returned.
    Otherwise returns ``None`` and the caller falls back (or errors
    out, depending on context: the runner integration ships once the
    Isaac Sim path is wired into Nav2 dispatch).
    """
    try:
        from simsentry_pro.adapters.isaac import IsaacAdapter

        return IsaacAdapter
    except ImportError:
        return None
