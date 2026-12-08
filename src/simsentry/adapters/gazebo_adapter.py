# SPDX-License-Identifier: MIT
"""Gazebo Classic engine adapter: the :class:`EngineAdapter` strategy.

Wraps the subprocess helpers in :mod:`simsentry.adapters.gazebo` and the
headless virtual-display (Xvfb) lifecycle behind the engine-agnostic
:class:`~simsentry.adapters.isaac.EngineAdapter` contract, so the runner
drives Gazebo through the same surface it uses for Isaac Sim.

Gazebo has no persistent in-process application object (unlike Isaac
Sim's ``SimulationApp``): :meth:`GazeboAdapter.launch_engine` starts
``gzserver`` as a subprocess, plus Xvfb when headless or the gzclient
viewer on the GUI path, and :meth:`GazeboAdapter.teardown` stops them.
:meth:`GazeboAdapter.run_blocking` is a direct pass-through:
``gzserver`` runs its own physics loop, so the runner's thread is free
to block on Nav2 calls.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from simsentry.adapters.gazebo import (
    GROUND_TRUTH_TOPIC,
    GZCLIENT_MISSING_MESSAGE,
    GZSERVER_LOG_NAME,
    GazeboDriveState,
    add_properties_plugin,
    gzserver_log_path,
    kill_gazebo,
    launch_gazebo_headless,
    launch_gzclient,
    remove_fuel_folders,
    spawn_from_seed,
    start_paused_world,
)
from simsentry.adapters.isaac import EngineExit
from simsentry.adapters.physics_thread import PhysicsThreadPriority, lower_physics_thread
from simsentry.adapters.process_group import (
    lower_run_processes,
    popen_session_leader,
    read_log_tail,
    release_exited_session_leader,
    run_command,
    terminate_process_group,
    topic_reader_exit_text,
)
from simsentry.adapters.ros2_graph import NO_DAEMON_FLAG
from simsentry.doctor import parse_sdf_diff_drive, parse_urdf_facts
from simsentry.eval.metrics import parse_odom_document
from simsentry.isolation import PRIVATE_DISPLAY_ENV
from simsentry.owned_processes import OwnedProcess
from simsentry.worlds.generator import generate_sdf_file, params_from_seed

if TYPE_CHECKING:
    from collections.abc import Callable

    from simsentry.adapters.drive_preflight import HeldStop
    from simsentry.adapters.isaac import ScanSource
    from simsentry.robot_profile import RobotProfile
    from simsentry.scenarios.loader import ScenarioSeed

logger = logging.getLogger(__name__)

# Wall seconds for one message of the robot's world pose topic. A fresh echo
# pays node startup and DDS discovery, tens of seconds on a loaded host.
ROBOT_POSE_READ_TIMEOUT_S: float = 20.0

# An X server writes its pid to /tmp/.X<n>-lock for display :<n>.
_X_LOCK_DIR = Path("/tmp")
_LOCAL_DISPLAY_RE = re.compile(r"^:(\d+)(?:\.\d+)?$")


def _ensure_xvfb() -> subprocess.Popen | None:
    """Start Xvfb on this process's ``DISPLAY`` unless one is reusable.

    The target display is ``$DISPLAY`` when set (a concurrent worker
    assigns itself a private one (``:100``, ``:101``, …) before launch so
    each worker owns its framebuffer), and ``:99`` otherwise, leaving the
    single-run path unchanged. A non-isolated run reuses an already-active
    display (e.g. a dev's X server); a pool worker never does. See below.

    Before starting, a live X server that holds the target display's lock
    file stops the launch with an error naming its pid, on every scenario
    alike. ``DISPLAY`` is set in this process only once the new server is
    running.

    Returns:
        The :class:`subprocess.Popen` handle for the Xvfb process, or
        ``None`` if an X display was already reachable and reusable.

    Raises:
        RuntimeError: If another X server holds the display, or Xvfb fails
            to start.
    """
    display = os.environ.get("DISPLAY") or ":99"

    # A pool worker owns its assigned display outright: adopting a leaked
    # or foreign X server there would let that server's teardown pull the
    # framebuffer out from under gzserver mid-run and corrupt its sensor
    # rendering. Reuse is only for a non-isolated run (e.g. a dev's X).
    if os.environ.get("DISPLAY") and not os.environ.get(PRIVATE_DISPLAY_ENV):
        try:
            result = subprocess.run(
                run_command(["xdpyinfo"]),
                capture_output=True,
                timeout=5,
            )
            if result.returncode == 0:
                logger.debug("X display %s is already active", display)
                return None
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

    holder = _x_server_pid(display)
    if holder is not None:
        advice = (
            "Stop it and rerun."
            if os.environ.get(PRIVATE_DISPLAY_ENV)
            else f"Stop it and rerun, or set DISPLAY={display} to run on it."
        )
        raise RuntimeError(
            f"Another X server (pid {holder}) is already running on {display}. One cause is an "
            f"Xvfb that a killed or canceled run left running. {advice}"
        )

    logger.info("Starting Xvfb on %s", display)
    try:
        # Session leader, registered like the other sim launches, so the
        # pool's parent backstop reaps a SIGKILL'd worker's Xvfb instead of
        # leaking it on that worker's display.
        proc = popen_session_leader(
            ["Xvfb", display, "-screen", "0", "1024x768x24"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("Xvfb binary not found. Install xvfb (apt install xvfb).") from exc

    # Give Xvfb a moment to initialize.
    time.sleep(1.0)
    if proc.poll() is not None:
        release_exited_session_leader(proc)
        raise RuntimeError(
            f"Xvfb exited immediately with code {proc.returncode}. Is "
            f"another X server already serving {display}?"
        )

    os.environ["DISPLAY"] = display
    logger.info("Xvfb running (PID %d, DISPLAY=%s)", proc.pid, display)
    return proc


def _x_server_pid(display: str) -> int | None:
    """Return the pid in *display*'s X lock file when that process is alive, else ``None``."""
    match = _LOCAL_DISPLAY_RE.match(display)
    if match is None:
        return None
    try:
        pid = int((_X_LOCK_DIR / f".X{match.group(1)}-lock").read_text().strip())
    except (OSError, ValueError):
        return None
    if pid <= 0:
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        pass
    return pid


def _require_gui_display() -> None:
    """Verify a real X display can serve the Gazebo GUI, or raise.

    Runs before ``gzserver`` launch on the GUI path so a host that can
    never open the viewer fails fast with a named error instead of
    burning setup budget on a full stack bringup.

    Raises:
        RuntimeError: If ``DISPLAY`` is unset, the display does not
            answer an ``xdpyinfo`` probe, or the ``xdpyinfo`` or
            ``gzclient`` binary is missing.
    """
    display = os.environ.get("DISPLAY")
    if not display:
        raise RuntimeError(
            "--no-headless needs a reachable X display but DISPLAY is unset; "
            "set DISPLAY or drop the flag."
        )
    dead_display_message = (
        f"--no-headless needs a reachable X display but {display!r} did not "
        "answer an xdpyinfo probe; set DISPLAY to a live X server or drop "
        "the flag."
    )
    try:
        result = subprocess.run(run_command(["xdpyinfo"]), capture_output=True, timeout=5)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "xdpyinfo binary not found; the GUI display preflight needs it (apt install x11-utils)."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(dead_display_message) from exc
    if result.returncode != 0:
        raise RuntimeError(dead_display_message)
    if shutil.which("gzclient") is None:
        raise RuntimeError(GZCLIENT_MISSING_MESSAGE)


def _stop_gzclient(proc: subprocess.Popen) -> None:
    """Stop the GUI client, tolerating one that already exited.

    A viewer that died mid-run is presentation loss only, never a
    verdict input: it is logged and released from the session registry
    so the registry sweep does not reap a dead group.

    Args:
        proc: The Popen handle returned by
            :func:`~simsentry.adapters.gazebo.launch_gzclient`.
    """
    if proc.poll() is not None:
        logger.warning(
            "gzclient exited mid-run with code %d; the viewer is "
            "presentation-only, verdicts are unaffected",
            proc.returncode,
        )
        release_exited_session_leader(proc)
        return
    terminate_process_group(proc, name="gzclient")


def _kill_xvfb(proc: subprocess.Popen | None) -> None:
    """Terminate an Xvfb process if one was started by the adapter.

    Args:
        proc: The Popen handle returned by :func:`_ensure_xvfb`, or
            ``None`` if Xvfb was pre-existing.
    """
    if proc is None:
        return
    terminate_process_group(proc, name="Xvfb")


def _get_actor_injector():
    """Return the Pro dynamic-actor SDF injector, or ``None``.

    When ``simsentry-pro`` is installed, its
    ``simsentry_pro.actors.inject_dynamic_actors`` function is
    returned; otherwise ``None``.
    """
    try:
        from simsentry_pro.actors import inject_dynamic_actors

        return inject_dynamic_actors
    except ImportError:
        return None


class GazeboAdapter:
    """Gazebo Classic implementation of :class:`EngineAdapter`.

    Use as a context manager so ``gzserver`` and Xvfb are stopped even
    on exception::

        with GazeboAdapter(profile) as adapter:
            world = adapter.generate_world(seed, work_dir, timeout_s=30)
            adapter.launch_engine(world, headless=True, timeout_s=30)
            adapter.spawn_robot(seed, work_dir, held_stop=HeldStop())

    Args:
        profile: Resolved robot profile for the robot under test.
    """

    def __init__(self, profile: "RobotProfile") -> None:
        self._profile = profile
        self._gz_proc: subprocess.Popen | None = None
        self._gz_log_path: Path | None = None
        self._world_path: Path | None = None
        self._physics_thread: PhysicsThreadPriority | None = None
        self._gzclient_proc: subprocess.Popen | None = None
        self._xvfb_proc: subprocess.Popen | None = None
        self._world_frame_odom: bool | None = None

    @property
    def engine_name(self) -> "Literal['gazebo']":
        """Stable engine identifier stamped onto ``ScenarioResult.engine`` and ``MetricsSnapshot.engine`` for per-backend provenance."""
        return "gazebo"

    @property
    def needs_xvfb(self) -> bool:
        """Gazebo's renderer needs an X server even in headless CI."""
        return True

    @property
    def clock_repeats_stamps(self) -> bool:
        """gazebo_ros publishes the clock inside the world update, throttled on sim time, so a stamp never repeats."""
        return False

    def sim_progress(self) -> None:
        """Return ``None``: gzserver steps in another process, so a run reads its clock on ``/clock``."""
        return None

    @property
    def sim_waits_past_limit_s(self) -> float:
        """Gazebo's spawn waits on no simulator step, so this is always 0.0."""
        return 0.0

    @property
    def uses_ros2_daemon(self) -> bool:
        """Humble's daemon answers every graph query with an error once a SIGTERM reached it, so each call uses its own node."""
        return False

    @property
    def renderer_first_frames_s(self) -> float:
        """Gazebo's spawn times no rendering calls, so this is always 0.0."""
        return 0.0

    @property
    def needs_robot_state_publisher(self) -> bool:
        """The Gazebo robot's TF tree comes from an external RSP."""
        return True

    @property
    def record_rosbag(self) -> bool:
        """The Pro rosbag recorder is supported on the Gazebo path."""
        return True

    @property
    def drive_actors_subprocess(self) -> bool:
        """Dynamic actors are driven by the Pro actor-driver subprocess."""
        return True

    @property
    def provides_contact_log(self) -> bool:
        """Gazebo contacts reach the collector as a topic stream, not a
        log file the adapter writes."""
        return False

    @property
    def provides_drive_preflight(self) -> bool:
        """The adapter runs no spawn-time probe of its own, so the
        runner's generic drive preflight applies."""
        return False

    @property
    def drive_probe_record(self) -> None:
        """The runner runs the Gazebo drive probe, so the adapter records none."""
        return None

    def drive_state_source(self) -> GazeboDriveState:
        """Return ground truth and wheel joint rates for the runner's drive probe.

        The wheel joints are the ones the URDF's diff-drive plugin names. A
        robot without a readable URDF or plugin gets ground truth alone.
        """
        asset = self._profile.gazebo_asset
        urdf_path = asset.urdf_path if asset is not None else None
        wheel_joints: list[str] = []
        if urdf_path is not None:
            try:
                facts = parse_urdf_facts(Path(urdf_path))
            except ValueError as exc:
                logger.debug("No wheel joints for the drive probe: %s", exc)
            else:
                if facts.diff_drive is not None:
                    wheel_joints = [*facts.diff_drive.left_joints, *facts.diff_drive.right_joints]
        return GazeboDriveState(wheel_joints)

    @property
    def provides_ground_truth_speed_track(self) -> bool:
        """The adapter records no track itself. A robot whose ``/odom`` is
        not its world pose publishes one on :attr:`ground_truth_odom_topic`."""
        return False

    def drain_ground_truth_speed_track(self) -> list[tuple[float, float, float, float, float]]:
        """No adapter-recorded speed track on Gazebo."""
        return []

    @property
    def odom_is_world_frame(self) -> bool:
        """Whether the robot's diff-drive plugin publishes its world pose on ``/odom``.

        Read from the SDF Gazebo spawns. ``False`` for wheel odometry
        (``odometry_source`` 0), for any value the plugin does not read as
        its world pose, and for a robot with no readable diff-drive plugin.
        """
        if self._world_frame_odom is None:
            self._world_frame_odom = self._read_world_frame_odom()
        return self._world_frame_odom

    def _read_world_frame_odom(self) -> bool:
        asset = self._profile.gazebo_asset
        if asset is None or asset.sdf_path is None:
            return False
        try:
            diff_drive = parse_sdf_diff_drive(Path(asset.sdf_path))
        except ValueError as exc:
            logger.warning("Could not read the robot's odometry source: %s", exc)
            return False
        return diff_drive is not None and diff_drive.publishes_world_odometry

    @property
    def ground_truth_odom_topic(self) -> str | None:
        """The robot's world pose topic, added at spawn when ``/odom`` is not it."""
        return None if self.odom_is_world_frame else GROUND_TRUTH_TOPIC

    @property
    def scan_source(self) -> "ScanSource":
        """The robot's ray-sensor plugin publishes ``sensor_msgs/LaserScan``
        on ``/scan`` itself; nothing derives it from a point cloud."""
        return "laser_scan"

    @property
    def scan_band(self) -> None:
        """No band: ``/scan`` is the ray sensor's own two-dimensional scan."""
        return None

    @property
    def low_scan(self) -> None:
        """No low scan: a Gazebo robot publishes ``/scan`` only."""
        return None

    @property
    def physics_thread(self) -> PhysicsThreadPriority | None:
        """What the run recorded about gzserver's physics thread, or ``None`` before the world starts."""
        return self._physics_thread

    def __enter__(self) -> "GazeboAdapter":
        # Physics waits for no sensor thread, so one that waits for a CPU loses contacts.
        # Its own thread gets these processes' priority once the robot is spawned.
        lower_run_processes(True)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self.teardown()
        finally:
            lower_run_processes(False)

    @classmethod
    def generate_world(
        cls,
        seed: "ScenarioSeed",
        work_dir: Path,
        *,
        timeout_s: int,
    ) -> Path:
        """Generate the SDF world for ``seed`` and return its path.

        Args:
            seed: The validated scenario seed.
            work_dir: Directory for the generated ``.sdf`` file.
            timeout_s: Accepted for :class:`EngineAdapter` parity; SDF
                generation is synchronous and cannot hang, so it is
                unused here.

        Returns:
            Path to the generated SDF world file.
        """
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        sdf_path = work_dir / f"{seed.id}.sdf"
        generate_sdf_file(params_from_seed(seed), sdf_path)
        logger.debug("Generated SDF world for %s → %s", seed.id, sdf_path)
        return sdf_path

    def inject_dynamic_actors(
        self,
        seed: "ScenarioSeed",
        world_path: Path,
        work_dir: Path,
    ) -> None:
        """Inject the seed's dynamic actors into the SDF world.

        No-op when the seed has no dynamic actors.

        Args:
            seed: The validated scenario seed.
            world_path: SDF world file to modify in-place.
            work_dir: Scenario work directory; unused on the Gazebo
                path: the Pro injector edits ``world_path`` directly.

        Raises:
            RuntimeError: If the seed has dynamic actors and
                ``simsentry-pro`` is not installed.
        """
        if not seed.actors_dynamic:
            return
        injector = _get_actor_injector()
        if injector is None:
            raise RuntimeError(
                f"The seed has {len(seed.actors_dynamic)} dynamic actor(s), and "
                "injecting them requires simsentry-pro, which is not installed"
            )
        injector(seed.actors_dynamic, world_path)
        logger.info(
            "Injected %d dynamic actor(s) into %s",
            len(seed.actors_dynamic),
            world_path,
        )

    def arm_dynamic_actors(self, seed: "ScenarioSeed", origin_s: float | None) -> None:
        """No-op: the subprocess actor driver is armed by a start file the runner writes."""
        return None

    def stop_dynamic_actors(self) -> None:
        """No-op: the runner stops the subprocess actor driver it started."""
        return None

    def launch_engine(self, world_path: Path, headless: bool, *, timeout_s: int) -> None:
        """Start ``gzserver`` on ``world_path``, plus Xvfb when headless.

        On the GUI path (``headless=False``) a real X display is
        verified first, and the Gazebo GUI client (``gzclient``) is
        attached once ``gzserver`` is ready; the generated world's
        ``<gui><camera>`` block frames the attached view.

        Args:
            world_path: Path to the SDF world file.
            headless: When ``True``, a virtual X server is started
                first so Gazebo's renderer has a display. When
                ``False``, a verified real X display serves both
                rendering and the GUI client.
            timeout_s: Seconds to wait for ``gzserver`` to expose
                ``/spawn_entity`` before raising.

        Raises:
            RuntimeError: If a GUI launch has no reachable X display or
                no ``gzclient`` binary.
        """
        if headless:
            self._xvfb_proc = _ensure_xvfb()
        else:
            _require_gui_display()
        # Only a custom robot gets the drive probe, which reads its wheel
        # joint rates through the properties plugin.
        if self._profile.model_name == "custom":
            add_properties_plugin(world_path)
        self._gz_log_path = gzserver_log_path(world_path)
        self._world_path = world_path
        self._physics_thread = None
        self._gz_proc = launch_gazebo_headless(world_path, timeout_s=timeout_s)
        self._physics_thread = start_paused_world(self._gz_proc, self._gz_log_path)
        if not headless:
            self._gzclient_proc = launch_gzclient(world_path)

    def engine_exit(self) -> EngineExit | None:
        """Return how ``gzserver`` exited, or ``None`` while it runs or is not launched."""
        gz, log_path = self._gz_proc, self._gz_log_path
        if gz is None or log_path is None:
            return None
        returncode = gz.poll()
        if returncode is None:
            return None
        return EngineExit(
            process="gzserver",
            returncode=returncode,
            log_name=GZSERVER_LOG_NAME,
            last_log_line=read_log_tail(log_path, last_n=1) or None,
        )

    def read_robot_asset(self, *, wall_deadline: float) -> None:
        """Do nothing, since the spawn reads the robot's local SDF or URDF itself.

        Args:
            wall_deadline: Not read.
        """

    def spawn_robot(
        self,
        seed: "ScenarioSeed",
        work_dir: Path,
        *,
        wall_deadline: float | None = None,
        held_stop: "HeldStop",
    ) -> None:
        """Spawn the robot under test into the running Gazebo world.

        Args:
            seed: The validated scenario seed.
            work_dir: Directory for the patched robot SDF.
            wall_deadline: Not read. Gazebo's drive probe runs after the
                spawn, with its own deadline.
            held_stop: Not read. Gazebo's drive probe runs after the spawn.

        Raises:
            RuntimeError: If the spawn subprocess reports failure.
        """
        spawn_from_seed(
            seed,
            self._profile,
            work_dir=work_dir,
            publish_ground_truth=self.ground_truth_odom_topic is not None,
        )
        if self._gz_proc is not None and self._physics_thread is not None:
            self._physics_thread = lower_physics_thread(self._gz_proc.pid, self._physics_thread)

    def nav2_initial_pose_override(self, seed: "ScenarioSeed") -> dict | None:
        """Return the seed's start pose for AMCL's ``initial_pose``.

        Without a pose at configure time the AMCL → costmap →
        bt_navigator chain cannot activate: ``global_costmap`` blocks on
        ``base_link → map`` TF, which only resolves once AMCL has a pose.
        Pre-merging via params unblocks lifecycle activation.

        Args:
            seed: The validated scenario seed.

        Returns:
            ``{"x": ..., "y": ..., "yaw": ...}`` from
            ``seed.actors_robot.start``.
        """
        start = seed.actors_robot.start
        return {"x": start.x, "y": start.y, "yaw": start.yaw}

    def read_robot_pose(self) -> tuple[float, float, float] | None:
        """Return the robot's world pose from one message of its world-frame odometry topic.

        The topic is ``/odom`` when the diff-drive plugin publishes the
        world pose there, else the ground-truth topic added at spawn.

        Returns:
            ``(x, y, yaw)``, or ``None`` when no message arrived within
            :data:`ROBOT_POSE_READ_TIMEOUT_S` or it held no pose.

        Raises:
            RuntimeError: If the reader exits with an error. The message
                quotes the last line it printed.
        """
        # gz model calls have hung for minutes under load and crashed gzserver when polled.
        topic = self.ground_truth_odom_topic or "/odom"
        cmd = ["ros2", "topic", "echo", "--once", NO_DAEMON_FLAG, topic, "nav_msgs/msg/Odometry"]
        try:
            check = subprocess.run(
                run_command(cmd),
                capture_output=True,
                text=True,
                timeout=ROBOT_POSE_READ_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            logger.warning("No %s message arrived within %.0fs", topic, ROBOT_POSE_READ_TIMEOUT_S)
            return None
        except OSError as exc:
            logger.warning("Could not start the %s read: %s", topic, exc)
            return None
        if check.returncode != 0:
            raise RuntimeError(
                topic_reader_exit_text(topic, check.returncode, check.stderr, check.stdout)
            )
        parsed = parse_odom_document(check.stdout)
        if parsed is None:
            logger.warning("The %s read printed no pose", topic)
            return None
        _stamp, x, y, yaw, _speed = parsed
        return (x, y, yaw)

    def nav2_amcl_base_frame_id(self) -> str | None:
        """Return ``None``: Gazebo uses Nav2's default AMCL base frame."""
        return None

    def run_blocking(self, fn: "Callable[..., Any]", *args: Any, **kwargs: Any) -> Any:
        """Call ``fn`` directly and return its result.

        ``gzserver`` runs its own physics loop, so the runner's thread
        can block on ``fn`` without stepping the engine.
        """
        return fn(*args, **kwargs)

    def owned_processes(self) -> list[OwnedProcess]:
        """Return the Xvfb this adapter started, or nothing when it started none."""
        if self._xvfb_proc is None:
            return []
        return [
            OwnedProcess(
                "Xvfb",
                self._xvfb_proc,
                "named",
                "Neither Nav2 nor a gate reads the display. A sensor that renders through it "
                "and stops shows as a silent stream.",
            )
        ]

    def close_run_logs(self) -> None:
        """Do nothing, because every log of a Gazebo run is a process's own output."""

    def teardown(self) -> None:
        """Stop gzclient, ``gzserver`` and Xvfb in that order, then remove their Fuel cache folders.

        Idempotent. The viewer goes first so it never hangs on a
        vanished master; each later stop runs even if an earlier one
        raises, so a failure cannot leak the server or the X display.
        """
        gzclient, gz, xvfb = self._gzclient_proc, self._gz_proc, self._xvfb_proc
        world_path = self._world_path
        self._gzclient_proc = None
        self._gz_proc = None
        self._xvfb_proc = None
        self._world_path = None
        try:
            if gzclient is not None:
                _stop_gzclient(gzclient)
        finally:
            try:
                if gz is not None:
                    kill_gazebo(gz)
            finally:
                try:
                    if xvfb is not None:
                        _kill_xvfb(xvfb)
                finally:
                    if world_path is not None:
                        remove_fuel_folders(world_path)
