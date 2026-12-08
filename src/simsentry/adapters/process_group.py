# SPDX-License-Identifier: MIT
"""Group-scoped subprocess teardown.

A launch process (``gzserver``, ``ros2 launch``, ``ros2 run``) forks a
tree of children: Gazebo plugins, the Nav2 lifecycle nodes, a filter
server. Killing it by name (``pkill -f nav2_container``) would reach
*every* such tree on the host, so concurrent workers running identical
stacks would tear down each other's processes.

The fix is to launch each tree in its own session
(``start_new_session=True``, which makes the child a process-group
leader with ``pgid == pid``) and signal the whole group through
:func:`os.killpg`. A worker can then only ever kill the group it owns:
the single property concurrent seed execution depends on.

Pure stdlib; no ``rclpy``.
"""

from __future__ import annotations

import errno
import logging
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from multiprocessing import resource_tracker
from pathlib import Path

logger = logging.getLogger(__name__)

# gzserver --verbose wraps every console line in color codes even when writing
# to a file, and an escape byte in a message makes the JUnit report invalid XML.
_TERMINAL_COLOR_CODE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _killpg(pgid: int, sig: int) -> None:
    """Send *sig* to process group *pgid*, ignoring an already-gone group.

    Raises:
        TypeError: If *pgid* is not an ``int``.
    """
    # os.killpg coerces through __index__, and a MagicMock's reads as 1, so a
    # stand-in that reaches this call signals the init group instead of failing.
    if not isinstance(pgid, int):
        raise TypeError(f"pgid must be an int, got {type(pgid).__name__}")
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass  # group already empty: nothing left to signal
    except PermissionError:
        logger.warning("Not permitted to signal process group %d", pgid)


#
# A pool worker the parent has to SIGKILL, or an engine child that hard-exits
# on a crash, never runs its own killpg teardown. Its detached
# (``start_new_session``) gzserver / Nav2 / filter server / RSP groups
# then survive as orphans holding that run's ROS domain and Gazebo port. To let
# the parent reap them as a backstop, each such process records the pgid of
# every session leader it launches into a file the parent reads once the
# process is gone. Cleanly torn down leaders are released, so a process that
# exits normally leaves an empty file and the parent sweep is a no-op. The pool
# workers and both Isaac engine children enable it; a plain sequential run
# leaves it disabled and records nothing.
#
# One process launches session leaders from several threads at once, one per
# env on the packed Isaac path, so the dict and the file are written under one
# lock. Without it, a thread that has read the live pgids and is then held up
# writes that stale set over a newer one, and the parent never sees the group
# another thread registered.
#
# Each registry line is ``<pgid> <starttime>``: the leader's kernel start
# time when ``/proc`` is available, omitted otherwise. The pair identifies a
# process incarnation, so the parent sweep can tell a registered leader from
# an unrelated process that recycled its pid between the owner's death and
# the reap, and skip it instead of killpg-ing the wrong group.

_SESSION_REGISTRY_FILENAME = "sim_pgids"

_session_registry_path: Path | None = None
_live_session_pgids: dict[int, str | None] = {}
_registry_lock = threading.Lock()


def _proc_starttime(pid: int) -> str | None:
    """Return *pid*'s kernel start-time ticks, or ``None`` when unavailable.

    Read from ``/proc/<pid>/stat`` field 22 (the first 21 fields are
    skipped past the parenthesized comm, which may itself contain spaces).
    ``None`` means the process is gone or the host has no ``/proc``.
    """
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def session_registry_path(work_dir: Path) -> Path:
    """Return the session-registry file path for a process's *work_dir*."""
    return Path(work_dir) / _SESSION_REGISTRY_FILENAME


def set_session_registry(path: Path | None) -> None:
    """Enable (or disable) this process's session registry.

    Called once per process with its private path so the parent can locate the
    file after the process is gone; called with ``None`` (the default) leaves
    the registry disabled and :func:`popen_session_leader` records nothing.

    Args:
        path: Registry file for this process, or ``None`` to disable.
    """
    global _session_registry_path
    with _registry_lock:
        _session_registry_path = path
        _live_session_pgids.clear()
        if path is not None:
            _write_session_registry()


def _write_session_registry() -> None:
    """Rewrite the registry file from the live pgids; the caller holds the lock."""
    if _session_registry_path is None:
        return
    lines = "".join(
        f"{pgid}\n" if start is None else f"{pgid} {start}\n"
        for pgid, start in sorted(_live_session_pgids.items())
    )
    # Atomic replace: a worker SIGKILL'd mid-write must leave the previous
    # complete registry, never a truncated one that loses pgids to reap.
    tmp = _session_registry_path.with_name(_session_registry_path.name + ".tmp")
    try:
        tmp.write_text(lines)
        os.replace(tmp, _session_registry_path)
    except OSError:
        logger.warning("Could not write session registry %s", _session_registry_path)


def track_session_leader(proc: subprocess.Popen) -> None:
    """Record a session leader's pgid in the registry (no-op if disabled)."""
    if _session_registry_path is None:
        return
    starttime = _proc_starttime(proc.pid)
    with _registry_lock:
        _live_session_pgids[proc.pid] = starttime
        _write_session_registry()


def _release_session_leader(pgid: int) -> None:
    """Drop a torn-down leader from the registry (no-op if disabled)."""
    if _session_registry_path is None:
        return
    with _registry_lock:
        _live_session_pgids.pop(pgid, None)
        _write_session_registry()


RUN_PROCESS_NICE: int = 10
"""Nice levels by which a Gazebo run starts its processes below the simulated world's."""

_AUTOGROUP_WRITE_TRIES: int = 10

_run_processes_lowered: bool = False


def lower_run_processes(enabled: bool) -> None:
    """Start later run processes below the simulated world's priority, or stop doing so.

    While enabled, :func:`run_command` starts each command under ``nice`` and
    :func:`popen_session_leader` also lowers the session it starts, except for
    a process the caller marks as the simulated world's.

    Args:
        enabled: Whether later launches are lowered.
    """
    global _run_processes_lowered
    _run_processes_lowered = enabled


def run_command(cmd: Sequence[str], env: Mapping[str, str] | None = None) -> list[str]:
    """Return *cmd* as the run starts it.

    Args:
        cmd: Command argv.
        env: The environment the command runs in, whose ``PATH`` finds its
            program. ``None`` means this process's.

    Returns:
        *cmd* prefixed with ``nice -n`` :data:`RUN_PROCESS_NICE` while
        :func:`lower_run_processes` is enabled, else a copy of *cmd*. ``nice``
        replaces itself with the command, so the pid is the command's.

    Raises:
        FileNotFoundError: If the command is lowered and its program is not
            on that ``PATH``, as :class:`subprocess.Popen` raises for a
            command it starts itself.
    """
    if not _run_processes_lowered:
        return list(cmd)
    search_path = (os.environ if env is None else env).get("PATH", os.defpath)
    if shutil.which(cmd[0], path=search_path) is None:
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), cmd[0])
    return ["nice", "-n", str(RUN_PROCESS_NICE), *cmd]


def lower_autogroup(pid: int) -> None:
    """Set the autogroup nice of *pid*'s session :data:`RUN_PROCESS_NICE` above this process's own."""
    # Outside a CPU cgroup each session is one scheduling group, ranked by this value.
    try:
        own = int(Path("/proc/self/autogroup").read_text().split("nice")[1])
    except (OSError, IndexError, ValueError):
        return
    value = str(min(own + RUN_PROCESS_NICE, 19))
    for _ in range(_AUTOGROUP_WRITE_TRIES):
        try:
            Path(f"/proc/{pid}/autogroup").write_text(value)
            return
        except BlockingIOError:
            # Without CAP_SYS_ADMIN the kernel takes one such write per 100 ms.
            time.sleep(0.1)
        except OSError:
            return
    logger.warning("Could not lower the autogroup of session %d", pid)


def subprocess_environment(env: Mapping[str, str] | None) -> dict[str, str]:
    """Return a copy of *env* for a subprocess, or of this process's environment when it is ``None``.

    Args:
        env: The environment the subprocess runs in. ``None`` inherits this
            process's.

    Returns:
        A new dict the caller may add to.
    """
    return dict(os.environ if env is None else env)


def popen_session_leader(
    cmd: list[str], *, log_path: Path | None = None, world_process: bool = False, **popen_kwargs
) -> subprocess.Popen:
    """Launch *cmd* as its own session leader, registered for orphan cleanup.

    ``start_new_session=True`` makes the child a process-group leader
    (``pgid == pid``) so teardown can :func:`os.killpg` its whole tree without
    touching a sibling worker's identically named processes. The pid is then
    recorded in this process's session registry, so a parent whose worker or
    engine child died without running its own killpg teardown can still reap
    the detached group. Registration is a no-op while the registry is disabled.

    Args:
        cmd: Command argv to launch.
        log_path: When given, the child's stdout and stderr both go to this
            file (truncated first). A long-lived child must never be left
            with an unread ``PIPE``: once the pipe buffer fills, its next
            write blocks and the process stalls.
        world_process: Whether the process simulates the world (gzserver,
            the actor driver). It then keeps this process's priority while
            :func:`lower_run_processes` is enabled.
        **popen_kwargs: Forwarded to :class:`subprocess.Popen` (must not
            include ``start_new_session``, nor ``stdout``/``stderr`` when
            *log_path* is given).

    Returns:
        The :class:`subprocess.Popen` handle for the session leader.
    """
    lowered = _run_processes_lowered and not world_process
    argv = run_command(cmd, popen_kwargs.get("env")) if lowered else cmd
    if log_path is None:
        proc = subprocess.Popen(argv, start_new_session=True, **popen_kwargs)
    else:
        # The child inherits its own copy of the descriptor, so the parent's
        # handle can close as soon as the launch returns.
        with open(log_path, "w") as log_fh:
            proc = subprocess.Popen(
                argv,
                start_new_session=True,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                **popen_kwargs,
            )
    track_session_leader(proc)
    if lowered:
        lower_autogroup(proc.pid)
    return proc


_received_signals: list[str] = []
_deferral_depth: int = 0
_interrupt_raised: bool = False
_holding: bool = False


def install_interrupt_handlers(*, hold: bool = False) -> None:
    """Make the first SIGINT or SIGTERM raise ``KeyboardInterrupt``, and log every later one.

    SIGTERM is what a canceled CI job and ``docker stop`` send. Its default
    action ends the process without running a ``finally``, so every session
    leader it launched keeps running. With these handlers a SIGTERM unwinds
    through the same teardown a Ctrl-C runs. The exception's argument is the
    signal's name. A later signal, such as the SIGTERM a CI runner sends after
    its SIGINT, cannot cut that teardown short, and neither can the first one
    inside a :func:`deferred_interrupts` block. Installing a handler also
    replaces a SIGINT the process inherited as ignored, as a process started
    in the background does. The handlers are Python functions, so a child
    started during the teardown gets the default dispositions.

    Args:
        hold: Record the first signal instead of raising it, until
            :func:`end_interrupt_hold` raises it.
    """
    global _interrupt_raised, _holding
    _received_signals.clear()
    _interrupt_raised = False
    _holding = hold

    def _interrupt(signum: int, _frame: object) -> None:
        global _interrupt_raised
        name = signal.Signals(signum).name
        if _received_signals:
            logger.warning(
                "%s received while stopping after %s; the teardown continues",
                name,
                _received_signals[0],
            )
            return
        _received_signals.append(name)
        if _holding:
            logger.warning(
                "%s received during the run's setup; it stops before its first scenario", name
            )
            return
        if _deferral_depth:
            logger.warning(
                "%s received during a teardown; the teardown continues, and the run stops after it",
                name,
            )
            return
        _interrupt_raised = True
        raise KeyboardInterrupt(name)

    signal.signal(signal.SIGINT, _interrupt)
    signal.signal(signal.SIGTERM, _interrupt)


@contextmanager
def deferred_interrupts() -> Iterator[None]:
    """Run a teardown to its end, then raise the signal that arrived during it.

    An interrupt raised part way through a teardown skips its later steps,
    so the processes those steps stop keep running. A second signal cannot
    reach that teardown either, because :func:`install_interrupt_handlers`
    logs every signal after the first. Inside this block the first signal is
    recorded instead, and the block raises it once the teardown is done, so
    the caller still stops.

    Raises:
        KeyboardInterrupt: When a signal arrived inside the block and no
            earlier one has already raised. The argument is the signal's
            name, as it is on the handler's own path.
    """
    global _deferral_depth, _interrupt_raised
    _deferral_depth += 1
    try:
        yield
    finally:
        _deferral_depth -= 1
        if _deferral_depth == 0 and not _holding and _received_signals and not _interrupt_raised:
            _interrupt_raised = True
            raise KeyboardInterrupt(_received_signals[0])


def end_interrupt_hold() -> None:
    """Stop holding signals, and raise the first one that arrived while they were held.

    Raises:
        KeyboardInterrupt: When a signal arrived while signals were held. The argument
            is the signal's name, as it is on the handler's own path.
    """
    global _holding, _interrupt_raised
    _holding = False
    if _deferral_depth == 0 and _received_signals and not _interrupt_raised:
        _interrupt_raised = True
        raise KeyboardInterrupt(_received_signals[0])


def signal_received() -> bool:
    """Return whether the handlers of :func:`install_interrupt_handlers` have received a signal."""
    return bool(_received_signals)


def interrupt_signal_name(exc: KeyboardInterrupt) -> str:
    """Return the name of the signal behind *exc*, ``SIGINT`` for a plain Ctrl-C."""
    return str(exc.args[0]) if exc.args else "SIGINT"


RUN_ID_ENV: str = "SIMSENTRY_RUN_ID"
"""Environment variable whose value names the run that started a process."""

_KILL_ROUNDS: int = 50
_KILL_ROUND_PAUSE_S: float = 0.1

_run_id: str | None = None


def mark_run_processes() -> None:
    """Set :data:`RUN_ID_ENV` to a new run ID, which every process started later inherits."""
    global _run_id
    _run_id = uuid.uuid4().hex
    os.environ[RUN_ID_ENV] = _run_id


def _marked_processes(entry: bytes, proc_root: Path) -> dict[int, str]:
    """Return the name of each other process whose starting environment holds *entry*, by pid."""
    try:
        pids = [int(name) for name in os.listdir(proc_root) if name.isdigit()]
    except OSError:
        return {}
    marked: dict[int, str] = {}
    for pid in pids:
        if pid == os.getpid():
            continue
        try:
            environ = (proc_root / str(pid) / "environ").read_bytes()
            if entry in environ.split(b"\0"):
                marked[pid] = (proc_root / str(pid) / "comm").read_text().strip()
        except OSError:
            continue
    return marked


def kill_marked_processes(proc_root: Path = Path("/proc")) -> dict[int, str]:
    """SIGKILL every process :func:`mark_run_processes` marked that is still running.

    Args:
        proc_root: The mounted ``proc`` filesystem.

    Returns:
        The name of each process it killed, by pid. Empty when no run ID is
        set or the host has no ``proc`` filesystem.
    """
    if _run_id is None:
        return {}
    entry = f"{RUN_ID_ENV}={_run_id}".encode()
    # multiprocessing's tracker removes a pool's semaphores when this process exits.
    skipped: set[int | None] = {getattr(resource_tracker._resource_tracker, "_pid", None)}
    killed: dict[int, str] = {}

    def _still_running() -> dict[int, str]:
        marked = _marked_processes(entry, proc_root)
        return {pid: name for pid, name in marked.items() if pid not in skipped}

    # A process can start another before it dies, so read again until none is left.
    for _ in range(_KILL_ROUNDS):
        remaining = _still_running()
        if not remaining:
            break
        for pid, name in remaining.items():
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                continue
            except PermissionError:
                logger.warning(
                    "Not permitted to kill %s (pid %d), which the run started", name, pid
                )
                skipped.add(pid)
                continue
            killed[pid] = name
        time.sleep(_KILL_ROUND_PAUSE_S)
    else:
        remaining = _still_running()
    if killed:
        logger.warning(
            "Killed %d process(es) the interrupted run had left running: %s",
            len(killed),
            ", ".join(f"{name} (pid {pid})" for pid, name in sorted(killed.items())),
        )
    if remaining:
        logger.warning(
            "Still running after SIGKILL: %s",
            ", ".join(f"{name} (pid {pid})" for pid, name in sorted(remaining.items())),
        )
    return killed


def exit_status_text(returncode: int) -> str:
    """Return how a process ended, reading a negative *returncode* as its signal."""
    if returncode >= 0:
        return f"code {returncode}"
    try:
        return f"signal {signal.Signals(-returncode).name}"
    except ValueError:
        return f"signal {-returncode}"


# ros2 run prints this and exits with the signal's negative number when its node
# died of a signal, which is exit status 256 minus the number. For any other
# nonzero exit it prints "[ros2run]: Process exited with failure N".
_ROS2_RUN_SIGNAL_LINE_PREFIX: str = "[ros2run]: "
_ROS2_RUN_FAILURE_TEXT: str = "Process exited with failure"


def ros2_run_exit_text(returncode: int, output_tail: str) -> str:
    """Return how a ``ros2 run`` process ended, naming the signal that ended its node.

    Args:
        returncode: The ``ros2 run`` process's exit status.
        output_tail: The end of its output, where it reports its node's signal.

    Returns:
        ``"died of signal SIGSEGV (exit code 245)"`` for a node a signal ended,
        and otherwise how the process itself ended.
    """
    if returncode < 0:
        return f"died of {exit_status_text(returncode)} (exit code {returncode})"
    node_signal_reported = any(
        line.startswith(_ROS2_RUN_SIGNAL_LINE_PREFIX) and _ROS2_RUN_FAILURE_TEXT not in line
        for line in output_tail.splitlines()
    )
    if 129 <= returncode <= 255 and node_signal_reported:
        return f"died of {exit_status_text(returncode - 256)} (exit code {returncode})"
    return f"exited with {exit_status_text(returncode)}"


def strip_color_codes(text: str) -> str:
    """Return *text* without terminal color codes."""
    return _TERMINAL_COLOR_CODE_RE.sub("", text)


def last_output_line(*outputs: str | bytes | None) -> str | None:
    """Return the last non-empty line of the first of *outputs* that holds one, without color codes."""
    for output in outputs:
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        lines = [line.strip() for line in strip_color_codes(output or "").splitlines()]
        lines = [line for line in lines if line]
        if lines:
            return lines[-1]
    return None


def topic_reader_exit_text(topic: str, returncode: int, *outputs: str | bytes | None) -> str:
    """Return how a ``ros2 topic echo`` of *topic* ended, quoting the last line it printed.

    Args:
        topic: The topic the echo read.
        returncode: The echo's exit status.
        outputs: What the echo printed, searched as :func:`last_output_line` searches them.

    Returns:
        e.g. ``'the /odom reader exited with code 1 after printing "..."'``.
    """
    status = exit_status_text(returncode)
    line = last_output_line(*outputs)
    if line is None:
        return f"the {topic} subscriber exited with {status} and printed nothing"
    return f'the {topic} subscriber exited with {status} after printing "{line}"'


def read_log_tail(log_path: Path, last_n: int = 20) -> str:
    """Return the last *last_n* lines of *log_path*, without terminal color codes.

    Args:
        log_path: Path to the on-disk log file.
        last_n: Number of trailing lines to return.

    Returns:
        The trailing lines as a single string, or ``""`` if the file
        is missing, unreadable, or empty.
    """
    try:
        text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    text = strip_color_codes(text)
    if not text:
        return ""
    return "\n".join(text.strip().splitlines()[-last_n:])


def kill_orphan_session_groups(registry_path: Path, *, owner: str) -> int:
    """SIGKILL any session groups a dead worker or engine child left registered.

    The parent-side companion to :func:`popen_session_leader`: reads the
    registry file (which a SIGKILL or a hard exit could not erase) and killpgs
    each leftover group. A process that tore down cleanly leaves an empty file,
    so this is a no-op on the normal path. A pgid whose recorded leader
    start time no longer matches the live process is skipped; the pid was
    recycled by an unrelated process after the group died.

    Args:
        registry_path: The owner's :func:`session_registry_path`.
        owner: What launched the groups, named in each warning.

    Returns:
        Number of leftover groups signaled.
    """
    try:
        text = Path(registry_path).read_text()
    except OSError:
        return 0
    killed = 0
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        try:
            pgid = int(fields[0])
        except ValueError:
            continue
        recorded_start = fields[1] if len(fields) > 1 else None
        if recorded_start is not None:
            current_start = _proc_starttime(pgid)
            # A live process at this pid with a different start time means
            # the pid was recycled. The registered group is gone and the
            # killpg would hit a stranger. No process at all is NOT proof
            # the group is gone: a leader can exit while its group lives
            # on (POSIX reserves the pgid until the group empties, so no
            # recycle is possible then), and killpg of a truly empty group
            # is a swallowed ProcessLookupError.
            if current_start is not None and current_start != recorded_start:
                logger.info(
                    "Skipping registered group %d: pid recycled by an unrelated process", pgid
                )
                continue
        logger.warning(
            "Reaping orphaned session group %d left by %s; it would otherwise "
            "publish into the next run on this host",
            pgid,
            owner,
        )
        _killpg(pgid, signal.SIGKILL)
        killed += 1
    return killed


def terminate_process_group(
    proc: subprocess.Popen,
    *,
    name: str = "process",
    term_timeout: float = 5.0,
    kill_timeout: float = 5.0,
) -> None:
    """SIGTERM, then SIGKILL, *proc* and every process in the group it leads.

    *proc* must have been started with ``start_new_session=True`` so it
    is its own process-group leader (``pgid == pid``); the group is
    signaled via :func:`os.killpg` so the launch's children exit with it
    instead of leaking as orphans. Scoping teardown to the leader's own
    group (rather than a name-based ``pkill`` sweep) is what lets
    concurrent workers tear down without killing each other's identically
    named processes.

    Args:
        proc: Handle for a process launched with ``start_new_session=True``.
        name: Human-readable label for log lines.
        term_timeout: Seconds to wait for the group to exit after SIGTERM.
        kill_timeout: Seconds to wait for the leader to exit after SIGKILL.
    """
    pgid = proc.pid  # == process-group id, guaranteed by start_new_session
    logger.info("Terminating %s process group (PGID %d)", name, pgid)

    _killpg(pgid, signal.SIGTERM)
    try:
        proc.wait(timeout=term_timeout)
        logger.debug("%s group exited after SIGTERM", name)
    except subprocess.TimeoutExpired:
        logger.warning("%s did not exit after SIGTERM; sending SIGKILL to the group", name)
        _kill_process_group(proc, name=name, kill_timeout=kill_timeout)

    # Torn down through our own path; the parent need not reap this group.
    _release_session_leader(pgid)


def kill_process_group(proc: subprocess.Popen, *, name: str = "process") -> None:
    """SIGKILL *proc* and every process in the group it leads, when their output is not needed.

    Args:
        proc: Handle for a process launched with ``start_new_session=True``.
        name: Human-readable label for log lines.
    """
    logger.info("Killing %s process group (PGID %d)", name, proc.pid)
    _kill_process_group(proc, name=name, kill_timeout=5.0)
    _release_session_leader(proc.pid)


def _kill_process_group(proc: subprocess.Popen, *, name: str, kill_timeout: float) -> None:
    """SIGKILL *proc*'s group and wait up to *kill_timeout* for the leader."""
    _killpg(proc.pid, signal.SIGKILL)
    try:
        proc.wait(timeout=kill_timeout)
    except subprocess.TimeoutExpired:
        logger.warning("%s leader still present after SIGKILL", name)


def release_exited_session_leader(proc: subprocess.Popen) -> None:
    """Drop a self-exited leader from the registry (no-op while it runs).

    For session leaders that end by finishing their job (a goal client
    exiting with the action result) rather than by group teardown: left
    registered, the next registry sweep would "reap" the dead group and
    warn about an orphan that is not there.

    Args:
        proc: Handle for a process launched with ``start_new_session=True``.
    """
    if proc.poll() is not None:
        _release_session_leader(proc.pid)


def interrupt_process_group(
    proc: subprocess.Popen,
    *,
    name: str = "process",
    int_timeout: float = 5.0,
    term_timeout: float | None = 5.0,
    kill_timeout: float = 5.0,
) -> None:
    """SIGINT *proc*'s group, escalating to SIGTERM → SIGKILL if it stays up.

    The interrupt-first variant of :func:`terminate_process_group`, for
    launches whose clean shutdown is SIGINT-driven (``ros2 bag record``
    flushes its bag on SIGINT; a plain SIGTERM can leave it unreadable).
    Same contract: *proc* must have been started with
    ``start_new_session=True`` so the whole group is signaled together.

    Args:
        proc: Handle for a process launched with ``start_new_session=True``.
        name: Human-readable label for log lines.
        int_timeout: Seconds to wait for the group to exit after SIGINT.
        term_timeout: Seconds to wait for the group to exit after SIGTERM,
            or ``None`` to send SIGKILL right after the SIGINT wait, for a
            process that handles SIGTERM without exiting.
        kill_timeout: Seconds to wait for the leader to exit after SIGKILL.
    """
    pgid = proc.pid  # == process-group id, guaranteed by start_new_session
    logger.info("Interrupting %s process group (PGID %d)", name, pgid)

    _killpg(pgid, signal.SIGINT)
    try:
        proc.wait(timeout=int_timeout)
    except subprocess.TimeoutExpired:
        if term_timeout is None:
            logger.warning("%s did not exit after SIGINT; sending SIGKILL to the group", name)
            _kill_process_group(proc, name=name, kill_timeout=kill_timeout)
            _release_session_leader(pgid)
            return
        logger.warning("%s did not exit after SIGINT; escalating to SIGTERM", name)
        terminate_process_group(
            proc,
            name=name,
            term_timeout=term_timeout,
            kill_timeout=kill_timeout,
        )
        return

    logger.debug("%s group exited after SIGINT", name)
    _release_session_leader(pgid)
