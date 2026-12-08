# SPDX-License-Identifier: MIT
"""Per-worker resource isolation for concurrent seed execution.

Maps a worker index to a collision-free set of resources: a private
``work_dir``, a private ``ROS_DOMAIN_ID``, a private
``GAZEBO_MASTER_URI``, and a private X ``DISPLAY``. Concurrent
workers never cross-talk on the filesystem, the ROS 2 graph, the Gazebo
transport, or the virtual framebuffer. This is the single source of
truth for that mapping; the worker pool and the adapters both derive
isolation from here.

Each worker is its own OS process that calls :func:`apply_isolation_env`
once at startup, so every subprocess the adapters launch inherits the
worker's domain, Gazebo master, and display. The envs of a packed Isaac run
share one process, so each env's subprocesses are launched with the
environment :func:`ros_domain_environment` gives its domain.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping
from pathlib import Path

import logging
import os
import re
import select
import subprocess
import sys
import time

from pydantic import BaseModel

from simsentry.adapters.process_group import subprocess_environment

logger = logging.getLogger(__name__)


ROS_DOMAIN_ID_ENV: str = "ROS_DOMAIN_ID"

# The domains the ROS 2 docs call safe from Linux's default ephemeral port range
# (32768 to 60999). On a domain between them a DDS participant's ports lie
# inside the ephemeral range, and above 232 they pass 65535.
SAFE_ROS_DOMAIN_RANGES: tuple[tuple[int, int], ...] = ((0, 101), (215, 232))

_SAFE_ROS_DOMAINS_TEXT: str = " and ".join(
    f"{low} to {high}" for low, high in SAFE_ROS_DOMAIN_RANGES
)

_DEFAULT_BASE_DOMAIN_ID: int = 0

# ROS 2 reads the variable with strtoul in base 0, so a leading zero is octal
# and a 0x prefix is hexadecimal. It refuses "0 " but reads "42 " as 42. The
# run accepts only the digits every reader agrees on.
_DECIMAL_DOMAIN_RE: re.Pattern[str] = re.compile(r"0|[1-9][0-9]*")

# One above Gazebo's default master port 11345, below the ros2 daemon's ports
# (11511 + domain id) and below the ephemeral port range, where gzserver and gz
# clients open listeners that block a master bind.
_DEFAULT_BASE_GAZEBO_PORT: int = 11346

EPHEMERAL_PORT_RANGE_PATH: Path = Path("/proc/sys/net/ipv4/ip_local_port_range")

# A container's process limit, under cgroup v2 and then v1. The kernel counts
# every thread against it, and a new thread past it fails with EAGAIN.
PIDS_MAX_PATHS: tuple[Path, ...] = (
    Path("/sys/fs/cgroup/pids.max"),
    Path("/sys/fs/cgroup/pids/pids.max"),
)

# Threads one pool worker holds at its peak: a fixed part plus a part per CPU,
# because gzserver starts three threads per CPU (111 on 24 CPUs, 135 on 32).
# Fitted to four Pro actor-seed workers on 24 CPUs, whose busiest held 308.
WORKER_THREADS_FIXED: int = 250
WORKER_THREADS_PER_CPU: int = 3

# A container's CPU quota, under cgroup v2 and then v1. cgroup v1 keeps the
# period in cpu.cfs_period_us beside the quota.
CPU_MAX_PATH: Path = Path("/sys/fs/cgroup/cpu.max")
CFS_QUOTA_PATH: Path = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")

# CPUs one Gazebo worker needs. Four workers with their simulators near real
# time kept 6.3 to 7.2 CPUs busy, and at one CPU each Nav2 missed its heartbeat.
CPUS_PER_WORKER: int = 2

# A quota on a cgroup above the run's container does not show in the run's own
# cpu.max, so a short busy loop on every CPU reads the CPU the host gives. Two
# seconds read a 300 % quota as 3.0 to 3.1 CPUs; half a second overstates it by
# the quota left unused at the start.
CPU_PROBE_S: float = 2.0

# A busy loop never reads a whole CPU, and a host with no slowdown read up to 1.09
# CPUs short of 8 at 2 s. A shortfall under this is not counted.
CPU_PROBE_MARGIN: float = 1.5

# Seconds the loops' interpreters get to start, and to report after the loops end.
_CPU_PROBE_WAIT_S: float = 30.0

_CPU_PROBE_CHILD = (
    "import sys, time\n"
    "seconds = float(sys.argv[1])\n"
    "print('ready', flush=True)\n"
    "sys.stdin.read(1)\n"
    "cpu, start = time.process_time(), time.monotonic()\n"
    "while time.monotonic() < start + seconds:\n"
    "    pass\n"
    "print(time.process_time() - cpu, start, time.monotonic(), flush=True)\n"
)

SHM_PATH: Path = Path("/dev/shm")

# Shared memory one Gazebo worker's Fast DDS processes hold at its peak, with the
# reference robot on the heaviest shipped seed: gzserver's 5 MiB segment and about
# 0.6 MiB per process beside it, 13.75 MiB in all.
SHM_BYTES_PER_WORKER: int = 14 * 1024 * 1024

# OpenBLAS starts one thread per CPU, up to 64, in each process that loads
# numpy, which every Python ROS 2 tool does. No process a run starts
# multiplies matrices large enough to use more than one.
BLAS_THREADS_ENV: str = "OPENBLAS_NUM_THREADS"
CHILD_BLAS_THREADS: int = 1

# Highest valid TCP port; the Gazebo master band must stay within it.
_MAX_TCP_PORT: int = 65535

# X display numbers start at :100, above the single-run default :99, so a
# pool worker never lands on (and silently adopts) a stale single-run Xvfb.
_DEFAULT_BASE_DISPLAY: int = 100

# X11 maps display :N to TCP port 6000+N, so display numbers above this
# cannot be addressed; cap the band where the X protocol does.
_MAX_X_DISPLAY: int = _MAX_TCP_PORT - 6000

# Set by apply_isolation_env so display consumers (the Xvfb launcher) can
# tell a worker's assigned private display from an inherited dev DISPLAY.
# The former must be owned outright, never reused.
PRIVATE_DISPLAY_ENV: str = "SIMSENTRY_PRIVATE_DISPLAY"


class RosDomainError(ValueError):
    """The environment's ``ROS_DOMAIN_ID``, or the domains a run takes from it, cannot be used."""


class RosDomainPlan(BaseModel):
    """The ROS domains a run takes, one per concurrent scenario, counting up from its base.

    Attributes:
        base: The environment's ``ROS_DOMAIN_ID``, 0 when it sets none.
        count: Concurrent scenarios, each on its own domain.
    """

    base: int
    count: int

    model_config = {"extra": "forbid"}

    def domain(self, index: int) -> int:
        """Return the domain of the worker or env at *index*."""
        return self.base + index

    @property
    def domains(self) -> list[int]:
        """The domain of every worker or env, in index order."""
        return [self.base + index for index in range(self.count)]

    @property
    def highest(self) -> int:
        """The domain of the last worker or env."""
        return self.base + self.count - 1


def read_ros_domain_id(env: Mapping[str, str] | None = None) -> int:
    """Return the ``ROS_DOMAIN_ID`` *env* sets, or 0 when it sets none.

    Args:
        env: The environment to read. ``None`` reads this process's.

    Returns:
        The domain as a whole number.

    Raises:
        RosDomainError: If the value is not ``0`` or a decimal number with no
            sign, prefix, leading zero or space.
    """
    value = (os.environ if env is None else env).get(ROS_DOMAIN_ID_ENV, "")
    if value == "":
        return 0
    if _DECIMAL_DOMAIN_RE.fullmatch(value) is None:
        raise RosDomainError(
            f"{ROS_DOMAIN_ID_ENV}={value!r} is not a plain decimal number. The run reads the "
            "domain as digits only, with no sign, prefix, leading zero or space. ROS 2 reads "
            "a leading zero as octal and a 0x prefix as hexadecimal, so a worker pool would "
            f"run on other domains than a sequential run. Set {ROS_DOMAIN_ID_ENV} to a plain "
            "decimal, or unset it for domain 0."
        )
    return int(value)


def _safe_range_of(domain: int) -> tuple[int, int] | None:
    """Return the range of :data:`SAFE_ROS_DOMAIN_RANGES` that holds *domain*, or ``None``."""
    for low, high in SAFE_ROS_DOMAIN_RANGES:
        if low <= domain <= high:
            return low, high
    return None


def plan_ros_domains(count: int, env: Mapping[str, str] | None = None) -> RosDomainPlan:
    """Return the domains a run of *count* concurrent scenarios takes from *env*.

    Args:
        count: Concurrent scenarios that each take their own domain, the
            next one up from the base.
        env: The environment to read. ``None`` reads this process's.

    Returns:
        The plan, with ``base`` the environment's ``ROS_DOMAIN_ID`` (0 when unset).

    Raises:
        ValueError: If *count* is below 1.
        RosDomainError: If the environment's value cannot be read, or a
            domain the run would take is outside
            :data:`SAFE_ROS_DOMAIN_RANGES`. The message names the domains and
            the settings that fit.
    """
    if count < 1:
        raise ValueError(f"count must be at least 1, got {count}")
    plan = RosDomainPlan(base=read_ros_domain_id(env), count=count)
    held_by = _safe_range_of(plan.base)
    if held_by is not None and plan.highest <= held_by[1]:
        return plan
    if count == 1:
        subject = f"{ROS_DOMAIN_ID_ENV}={plan.base} is outside the domains the run uses."
    else:
        first_outside = plan.base if held_by is None else held_by[1] + 1
        subject = (
            f"{ROS_DOMAIN_ID_ENV}={plan.base} with {count} concurrent scenarios (--parallel) "
            f"would use domains {plan.base} to {plan.highest}, and {first_outside} is outside "
            "the domains the run uses."
        )
    safe = (
        "The run uses only the domains the ROS 2 docs call safe from Linux's default "
        f"ephemeral port range (32768 to 60999): {_SAFE_ROS_DOMAINS_TEXT}."
    )
    bases = [
        f"between {low} and {high - count + 1}" if high - count + 1 > low else f"to {low}"
        for low, high in SAFE_ROS_DOMAIN_RANGES
        if high - low + 1 >= count
    ]
    remedies = []
    if bases:
        remedies.append(f"set {ROS_DOMAIN_ID_ENV} {' or '.join(bases)}")
    if held_by is not None:
        remedies.append(f"run --parallel {held_by[1] - plan.base + 1}")
    if not remedies:
        widest = max(high - low + 1 for low, high in SAFE_ROS_DOMAIN_RANGES)
        remedies.append(f"run --parallel {widest} or lower with {ROS_DOMAIN_ID_ENV} unset")
    remedy = ", or ".join(remedies)
    raise RosDomainError(f"{subject} {safe} {remedy[:1].upper()}{remedy[1:]}.")


def ros_domain_environment(domain: int, env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a copy of *env* whose ``ROS_DOMAIN_ID`` is *domain*.

    Args:
        domain: The ROS domain the subprocesses launched with the copy join.
        env: The environment to copy. ``None`` copies this process's.

    Returns:
        A new dict for a subprocess launch.
    """
    run_env = subprocess_environment(env)
    run_env[ROS_DOMAIN_ID_ENV] = str(domain)
    return run_env


class WorkerIsolation(BaseModel):
    """Resources reserved for a single concurrent worker.

    Attributes:
        worker_id: Zero-based index of the worker within the pool.
        work_dir: Private temp directory for SDF, map, and log files.
        ros_domain_id: Private ``ROS_DOMAIN_ID`` isolating the ROS 2
            graph (DDS discovery) from other workers.
        gazebo_master_uri: Private ``GAZEBO_MASTER_URI`` isolating the
            Gazebo transport from other workers.
        display: Private X ``DISPLAY`` (e.g. ``:100``) so each worker
            runs its own Xvfb. A shared display would let one worker's
            teardown pull the framebuffer out from under another and
            corrupt its gzserver sensor rendering.
    """

    worker_id: int
    work_dir: Path
    ros_domain_id: int
    gazebo_master_uri: str
    display: str

    model_config = {"extra": "forbid"}


def compute_worker_isolation(
    worker_id: int,
    *,
    base_dir: Path,
    base_domain_id: int = _DEFAULT_BASE_DOMAIN_ID,
    base_gazebo_port: int = _DEFAULT_BASE_GAZEBO_PORT,
    base_display: int = _DEFAULT_BASE_DISPLAY,
) -> WorkerIsolation:
    """Deterministically map a worker index to isolated resources.

    Args:
        worker_id: Zero-based worker index.
        base_dir: Parent directory for per-worker work dirs. A fixed default
            here would be a predictable shared path; the pool creates a
            private per-run directory instead.
        base_domain_id: ``ROS_DOMAIN_ID`` assigned to worker 0.
        base_gazebo_port: Gazebo master port assigned to worker 0.
        base_display: X display number assigned to worker 0.

    Returns:
        A :class:`WorkerIsolation` with distinct resources per worker.

    Raises:
        ValueError: If *worker_id* or *base_domain_id* is negative, the
            resulting ``ros_domain_id`` is outside
            :data:`SAFE_ROS_DOMAIN_RANGES`, or the Gazebo master port or X
            display number exceeds its band's ceiling.
    """
    if worker_id < 0:
        raise ValueError(f"worker_id must be non-negative, got {worker_id}")
    if base_domain_id < 0:
        raise ValueError(f"base_domain_id must be non-negative, got {base_domain_id}")

    ros_domain_id = base_domain_id + worker_id
    if _safe_range_of(ros_domain_id) is None:
        raise ValueError(
            f"ros_domain_id {ros_domain_id} is outside the safe domains "
            f"{_SAFE_ROS_DOMAINS_TEXT} (worker_id={worker_id}, "
            f"base_domain_id={base_domain_id}); choose a base domain id and "
            f"a worker count whose domains lie in one of them."
        )

    gazebo_port = base_gazebo_port + worker_id
    if gazebo_port > _MAX_TCP_PORT:
        raise ValueError(
            f"Gazebo master port {gazebo_port} exceeds the TCP port ceiling "
            f"{_MAX_TCP_PORT} (worker_id={worker_id}, "
            f"base_gazebo_port={base_gazebo_port}); reduce --parallel or the "
            f"base port."
        )

    display_number = base_display + worker_id
    if display_number > _MAX_X_DISPLAY:
        raise ValueError(
            f"X display :{display_number} exceeds the display ceiling "
            f":{_MAX_X_DISPLAY} (worker_id={worker_id}, "
            f"base_display={base_display}); reduce --parallel or the base "
            f"display."
        )

    return WorkerIsolation(
        worker_id=worker_id,
        work_dir=base_dir / f"worker_{worker_id}",
        ros_domain_id=ros_domain_id,
        gazebo_master_uri=f"http://localhost:{gazebo_port}",
        display=f":{display_number}",
    )


def read_ephemeral_port_range(
    path: Path = EPHEMERAL_PORT_RANGE_PATH,
) -> tuple[int, int] | None:
    """Return the host's ephemeral port range, or ``None`` where the kernel does not expose it.

    Args:
        path: The Linux sysctl file holding the first and last port.

    Returns:
        ``(first, last)``, both inclusive, or ``None`` when *path* is
        missing or does not hold two port numbers.
    """
    try:
        first, last = (int(field) for field in path.read_text().split())
    except (OSError, ValueError):
        return None
    return first, last


def check_gazebo_master_ports(
    num_workers: int,
    ephemeral_range: tuple[int, int] | None,
    *,
    base_gazebo_port: int = _DEFAULT_BASE_GAZEBO_PORT,
) -> None:
    """Refuse worker Gazebo master ports inside the host's ephemeral port range.

    Args:
        num_workers: Number of pool workers; they use the master ports
            ``base_gazebo_port`` to ``base_gazebo_port + num_workers - 1``.
        ephemeral_range: ``(first, last)`` as returned by
            :func:`read_ephemeral_port_range`. ``None`` skips the check.
        base_gazebo_port: Gazebo master port assigned to worker 0.

    Raises:
        ValueError: If any worker's master port is inside *ephemeral_range*.
    """
    if ephemeral_range is None:
        return
    first, last = ephemeral_range
    lowest = base_gazebo_port
    highest = base_gazebo_port + num_workers - 1
    if lowest > last or highest < first:
        return
    ports = f"port {lowest}" if lowest == highest else f"ports {lowest} to {highest}"
    # A range that ends inside the worker ports cannot start above them.
    if last > highest:
        remedy = f"Move the start of the range above {highest}"
    else:
        remedy = f"Move the range below {lowest}"
    raise ValueError(
        f"This host's ephemeral port range {first} to {last} "
        f"({EPHEMERAL_PORT_RANGE_PATH}) includes the workers' Gazebo master "
        f"{ports}. The kernel gives ports in that range to gzserver's own "
        f"listeners, and a listener on a worker's master port stops that "
        f"worker's gzserver from starting. {remedy} "
        f"(sysctl net.ipv4.ip_local_port_range) and rerun."
    )


class PidsCeiling(BaseModel):
    """A container's process limit and its use.

    Attributes:
        limit: The most processes and threads the container may hold.
        current: How many it holds now.
        path: The ``pids.max`` file the limit was read from.
    """

    limit: int
    current: int
    path: Path

    model_config = {"extra": "forbid"}


def read_pids_ceiling(paths: tuple[Path, ...] = PIDS_MAX_PATHS) -> PidsCeiling | None:
    """Return this container's process limit, or ``None`` when it has none.

    Args:
        paths: ``pids.max`` files to try in order; ``pids.current`` is read
            beside the first one that exists.

    Returns:
        The limit and its use, or ``None`` when no file exists, the limit
        is ``max``, or a file does not hold a number.
    """
    for max_path in paths:
        try:
            raw_limit = max_path.read_text().strip()
        except OSError:
            continue
        try:
            limit = int(raw_limit)
            current = int(max_path.with_name("pids.current").read_text())
        except (OSError, ValueError):
            return None
        return PidsCeiling(limit=limit, current=current, path=max_path)
    return None


def usable_cpu_count() -> int:
    """Return how many CPUs this process may run on."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


class CpuBudget(BaseModel):
    """The CPUs a run may keep busy, and what sets that number.

    Attributes:
        cpus: How many CPUs the run may keep busy.
        limit: What sets that number.
        measured_cpus: What the CPU probe read, or ``None`` when it did not run.
    """

    cpus: float
    limit: str
    measured_cpus: float | None = None

    model_config = {"extra": "forbid"}


class CpuSizing(BaseModel):
    """The requested and the actual Gazebo worker count, and the budget that decided it.

    Attributes:
        requested: Scenarios the suite would run at once on its ``--parallel`` value.
        actual: Scenarios it ran at once.
        budget: The CPU budget the count was sized to.
    """

    requested: int
    actual: int
    budget: CpuBudget

    model_config = {"extra": "forbid"}


def _read_cpu_quota(cpu_max_path: Path, cfs_quota_path: Path) -> CpuBudget | None:
    """Return the container's CPU quota, or ``None`` when it sets none."""
    try:
        fields = cpu_max_path.read_text().split()
    except OSError:
        fields = []
    if fields:
        try:
            return CpuBudget(
                cpus=int(fields[0]) / int(fields[1]),
                limit=f"the container's CPU quota, {cpu_max_path}",
            )
        except (ValueError, IndexError, ZeroDivisionError):
            return None
    try:
        quota = int(cfs_quota_path.read_text())
        period = int(cfs_quota_path.with_name("cpu.cfs_period_us").read_text())
    except (OSError, ValueError):
        return None
    if quota <= 0 or period <= 0:
        return None
    return CpuBudget(cpus=quota / period, limit=f"the container's CPU quota, {cfs_quota_path}")


def _read_probe_line(proc: subprocess.Popen[str], deadline: float) -> str | None:
    """Return the next line *proc* prints before *deadline*, stripped, or ``None``."""
    if proc.stdout is None:
        return None
    ready, _, _ = select.select([proc.stdout], [], [], max(0.0, deadline - time.monotonic()))
    return proc.stdout.readline().strip() if ready else None


def probe_delivered_cpus(seconds: float = CPU_PROBE_S) -> float | None:
    """Return the CPUs this run got while a busy loop ran on each CPU it may use.

    Args:
        seconds: How long each loop runs.

    Returns:
        The loops' CPU time over the wall time from the first start to the
        last end, or ``None`` when a loop did not start or report.
    """
    procs: list[subprocess.Popen[str]] = []
    try:
        for _ in range(usable_cpu_count()):
            procs.append(
                subprocess.Popen(
                    [sys.executable, "-c", _CPU_PROBE_CHILD, str(seconds)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
            )
        # Each loop starts only once every interpreter is up, so a slow start
        # does not read as a CPU shortfall.
        deadline = time.monotonic() + _CPU_PROBE_WAIT_S
        for proc in procs:
            if _read_probe_line(proc, deadline) != "ready":
                return None
        for proc in procs:
            proc.stdin.write("x")  # type: ignore[union-attr]
            proc.stdin.close()  # type: ignore[union-attr]
        deadline = time.monotonic() + _CPU_PROBE_WAIT_S + seconds * 5
        rows = []
        for proc in procs:
            line = _read_probe_line(proc, deadline)
            if not line:
                return None
            rows.append([float(v) for v in line.split()])
            proc.wait(timeout=max(1.0, deadline - time.monotonic()))
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    if not rows or any(len(row) != 3 for row in rows):
        return None
    span = max(row[2] for row in rows) - min(row[1] for row in rows)
    return sum(row[0] for row in rows) / span if span > 0 else None


def read_cpu_budget(
    cpu_max_path: Path = CPU_MAX_PATH,
    cfs_quota_path: Path = CFS_QUOTA_PATH,
    probe: Callable[[], float | None] | None = probe_delivered_cpus,
) -> CpuBudget:
    """Return the CPUs this run may keep busy, from the CPUs it may run on, its own quota and a CPU probe.

    Args:
        cpu_max_path: The cgroup v2 ``cpu.max`` file. A quota of ``max``
            sets none.
        cfs_quota_path: The cgroup v1 ``cpu.cfs_quota_us`` file, read when
            *cpu_max_path* does not exist. A quota of -1 sets none.
        probe: Returns the CPUs the host delivers, as
            :func:`probe_delivered_cpus` does. ``None`` reads the files only.

    Returns:
        The lower of the CPUs it may run on and its own quota, or the probe's
        reading when that is ``CPU_PROBE_MARGIN`` or more below them.
    """
    cpus = usable_cpu_count()
    quota = _read_cpu_quota(cpu_max_path, cfs_quota_path)
    if quota is not None and quota.cpus < cpus:
        visible = quota
    else:
        visible = CpuBudget(cpus=cpus, limit="its CPU affinity")
    measured = probe() if probe is not None else None
    if measured is None:
        if probe is not None:
            logger.warning(
                "The CPU probe did not finish, so the worker count is based on the run's CPU "
                "affinity and its container's CPU quota, which do not reflect a quota on a parent "
                "cgroup."
            )
        return visible
    measured = round(measured, 2)
    if visible.cpus - measured >= CPU_PROBE_MARGIN:
        return CpuBudget(
            cpus=measured,
            limit=f"measured by a {CPU_PROBE_S:g} s busy loop on each CPU",
            measured_cpus=measured,
        )
    return visible.model_copy(update={"measured_cpus": measured})


def size_workers(asked: int, budget: CpuBudget | None) -> int:
    """Return how many Gazebo workers fit the budget at ``CPUS_PER_WORKER`` CPUs each.

    Args:
        asked: Scenarios the suite would run at once.
        budget: As returned by :func:`read_cpu_budget`. ``None`` keeps *asked*.

    Returns:
        *asked*, or fewer when the budget holds fewer, and never under one.
    """
    if budget is None:
        return asked
    return max(1, min(asked, int(budget.cpus // CPUS_PER_WORKER)))


def lowered_workers_text(sizing: CpuSizing) -> str:
    """Return the warning a suite logs when it runs fewer workers than it asked for."""
    budget = sizing.budget
    return (
        f"Running {sizing.actual} Gazebo worker{'s' if sizing.actual != 1 else ''} instead of the "
        f"requested {sizing.requested}: the run has {budget.cpus:g} usable CPUs ({budget.limit}), and "
        f"each worker needs {CPUS_PER_WORKER}. The suite takes longer. Give the run more CPUs to "
        f"run {sizing.requested} workers."
    )


def worker_thread_need(cpu_count: int) -> int:
    """Return the threads one pool worker holds at its peak on *cpu_count* CPUs."""
    return WORKER_THREADS_FIXED + WORKER_THREADS_PER_CPU * cpu_count


def check_pids_ceiling(num_workers: int, ceiling: PidsCeiling | None, cpu_count: int) -> None:
    """Refuse a pool whose workers need more threads than the container allows.

    Args:
        num_workers: Number of pool workers. A single worker is not checked.
        ceiling: As returned by :func:`read_pids_ceiling`. ``None`` skips
            the check.
        cpu_count: CPUs the workers may run on.

    Raises:
        ValueError: If the threads in use plus the workers' need exceed the
            container's limit.
    """
    if ceiling is None or num_workers < 2:
        return
    need = worker_thread_need(cpu_count)
    if ceiling.current + num_workers * need <= ceiling.limit:
        return
    fits = (ceiling.limit - ceiling.current) // need
    remedy = f"Run with --parallel {fits} or lower" if fits >= 2 else "Run without --parallel"
    raise ValueError(
        f"This container allows {ceiling.limit} processes and threads ({ceiling.path}) "
        f"and {ceiling.current} are in use. {num_workers} workers need about "
        f"{num_workers * need}: {need} each on {cpu_count} CPUs, because gzserver creates "
        f"threads per CPU. Past the limit a new thread cannot start and the runs fail. "
        f"{remedy}, or raise the container's limit (docker run --pids-limit)."
    )


class ShmSpaceError(ValueError):
    """``/dev/shm`` has too little free space for the run's Fast DDS processes."""


class ShmSpace(BaseModel):
    """How much ``/dev/shm`` holds.

    Attributes:
        free: Bytes a new file can take.
        total: The mount's size in bytes.
    """

    free: int
    total: int

    model_config = {"extra": "forbid"}


def read_shm_space(path: Path = SHM_PATH) -> ShmSpace | None:
    """Return the shared memory mount's free and total bytes.

    Args:
        path: The mount to read.

    Returns:
        Its space, or ``None`` when it does not exist.
    """
    try:
        stat = os.statvfs(path)
    except OSError:
        return None
    return ShmSpace(free=stat.f_bavail * stat.f_frsize, total=stat.f_blocks * stat.f_frsize)


def check_shm_space(num_workers: int, space: ShmSpace | None) -> None:
    """Refuse a run whose Gazebo workers need more ``/dev/shm`` than it has free.

    Args:
        num_workers: Gazebo scenarios that run at once.
        space: As returned by :func:`read_shm_space`. ``None`` skips the check.

    Raises:
        ShmSpaceError: If the workers' Fast DDS processes need more than the
            free space.
    """
    if space is None:
        return
    need = num_workers * SHM_BYTES_PER_WORKER
    if need <= space.free:
        return
    fits = space.free // SHM_BYTES_PER_WORKER
    if num_workers > 1 and fits >= 2:
        remedy = f"Run with --parallel {fits} or lower, or raise the container's /dev/shm"
    elif num_workers > 1 and fits == 1:
        remedy = "Run without --parallel, or raise the container's /dev/shm"
    else:
        remedy = "Raise the container's /dev/shm"
    workers = "1 worker needs" if num_workers == 1 else f"{num_workers} workers need"
    mib = 1024 * 1024
    raise ShmSpaceError(
        f"/dev/shm has {space.free // mib} MiB free of {space.total // mib} MiB, and {workers} "
        f"about {need // mib} MiB, {SHM_BYTES_PER_WORKER // mib} MiB each, for Fast DDS's shared "
        f"memory. A process whose segment does not fit runs over UDP instead. {remedy} "
        f"(docker run --shm-size=512m, shm_size in Docker Compose or in a GitLab runner's "
        f"config.toml)."
    )


def apply_isolation_env(
    iso: WorkerIsolation,
    env: MutableMapping[str, str] | None = None,
    *,
    keep_display: bool = False,
) -> MutableMapping[str, str]:
    """Set the worker's transport env vars on a process environment.

    Mutates *env* in place. Intended to be called once per worker
    process so subsequent ``os.environ.copy()`` calls inherit the
    worker's ROS domain, Gazebo master, and X display. Also stamps
    :data:`PRIVATE_DISPLAY_ENV` so the Xvfb launcher knows the display
    is an assigned private one it must own, not a dev X to reuse.

    Args:
        iso: The worker's resource reservation.
        env: Environment mapping to mutate. Defaults to ``os.environ``.
        keep_display: When ``True``, leave ``DISPLAY`` and the
            :data:`PRIVATE_DISPLAY_ENV` stamp untouched so a GUI run
            keeps the inherited real X display. Only safe when workers
            never run concurrently; a shared display would let one
            worker's teardown pull the framebuffer out from under
            another.

    Returns:
        The mutated environment mapping.
    """
    if env is None:
        env = os.environ
    env["ROS_DOMAIN_ID"] = str(iso.ros_domain_id)
    env["GAZEBO_MASTER_URI"] = iso.gazebo_master_uri
    if not keep_display:
        env["DISPLAY"] = iso.display
        env[PRIVATE_DISPLAY_ENV] = "1"
    return env


def apply_blas_thread_env(env: MutableMapping[str, str] | None = None) -> None:
    """Hold every process the run starts to one OpenBLAS thread, unless *env* sets a count.

    Mutates *env* in place, so every child process inherits the count. A
    count the caller set is kept and logged. Calling it more than once per
    process is harmless.

    Args:
        env: Environment mapping to mutate. Defaults to ``os.environ``.
    """
    if env is None:
        env = os.environ
    existing = env.get(BLAS_THREADS_ENV)
    if existing is None:
        env[BLAS_THREADS_ENV] = str(CHILD_BLAS_THREADS)
    elif existing != str(CHILD_BLAS_THREADS):
        logger.info("Child processes keep %s=%s from the environment", BLAS_THREADS_ENV, existing)
