# SPDX-License-Identifier: MIT
"""The processes a run starts and owns during the drive, and how an exit of each is typed."""

from __future__ import annotations

import subprocess
from typing import Callable, Literal, NamedTuple, Sequence

from pydantic import BaseModel, ConfigDict

from simsentry.adapters.process_group import exit_status_text

OWNED_PROCESS_EXITED_STATUS: str = "owned_process_exited"

OwnedRole = Literal["ends_drive", "named"]
"""What an exit takes from the run.

``ends_drive``: the navigation stack or the drive's budget reads what the
process publishes, so an exit seen during the drive ends it. ``named``:
nothing the drive or a gate reads needs it after bringup, so its exit is
named in the result and the verdict stays.
"""


class OwnedProcess(NamedTuple):
    """One process the run owns during the drive.

    Attributes:
        name: What the result calls it, e.g. ``"the scan merger"``.
        proc: Its handle.
        role: What its exit takes from the run.
        consequence: Why its exit costs the run what *role* says, as a
            sentence, e.g. ``"Nav2 reads its /scan."``.
    """

    name: str
    proc: subprocess.Popen
    role: OwnedRole
    consequence: str


class OwnedExit(BaseModel):
    """An owned process the run saw exit during the drive or right after it.

    Attributes:
        name: The process, as :attr:`OwnedProcess.name` gives it.
        pid: Its process id.
        status: How it ended, e.g. ``"signal SIGKILL"``.
        role: What its exit takes from the run.
        consequence: Why its exit costs the run what *role* says.
        seen_sim_s: The simulation time of the poll that saw the exit, or
            ``None`` when no clock was read.
        after_dispatch_s: Simulation seconds from goal dispatch to that
            poll, or ``None`` when no clock was read.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    pid: int
    status: str
    role: OwnedRole
    consequence: str
    seen_sim_s: float | None = None
    after_dispatch_s: float | None = None

    def describe(self) -> str:
        """Return what the run saw and what the exit costs."""
        when = (
            "with no clock read"
            if self.after_dispatch_s is None
            else f"{self.after_dispatch_s:.1f} s after goal dispatch"
        )
        return (
            f"{self.name} (PID {self.pid}) exited with {self.status}, seen {when}. "
            f"{self.consequence}"
        )


class OwnedProcessWatch:
    """Poll the owned processes and keep each exit the first time it is seen.

    Args:
        processes: The processes to watch.
        sim_now: Returns the current simulation time, or ``None`` when no
            clock is read.
        dispatch_sim_s: The simulation time the goal was sent at, or
            ``None`` when no clock was read.
    """

    def __init__(
        self,
        processes: Sequence[OwnedProcess],
        sim_now: Callable[[], float | None],
        dispatch_sim_s: float | None,
    ) -> None:
        self._processes = list(processes)
        self._sim_now = sim_now
        self._dispatch_sim_s = dispatch_sim_s
        self._exits: dict[int, OwnedExit] = {}

    @property
    def exits(self) -> list[OwnedExit]:
        """Every exit seen so far, in the order they were seen."""
        return list(self._exits.values())

    def poll(self) -> OwnedExit | None:
        """Read every watched process once.

        Returns:
            The first exit seen of a process whose exit ends the drive, or
            ``None`` while each one runs. Exits of the other processes are
            kept in :attr:`exits`.
        """
        for index, owned in enumerate(self._processes):
            if index in self._exits:
                continue
            returncode = owned.proc.poll()
            if returncode is None:
                continue
            seen_sim_s = self._sim_now()
            after_dispatch_s = (
                None
                if seen_sim_s is None or self._dispatch_sim_s is None
                else round(seen_sim_s - self._dispatch_sim_s, 3)
            )
            self._exits[index] = OwnedExit(
                name=owned.name,
                pid=owned.proc.pid,
                status=exit_status_text(returncode),
                role=owned.role,
                consequence=owned.consequence,
                seen_sim_s=seen_sim_s,
                after_dispatch_s=after_dispatch_s,
            )
        return next((e for e in self._exits.values() if e.role == "ends_drive"), None)
