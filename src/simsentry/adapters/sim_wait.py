# SPDX-License-Identifier: MIT
"""Waits for something that arrives only while the simulator steps.

A stream's first message, a bridge topic's echo and a call queued to the step
thread all arrive only while the simulator steps. :func:`wait_on_simulator`
ends such a wait at its limit only once the limit has passed on the wall clock
and on the simulation clock, so a simulator that stands still for a while does
not use up the wait's limit. It ends the
wait once the simulation clock has not advanced for :data:`SIM_STOPPED_LIMIT_S`.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict

SIM_STOPPED_LIMIT_S: float = 120.0
"""Wall seconds without simulator progress after which a wait ends the run."""

SIMULATOR_STOPPED_STATUS: str = "simulator_stopped"

TOPIC_READERS_SILENT_STATUS: str = "topic_readers_silent"

CONTROL_TOPIC: str = "/clock"

_POLL_S: float = 0.05
_STILL_STRETCH_MIN_S: float = 1.0


class SimProgress(Protocol):
    """A reading of how far the simulator has come and when it last advanced."""

    reader_name: str

    def sim_now_s(self) -> float | None:
        """Return the simulation clock in seconds, or ``None`` when it cannot be read."""

    def stood_still_s(self) -> float | None:
        """Return the wall seconds since the simulator last advanced, or ``None`` when that cannot be read."""


class ControlReader(Protocol):
    """A second topic reader, started when a wait's own reader has no message at the wait's limit."""

    def heard(self) -> bool:
        """Return whether the reader has received a message."""

    def exit_text(self) -> str | None:
        """Return how the reader ended without a message, or ``None`` while it runs or once it has one."""

    def stop(self) -> None:
        """End the reader."""


class SimWaitRecord(BaseModel):
    """How long one wait on the simulator took and how it ended.

    Attributes:
        what: What the wait was for, as its messages name it.
        ended: ``"done"`` when what it waited for arrived, ``"limit"`` when
            its limit passed, ``"simulator_stopped"`` when the simulator made
            no progress for :data:`SIM_STOPPED_LIMIT_S`,
            ``"topic_readers_silent"`` when the wait's second reader
            received nothing either.
        reader: Where the simulator's progress was read, or ``"no reading"``.
        reading_age_s: Wall seconds since the simulator last advanced when
            the wait began, or ``None`` without a reading.
        limit_s: The wait's limit in seconds.
        wall_s: Wall seconds the wait took.
        sim_s: Simulation seconds that passed during the wait, or ``None``
            without a reading.
        past_limit_s: Wall seconds the wait ran past its limit.
        longest_still_s: The longest wall stretch in which the simulation
            clock did not move.
        still_stretches: How many such stretches lasted a second or more.
        still_sum_s: The wall seconds those stretches add up to.
        stood_still_s: Wall seconds since the simulator last advanced when
            the wait ended, or ``None`` without a reading.
        control_started_s: Wall seconds into the wait at which its control
            reader started, or ``None`` when the wait started none.
        control_heard_s: Wall seconds into the wait at which the control
            reader had a message, or ``None`` when it had none.
        control_sim_s: Simulation seconds that passed while the control
            reader ran without a message, or ``None`` when that was not read.
        control_exit: How the second reader ended without a message, or
            ``None``.
    """

    model_config = ConfigDict(extra="forbid")

    what: str
    ended: Literal["done", "limit", "simulator_stopped", "topic_readers_silent"]
    reader: str
    reading_age_s: float | None
    limit_s: float
    wall_s: float
    sim_s: float | None
    past_limit_s: float
    longest_still_s: float
    still_stretches: int
    still_sum_s: float
    stood_still_s: float | None
    control_started_s: float | None = None
    control_heard_s: float | None = None
    control_sim_s: float | None = None
    control_exit: str | None = None

    def took(self) -> str:
        """Return the wait's time as message text, with the simulation seconds when they were read."""
        if self.sim_s is None:
            return f"{self.wall_s:.0f} s"
        return f"{self.wall_s:.0f} s ({self.sim_s:.0f} s on the simulation clock)"

    def describe(self) -> str:
        """Return the record as one log line."""
        sim = "not read" if self.sim_s is None else f"{self.sim_s:.2f} s"
        age = "not read" if self.reading_age_s is None else f"{self.reading_age_s:.2f} s"
        return (
            f"Sim wait [{self.what}]: {self.ended}, wall {self.wall_s:.2f} s, sim {sim}, "
            f"limit {self.limit_s:g} s, past limit {self.past_limit_s:.2f} s, "
            f"reader {self.reader}, sample age {age}, "
            f"longest stall {self.longest_still_s:.2f} s, "
            f"stalls {self.still_stretches} ({self.still_sum_s:.2f} s)"
            f"{self._control_part()}"
        )

    def _control_part(self) -> str:
        if self.control_started_s is None:
            return ""
        if self.control_heard_s is None:
            heard = "received nothing"
        else:
            heard = f"received a message at {self.control_heard_s:.2f} s"
        return f", second subscriber started at {self.control_started_s:.2f} s, {heard}"

    def control_heard_text(self) -> str:
        """Return a sentence on when the second reader received the clock, or ``""`` when it did not."""
        if self.control_started_s is None or self.control_heard_s is None:
            return ""
        return (
            f" A second subscriber, started on {CONTROL_TOPIC} {self.control_started_s:.0f} s into "
            f"the wait, received a message {self.control_heard_s - self.control_started_s:.0f} s "
            f"later."
        )


class SimulatorStoppedError(RuntimeError):
    """The simulation clock did not advance for :data:`SIM_STOPPED_LIMIT_S` while a wait needed it to.

    Args:
        message: The error text.
        record: The record of the wait that ended, or ``None``.
    """

    def __init__(self, message: str, record: SimWaitRecord | None = None) -> None:
        super().__init__(message)
        self.record = record


class TopicReadersSilentError(RuntimeError):
    """A wait's own reader and its second reader of the clock both received nothing."""


def past_limit_s(waits: Iterable[SimWaitRecord]) -> float:
    """Return the wall seconds *waits* ran past their limits, added up."""
    return sum(wait.past_limit_s for wait in waits)


def simulator_stopped_text(record: SimWaitRecord) -> str:
    """Return the error text of a run whose simulator stalled through *record*'s wait."""
    stood = record.wall_s if record.stood_still_s is None else record.stood_still_s
    return (
        f"{SIMULATOR_STOPPED_STATUS}: the simulation clock, read from {record.reader}, did not "
        f"advance for {stood:.0f} s while the run waited for {record.what}. The run ends once "
        f"that clock has stalled for {SIM_STOPPED_LIMIT_S:.0f} s. Check what else the host "
        f"ran at that time."
    )


def topic_readers_silent_text(record: SimWaitRecord, waiting: Sequence[str] = ()) -> str:
    """Return the error text of a run whose second reader received nothing through *record*'s wait.

    Args:
        record: The wait that ended.
        waiting: What still had no message, e.g. ``["/odom"]``. Empty when
            *record*'s ``what`` names the one topic the wait read.

    Returns:
        The error text.
    """
    started = 0.0 if record.control_started_s is None else record.control_started_s
    if waiting:
        missing = f", and {', '.join(waiting)} recorded no message"
    else:
        missing = " and received nothing"
    if record.control_exit is not None:
        control = (
            f"A second subscriber, started on {CONTROL_TOPIC}, ended without a message "
            f"({record.control_exit})"
        )
    else:
        clock = (
            ""
            if record.control_sim_s is None
            else (
                f" while the simulation clock, read from {record.reader}, advanced "
                f"{record.control_sim_s:.0f} s"
            )
        )
        control = (
            f"A second subscriber, started on {CONTROL_TOPIC}, received no message in "
            f"{record.wall_s - started:.0f} s{clock}"
        )
    return (
        f"{TOPIC_READERS_SILENT_STATUS}: the run waited {started:.0f} s for {record.what}"
        f"{missing}. {control}. The run cannot distinguish a silent topic from subscribers that "
        f"receive nothing on this host, so the robot has no verdict."
    )


def _limit_passed(
    now: float, since: float, sim_now: float | None, sim_since: float | None, limit_s: float
) -> bool:
    if now - since < limit_s:
        return False
    return sim_now is None or sim_since is None or sim_now - sim_since >= limit_s


def wait_on_simulator(
    done: Callable[[], bool],
    limit_s: float,
    progress: SimProgress | None,
    *,
    what: str,
    gives_up_at_limit: bool = True,
    start_control: Callable[[], ControlReader | None] | None = None,
    pause: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> SimWaitRecord:
    """Wait until *done* holds, ending at the limit only once it has passed on both clocks.

    The wait gives up only when *limit_s* has passed on both clocks, so it
    never gives up earlier than a wall-clock wait of *limit_s*. With no
    reading of the simulation clock it follows the wall clock alone.

    Args:
        done: Returns whether what the wait is for has arrived.
        limit_s: The wait's limit in seconds.
        progress: The simulator's progress, or ``None`` when nothing reads it.
        what: What the wait is for, as its messages name it.
        gives_up_at_limit: Whether the limit ends the wait. When ``False``
            only *done* and a stopped simulator end it.
        start_control: Starts the second reader of a wait that uses a
            topic reader it started, in that reader's environment, once
            *limit_s* has passed. The limit then ends the wait only once the
            second reader has a message and *limit_s* has passed again, and
            a second reader with no message for :data:`SIM_STOPPED_LIMIT_S`
            ends it. It returns ``None`` when what is still missing needs no
            control, and the limit then ends the wait. ``None`` for a wait
            that uses no such reader.
        pause: Waits the given seconds between two reads.
        monotonic: Returns the wall clock in seconds.

    Returns:
        The wait's record. Its ``ended`` says whether *done* held, the limit
        passed, the simulator stalled for :data:`SIM_STOPPED_LIMIT_S`, or the
        second reader received nothing.
    """
    started = monotonic()
    first_sim = None if progress is None else progress.sim_now_s()
    reading_age = None if progress is None else progress.stood_still_s()
    last_sim = first_sim
    last_change = started
    stretches: list[float] = []
    stood: float | None = reading_age
    control: ControlReader | None = None
    control_started: float | None = None
    control_heard: float | None = None
    control_exit: str | None = None
    sim_at_control: float | None = None
    sim_at_heard: float | None = None
    sim_now: float | None = first_sim
    ended: Literal["done", "limit", "simulator_stopped", "topic_readers_silent"]
    try:
        while True:
            if done():
                ended = "done"
                break
            now = monotonic()
            sim_now = None if progress is None else progress.sim_now_s()
            stood = None if progress is None else progress.stood_still_s()
            if sim_now is not None and sim_now != last_sim:
                if last_sim is not None:
                    stretches.append(now - last_change)
                if first_sim is None:
                    first_sim = sim_now
                last_sim = sim_now
                last_change = now
            if stood is not None and stood >= SIM_STOPPED_LIMIT_S:
                ended = "simulator_stopped"
                break
            if gives_up_at_limit and _limit_passed(now, started, sim_now, first_sim, limit_s):
                if start_control is None:
                    ended = "limit"
                    break
                if control is None or control_started is None:
                    control = start_control()
                    if control is None:
                        ended = "limit"
                        break
                    control_started = now
                    sim_at_control = sim_now
                elif control_heard is None:
                    if control.heard():
                        control_heard = now
                        sim_at_heard = sim_now
                    else:
                        control_exit = control.exit_text()
                        if control_exit is not None or _limit_passed(
                            now, control_started, sim_now, sim_at_control, SIM_STOPPED_LIMIT_S
                        ):
                            ended = "topic_readers_silent"
                            break
                elif _limit_passed(now, control_heard, sim_now, sim_at_heard, limit_s):
                    ended = "limit"
                    break
            pause(_POLL_S)
    finally:
        if control is not None:
            control.stop()
    finished = monotonic()
    if last_sim is not None:
        stretches.append(finished - last_change)
    long_stretches = [stretch for stretch in stretches if stretch >= _STILL_STRETCH_MIN_S]
    wall_s = finished - started
    return SimWaitRecord(
        what=what,
        ended=ended,
        reader="no reading" if progress is None else progress.reader_name,
        reading_age_s=reading_age,
        limit_s=limit_s,
        wall_s=wall_s,
        sim_s=None if last_sim is None or first_sim is None else last_sim - first_sim,
        past_limit_s=max(0.0, wall_s - limit_s),
        longest_still_s=max(stretches, default=0.0),
        still_stretches=len(long_stretches),
        still_sum_s=sum(long_stretches),
        stood_still_s=stood,
        control_started_s=None if control_started is None else control_started - started,
        control_heard_s=None if control_heard is None else control_heard - started,
        control_sim_s=(
            None
            if control_heard is not None or sim_now is None or sim_at_control is None
            else sim_now - sim_at_control
        ),
        control_exit=control_exit,
    )
