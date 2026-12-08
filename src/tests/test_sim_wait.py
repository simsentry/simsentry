# SPDX-License-Identifier: MIT
"""Tests for waits that follow the simulator's clock."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from simsentry.adapters.sim_wait import (
    SIM_STOPPED_LIMIT_S,
    SIMULATOR_STOPPED_STATUS,
    SimWaitRecord,
    past_limit_s,
    simulator_stopped_text,
    topic_readers_silent_text,
    wait_on_simulator,
)


class _Clock:
    """A wall clock the test moves, with a simulator whose clock follows a rule."""

    def __init__(self, sim_at: Callable[[float], float | None] | None = None) -> None:
        self.now = 1000.0
        self._started = self.now
        self._sim_at = sim_at
        self._last_sim: float | None = None
        self._last_change = self.now
        self.reader_name = "a test clock"

    @property
    def elapsed(self) -> float:
        return self.now - self._started

    def monotonic(self) -> float:
        return self.now

    def pause(self, seconds: float) -> None:
        self.now += seconds

    def sim_now_s(self) -> float | None:
        if self._sim_at is None:
            return None
        sim = self._sim_at(self.elapsed)
        if sim is not None and sim != self._last_sim:
            self._last_sim = sim
            self._last_change = self.now
        return sim

    def stood_still_s(self) -> float | None:
        if self.sim_now_s() is None:
            return None
        return self.now - self._last_change


def _wait(
    clock: _Clock,
    done: Callable[[], bool],
    limit_s: float,
    *,
    reads_sim: bool = True,
    gives_up_at_limit: bool = True,
) -> SimWaitRecord:
    return wait_on_simulator(
        done,
        limit_s,
        clock if reads_sim else None,
        what="a test message",
        gives_up_at_limit=gives_up_at_limit,
        pause=clock.pause,
        monotonic=clock.monotonic,
    )


def _stops_between(start_s: float, end_s: float) -> Callable[[float], float]:
    """Return a simulator that runs at real time and stands still from *start_s* to *end_s*."""

    def sim_at(elapsed: float) -> float:
        if elapsed <= start_s:
            return elapsed
        if elapsed <= end_s:
            return start_s
        return elapsed - (end_s - start_s)

    return sim_at


class TestWaitOnSimulator:
    def test_a_wait_whose_message_is_there_ends_at_once(self) -> None:
        clock = _Clock(lambda elapsed: elapsed)
        record = _wait(clock, lambda: True, 20.0)
        assert record.ended == "done"
        assert record.wall_s == 0.0
        assert record.past_limit_s == 0.0
        assert record.reader == "a test clock"

    def test_without_a_reading_the_wait_gives_up_at_its_wall_limit(self) -> None:
        clock = _Clock()
        record = _wait(clock, lambda: False, 20.0, reads_sim=False)
        assert record.ended == "limit"
        assert record.wall_s == pytest.approx(20.0, abs=0.1)
        assert record.sim_s is None
        assert record.reader == "no reading"

    def test_on_a_running_simulator_the_wait_gives_up_at_its_limit(self) -> None:
        clock = _Clock(lambda elapsed: elapsed)
        record = _wait(clock, lambda: False, 20.0)
        assert record.ended == "limit"
        assert record.wall_s == pytest.approx(20.0, abs=0.1)
        assert record.past_limit_s == pytest.approx(0.0, abs=0.1)
        assert record.still_stretches == 0

    def test_a_stop_inside_the_wait_costs_it_no_time(self) -> None:
        clock = _Clock(_stops_between(5.0, 35.0))
        record = _wait(clock, lambda: clock.elapsed >= 40.0, 20.0)
        assert record.ended == "done"
        assert record.wall_s == pytest.approx(40.0, abs=0.1)
        assert record.sim_s == pytest.approx(10.0, abs=0.1)
        assert record.past_limit_s == pytest.approx(20.0, abs=0.1)
        assert record.longest_still_s == pytest.approx(30.0, abs=0.2)
        assert record.still_stretches == 1
        assert record.still_sum_s == pytest.approx(30.0, abs=0.2)

    def test_a_stopped_simulator_does_not_let_the_limit_end_the_wait(self) -> None:
        clock = _Clock(_stops_between(5.0, 35.0))
        record = _wait(clock, lambda: False, 20.0)
        assert record.ended == "limit"
        assert record.wall_s == pytest.approx(50.0, abs=0.1)
        assert record.sim_s == pytest.approx(20.0, abs=0.1)

    def test_a_slow_simulator_gets_the_limit_in_simulation_seconds(self) -> None:
        clock = _Clock(lambda elapsed: elapsed / 3.0)
        record = _wait(clock, lambda: False, 20.0)
        assert record.ended == "limit"
        assert record.wall_s == pytest.approx(60.0, abs=0.2)
        assert record.past_limit_s == pytest.approx(40.0, abs=0.2)

    def test_a_clock_that_jumps_ahead_never_ends_the_wait_before_the_wall_limit(self) -> None:
        clock = _Clock(lambda elapsed: elapsed if elapsed < 1.0 else elapsed + 500.0)
        record = _wait(clock, lambda: False, 20.0)
        assert record.ended == "limit"
        assert record.wall_s >= 20.0

    def test_a_simulator_that_stands_still_for_the_limit_ends_the_wait(self) -> None:
        clock = _Clock(lambda elapsed: min(elapsed, 3.0))
        record = _wait(clock, lambda: False, 20.0)
        assert record.ended == "simulator_stopped"
        assert record.wall_s == pytest.approx(3.0 + SIM_STOPPED_LIMIT_S, abs=0.2)
        assert record.stood_still_s == pytest.approx(SIM_STOPPED_LIMIT_S, abs=0.2)

    def test_time_stood_still_before_the_wait_counts_toward_the_stopped_end(self) -> None:
        clock = _Clock(lambda elapsed: 7.0)
        clock.sim_now_s()
        clock.pause(100.0)
        record = _wait(clock, lambda: False, 10.0)
        assert record.ended == "simulator_stopped"
        assert record.reading_age_s == pytest.approx(100.0, abs=0.1)
        assert record.wall_s == pytest.approx(20.0, abs=0.2)

    def test_a_reading_lost_inside_the_wait_leaves_the_wall_limit(self) -> None:
        clock = _Clock(lambda elapsed: 2.0 if elapsed < 5.0 else None)
        record = _wait(clock, lambda: False, 20.0)
        assert record.ended == "limit"
        assert record.wall_s == pytest.approx(20.0, abs=0.1)

    def test_a_wait_that_does_not_give_up_runs_until_its_message_arrives(self) -> None:
        clock = _Clock(lambda elapsed: elapsed)
        record = _wait(clock, lambda: clock.elapsed >= 45.0, 10.0, gives_up_at_limit=False)
        assert record.ended == "done"
        assert record.past_limit_s == pytest.approx(35.0, abs=0.1)

    def test_a_wait_that_does_not_give_up_still_ends_on_a_stopped_simulator(self) -> None:
        clock = _Clock(lambda elapsed: 0.5)
        record = _wait(clock, lambda: False, 10.0, gives_up_at_limit=False)
        assert record.ended == "simulator_stopped"


class TestSimWaitText:
    def _record(self, **changes: object) -> SimWaitRecord:
        fields: dict[str, object] = {
            "what": "a message on /odom",
            "ended": "limit",
            "reader": "its step loop",
            "reading_age_s": 0.03,
            "limit_s": 10.0,
            "wall_s": 41.2,
            "sim_s": 10.0,
            "past_limit_s": 31.2,
            "longest_still_s": 31.0,
            "still_stretches": 1,
            "still_sum_s": 31.0,
            "stood_still_s": 0.02,
        }
        fields.update(changes)
        return SimWaitRecord.model_validate(fields)

    def test_the_log_line_holds_every_number(self) -> None:
        assert self._record().describe() == (
            "Sim wait [a message on /odom]: limit, wall 41.20 s, sim 10.00 s, limit 10 s, "
            "past limit 31.20 s, reader its step loop, sample age 0.03 s, "
            "longest stall 31.00 s, stalls 1 (31.00 s)"
        )

    def test_the_log_line_says_when_the_clock_was_not_read(self) -> None:
        line = self._record(sim_s=None, reading_age_s=None, reader="no reading").describe()
        assert "sim not read" in line
        assert "sample age not read" in line

    def test_the_time_names_the_simulation_seconds_when_they_were_read(self) -> None:
        assert self._record().took() == "41 s (10 s on the simulation clock)"
        assert self._record(sim_s=None).took() == "41 s"

    def test_the_stopped_text_names_the_reader_the_time_and_the_wait(self) -> None:
        text = simulator_stopped_text(
            self._record(ended="simulator_stopped", stood_still_s=120.4, reader="/clock")
        )
        assert text == (
            f"{SIMULATOR_STOPPED_STATUS}: the simulation clock, read from /clock, did not advance "
            "for 120 s while the run waited for a message on /odom. The run ends once that clock "
            "has stalled for 120 s. Check what else the host ran at that time."
        )

    def test_the_time_past_the_limits_adds_up(self) -> None:
        waits = [self._record(), self._record(past_limit_s=0.0), self._record(past_limit_s=2.5)]
        assert past_limit_s(waits) == pytest.approx(33.7)


class _Control:
    """A second reader that has a message from *heard_at_s* on the test's wall clock, or never."""

    def __init__(
        self, clock: _Clock, heard_at_s: float | None = None, exit_text: str | None = None
    ) -> None:
        self._clock = clock
        self._heard_at_s = heard_at_s
        self._exit_text = exit_text
        self.started_at: list[float] = []
        self.stops = 0

    def start(self) -> "_Control":
        self.started_at.append(self._clock.elapsed)
        return self

    def heard(self) -> bool:
        return self._heard_at_s is not None and self._clock.elapsed >= self._heard_at_s

    def exit_text(self) -> str | None:
        return self._exit_text

    def stop(self) -> None:
        self.stops += 1


def _wait_with_control(
    clock: _Clock, control: _Control, done: Callable[[], bool], limit_s: float = 10.0
) -> SimWaitRecord:
    return wait_on_simulator(
        done,
        limit_s,
        clock,
        what="a message on /odom",
        start_control=control.start,
        pause=clock.pause,
        monotonic=clock.monotonic,
    )


class TestControlReader:
    def test_a_wait_that_ends_before_its_limit_starts_no_control_reader(self) -> None:
        clock = _Clock(lambda elapsed: elapsed)
        control = _Control(clock)
        record = _wait_with_control(clock, control, lambda: clock.elapsed >= 9.0)
        assert record.ended == "done"
        assert control.started_at == []
        assert record.control_started_s is None
        assert "second subscriber" not in record.describe()

    def test_a_stopped_simulator_ends_the_wait_without_a_control_reader(self) -> None:
        clock = _Clock(lambda elapsed: 0.0)
        control = _Control(clock)
        record = _wait_with_control(clock, control, lambda: False)
        assert record.ended == "simulator_stopped"
        assert control.started_at == []

    def test_the_control_reader_starts_when_the_limit_has_passed_on_both_clocks(self) -> None:
        clock = _Clock(_stops_between(2.0, 8.0))
        control = _Control(clock, heard_at_s=0.0)
        _wait_with_control(clock, control, lambda: False)
        assert control.started_at == [pytest.approx(16.0, abs=0.1)]

    def test_a_silent_topic_ends_at_the_limit_counted_from_the_control_readers_message(
        self,
    ) -> None:
        clock = _Clock(lambda elapsed: elapsed)
        control = _Control(clock, heard_at_s=12.0)
        record = _wait_with_control(clock, control, lambda: False)
        assert record.ended == "limit"
        assert record.wall_s == pytest.approx(22.0, abs=0.2)
        assert record.control_started_s == pytest.approx(10.0, abs=0.1)
        assert record.control_heard_s == pytest.approx(12.0, abs=0.1)
        assert control.stops == 1
        assert record.describe().endswith(
            ", second subscriber started at 10.05 s, received a message at 12.05 s"
        )

    def test_the_limit_after_the_control_readers_message_counts_on_both_clocks(self) -> None:
        clock = _Clock(_stops_between(13.0, 43.0))
        control = _Control(clock, heard_at_s=12.0)
        record = _wait_with_control(clock, control, lambda: False)
        assert record.ended == "limit"
        assert record.wall_s == pytest.approx(52.0, abs=0.2)

    def test_readers_released_after_the_limit_end_the_wait_with_their_message(self) -> None:
        clock = _Clock(lambda elapsed: elapsed)
        control = _Control(clock, heard_at_s=26.0)
        record = _wait_with_control(clock, control, lambda: clock.elapsed >= 28.7)
        assert record.ended == "done"
        assert record.wall_s == pytest.approx(28.7, abs=0.1)
        assert record.control_heard_s == pytest.approx(26.0, abs=0.1)
        assert control.stops == 1

    def test_a_reader_whose_message_comes_before_the_control_readers_ends_the_wait(self) -> None:
        clock = _Clock(lambda elapsed: elapsed)
        control = _Control(clock)
        record = _wait_with_control(clock, control, lambda: clock.elapsed >= 27.0)
        assert record.ended == "done"
        assert record.control_started_s == pytest.approx(10.0, abs=0.1)
        assert record.control_heard_s is None
        assert control.stops == 1

    def test_a_control_reader_that_hears_nothing_ends_the_wait_as_the_readers(self) -> None:
        clock = _Clock(lambda elapsed: elapsed)
        control = _Control(clock)
        record = _wait_with_control(clock, control, lambda: False)
        assert record.ended == "topic_readers_silent"
        assert record.wall_s == pytest.approx(10.0 + SIM_STOPPED_LIMIT_S, abs=0.2)
        assert record.control_sim_s == pytest.approx(SIM_STOPPED_LIMIT_S, abs=0.2)
        assert control.stops == 1
        assert record.describe().endswith(
            ", second subscriber started at 10.05 s, received nothing"
        )

    def test_a_slow_simulator_gives_the_control_reader_its_time_in_simulation_seconds(
        self,
    ) -> None:
        clock = _Clock(lambda elapsed: elapsed / 2.0)
        control = _Control(clock)
        record = _wait_with_control(clock, control, lambda: False)
        assert record.ended == "topic_readers_silent"
        assert record.wall_s == pytest.approx(20.0 + 2.0 * SIM_STOPPED_LIMIT_S, abs=0.3)

    def test_a_simulator_that_stops_under_the_control_reader_ends_the_wait_as_stopped(
        self,
    ) -> None:
        clock = _Clock(_stops_between(15.0, 1000.0))
        control = _Control(clock)
        record = _wait_with_control(clock, control, lambda: False)
        assert record.ended == "simulator_stopped"
        assert control.stops == 1

    def test_a_control_reader_that_exits_ends_the_wait_as_the_readers(self) -> None:
        clock = _Clock(lambda elapsed: elapsed)
        control = _Control(clock, exit_text="the /clock subscriber exited with code 1")
        record = _wait_with_control(clock, control, lambda: False)
        assert record.ended == "topic_readers_silent"
        assert record.wall_s == pytest.approx(10.0, abs=0.2)
        assert record.control_exit == "the /clock subscriber exited with code 1"

    def test_a_wait_that_needs_no_control_reader_ends_at_its_limit(self) -> None:
        clock = _Clock(lambda elapsed: elapsed)
        record = wait_on_simulator(
            lambda: False,
            10.0,
            clock,
            what="a message on /scan",
            start_control=lambda: None,
            pause=clock.pause,
            monotonic=clock.monotonic,
        )
        assert record.ended == "limit"
        assert record.wall_s == pytest.approx(10.0, abs=0.1)
        assert record.control_started_s is None

    def test_a_control_reader_is_stopped_when_the_wait_raises(self) -> None:
        clock = _Clock(lambda elapsed: elapsed)
        control = _Control(clock)

        def done() -> bool:
            if control.started_at and clock.elapsed >= 12.0:
                raise KeyboardInterrupt
            return False

        with pytest.raises(KeyboardInterrupt):
            _wait_with_control(clock, control, done)
        assert control.stops == 1

    def test_the_text_of_a_heard_control_reader_says_when(self) -> None:
        clock = _Clock(lambda elapsed: elapsed)
        record = _wait_with_control(clock, _Control(clock, heard_at_s=12.0), lambda: False)
        assert record.control_heard_text() == (
            " A second subscriber, started on /clock 10 s into the wait, received a message 2 s later."
        )

    def test_a_wait_without_a_control_reader_has_no_such_text(self) -> None:
        clock = _Clock(lambda elapsed: elapsed)
        assert _wait(clock, lambda: False, 10.0).control_heard_text() == ""

    def test_the_readers_text_names_both_readers_and_the_clock(self) -> None:
        clock = _Clock(lambda elapsed: elapsed)
        record = _wait_with_control(clock, _Control(clock), lambda: False)
        assert topic_readers_silent_text(record) == (
            "topic_readers_silent: the run waited 10 s for a message on /odom and received "
            "nothing. A second subscriber, started on /clock, received no message in 120 s while the "
            "simulation clock, read from a test clock, advanced 120 s. The run cannot distinguish "
            "a silent topic from subscribers that receive nothing on this host, so the robot has "
            "no verdict."
        )

    def test_the_readers_text_names_the_streams_that_had_no_message(self) -> None:
        clock = _Clock(lambda elapsed: elapsed)
        record = _wait_with_control(clock, _Control(clock), lambda: False).model_copy(
            update={"what": "the topic streams' first messages and a moving clock"}
        )
        assert topic_readers_silent_text(record, ["/odom", "/scan"]).startswith(
            "topic_readers_silent: the run waited 10 s for the topic streams' first messages "
            "and a moving clock, and /odom, /scan recorded no message. A second subscriber, "
            "started on /clock, received no message in 120 s"
        )

    def test_the_readers_text_quotes_a_control_reader_that_exited(self) -> None:
        clock = _Clock(lambda elapsed: elapsed)
        control = _Control(clock, exit_text="the /clock subscriber exited with code 1")
        text = topic_readers_silent_text(_wait_with_control(clock, control, lambda: False))
        assert (
            "A second subscriber, started on /clock, ended without a message (the /clock subscriber "
            "exited with code 1)." in text
        )
