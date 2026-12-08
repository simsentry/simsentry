# SPDX-License-Identifier: MIT
"""Tests for the per-actor release records the reports read."""

import json
from pathlib import Path

import pytest

from simsentry.eval.actors import (
    ACTOR_POSITIONS_NAME,
    ActorRelease,
    actor_releases,
    read_cleared_area_holds,
    read_lane_entry_holds,
    read_trigger_records,
)
from simsentry.scenarios.loader import ActorTrigger, DynamicActor, Pose

_TRACK = [
    (1.0, -4.0, 2.0, 0.0, 0.2),
    (2.0, -2.0, 2.4, 0.0, 0.2),
    (3.0, 0.0, 3.1, 0.0, 0.2),
]


def _triggered_actor(x: float, y: float, radius_m: float = 1.5) -> DynamicActor:
    return DynamicActor(
        type="forklift",
        behavior="traverse",
        speed_mps=0.4,
        distance_m=4.0,
        start=Pose(x=0.0, y=2.0, yaw=0.0),
        trigger=ActorTrigger(x=x, y=y, radius_m=radius_m),
    )


class TestReadTriggerRecords:
    def test_missing_log_reads_as_no_evidence(self, tmp_path: Path) -> None:
        assert read_trigger_records(tmp_path) is None

    def test_unreadable_log_reads_as_no_evidence(self, tmp_path: Path) -> None:
        (tmp_path / ACTOR_POSITIONS_NAME).write_text("{not json", encoding="utf-8")
        assert read_trigger_records(tmp_path) is None

    def test_log_without_triggers_reads_as_an_empty_map(self, tmp_path: Path) -> None:
        (tmp_path / ACTOR_POSITIONS_NAME).write_text(
            json.dumps({"dynamic_actor_0": [[0.0, 1.0, 2.0, 0.0]]}), encoding="utf-8"
        )
        assert read_trigger_records(tmp_path) == {}

    def test_records_are_read_by_actor_name(self, tmp_path: Path) -> None:
        (tmp_path / ACTOR_POSITIONS_NAME).write_text(
            json.dumps(
                {
                    "dynamic_actor_0": [],
                    "triggers": {
                        "dynamic_actor_0": {"t_s": 27.3, "robot_distance_m": 1.21},
                        "dynamic_actor_1": None,
                    },
                }
            ),
            encoding="utf-8",
        )
        records = read_trigger_records(tmp_path)
        assert records["dynamic_actor_0"] == {"t_s": 27.3, "robot_distance_m": 1.21}
        assert records["dynamic_actor_1"] is None


class TestActorReleases:
    def test_no_driver_records_means_no_release_records(self) -> None:
        assert actor_releases([_triggered_actor(-3.0, 2.0)], None, _TRACK) == []

    def test_a_fired_trigger_is_released_with_its_time(self) -> None:
        (release,) = actor_releases(
            [_triggered_actor(-3.0, 2.0)],
            {"dynamic_actor_0": {"t_s": 12.5, "robot_distance_m": 0.9}},
            _TRACK,
        )
        assert release.released is True
        assert release.released_at_s == 12.5
        assert release.name == "dynamic_actor_0"
        assert release.actor_type == "forklift"

    def test_a_lead_release_carries_its_rule_speed_and_time_ahead(self) -> None:
        (release,) = actor_releases(
            [_triggered_actor(-3.0, 2.0)],
            {
                "dynamic_actor_0": {
                    "t_s": 8.1,
                    "robot_distance_m": 3.4,
                    "release": "lead",
                    "robot_speed_mps": 0.5,
                    "time_ahead_s": 1.98,
                }
            },
            _TRACK,
        )
        assert release.released is True
        assert release.release == "lead"
        assert release.robot_speed_mps == 0.5
        assert release.time_ahead_s == 1.98

    def test_a_record_without_a_rule_leaves_the_rule_unknown(self) -> None:
        (release,) = actor_releases(
            [_triggered_actor(-3.0, 2.0)],
            {"dynamic_actor_0": {"t_s": 12.5, "robot_distance_m": 0.9}},
            _TRACK,
        )
        assert release.release is None
        assert release.robot_speed_mps is None
        assert release.time_ahead_s is None

    def test_an_unfired_trigger_carries_the_closest_distance_to_its_center(self) -> None:
        (release,) = actor_releases(
            [_triggered_actor(-0.08, 2.05)], {"dynamic_actor_0": None}, _TRACK
        )
        assert release.released is False
        assert release.released_at_s is None
        assert release.closest_to_trigger_center_m == pytest.approx(1.053, abs=1e-3)
        assert release.trigger.radius_m == 1.5

    def test_an_actor_without_a_trigger_is_always_released(self) -> None:
        parked = DynamicActor(
            type="human", behavior="stationary", start=Pose(x=1.0, y=0.0, yaw=0.0)
        )
        (release,) = actor_releases([parked], {}, _TRACK)
        assert release.released is True
        assert release.trigger is None
        assert release.closest_to_trigger_center_m is None

    def test_without_a_track_the_distance_is_unknown(self) -> None:
        (release,) = actor_releases([_triggered_actor(-3.0, 2.0)], {"dynamic_actor_0": None}, [])
        assert release.released is False
        assert release.closest_to_trigger_center_m is None

    def test_records_follow_the_seed_order(self) -> None:
        releases = actor_releases(
            [_triggered_actor(-3.0, 2.0), _triggered_actor(4.0, 2.0)],
            {"dynamic_actor_0": {"t_s": 1.0, "robot_distance_m": 0.1}, "dynamic_actor_1": None},
            _TRACK,
        )
        assert [r.name for r in releases] == ["dynamic_actor_0", "dynamic_actor_1"]
        assert [r.released for r in releases] == [True, False]


class TestDescribe:
    def test_the_line_names_the_area_and_the_distance_to_its_center(self) -> None:
        release = ActorRelease(
            name="dynamic_actor_0",
            actor_type="forklift",
            released=False,
            trigger=ActorTrigger(x=-0.08, y=2.05, radius_m=1.5),
            closest_to_trigger_center_m=1.6312,
        )
        assert release.describe() == (
            "dynamic_actor_0 (forklift) was never released: its trigger area is at "
            "(-0.08, 2.05), radius 1.50 m, and the robot came no closer than 1.63 m to its center"
        )

    def test_without_a_track_the_line_says_so(self) -> None:
        release = ActorRelease(
            name="dynamic_actor_1",
            actor_type="human",
            released=False,
            trigger=ActorTrigger(x=3.82, y=2.05, radius_m=1.5),
        )
        assert release.describe().endswith("the run recorded no track to measure against")


class TestSpeedBand:
    @staticmethod
    def _release(speed: float | None, speed_range: tuple | None) -> ActorRelease:
        return ActorRelease(
            name="dynamic_actor_1",
            actor_type="human",
            released=True,
            released_at_s=9.4,
            trigger=ActorTrigger(x=3.82, y=2.05, radius_m=1.5),
            release="area",
            robot_speed_mps=speed,
            presented_speeds_mps=speed_range,
        )

    def test_the_band_is_carried_by_actor_index(self) -> None:
        (release,) = actor_releases(
            [_triggered_actor(-3.0, 2.0)],
            {"dynamic_actor_0": {"t_s": 8.1, "robot_distance_m": 1.4, "robot_speed_mps": 0.5}},
            _TRACK,
            {0: ((0.29, 0.32),)},
        )
        assert release.presented_speeds_mps == ((0.29, 0.32),)

    def test_without_bands_the_band_is_unknown(self) -> None:
        (release,) = actor_releases(
            [_triggered_actor(-3.0, 2.0)],
            {"dynamic_actor_0": {"t_s": 8.1, "robot_distance_m": 1.4}},
            _TRACK,
        )
        assert release.presented_speeds_mps is None

    def test_a_speed_inside_the_band_carries_no_line(self) -> None:
        assert self._release(0.3, ((0.29, 0.32),)).describe_speed_range() is None

    def test_a_speed_outside_the_band_is_named_with_the_band(self) -> None:
        assert self._release(0.5, ((0.29, 0.32),)).describe_speed_range() == (
            "dynamic_actor_1 (human) was released with the robot at 0.50 m/s, and its "
            "encounter is presented at 0.29-0.32 m/s: the robot may not have met it as the "
            "seed describes"
        )

    def test_an_empty_band_reads_no_speed(self) -> None:
        assert "presented at no speed:" in self._release(0.26, ()).describe_speed_range()

    def test_a_robot_at_rest_carries_no_line(self) -> None:
        assert self._release(0.01, ((0.29, 0.32),)).describe_speed_range() is None

    @pytest.mark.parametrize(("speed", "speed_range"), [(None, ((0.29, 0.32),)), (0.5, None)])
    def test_an_unknown_speed_or_band_carries_no_line(self, speed, speed_range) -> None:
        assert self._release(speed, speed_range).describe_speed_range() is None

    def test_an_unreleased_actor_carries_no_band_line(self) -> None:
        release = self._release(0.5, ((0.29, 0.32),)).model_copy(update={"released": False})
        assert release.describe_speed_range() is None


class TestPlacedStop:
    """A stop the driver placed from the robot's own line is carried, and a held one is named."""

    @staticmethod
    def _release(record: dict) -> ActorRelease:
        actor = _triggered_actor(10.0, 2.0)
        return actor_releases([actor], {"dynamic_actor_0": record}, _TRACK)[0]

    def test_the_line_and_the_shift_are_carried(self) -> None:
        release = self._release(
            {"t_s": 3.0, "robot_distance_m": 1.0, "line_shift_m": -0.15, "stop_shift_m": -0.15}
        )
        assert (release.line_shift_m, release.stop_shift_m, release.stop_clamp) == (
            -0.15,
            -0.15,
            None,
        )
        assert release.describe_stop_clamp() is None

    def test_a_record_without_a_placed_stop_carries_none(self) -> None:
        release = self._release({"t_s": 3.0, "robot_distance_m": 1.0})
        assert (release.line_shift_m, release.stop_shift_m, release.stop_clamp) == (
            None,
            None,
            None,
        )
        assert release.describe_stop_clamp() is None

    def test_a_held_stop_is_named_with_its_bound(self) -> None:
        release = self._release(
            {
                "t_s": 3.0,
                "robot_distance_m": 1.0,
                "line_shift_m": -0.3,
                "stop_shift_m": -0.2,
                "stop_clamp": "end",
            }
        )
        assert release.describe_stop_clamp() == (
            "dynamic_actor_0 (forklift) is 0.20 m along its track from its authored place, "
            "where the robot's own line met its track 0.30 m short of the route's crossing: "
            "the stop was clamped at the end of its walk"
        )

    def test_a_stop_that_did_not_move_says_so(self) -> None:
        release = self._release(
            {
                "t_s": 3.0,
                "robot_distance_m": 1.0,
                "line_shift_m": 0.24,
                "stop_shift_m": 0.0,
                "stop_clamp": "near_side",
            }
        )
        assert release.describe_stop_clamp() == (
            "dynamic_actor_0 (forklift) is at its authored place, where the robot's own line "
            "met its track 0.24 m past the route's crossing: the stop was clamped at the least "
            "width kept on the side it came from"
        )


class TestLaneEntryHold:
    """An actor that waited short of the robot's lane is read from the log and named."""

    def test_holds_are_read_from_the_log(self, tmp_path: Path) -> None:
        log = {"dynamic_actor_0": [], "lane_entry_holds": {"dynamic_actor_0": 1.4}}
        (tmp_path / ACTOR_POSITIONS_NAME).write_text(json.dumps(log), encoding="utf-8")
        assert read_lane_entry_holds(tmp_path) == {"dynamic_actor_0": 1.4}

    def test_no_log_or_no_wait_reads_empty(self, tmp_path: Path) -> None:
        assert read_lane_entry_holds(tmp_path) == {}
        (tmp_path / ACTOR_POSITIONS_NAME).write_text('{"dynamic_actor_0": []}', encoding="utf-8")
        assert read_lane_entry_holds(tmp_path) == {}

    def test_the_wait_is_carried_and_named(self) -> None:
        (release,) = actor_releases(
            [_triggered_actor(-3.0, 2.0)],
            {"dynamic_actor_0": {"t_s": 8.1, "robot_distance_m": 1.4}},
            _TRACK,
            entry_holds={"dynamic_actor_0": 1.4},
        )
        assert release.entry_held_s == 1.4
        assert release.describe_entry_hold() == (
            "dynamic_actor_0 (forklift) stopped for 1.4 s before the robot's lane, because "
            "the robot was within its stopping time or on the actor's track"
        )

    def test_an_actor_that_never_waited_carries_no_line(self) -> None:
        (release,) = actor_releases(
            [_triggered_actor(-3.0, 2.0)],
            {"dynamic_actor_0": {"t_s": 8.1, "robot_distance_m": 1.4}},
            _TRACK,
        )
        assert release.entry_held_s is None
        assert release.describe_entry_hold() is None


class TestClearedAreaHold:
    """An actor the robot's cleared area held is read from the log and named separately from the wait at the robot's lane."""

    def test_holds_are_read_from_the_log(self, tmp_path: Path) -> None:
        log = {"dynamic_actor_0": [], "cleared_area_holds": {"dynamic_actor_0": 0.3}}
        (tmp_path / ACTOR_POSITIONS_NAME).write_text(json.dumps(log), encoding="utf-8")
        assert read_cleared_area_holds(tmp_path) == {"dynamic_actor_0": 0.3}
        assert read_lane_entry_holds(tmp_path) == {}

    def test_no_log_or_no_wait_reads_empty(self, tmp_path: Path) -> None:
        assert read_cleared_area_holds(tmp_path) == {}
        (tmp_path / ACTOR_POSITIONS_NAME).write_text('{"dynamic_actor_0": []}', encoding="utf-8")
        assert read_cleared_area_holds(tmp_path) == {}

    def test_the_wait_is_carried_and_named_without_a_lane_line(self) -> None:
        (release,) = actor_releases(
            [_triggered_actor(-3.0, 2.0)],
            {"dynamic_actor_0": {"t_s": 8.1, "robot_distance_m": 1.4}},
            _TRACK,
            cleared_area_holds={"dynamic_actor_0": 1.6},
        )
        assert release.cleared_area_held_s == 1.6
        assert release.describe_cleared_area_hold() == (
            "dynamic_actor_0 (forklift) waited 1.6 s, because its next step would have ended "
            "inside the robot's cleared area and deeper in it than before the step"
        )
        assert release.describe_entry_hold() is None

    def test_both_waits_get_their_own_line(self) -> None:
        (release,) = actor_releases(
            [_triggered_actor(-3.0, 2.0)],
            {"dynamic_actor_0": {"t_s": 8.1, "robot_distance_m": 1.4}},
            _TRACK,
            entry_holds={"dynamic_actor_0": 4.9},
            cleared_area_holds={"dynamic_actor_0": 0.3},
        )
        assert release.describe_entry_hold().startswith(
            "dynamic_actor_0 (forklift) stopped for 4.9 s"
        )
        assert release.describe_cleared_area_hold().startswith(
            "dynamic_actor_0 (forklift) waited 0.3 s"
        )

    def test_an_actor_without_a_trigger_carries_the_wait(self) -> None:
        actor = _triggered_actor(-3.0, 2.0).model_copy(update={"trigger": None})
        (release,) = actor_releases(
            [actor], {}, _TRACK, cleared_area_holds={"dynamic_actor_0": 1.6}
        )
        assert release.cleared_area_held_s == 1.6
