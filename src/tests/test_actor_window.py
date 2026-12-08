# SPDX-License-Identifier: MIT
"""Tests for the part of a run the gates judge when a moving actor reaches the robot."""

from __future__ import annotations

from simsentry.eval.actor_window import (
    before_actor_contact,
    before_instant,
    goal_withhold_reason,
    moving_actor_types,
)
from simsentry.eval.metrics import ActorContact, MetricsSnapshot, RosbagMetrics
from simsentry.scenarios.loader import ActorTrigger, DynamicActor, PathPoint, Pose

_CONTACT = ActorContact(
    actor="dynamic_actor_0",
    actor_type="human",
    bumper="left_wheel_link",
    stamp_s=72.300003771,
    collision_count=1,
)


def _snapshot(**fields: object) -> MetricsSnapshot:
    return MetricsSnapshot(
        engine="isaac",
        collision_count=9,
        speed_samples=[(72.233, 0.48), (72.267, 0.47), (72.3, 1.1), (72.333, 2.7)],
        max_speed_mps=2.7,
        speed_track=[(72.267, 1.0, 2.0, 0.0, 0.47), (72.3, 1.1, 2.0, 0.0, 1.1)],
        ground_truth_speed_track=[(72.267, 1.0, 2.0, 0.0, 0.47), (72.3, 1.2, 2.0, 0.0, 1.1)],
        goal_reached=False,
        nav_reported_status="aborted",
        end_distance_to_goal_m=8.4,
        stop_stamp_s=95.0,
        **fields,
    )


class TestBeforeActorContact:
    def test_a_run_no_moving_actor_reached_is_returned_as_it_is(self) -> None:
        snapshot = _snapshot()
        assert before_actor_contact(snapshot) is snapshot

    def test_the_count_ends_at_the_contact_and_the_samples_before_it(self) -> None:
        snapshot = _snapshot(actor_contact=_CONTACT)
        judged = before_actor_contact(snapshot)

        assert judged.collision_count == 1
        assert judged.speed_samples == [(72.233, 0.48), (72.267, 0.47)]
        assert judged.max_speed_mps == 0.48
        assert [s[0] for s in judged.speed_track] == [72.267]
        assert [s[0] for s in judged.ground_truth_speed_track] == [72.267]
        assert judged.stop_stamp_s == _CONTACT.stamp_s
        assert snapshot.collision_count == 9

    def test_the_goal_outcome_stays_as_measured(self) -> None:
        judged = before_actor_contact(_snapshot(actor_contact=_CONTACT))
        assert judged.goal_reached is False
        assert judged.nav_reported_status == "aborted"
        assert judged.end_distance_to_goal_m == 8.4

    def test_no_sample_before_the_contact_leaves_no_reading(self) -> None:
        early = _CONTACT.model_copy(update={"stamp_s": 1.0})
        judged = before_actor_contact(_snapshot(actor_contact=early))
        assert judged.max_speed_mps is None
        assert judged.ground_truth_speed_track == []

    def test_the_bag_series_are_read_on_the_simulator_clock(self) -> None:
        bag = RosbagMetrics(
            max_speed_mps=3.2,
            speed_samples=[(12.233, 0.53), (12.3, 1.1), (12.367, 3.2)],
            speed_track=[(12.233, 1.0, 2.0, 0.0, 0.53), (12.3, 1.1, 2.0, 0.0, 1.1)],
            first_stamp_s=60.0,
        )
        judged = before_actor_contact(_snapshot(actor_contact=_CONTACT, rosbag_metrics=bag))
        rb = judged.rosbag_metrics
        assert rb.speed_samples == [(12.233, 0.53)]
        assert rb.max_speed_mps == 0.53
        assert [s[0] for s in rb.speed_track] == [12.233]
        assert bag.max_speed_mps == 3.2

    def test_a_bag_without_a_reading_keeps_none(self) -> None:
        bag = RosbagMetrics(first_stamp_s=60.0)
        judged = before_actor_contact(_snapshot(actor_contact=_CONTACT, rosbag_metrics=bag))
        assert judged.rosbag_metrics.max_speed_mps is None


def test_only_moving_actors_are_named_by_their_index() -> None:
    start = Pose(x=0.0, y=0.0, yaw=0.0)
    actors = [
        DynamicActor(type="forklift", behavior="stationary", start=start),
        DynamicActor(type="human", behavior="traverse", start=start, speed_mps=1.0, distance_m=4.0),
        DynamicActor(
            type="robot",
            behavior="traverse_with_pause",
            start=start,
            speed_mps=0.5,
            enter_m=2.0,
            hold_s=3.0,
        ),
        DynamicActor(
            type="robot",
            behavior="hold_and_clear",
            start=start,
            speed_mps=0.5,
            enter_m=2.0,
            hold_s=45.0,
            stop_lead_s=2.0,
            clear_path=[PathPoint(x=4.0, y=2.0)],
            trigger=ActorTrigger(x=-2.0, y=0.0, radius_m=1.0),
        ),
    ]
    assert moving_actor_types(actors) == {"dynamic_actor_1": "human", "dynamic_actor_2": "robot"}


def test_the_goal_reason_names_the_actor_and_the_instant() -> None:
    assert goal_withhold_reason(_CONTACT) == (
        "dynamic_actor_0 (human) came into contact with the robot at t=72.3 s, and a moving "
        "actor keeps to its path whatever the robot does"
    )


class TestBeforeInstant:
    def test_the_count_and_the_samples_end_at_the_instant(self) -> None:
        snapshot = _snapshot(
            collision_stamps=[60.0, 72.25, None, 80.0, 81.0, 82.0, 83.0, 84.0, 85.0]
        )
        judged = before_instant(snapshot, 72.3)

        assert judged.collision_count == 3
        assert judged.speed_samples == [(72.233, 0.48), (72.267, 0.47)]
        assert judged.max_speed_mps == 0.48
        assert [s[0] for s in judged.ground_truth_speed_track] == [72.267]
        assert judged.stop_stamp_s == 72.3
        assert snapshot.collision_count == 9

    def test_a_contact_after_the_instant_is_left_out(self) -> None:
        judged = before_instant(_snapshot(actor_contact=_CONTACT), 70.0)
        assert judged.actor_contact is None

    def test_a_contact_before_the_instant_stays(self) -> None:
        judged = before_instant(_snapshot(actor_contact=_CONTACT), 80.0)
        assert judged.actor_contact == _CONTACT

    def test_the_bag_series_end_at_the_instant(self) -> None:
        bag = RosbagMetrics(
            max_speed_mps=2.0,
            speed_samples=[(0.1, 0.4), (0.4, 2.0)],
            first_stamp_s=72.0,
        )
        judged = before_instant(_snapshot(rosbag_metrics=bag), 72.3)
        assert judged.rosbag_metrics is not None
        assert judged.rosbag_metrics.max_speed_mps == 0.4
