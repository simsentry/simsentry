# SPDX-License-Identifier: MIT
"""Cross-engine identifier contract tests.

The shared identifiers are the single source of truth for the names
both packages give the robot under test and each dynamic actor.
Both engine adapters and the Gazebo spawn entity name read from this
module, so a change here is a contract break. Tests pin the literal
values so a careless rename surfaces here instead of as a silent
ground-truth gap on the next run.
"""

from __future__ import annotations

from simsentry.adapters.identifiers import ROBOT_POSE_KEY, actor_pose_key


class TestIdentifiers:
    def test_robot_pose_key_literal(self) -> None:
        assert ROBOT_POSE_KEY == "robot_under_test"

    def test_actor_pose_key_literal(self) -> None:
        assert actor_pose_key(0) == "dynamic_actor_0"
        assert actor_pose_key(7) == "dynamic_actor_7"

    def test_actor_pose_key_distinct_per_index(self) -> None:
        keys = {actor_pose_key(i) for i in range(5)}
        assert len(keys) == 5
