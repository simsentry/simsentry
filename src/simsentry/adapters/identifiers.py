# SPDX-License-Identifier: MIT
"""Cross-engine names for the robot under test and each dynamic actor.

Single source of truth for the names both packages use to refer to
entities each engine adapter resolves to its own native handle (Gazebo
entity name, USD prim path, ...). A rename here is a
``NameError`` everywhere; without the shared constants the strings
duplicated across packages can drift silently because ``try: import``
discovery never sees argument values.
"""

from __future__ import annotations


ROBOT_POSE_KEY: str = "robot_under_test"
"""Identifier handed to the adapter to sample the robot under test."""


def actor_pose_key(index: int) -> str:
    """Return the identifier for the *index*-th dynamic actor."""
    return f"dynamic_actor_{index}"
