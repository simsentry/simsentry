# SPDX-License-Identifier: MIT
"""Tests for the words that name where a top speed came from."""

from __future__ import annotations

import pytest

from simsentry.top_speed import (
    TOP_SPEED_SOURCE_CONFIG,
    TOP_SPEED_SOURCE_ISAAC_BAKE,
    TOP_SPEED_SOURCE_NAV2_PARAMS,
    TOP_SPEED_SOURCE_PROFILE,
    top_speed_source_text,
)


@pytest.mark.parametrize(
    ("source", "text"),
    [
        (TOP_SPEED_SOURCE_CONFIG, "robot.top_speed_mps in simsentry.yaml"),
        (TOP_SPEED_SOURCE_NAV2_PARAMS, "the controller's speed limit in the Nav2 parameters"),
        (TOP_SPEED_SOURCE_PROFILE, "the robot profile"),
        (TOP_SPEED_SOURCE_ISAAC_BAKE, "the speed cap of the robot's drive on Isaac Sim"),
    ],
)
def test_each_source_id_has_its_words(source: str, text: str) -> None:
    assert top_speed_source_text(source) == text


def test_an_unknown_source_keeps_its_id() -> None:
    assert top_speed_source_text("measured") == "measured"
