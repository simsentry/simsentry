# SPDX-License-Identifier: MIT
"""Where a robot's commanded top speed came from, as an id and as words."""

TOP_SPEED_SOURCE_CONFIG: str = "config"
TOP_SPEED_SOURCE_NAV2_PARAMS: str = "nav2_params"
TOP_SPEED_SOURCE_PROFILE: str = "profile"
TOP_SPEED_SOURCE_ISAAC_BAKE: str = "isaac_bake_cap"

_TOP_SPEED_SOURCE_TEXT: dict[str, str] = {
    TOP_SPEED_SOURCE_CONFIG: "robot.top_speed_mps in simsentry.yaml",
    TOP_SPEED_SOURCE_NAV2_PARAMS: "the controller's speed limit in the Nav2 parameters",
    TOP_SPEED_SOURCE_PROFILE: "the robot profile",
    TOP_SPEED_SOURCE_ISAAC_BAKE: "the speed cap of the robot's drive on Isaac Sim",
}


def top_speed_source_text(source: str) -> str:
    """Return the words that name where a top speed came from."""
    return _TOP_SPEED_SOURCE_TEXT.get(source, source)
