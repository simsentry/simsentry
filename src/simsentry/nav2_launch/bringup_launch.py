# SPDX-License-Identifier: MIT
"""Launch nav2_bringup's bringup_launch.py with LaunchContext's cache of its locals locked."""

from __future__ import annotations

import threading
from pathlib import Path

import launch.logging
from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext, LaunchDescription
from launch.actions import IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource

LOCK_NOT_SET_TEXT = (
    "SimSentry's Nav2 launch file set no lock around LaunchContext's cache of its locals"
)

_CACHE_METHODS = ("_get_combined_locals", "_clear_combined_locals_cache")


def lock_locals_cache() -> list[str]:
    """Put one lock around the two LaunchContext methods that read and clear its cache of locals.

    Returns:
        The methods it did not find on LaunchContext, in which case it changes
        nothing. Empty when it set the lock.
    """
    missing = [name for name in _CACHE_METHODS if getattr(LaunchContext, name, None) is None]
    if missing:
        return missing
    stock_get = LaunchContext._get_combined_locals
    stock_clear = LaunchContext._clear_combined_locals_cache
    # launch_ros's node-loading threads read this cache while launch's main thread clears it.
    lock = threading.RLock()

    def get_combined_locals(self: LaunchContext) -> dict:
        with lock:
            return stock_get(self)

    def clear_combined_locals_cache(self: LaunchContext) -> None:
        with lock:
            stock_clear(self)

    LaunchContext._get_combined_locals = get_combined_locals
    LaunchContext._clear_combined_locals_cache = clear_combined_locals_cache
    return []


def _include_bringup(context: LaunchContext) -> list[IncludeLaunchDescription]:
    bringup = Path(get_package_share_directory("nav2_bringup")) / "launch" / "bringup_launch.py"
    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(bringup)),
            launch_arguments=dict(context.launch_configurations).items(),
        )
    ]


def generate_launch_description() -> LaunchDescription:
    """Return an include of nav2_bringup's bringup_launch.py with this launch's arguments."""
    missing = lock_locals_cache()
    if missing:
        launch.logging.get_logger("launch").warning(
            f"{LOCK_NOT_SET_TEXT}, because LaunchContext has no {' and no '.join(missing)} method"
        )
    return LaunchDescription([OpaqueFunction(function=_include_bringup)])
