# SPDX-License-Identifier: MIT
"""The tf2 build the host's ROS 2 install provides, and whether it can deadlock.

Humble's tf2_ros 0.25.23 holds a lock in ``Buffer::waitForTransform`` while it
registers a transform request. tf2 up to 0.25.23 calls a ready request's
callback while it holds its own lock, and that callback takes the first lock. A
costmap's transform listener and its scan filter take the two locks in
opposite order, so they can deadlock, and the costmap's buffer then takes no
transform again. tf2 0.25.24 calls the callbacks after it releases its lock
(ros2/geometry2#990).
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import os
import re

TF2_DEADLOCK_ISSUE: str = "ros2/geometry2#990"

TF2_DEADLOCK_FIX: str = "Install version 0.25.22 or 0.25.24 of both packages."
"""What a host on a tf2 build that can deadlock installs instead."""

# The Humble release line; Jazzy's first release with the lock also holds the fix.
_HUMBLE_LINE: tuple[int, int] = (0, 25)
# tf2_ros holds its lock across the request from this release on.
_LOCK_RELEASE: tuple[int, int, int] = (0, 25, 23)
# tf2 calls the ready callbacks without its lock from this release on.
_FIX_RELEASE: tuple[int, int, int] = (0, 25, 24)

_VERSION_RE = re.compile(r"<version>\s*(\d+)\.(\d+)\.(\d+)\s*</version>")


class Tf2Build(NamedTuple):
    """The installed tf2 and tf2_ros versions.

    Attributes:
        tf2: tf2's ``(major, minor, patch)``.
        tf2_ros: tf2_ros's ``(major, minor, patch)``.
    """

    tf2: tuple[int, int, int]
    tf2_ros: tuple[int, int, int]

    def describe(self) -> str:
        """Return the build as a reader names it, e.g. ``"tf2 0.25.23 and tf2_ros 0.25.23"``."""
        return f"tf2 {_dotted(self.tf2)} and tf2_ros {_dotted(self.tf2_ros)}"

    def can_deadlock(self) -> bool:
        """Return whether tf2_ros locks across a request while tf2 runs callbacks under its lock."""
        return (
            self.tf2[:2] == _HUMBLE_LINE
            and self.tf2_ros[:2] == _HUMBLE_LINE
            and self.tf2_ros >= _LOCK_RELEASE
            and self.tf2 < _FIX_RELEASE
        )

    def describe_risk(self) -> str:
        """Return the clause naming the build and the defect, without a closing period."""
        return (
            f"The installed {self.describe()} can deadlock a costmap's transform buffer "
            f"({TF2_DEADLOCK_ISSUE})"
        )

    def warning(self) -> str:
        """Return the line a run logs before it starts Nav2 on this build."""
        return (
            f"{self.describe_risk()}. Nav2 then aborts on a transform that stopped updating or "
            "on plans that no longer pass near the robot. A run whose Nav2 log shows either is "
            "reported as a tf2_deadlock error. A failed run whose log shows neither can still "
            f"have this cause. {TF2_DEADLOCK_FIX}"
        )


def _dotted(version: tuple[int, int, int]) -> str:
    return ".".join(str(part) for part in version)


def package_version(name: str) -> tuple[int, int, int] | None:
    """Return the version of the ROS 2 package *name* that the install resolves first.

    Args:
        name: The package name, e.g. ``"tf2_ros"``.

    Returns:
        The ``(major, minor, patch)`` from the ``package.xml`` of the first
        ``AMENT_PREFIX_PATH`` entry that holds the package, or ``None`` when no
        entry holds it or its version cannot be read.
    """
    for entry in os.environ.get("AMENT_PREFIX_PATH", "").split(os.pathsep):
        if not entry:
            continue
        manifest = Path(entry) / "share" / name / "package.xml"
        try:
            text = manifest.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        match = _VERSION_RE.search(text)
        return (int(match[1]), int(match[2]), int(match[3])) if match else None
    return None


def deadlocking_tf2_build() -> Tf2Build | None:
    """Return the installed tf2 build when it can deadlock a transform buffer.

    Returns:
        The build, or ``None`` when it cannot deadlock or either package's
        version cannot be read.
    """
    tf2 = package_version("tf2")
    tf2_ros = package_version("tf2_ros")
    if tf2 is None or tf2_ros is None:
        return None
    build = Tf2Build(tf2=tf2, tf2_ros=tf2_ros)
    return build if build.can_deadlock() else None
