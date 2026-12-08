# SPDX-License-Identifier: MIT
"""Tests for reading the tf2 build the ROS 2 install provides."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from simsentry.ros_install import (
    TF2_DEADLOCK_FIX,
    Tf2Build,
    deadlocking_tf2_build,
    package_version,
)


def _install(prefix: Path, **versions: str) -> Path:
    for name, version in versions.items():
        share = prefix / "share" / name
        share.mkdir(parents=True, exist_ok=True)
        (share / "package.xml").write_text(
            f'<?xml version="1.0"?>\n<package format="3">\n  <name>{name}</name>\n'
            f"  <version>{version}</version>\n</package>\n",
            encoding="utf-8",
        )
    return prefix


def _use(monkeypatch: pytest.MonkeyPatch, *prefixes: Path) -> None:
    monkeypatch.setenv("AMENT_PREFIX_PATH", os.pathsep.join(str(p) for p in prefixes))


class TestPackageVersion:
    def test_the_first_prefix_holding_the_package_wins(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        overlay = _install(tmp_path / "overlay", tf2_ros="0.25.24")
        underlay = _install(tmp_path / "underlay", tf2_ros="0.25.23")
        _use(monkeypatch, overlay, underlay)
        assert package_version("tf2_ros") == (0, 25, 24)

    def test_a_prefix_without_the_package_is_skipped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        overlay = _install(tmp_path / "overlay", nav2_amcl="1.1.20")
        underlay = _install(tmp_path / "underlay", tf2_ros="0.25.23")
        _use(monkeypatch, overlay, underlay)
        assert package_version("tf2_ros") == (0, 25, 23)

    def test_a_package_nowhere_on_the_path_has_no_version(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _use(monkeypatch, _install(tmp_path / "underlay", tf2="0.25.23"))
        assert package_version("tf2_ros") is None

    def test_an_unset_path_has_no_version(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("AMENT_PREFIX_PATH", raising=False)
        assert package_version("tf2_ros") is None

    def test_a_manifest_without_a_version_has_none(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        prefix = _install(tmp_path / "underlay", tf2_ros="unknown")
        _use(monkeypatch, prefix)
        assert package_version("tf2_ros") is None


class TestTf2Build:
    @pytest.mark.parametrize(
        ("tf2", "tf2_ros", "deadlocks"),
        [
            ((0, 25, 23), (0, 25, 23), True),
            ((0, 25, 22), (0, 25, 23), True),
            ((0, 25, 23), (0, 25, 24), True),
            ((0, 25, 22), (0, 25, 22), False),
            ((0, 25, 24), (0, 25, 24), False),
            ((0, 25, 24), (0, 25, 23), False),
            ((0, 36, 22), (0, 36, 22), False),
            ((0, 36, 23), (0, 36, 23), False),
        ],
    )
    def test_only_the_lock_without_the_fix_can_deadlock(
        self, tf2: tuple[int, int, int], tf2_ros: tuple[int, int, int], deadlocks: bool
    ) -> None:
        assert Tf2Build(tf2=tf2, tf2_ros=tf2_ros).can_deadlock() is deadlocks

    def test_the_warning_names_the_build_and_the_fix(self) -> None:
        build = Tf2Build(tf2=(0, 25, 23), tf2_ros=(0, 25, 23))
        warning = build.warning()
        assert build.describe_risk() == (
            "The installed tf2 0.25.23 and tf2_ros 0.25.23 can deadlock a costmap's "
            "transform buffer (ros2/geometry2#990)"
        )
        assert warning.startswith(f"{build.describe_risk()}. ")
        assert (
            "Nav2 then aborts on a transform that stopped updating or on plans that no longer "
            "pass near the robot. A run whose Nav2 log shows either is reported as a "
            "tf2_deadlock error. A failed run whose log shows neither can still have this cause."
        ) in warning
        assert warning.endswith(TF2_DEADLOCK_FIX)
        assert "0.25.22 or 0.25.24" in TF2_DEADLOCK_FIX


class TestDeadlockingTf2Build:
    def test_the_humble_release_of_the_lock_is_returned(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _use(monkeypatch, _install(tmp_path / "humble", tf2="0.25.23", tf2_ros="0.25.23"))
        assert deadlocking_tf2_build() == Tf2Build(tf2=(0, 25, 23), tf2_ros=(0, 25, 23))

    @pytest.mark.parametrize("version", ["0.25.22", "0.25.24"])
    def test_a_build_on_either_side_is_not(
        self, version: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _use(monkeypatch, _install(tmp_path / "humble", tf2=version, tf2_ros=version))
        assert deadlocking_tf2_build() is None

    def test_a_missing_package_is_not(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _use(monkeypatch, _install(tmp_path / "humble", tf2_ros="0.25.23"))
        assert deadlocking_tf2_build() is None
