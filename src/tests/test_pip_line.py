# SPDX-License-Identifier: MIT
"""Tests for the pip line SimSentry's messages name."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import simsentry.pip_line as pip_line


def test_outside_the_image_the_line_installs_with_this_interpreter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(pip_line, "IMAGE_INSTALLER", tmp_path / "absent")

    assert pip_line.pip_install_line("simsentry==0.1.1") == (
        f'{sys.executable} -m pip install "simsentry==0.1.1"'
    )


def test_in_the_image_the_line_runs_the_images_installer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    installer = tmp_path / "simsentry-install"
    installer.write_text("", encoding="utf-8")
    monkeypatch.setattr(pip_line, "IMAGE_INSTALLER", installer)

    assert pip_line.pip_install_line("simsentry[viz]") == 'simsentry-install "simsentry[viz]"'
