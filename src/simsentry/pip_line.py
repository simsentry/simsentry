# SPDX-License-Identifier: MIT
"""The pip line a SimSentry message names to install a package next to SimSentry."""

from __future__ import annotations

import sys
from pathlib import Path

IMAGE_INSTALLER = Path("/opt/simsentry/bin/simsentry-install")


def pip_install_line(requirement: str) -> str:
    """Return the line that installs *requirement* into the Python running SimSentry.

    Args:
        requirement: The requirement, such as ``simsentry==0.1.0``.

    Returns:
        A ``-m pip install`` line for this interpreter. In the SimSentry CI
        image the line runs ``simsentry-install``, as the image's install
        lines do.
    """
    if IMAGE_INSTALLER.is_file():
        return f'{IMAGE_INSTALLER.name} "{requirement}"'
    return f'{sys.executable} -m pip install "{requirement}"'
