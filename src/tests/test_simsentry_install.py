# SPDX-License-Identifier: MIT
"""Tests for ``docker/simsentry-install``, run against a stub pip."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "docker" / "simsentry-install"

pytestmark = pytest.mark.skipif(
    not _SCRIPT.is_file() or shutil.which("bash") is None,
    reason="needs the repository's docker/simsentry-install and bash",
)

_CONNECTION_NAMES = (
    "PIP_INDEX_URL",
    "PIP_EXTRA_INDEX_URL",
    "PIP_NO_INDEX",
    "PIP_FIND_LINKS",
    "PIP_TRUSTED_HOST",
    "PIP_CERT",
    "PIP_CLIENT_CERT",
    "PIP_PROXY",
    "PIP_TIMEOUT",
    "PIP_RETRIES",
    "PIP_RESUME_RETRIES",
    "PIP_KEYRING_PROVIDER",
    "PIP_NO_INPUT",
    "PIP_CACHE_DIR",
    "PIP_NO_CACHE_DIR",
    "PIP_CONFIG_FILE",
)


def _install(
    tmp_path: Path, *args: str, pip_exit: int = 0, **env: str
) -> tuple[subprocess.CompletedProcess, str, dict[str, str]]:
    """Run the script and return its result, pip's arguments and pip's environment."""
    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    pip = venv_bin / "pip"
    pip.write_text(
        "#!/bin/sh\n"
        f'echo "$*" > "{tmp_path / "args"}"\n'
        f'env > "{tmp_path / "env"}"\n'
        f"exit {pip_exit}\n",
        encoding="utf-8",
    )
    pip.chmod(0o755)
    job_env = {k: v for k, v in os.environ.items() if not k.startswith("PIP_")}
    done = subprocess.run(
        ["bash", str(_SCRIPT), *args],
        env={**job_env, "SIMSENTRY_VENV": str(tmp_path / "venv"), **env},
        capture_output=True,
        text=True,
        timeout=30,
    )
    pip_args = (tmp_path / "args").read_text(encoding="utf-8").strip()
    lines = (tmp_path / "env").read_text(encoding="utf-8").splitlines()
    return done, pip_args, dict(line.split("=", 1) for line in lines if "=" in line)


def test_the_install_runs_the_environments_pip_at_the_pins(tmp_path: Path) -> None:
    done, args, _ = _install(tmp_path, "simsentry==0.1.0")

    assert done.returncode == 0
    assert args == (
        f"--python {tmp_path}/venv/bin/python3 install --no-user --quiet "
        f"-c {tmp_path}/constraints.txt simsentry==0.1.0"
    )
    assert done.stderr == ""


def test_options_reach_pip_after_the_pins(tmp_path: Path) -> None:
    _, args, _ = _install(tmp_path, "--upgrade", "--no-index", "simsentry-pro==0.1.0")

    assert args.endswith(" --upgrade --no-index simsentry-pro==0.1.0")


@pytest.mark.parametrize("name", _CONNECTION_NAMES)
def test_a_setting_that_says_how_to_reach_an_index_reaches_pip(tmp_path: Path, name: str) -> None:
    done, _, pip_env = _install(tmp_path, "simsentry==0.1.0", **{name: "kept"})

    assert pip_env[name] == "kept"
    assert done.stderr == ""


@pytest.mark.parametrize(
    "name",
    [
        "PIP_TARGET",
        "PIP_PREFIX",
        "PIP_ROOT",
        "PIP_PYTHON",
        "PIP_DRY_RUN",
        "PIP_CONSTRAINT",
        "PIP_USER",
        "PIP_REQUIRE_HASHES",
        "PIP_NO_DEPS",
        "PIP_UPGRADE",
        "PIP_USE_DEPRECATED",
    ],
)
def test_a_setting_for_the_jobs_own_installs_stays_out_and_is_named(
    tmp_path: Path, name: str
) -> None:
    done, _, pip_env = _install(tmp_path, "simsentry==0.1.0", **{name: "1"})

    assert name not in pip_env
    assert name in done.stderr
    assert done.returncode == 0


def test_an_empty_setting_stays_out_too(tmp_path: Path) -> None:
    _, _, pip_env = _install(tmp_path, "simsentry==0.1.0", PIP_TARGET="")

    assert "PIP_TARGET" not in pip_env


def test_the_message_prints_names_and_never_a_value(tmp_path: Path) -> None:
    done, _, _ = _install(
        tmp_path,
        "simsentry==0.1.0",
        PIP_TARGET="https://__token__:secret@host/simple/",
        PIP_INDEX_URL="https://__token__:other@host/simple/",
    )

    assert "PIP_TARGET" in done.stderr
    assert "secret" not in done.stderr
    assert "other" not in done.stderr


def test_a_job_variable_outside_pip_stays_in_place(tmp_path: Path) -> None:
    _, _, pip_env = _install(tmp_path, "simsentry==0.1.0", SIMSENTRY_LICENSE="key")

    assert pip_env["SIMSENTRY_LICENSE"] == "key"


@pytest.mark.parametrize("code", [1, 3])
def test_pips_exit_code_is_the_scripts(tmp_path: Path, code: int) -> None:
    done, _, _ = _install(tmp_path, "simsentry==0.1.0", pip_exit=code)

    assert done.returncode == code
