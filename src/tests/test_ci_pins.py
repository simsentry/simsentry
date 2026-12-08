# SPDX-License-Identifier: MIT
"""The CI templates, the run script and the docs pin one SimSentry release, its image and its environment."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from simsentry.pip_line import IMAGE_INSTALLER

_REPO_ROOT = Path(__file__).resolve().parents[2]
_GITHUB = _REPO_ROOT / "ci" / "github-action-template.yml"
_GITLAB = _REPO_ROOT / "ci" / "gitlab-ci-template.yml"
_RUN_CI = _REPO_ROOT / "ci" / "run-ci.sh"
_CHANGELOG = _REPO_ROOT / "CHANGELOG.md"
_DOCKERFILE = _REPO_ROOT / "docker" / "Dockerfile.ci"
_BUILD_IMAGE = _REPO_ROOT / ".github" / "workflows" / "build-ci-image.yml"
_OWN_CI = (
    _REPO_ROOT / ".github" / "workflows" / "simsentry-ci.yml",
    _REPO_ROOT / "docker-compose.ci.yml",
)
_CI_DOCS = _REPO_ROOT / "docs" / "ci.md"
_INSTALL_DOCS = _REPO_ROOT / "docs" / "install.md"
_IMAGE_NAME = "ghcr.io/simsentry/simsentry"
_ENV_PIP = "/opt/simsentry/venv/bin/pip"
_PINS = "-c /opt/simsentry/constraints.txt"
_BUILD_PINS = "--build-constraint /opt/simsentry/constraints.txt"
_INSTALLER = "simsentry-install"
_INSTALL_LINE = re.compile(rf"{_INSTALLER} (?:--|\"?simsentry)[^\n]*")
# A pip call on SimSentry that is not the environment's pip: the container's own.
_CONTAINER_PIP = re.compile(
    r"(?<![/\w\"$])pip3? (?:install|download)\b[^`\n]*?(?:simsentry|/workspace/src)"
)

pytestmark = pytest.mark.skipif(
    not all(
        p.is_file()
        for p in (
            _GITHUB,
            _GITLAB,
            _RUN_CI,
            _CHANGELOG,
            _DOCKERFILE,
            _BUILD_IMAGE,
            *_OWN_CI,
            _CI_DOCS,
            _INSTALL_DOCS,
        )
    ),
    reason="needs the repository's ci/, docker/ and docs/ files and CHANGELOG.md (not a full checkout)",
)


def _release() -> str:
    pyproject = (_REPO_ROOT / "src" / "pyproject.toml").read_text(encoding="utf-8")
    return re.search(r'^version = "([^"]+)"$', pyproject, re.MULTILINE).group(1)


def _changelog_section(version: str) -> tuple[str | None, str]:
    """Return the release date the changelog gives *version* (None while unreleased) and its text."""
    text = _CHANGELOG.read_text(encoding="utf-8")
    heading = re.search(rf"^## \[{re.escape(version)}\] - (\S+)$", text, re.MULTILINE)
    assert heading, f"CHANGELOG.md has no section for {version}"
    body = text[heading.end() :].split("\n## [", 1)[0]
    date = heading.group(1)
    return (date if re.fullmatch(r"\d{4}-\d{2}-\d{2}", date) else None), body


def _github_env() -> dict:
    return yaml.safe_load(_GITHUB.read_text(encoding="utf-8"))["env"]


def _gitlab_variables() -> dict:
    return yaml.safe_load(_GITLAB.read_text(encoding="utf-8"))["variables"]


def test_the_github_run_step_starts_the_run_on_loopback() -> None:
    """The container that runs simsentry run gets ROS_LOCALHOST_ONLY=1, so two jobs on one machine do not meet."""
    jobs = yaml.safe_load(_GITHUB.read_text(encoding="utf-8"))["jobs"]
    scripts = [
        step["run"]
        for job in jobs.values()
        for step in job["steps"]
        if "simsentry run" in step.get("run", "")
    ]
    assert scripts
    for script in scripts:
        lines = [line for line in script.splitlines() if not line.strip().startswith("#")]
        command = "\n".join(lines).replace("\\\n", " ")
        start = command.index("docker run ")
        options = command[start : command.index("${{ env.SIMSENTRY_IMAGE }}", start)].split()
        passed = [options[i + 1] for i, option in enumerate(options[:-1]) if option == "-e"]
        localhost = [value for value in passed if value.startswith("ROS_LOCALHOST_ONLY=")]
        assert localhost[-1:] == ["ROS_LOCALHOST_ONLY=1"], passed


def test_the_github_run_step_and_the_run_script_pass_headless() -> None:
    """An explicit --headless wins over headless: false in a project's simsentry.yaml."""
    jobs = yaml.safe_load(_GITHUB.read_text(encoding="utf-8"))["jobs"]
    scripts = [
        step["run"]
        for job in jobs.values()
        for step in job["steps"]
        if "simsentry run" in step.get("run", "")
    ]
    assert scripts
    for script in scripts:
        lines = [line for line in script.splitlines() if not line.strip().startswith("#")]
        command = "\n".join(lines)
        assert "--headless" in command[command.index("simsentry run") :].split()
    run_ci = _RUN_CI.read_text(encoding="utf-8")
    array = run_ci[run_ci.index("local cmd=(") :]
    words = [line.split("#")[0].strip() for line in array[: array.index("\n    )")].splitlines()]
    assert "simsentry run" in words
    assert "--headless" in words


def test_both_templates_and_the_run_script_install_the_packages_release() -> None:
    release = _release()
    assert _github_env()["SIMSENTRY_VERSION"] == release
    assert _gitlab_variables()["SIMSENTRY_VERSION"] == release
    assert f'SIMSENTRY_VERSION="${{SIMSENTRY_VERSION:-{release}}}"' in _RUN_CI.read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize(
    ("path", "version_ref"),
    [
        (_GITHUB, "${{ env.SIMSENTRY_VERSION }}"),
        (_GITLAB, "${SIMSENTRY_VERSION}"),
    ],
    ids=["github", "gitlab"],
)
def test_every_template_install_line_names_one_package_at_the_pinned_version(
    path: Path, version_ref: str
) -> None:
    text = path.read_text(encoding="utf-8")
    installs = _INSTALL_LINE.findall(text)
    pinned = text.count(f"simsentry=={version_ref}") + text.count(f"simsentry-pro=={version_ref}")
    assert installs
    assert len(installs) == pinned, installs
    assert not re.search(r"simsentry(-pro)?(>=|~=|<|!=|['\"]?\s*$)", "\n".join(installs))


def test_the_run_script_installs_into_the_environment_at_the_pins() -> None:
    text = _RUN_CI.read_text(encoding="utf-8")
    installs = [m.group(0) for m in re.finditer(r'"\$installer" (?:--|")[^\n]*', text)]
    assert 'SIMSENTRY_VENV="${SIMSENTRY_VENV:-/opt/simsentry/venv}"' in text
    assert 'local installer="${SIMSENTRY_VENV%/*}/bin/simsentry-install"' in text
    assert 'local constraints="${SIMSENTRY_VENV%/*}/constraints.txt"' in text
    assert len(installs) == 3, installs
    assert all('--build-constraint "$constraints"' in i for i in installs[:2])
    assert installs[-1] == '"$installer" "simsentry==${SIMSENTRY_VERSION}"'


def test_the_run_script_uses_the_containers_pip_only_without_the_environment() -> None:
    assert _CONTAINER_PIP.findall(_RUN_CI.read_text(encoding="utf-8")) == [
        "pip install -e /workspace/src",
        "pip install -e /workspace/src",
        'pip install --quiet "simsentry',
    ]


@pytest.mark.parametrize(
    "path",
    [_GITHUB, _GITLAB, *_OWN_CI, _CI_DOCS],
    ids=["github", "gitlab", "simsentry-ci", "compose-ci", "ci-docs"],
)
def test_no_simsentry_install_line_uses_the_containers_pip(path: Path) -> None:
    assert not _CONTAINER_PIP.findall(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", _OWN_CI, ids=["simsentry-ci", "compose-ci"])
def test_our_own_ci_installs_the_checkout_into_the_environment(path: Path) -> None:
    lines = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if "-e /workspace/src" in line
    ]
    assert lines
    assert all(_INSTALLER in line and _BUILD_PINS in line for line in lines)


def test_the_docs_pro_and_air_gapped_lines_use_the_environment() -> None:
    assert f"{_INSTALLER} --upgrade --extra-index-url" in _CI_DOCS.read_text(encoding="utf-8")
    install = _INSTALL_DOCS.read_text(encoding="utf-8")
    assert f"{_ENV_PIP} download {_PINS}" in install
    assert f"{_INSTALLER} --no-index --find-links" in install


def test_the_image_pins_nothing_for_the_running_container() -> None:
    text = _DOCKERFILE.read_text(encoding="utf-8")
    assert "PIP_CONSTRAINT" not in text
    assert "ENV SIMSENTRY_VENV=/opt/simsentry/venv" in text
    assert "ENV PATH=/opt/simsentry/bin:${PATH}" in text


def test_the_image_puts_the_installer_where_the_messages_look_for_it() -> None:
    copied = f"COPY docker/{_INSTALLER} {IMAGE_INSTALLER}"
    assert copied in _DOCKERFILE.read_text(encoding="utf-8")
    assert IMAGE_INSTALLER.name == _INSTALLER


def test_a_change_to_the_installer_rebuilds_the_image() -> None:
    assert f'"docker/{_INSTALLER}"' in _BUILD_IMAGE.read_text(encoding="utf-8")


def test_the_templates_name_the_releases_image() -> None:
    release = _release()
    image = _github_env()["SIMSENTRY_IMAGE"]
    assert _gitlab_variables()["SIMSENTRY_IMAGE"] == image
    date, changelog = _changelog_section(release)
    if date is None:
        assert image == f"{_IMAGE_NAME}:{release}"
    else:
        # A tag can be pushed again, so a released template names the image by digest.
        assert re.fullmatch(rf"{re.escape(_IMAGE_NAME)}@sha256:[0-9a-f]{{64}}", image), image
        assert image.split("@", 1)[1] in changelog


def test_the_docs_name_the_templates_image_and_release() -> None:
    image = _github_env()["SIMSENTRY_IMAGE"]
    release = _release()
    pages = sorted((_REPO_ROOT / "docs").rglob("*.md")) + [_REPO_ROOT / "README.md"]
    for page in pages:
        text = page.read_text(encoding="utf-8")
        for ref in re.findall(rf"{re.escape(_IMAGE_NAME)}(?:[:@][\w.:<>-]+)?", text):
            assert ref in (image, _IMAGE_NAME, f"{_IMAGE_NAME}@sha256:<digest>"), (
                f"{page.name} names {ref}, the templates {image}"
            )
        for version in re.findall(r"SIMSENTRY_VERSION(?::\s*|=)\"?([\w.]+)", text):
            assert version == release, f"{page.name} names SIMSENTRY_VERSION {version}"
