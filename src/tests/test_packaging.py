# SPDX-License-Identifier: MIT
"""Packaging guards: shipped seeds, license files, SPDX headers, PyPI description.

The wheel is what a ``pip install simsentry`` user receives; these tests
build one via the real PEP 517 backend and assert the seed libraries, the
MIT LICENSE, and a non-empty long description actually land in it.
"""

from __future__ import annotations

import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:  # 3.10, the minimum this package supports, has no tomllib
    tomllib = pytest.importorskip("tomli")

_PROJECT_ROOT = Path(__file__).resolve().parents[1]  # simsentry/src
_REPO_ROOT = _PROJECT_ROOT.parent

_EXPECTED_STARTER_SEED_COUNT = 18
_EXPECTED_LIMITS_SEED_COUNT = 1

_SPDX_LINE = "# SPDX-License-Identifier: MIT"


def _spdx_line_of(path: Path) -> str | None:
    lines = path.read_text(encoding="utf-8").splitlines()[:2]
    if lines and lines[0].startswith("#!"):
        lines = lines[1:]
    return lines[0] if lines else None


def test_python_files_carry_spdx_header() -> None:
    """Every Python file in the shipped trees opens with the MIT SPDX identifier.

    The tag sits on line 1, or line 2 below a shebang. Repo-root ``tools/``
    is scanned only when present (not a full checkout otherwise).
    """
    trees = [_PROJECT_ROOT / "simsentry", _PROJECT_ROOT / "tests"]
    if (_REPO_ROOT / "tools").is_dir():
        trees.append(_REPO_ROOT / "tools")
    offenders = [
        str(path.relative_to(_REPO_ROOT))
        for tree in trees
        for path in sorted(tree.rglob("*.py"))
        if _spdx_line_of(path) != _SPDX_LINE
    ]
    assert offenders == [], offenders


def test_pyproject_declares_seed_package_data() -> None:
    """Every package-data glob is declared so the wheel ships what it needs.

    The cheap half of the wheel-ships-zero-seeds regression: seeds present
    on disk are only shipped if the glob that picks them up is also declared.
    """
    pyproject = tomllib.loads((_PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    globs = pyproject["tool"]["setuptools"]["package-data"]["simsentry"]
    assert "scenarios/seeds/*.yaml" in globs
    assert "scenarios/seeds_limits/*.yaml" in globs
    assert "nav2_params/*.yaml" in globs
    assert "dds_profiles/*.xml" in globs
    assert "nav2_launch/*.py" in globs


def test_packaged_license_matches_repo_root() -> None:
    """The packaged LICENSE stays byte-identical to the repo-root original."""
    root_license = _REPO_ROOT / "LICENSE"
    if not root_license.exists():
        pytest.skip("repo-root LICENSE not present (not a full checkout)")
    assert (_PROJECT_ROOT / "LICENSE").read_bytes() == root_license.read_bytes()


def test_packaged_readme_matches_repo_root() -> None:
    """The packaged README (the PyPI page) stays byte-identical to the repo-root original."""
    root_readme = _REPO_ROOT / "README.md"
    if not root_readme.exists():
        pytest.skip("repo-root README.md not present (not a full checkout)")
    assert (_PROJECT_ROOT / "README.md").read_bytes() == root_readme.read_bytes()


def test_provenance_manifest_matches_shipped_seeds() -> None:
    """docs/provenance.json regenerates byte-identical from the shipped seed data."""
    script = _REPO_ROOT / "tools" / "generate_provenance.py"
    if not script.exists():
        pytest.skip("repo-root tools/ not present (not a full checkout)")
    proc = subprocess.run(
        [sys.executable, str(script), "--check"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def _require_working_build_backend() -> None:
    """Skip when this interpreter cannot build a distribution at all.

    setuptools 77 validates the license expression through
    ``packaging.licenses``. Paired with an older packaging, which is what
    Isaac Sim's bundled interpreter ships, every build fails on that import
    and says nothing about this project's packaging.
    """
    pytest.importorskip("setuptools.build_meta")
    import setuptools

    if int(setuptools.__version__.split(".")[0]) >= 77:
        pytest.importorskip("packaging.licenses")


@pytest.fixture(scope="module")
def built_wheel(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the wheel once for this module via the PEP 517 backend.

    Runs in a subprocess rooted at the project so the build sees the real
    ``pyproject.toml``.
    """
    _require_working_build_backend()
    out_dir = tmp_path_factory.mktemp("wheel")
    code = f"import setuptools.build_meta as b; print(b.build_wheel({str(out_dir)!r}))"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=_PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"wheel build failed:\n{proc.stderr}"

    wheels = list(out_dir.glob("simsentry-*.whl"))
    assert len(wheels) == 1, f"expected one wheel, got {wheels}"
    return wheels[0]


def _read_metadata(wheel_path: Path) -> str:
    with zipfile.ZipFile(wheel_path) as zf:
        metadata_name = next(name for name in zf.namelist() if name.endswith(".dist-info/METADATA"))
        return zf.read(metadata_name).decode("utf-8")


def test_built_wheel_contains_all_free_seeds(built_wheel: Path) -> None:
    """A freshly built wheel carries both seed libraries and the seed schema."""
    with zipfile.ZipFile(built_wheel) as zf:
        names = zf.namelist()
    starter = [
        name
        for name in names
        if name.startswith("simsentry/scenarios/seeds/wh_nav_bas_") and name.endswith(".yaml")
    ]
    limits = [
        name
        for name in names
        if name.startswith("simsentry/scenarios/seeds_limits/wh_nav_bas_")
        and name.endswith(".yaml")
    ]
    assert len(starter) == _EXPECTED_STARTER_SEED_COUNT, sorted(starter)
    assert len(limits) == _EXPECTED_LIMITS_SEED_COUNT, sorted(limits)
    assert "simsentry/scenarios/schema/scenario_seed_v1.schema.json" in names
    assert "simsentry/nav2_params/turtlebot3.yaml" in names
    assert "simsentry/nav2_params/turtlebot3_burger.yaml" in names
    assert "simsentry/dds_profiles/service_qos.xml" in names
    assert "simsentry/nav2_launch/bringup_launch.py" in names


def test_built_wheel_ships_mit_license(built_wheel: Path) -> None:
    """The MIT LICENSE lands in dist-info and is declared in METADATA."""
    with zipfile.ZipFile(built_wheel) as zf:
        names = zf.namelist()
    assert any(name.endswith(".dist-info/licenses/LICENSE") for name in names)

    metadata = _read_metadata(built_wheel)
    headers = metadata.split("\n\n", 1)[0]
    assert "License-Expression: MIT" in headers
    assert "License-File: LICENSE" in headers


def test_built_wheel_has_nonempty_description(built_wheel: Path) -> None:
    """METADATA carries the README as a non-blank PyPI long description."""
    metadata = _read_metadata(built_wheel)
    headers, _, body = metadata.partition("\n\n")
    assert "Description-Content-Type: text/markdown" in headers
    assert body.strip().startswith("# SimSentry"), body[:200]


def test_built_wheel_declares_linux_only(built_wheel: Path) -> None:
    """METADATA carries the Linux platform classifier for the PyPI page."""
    metadata = _read_metadata(built_wheel)
    headers = metadata.split("\n\n", 1)[0]
    assert "Classifier: Operating System :: POSIX :: Linux" in headers


def test_built_wheel_declares_project_urls(built_wheel: Path) -> None:
    """METADATA carries the project links the PyPI sidebar renders."""
    metadata = _read_metadata(built_wheel)
    headers = metadata.split("\n\n", 1)[0]
    assert "Project-URL: Homepage, https://simsentry.io" in headers
    assert "Project-URL: Repository, https://github.com/simsentry/simsentry" in headers
    assert "Project-URL: Documentation, https://simsentry.io/docs/" in headers
    assert "Project-URL: Changelog, " in headers
    assert "Project-URL: Issues, " in headers


@pytest.fixture(scope="module")
def built_sdist(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the sdist once for this module via the PEP 517 backend."""
    _require_working_build_backend()
    out_dir = tmp_path_factory.mktemp("sdist")
    code = f"import setuptools.build_meta as b; print(b.build_sdist({str(out_dir)!r}))"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=_PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"sdist build failed:\n{proc.stderr}"

    sdists = list(out_dir.glob("simsentry-*.tar.gz"))
    assert len(sdists) == 1, f"expected one sdist, got {sdists}"
    return sdists[0]


def test_built_sdist_ships_package_data_and_no_tests(built_sdist: Path) -> None:
    """The sdist carries the seeds and schema but not the test tree."""
    with tarfile.open(built_sdist) as tf:
        names = tf.getnames()
    assert any(n.endswith("scenarios/schema/scenario_seed_v1.schema.json") for n in names)
    assert sum(n.endswith(".yaml") and "/scenarios/seeds/" in n for n in names) == 18
    assert not [n for n in names if "/tests/" in n], "sdist must not ship the test tree"
