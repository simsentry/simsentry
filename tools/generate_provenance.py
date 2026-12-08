#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate ``docs/provenance.json``: the machine-readable manifest of the shipped seed pack.

The manifest records the package identity and a per-suite inventory of every
bundled scenario seed (id, file, sha256) plus the seed schema, so a run's
inputs can be traced back to the exact pack that shipped them.

Usage::

    python3 tools/generate_provenance.py            # (re)write docs/provenance.json
    python3 tools/generate_provenance.py --check    # exit 1 if the committed file is stale
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = REPO_ROOT / "src" / "pyproject.toml"
SCHEMA_FILE = (
    REPO_ROOT / "src" / "simsentry" / "scenarios" / "schema" / "scenario_seed_v1.schema.json"
)
SUITE_DIRS = {
    "starter": REPO_ROOT / "src" / "simsentry" / "scenarios" / "seeds",
    "limits": REPO_ROOT / "src" / "simsentry" / "scenarios" / "seeds_limits",
}
OUTPUT_FILE = REPO_ROOT / "docs" / "provenance.json"


class SeedProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    file: str
    sha256: str


class SuiteProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    seed_count: int
    seeds: list[SeedProvenance]


class SchemaProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    file: str
    sha256: str


class PackProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    package: str
    version: str
    license: str
    seed_schema: SchemaProvenance
    suites: list[SuiteProvenance]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _repo_relative(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def _build_suite(name: str, seeds_dir: Path) -> SuiteProvenance:
    seeds = []
    for seed_file in sorted(seeds_dir.glob("*.yaml")):
        seed = yaml.safe_load(seed_file.read_text(encoding="utf-8"))
        seeds.append(
            SeedProvenance(
                id=seed["id"],
                file=_repo_relative(seed_file),
                sha256=_sha256(seed_file),
            )
        )
    return SuiteProvenance(name=name, seed_count=len(seeds), seeds=seeds)


def build_manifest() -> PackProvenance:
    """Build the pack manifest from the shipped seed data and package metadata.

    Returns:
        The fully populated manifest model.
    """
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    schema_id = json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))["$id"]
    return PackProvenance(
        package=project["name"],
        version=project["version"],
        license=project["license"],
        seed_schema=SchemaProvenance(
            id=schema_id,
            file=_repo_relative(SCHEMA_FILE),
            sha256=_sha256(SCHEMA_FILE),
        ),
        suites=[_build_suite(name, path) for name, path in SUITE_DIRS.items()],
    )


def render_manifest() -> str:
    """Render the manifest as the exact file content, trailing newline included.

    Returns:
        The JSON document for ``docs/provenance.json``.
    """
    return build_manifest().model_dump_json(indent=2) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the committed manifest matches the shipped seeds instead of writing it",
    )
    args = parser.parse_args()

    content = render_manifest()
    if args.check:
        if not OUTPUT_FILE.exists():
            print(f"MISSING: {_repo_relative(OUTPUT_FILE)}; run tools/generate_provenance.py")
            return 1
        if OUTPUT_FILE.read_text(encoding="utf-8") != content:
            print(f"STALE: {_repo_relative(OUTPUT_FILE)}; run tools/generate_provenance.py")
            return 1
        print(f"OK: {_repo_relative(OUTPUT_FILE)} matches the shipped seed data")
        return 0

    OUTPUT_FILE.write_text(content, encoding="utf-8")
    print(f"wrote {_repo_relative(OUTPUT_FILE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
