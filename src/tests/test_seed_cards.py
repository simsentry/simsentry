# SPDX-License-Identifier: MIT
"""Tests for the clearance floor line a gated seed card carries."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from simsentry.scenarios.loader import BUILTIN_SEEDS_DIR, LIMITS_SEEDS_DIR, load_seed

_SHIPPED_SEEDS = sorted(BUILTIN_SEEDS_DIR.glob("*.yaml")) + sorted(LIMITS_SEEDS_DIR.glob("*.yaml"))
_FLOOR_LINE = re.compile(r"^# Clearance floor: (\d+\.\d+) m, .+ in \d+( of \d+)? runs\b")


def card_floor_lines(seed_path: Path) -> list[str]:
    """Return each ``# Clearance floor:`` field of a seed file's header card, its wrapped lines joined."""
    fields: list[str] = []
    in_floor = False
    for line in seed_path.read_text().splitlines():
        if not line.startswith("#"):
            break
        if line.startswith("# Clearance floor:"):
            fields.append(line)
            in_floor = True
        elif in_floor and line.startswith("#   "):
            fields[-1] += " " + line[1:].strip()
        else:
            in_floor = False
    return fields


@pytest.mark.parametrize("seed_path", _SHIPPED_SEEDS, ids=lambda p: p.stem)
def test_card_floor_line_matches_the_gate(seed_path: Path) -> None:
    """A gated card states its floor once, equal to the gate, with the runs behind it; an ungated card states none."""
    gate = load_seed(seed_path).gates.min_clearance_m
    lines = card_floor_lines(seed_path)
    if gate is None:
        assert lines == []
        return
    assert len(lines) == 1, lines
    match = _FLOOR_LINE.match(lines[0])
    assert match is not None, lines[0]
    assert float(match.group(1)) == pytest.approx(gate.min)
