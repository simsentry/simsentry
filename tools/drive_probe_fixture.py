#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Cut a replay bundle's drive probe into a test fixture.

The fixture holds the bundle's ``drive_probe`` record, the run's status and
error message, and the stamped odometry samples inside the probe's windows. A
test re-derives every measurement and verdict from those samples, so a
recorded failure mode stays covered without shipping the bundle's full
stream.

Usage::

    python3 tools/drive_probe_fixture.py <bundle dir> <fixture dir>
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

from simsentry.adapters.drive_preflight import DRIVE_PROBE_ODOM_LOG_NAME, parse_odom_sample

# Samples kept on either side of a window, so a window's edge samples are never cut.
_MARGIN_S = 0.05


def _windows(record: dict) -> list[tuple[float, float]]:
    windows = [tuple(record["baseline_window_s"])]
    if record.get("forward_window_s"):
        windows.append(tuple(record["forward_window_s"]))
    for step in record.get("yaw_steps", []):
        for key in ("ccw_window_s", "cw_window_s"):
            if step.get(key):
                windows.append(tuple(step[key]))
    return windows


def _documents(text: str) -> list[str]:
    documents, lines = [], []
    for line in text.splitlines():
        if line.strip() == "---":
            if lines:
                documents.append("\n".join(lines) + "\n")
            lines = []
        else:
            lines.append(line)
    return documents


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundle", type=Path)
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()

    result = json.loads((args.bundle / "result.json").read_text(encoding="utf-8"))
    record = result.get("drive_probe")
    if record is None:
        print(f"{args.bundle} has no drive_probe record", file=sys.stderr)
        return 1
    windows = _windows(record)

    with gzip.open(args.bundle / f"{DRIVE_PROBE_ODOM_LOG_NAME}.gz", "rt", encoding="utf-8") as fh:
        samples = [s for d in _documents(fh.read()) if (s := parse_odom_sample(d)) is not None]
    kept = [s for s in samples if any(a - _MARGIN_S <= s.t <= b + _MARGIN_S for a, b in windows)]

    args.fixture.mkdir(parents=True, exist_ok=True)
    (args.fixture / "record.json").write_text(
        json.dumps(
            {
                "status": result["status"],
                "error_message": result.get("error_message"),
                "drive_probe": record,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    with open(args.fixture / "odom.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["t", "x", "y", "yaw"])
        writer.writerows(kept)
    print(f"{args.fixture}: {len(kept)} of {len(samples)} samples in {len(windows)} windows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
