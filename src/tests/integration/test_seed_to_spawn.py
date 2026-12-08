#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Integration test: seed YAML → generated SDF → Gazebo → robot spawn.

Requires: running inside the SimSentry Docker container with Gazebo available.
NOT a unit test; run manually or in CI, not with `pytest` by default.
"""

import subprocess
import sys
import time
from pathlib import Path

from simsentry.scenarios.loader import load_seed
from simsentry.worlds.generator import generate_sdf_file, params_from_seed
from simsentry.adapters.gazebo import (
    gzserver_log_path,
    launch_gazebo_headless,
    spawn_from_seed,
    kill_gazebo,
    start_paused_world,
)
from simsentry.robot_profile import BUILTIN_ROBOT_PROFILES


def main():
    seed_path = Path("/workspace/src/simsentry/scenarios/seeds/wh_nav_bas_001.yaml")
    print(f"[1/5] Loading seed: {seed_path}")
    seed = load_seed(seed_path)
    print(f"       Seed ID: {seed.id}, archetype: {seed.layout.archetype}")

    print("[2/5] Generating SDF world...")
    params = params_from_seed(seed)
    sdf_path = generate_sdf_file(params, Path("/tmp/integration_test_world.sdf"))
    print(f"       SDF written to: {sdf_path}")

    print("[3/5] Launching Gazebo headless...")
    gz_proc = launch_gazebo_headless(sdf_path, timeout_s=30)

    try:
        start_paused_world(gz_proc, gzserver_log_path(sdf_path))
        print("       Gazebo is running.")

        print("[4/5] Spawning robot...")
        spawn_from_seed(seed, BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"], timeout_s=30)
        print("       Robot spawned successfully.")

        print("[5/5] Checking ROS topics...")
        time.sleep(5)
        result = subprocess.run(
            ["ros2", "topic", "list"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        topics = result.stdout.strip().split("\n")
        required = ["/scan", "/odom", "/cmd_vel", "/clock"]
        missing = [t for t in required if t not in topics]
        if missing:
            print(f"  FAIL: Missing topics: {missing}")
            print(f"  Available: {topics}")
            sys.exit(1)

        print("       All required topics present.")
        print("\n=== INTEGRATION TEST PASSED ===")

    finally:
        print("Cleaning up Gazebo...")
        kill_gazebo(gz_proc)


if __name__ == "__main__":
    main()
