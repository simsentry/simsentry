# Changelog

All notable changes to SimSentry are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-08

Initial release. The CI templates name this release in two values
([Versions and upgrades](docs/versions.md)):

| Value | 0.1.0 |
|---|---|
| `SIMSENTRY_VERSION` | `0.1.0` |
| `SIMSENTRY_IMAGE` | `ghcr.io/simsentry/simsentry@sha256:bfcb4bab32439bde5ed837c9e8faa9977c8655abd6dd344dd72d44cad0aa8acd` |

A run in this image records the image build
`612de6dfaa715e4d35c4339b9fe30e3a07b0737f-48034676533.1` as `image_build` in
each replay bundle's `metadata.json`.

### Added

#### Suites and seeds

- The `starter` suite of 18 seeds and the `limits` suite of 1 seed, over
  three warehouse archetypes (`tight_aisle`, `mixed_flow`,
  `wide_industrial`) and six floor surfaces
  ([Seeds and gates](docs/seeds-and-gates.md),
  [Seed catalog](docs/seed-catalog.md)).
- The run generates each seed's Gazebo world and occupancy-grid map from
  the seed file when the scenario starts.
- The run passes forbidden zones to Nav2 as a keepout filter mask, and
  speed zones as a speed filter mask. `navigation.keepout_filter` and
  `navigation.speed_filter` turn either off, so you can test your own
  enforcement.
- `simsentry validate` checks seed files against the seed schema without
  starting a simulator ([Writing your own seeds](docs/own-seeds.md)).
- A suite run lists every seed file it left out, with the reason, and exits
  1. It records them in `replays/left_out.json`.

#### Gates and verdicts

- Six gates: `collisions`, `forbidden_zone_entry`, `speed_zone_violation`,
  `min_clearance_m`, `max_speed_mps` and `goal_reached`. Each verdict is
  pass, fail or skip, and a gate that cannot be measured never passes.
- `collisions` counts each change from clear to contact, and never a
  contact with the floor. One impact that trips several sensors at once is
  one collision. A sensor's contact counts again only after it has reported
  clear for 0.25 s of simulation time.
- Both speed gates count sustained excursions. An excursion opens on a
  sample more than 0.02 m/s over the limit, and counts once the speed stays
  over the limit for 0.20 s. A failing verdict states its duration and peak.
- `min_clearance_m` is measured from the world. At each sample of the
  robot's world-frame track, the run places the robot's outline and
  measures to every wall, rack, obstacle and actor SimSentry put in the
  world.
- A clearance verdict reports the nearest body and the instant. Between two
  track samples the gate bounds the clearance the robot could have had.
- When no sample is under the floor, a gap whose bound is under it, or two
  samples more than 0.5 s apart, leaves the clearance gate inconclusive.
- `goal_reached` is Nav2's result, checked against where the robot was when
  Nav2 reported it. A success farther from the goal than the goal checker's
  `xy_goal_tolerance` plus 0.35 m fails as `goal_unverified`.
- Each seed sets its own limits. Of the 52 seeds, 11 set a speed ceiling
  (1.2 m/s on nine, 0.18 m/s on two), 8 post a 0.3 m/s speed zone and 16
  set a clearance floor. A `site:` block in `simsentry.yaml` replaces them
  with your site's numbers.
- A seed gate whose measurement is missing, or whose source stopped
  covering the run, ends the scenario as `gates_inconclusive`, never as a
  pass.
- A seed whose route your robot is too wide to drive ends before the
  simulator starts, as `robot_out_of_envelope`. `simsentry validate
  --robot` prints the widest planning radius each seed admits.
- `simsentry validate --robot` and every run summary list the speed gates
  your robot is not expected to trip. The list is advice, never a verdict.

#### Runs

- `--parallel N` runs seeds in isolated workers, and `--reps N` judges
  each seed on the worst of N runs ([Run options](docs/run-options.md)).
- The drive probe runs before Nav2 starts, on a `custom` robot on Gazebo
  and on every robot on Isaac Sim. It measures the robot's motion with
  nothing commanded, its forward response and its slowest turn in place
  (`drive_probe` in `result.json`).
- A robot that does not move under a forward command is refused before
  Nav2 starts. The message says whether the robot is held in place or its
  drive chain is not wired.
- The run compares the robot's slowest turn in place with the first turn
  step the launched Nav2 parameters allow. A conflict is a warning at
  launch, and a timeout or a missed goal reports it.
- The run sends the goal once the first message has arrived on every topic
  that Nav2 or a gate reads.
- A run that ends without a robot verdict is an error. Its JUnit `type` names
  the cause: the infrastructure, the robot, the configuration, the setup
  budget, an interrupt, a gate with no measurement or a seed the robot
  cannot fit. [Troubleshooting](docs/troubleshooting.md) lists each message
  with its cause and its fix.
- A run refuses to start its simulator beside another process that
  publishes a clock on its ROS domain, or an X server that holds its
  display. The message reports the process.
- A Gazebo run starts fewer workers when they would get fewer than 2 CPUs
  each. The reports state the requested and the actual worker count.
- A worker that dies is reported with its signal or exit code. A seed it
  finished keeps its verdict.
- A CPU-starved Gazebo run ends as `host_cpu_short` unless it keeps its own
  result. Its scenario is retried, and the reports list the retried runs
  ([Troubleshooting](docs/troubleshooting.md)).
- Every ROS 2 process a run starts uses Fast DDS, with a profile SimSentry
  writes. A profile of your own, named by `FASTRTPS_DEFAULT_PROFILES_FILE`,
  stays in force, and the run launches a copy that adds each setting it
  needs.
- A canceled run (SIGINT or SIGTERM) stops every process it started, lists
  every selected scenario in both reports and exits 130.

#### Reports and replays

- A JUnit XML report with the measured values and the replay command in
  each failure, a run summary (`summary.md`) and a results table in the
  terminal ([Reading a result](docs/results.md)).
- A replay bundle per scenario: its seed, world, map, Nav2 parameters,
  behavior tree, recorded streams, every process log and its verdicts.
- `metadata.json` in each bundle records the `simsentry` and
  `simsentry-pro` versions and the CI image build.
- `simsentry replay` runs a bundle's seed again as a fresh run.
  `simsentry report` rebuilds the reports from bundles.
- A bundle whose `metadata.json` or `result.json` does not match the
  release's models stops `simsentry replay` with exit 1. The message reports
  the file, and the field when one field fails.
- `--keep-work-dir` keeps a run's work directory, which the run removes
  otherwise.

#### Your own robot

- A plain URDF and your Nav2 parameters run on Gazebo. The run converts
  the URDF, adds the contact sensors and wires Nav2
  ([Your own robot](docs/robot.md)).
- Your Nav2 file may name nodes with a leading slash and contain wildcard
  blocks. When a block is under a namespace, or a node name has a repeated
  or trailing slash, the run ends with a `ConfigError` before the simulator
  starts.
- `simsentry doctor` checks the URDF and the Nav2 parameters before a
  simulator starts. It reports a `robot_radius` or footprint that does not
  enclose the robot's outline.
- The reference TurtleBot3 Waffle and Burger ship with the Nav2 tune that
  [The reference robot](docs/robot.md#the-reference-robot) lists.

#### CI

- GitHub Actions and GitLab CI templates, and `ci/run-ci.sh` for any CI
  that can run a Linux Docker job, with the CI image on GHCR
  ([CI](docs/ci.md)).
- The GitHub template posts the run summary as a pull request comment and
  on the run's Summary page. The GitLab template keeps it as an artifact.
- `ci/run-ci.sh` exits 1 only when a scenario did not pass, 3 on a failed
  install, and 2 with `Result: NO VERDICT` on a stop before a verdict.
- `ci/run-ci.sh` removes an earlier job's reports and replay bundles from
  `REPORT_DIR` before the run.
- The templates keep each job's ROS 2 traffic inside its container
  (`ROS_LOCALHOST_ONLY=1`, [Host and network](docs/host-and-network.md)).

#### Pro

- 33 seeds: the `pro` suite of 32 seeds and the `pro-limits` suite, which
  contains `wh_nav_adv_033`. They add five encounter families with moving
  people, forklifts and other robots ([Seed catalog](docs/seed-catalog.md)).
- Moving people and vehicles with four behaviors. A trigger area, a lead
  release by the robot's approach, or goal dispatch starts each actor
  ([Moving people and vehicles](docs/dynamic-actors.md)).
- A moving actor's first contact with the robot ends the part of the run
  the gates judge. The reports list the actor, the robot link and the
  instant.
- The scenario generator, which draws seeds from a taxonomy for a robot
  class. `--robot-envelope-m` sets the class as the diameter of the circle
  a robot's outline fits in, 0.70 m by default
  ([Scenario generator](docs/scenario-generator.md)).
- A JSON evidence report with `--format json`, and JSON and HTML reports
  with `--format all` ([Evidence reports](docs/evidence-reports.md)).
- A rosbag of the drive on every Gazebo run and every single-environment
  Isaac Sim run. `max_speed_mps` prefers the bag's value
  ([Rosbag metrics](docs/rosbag-metrics.md)).
- Isaac Sim 5.1 as a second engine, with `--engine isaac`
  ([Isaac Sim host](docs/isaac-host.md)).
- An Isaac Sim start that does not load the world within 300 s is stopped,
  and the run restarts Isaac Sim. The reports note the restart.
- The reference Carter on Isaac Sim, from a copy of NVIDIA's USD files on
  your host. `simsentry isaac-usd fetch` writes the copy, and every run
  checks it. SimSentry does not ship the files.
- Your own robot on Isaac Sim, as a USD, or as the URDF of a two-wheel
  differential-drive robot that the run converts
  ([Your own robot on Isaac Sim](docs/robot-isaac.md)).
- `robot.base_frame` sets the chassis frame of your own robot on Isaac
  Sim. Its lidar may publish a `LaserScan` or a `PointCloud2`, and the run
  publishes `/clock` in place of the asset's own clock node.
- `simsentry validate --robot` and `simsentry doctor` check your own
  robot's USD and its Nav2 base frames on Isaac Sim, by check id, without
  gating a run.
- Every run reads a USD named by an assets root suffix from Isaac Sim's
  assets root. That root is NVIDIA's asset server by default.
- `simsentry isaac-usd build` bakes a USD from a two-wheel
  differential-drive URDF with a planar lidar, and
  `simsentry isaac-usd verify` drives it under PhysX.
- `simsentry-pro` requires the `simsentry` release of its own version. With
  another release installed, every command except `simsentry version` stops
  with exit 2.

### Requirements

- A Linux x86_64 host ([Requirements](docs/requirements.md)).
- Gazebo: ROS 2 Humble, Nav2 and Gazebo 11, as installed in the CI image.
- Isaac Sim (Pro): ROS 2 Jazzy, Isaac Sim 5.1 with Isaac Lab 2.3.2, and an
  NVIDIA RTX GPU.
- 2 CPUs and 14 MiB of `/dev/shm` for each Gazebo worker.
- Python 3.10 or later.

What a verdict shows, and the known limits of the model, are on
[What a verdict shows](docs/verdict-scope.md).
