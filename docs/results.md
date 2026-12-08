# Reading a result

Every run writes a JUnit report, a run summary and one replay bundle per
scenario, whether it ran in CI, locally or as a replay. This page says where
each one is, how to read a verdict and an exit code, and how to replay a
failure.

## Where the results are

The run writes into its report directory: `./output` by default, and
`./simsentry-output` in the CI templates. `--report` names another directory.

| Path | What it contains |
|---|---|
| `simsentry_results.xml` | the JUnit report, one test case per scenario, each with an `engine` attribute, `gazebo` or `isaac` |
| `summary.md` | the run summary in Markdown, ready for a pull request comment |
| `replays/<seed_id>/` | each scenario's replay bundle |
| `replays/suite_run.json` | when the run started, its wall time and its suites |
| `replays/left_out.json` | the seed files the run left out, when there were any |
| `replay_runs/replays/<seed_id>/` | the bundle of a replay |
| `_reps/rep_<r>/replays/<seed_id>/` | each repetition's bundle on a `--reps` run, on Gazebo and on Isaac Sim at `--parallel 1` |
| `_vectorized_envs/batch_<b>/rep_<r>/attempt_<a>/env_<i>/replays/<seed_id>/` | (Pro) on Isaac Sim with `--parallel` above 1, each environment's bundle, with or without `--reps` |
| `simsentry_results.json` and `report.html` | (Pro) the [evidence reports](evidence-reports.md), with `--format json` or `all` |

[CI](ci.md) shows where each CI system displays the report and keeps the
bundles.

### The run summary

`summary.md` opens with a headline, such as
`SimSentry: 17 of 18 scenarios passed (1 failed)`. A second line lists
the robot, the engine, the suites and the wall time. On Gazebo, two more lines
can follow:

| Line | When | What it says |
|---|---|---|
| `Workers:` | the run sized its `--parallel` workers, or a suite with workers retried a scenario | the actual and the requested worker count, the CPUs counted, and the scenarios retried because they were CPU-starved |
| `CPU waits:` | a suite that ran its scenarios one at a time retried one, or the host does not count how long a thread waits for a CPU | the retries, or that the suite cannot tell whether a run was CPU-starved |

A list under these lines shows each retry that ran with no other run beside
it, and each retry that lowered the worker count.
[Requirements](requirements.md) says when a run is CPU-starved. Then come:

| Section | What it shows |
|---|---|
| Failed scenarios | one row per failed gate with its measured value and its limit, each scenario's name and duration in its first row only, and the replay command |
| Errors and timeouts | the first line of each message, cut at a word to 200 characters, with every whole message in a collapsed block |
| Nav2's report | for a missed goal: Nav2's result, how far off its localizer was, and what it logged ([below](#when-a-goal-fails)) |
| Notes | one per case in the next table |
| Passed scenarios | collapsed at the end, with a line naming the gates the robot is [not expected to trip](#gates-the-robot-is-not-expected-to-trip) |

| A note reports | When |
|---|---|
| a drive limit that can explain the outcome | a scenario timed out or missed its goal, and the drive probe measured the robot's slowest turn above the first turn step its controller allows ([The drive probe](robot.md#the-drive-probe)) |
| a robot that moved on its own | the drive probe saw the robot move with no command |
| zones the navigation stack was never told about, and whether a zone gate judged the run anyway | a seed's zones never reached the navigation stack |
| a moving actor's contact | a moving person or vehicle touched the robot, which ends the part of the run the gates judge ([Moving people and vehicles](dynamic-actors.md)) |
| an actor the route never released | the robot never entered an actor's trigger area, so the actor never moved |
| an actor the robot may not have met as the seed describes | the actor was released while the robot was outside its speed range, it waited short of the robot's lane or at its cleared area, or a bound held its stop short of the robot's line |
| a silent localizer on a pass | the scenario passed, and the `map` to `odom` transform was late or missing for 1.5 s or more of simulation time |
| a restarted Isaac Sim | the first Isaac Sim start did not load the world within 300 s, so the run stopped it and started Isaac Sim again |
| an early goal | the goal went out before AMCL confirmed its localization |
| a skipped gate | a gate had no verdict |
| a `goal_reached` pass on Nav2's report alone | no world-frame track could check Nav2's success ([below](#goal_reached)) |

## Reading a verdict

Each scenario is one JUnit test case. It passes when every gate it sets
passes, fails when any gate fails, and is an error when the run produced no
verdict. A failure lists each failed gate and its measured value:

```text
collisions: FAIL: 2 collisions (max allowed: 0) [contact]
max_speed_mps: FAIL: over the 1.00 m/s limit (+0.02 m/s tolerance) for 3.10 s from t=12.4 s, peak 1.350 m/s [stream]
speed_zone_violation: FAIL: 1 over-limit event (max allowed: 0): over the 0.15 m/s limit (+0.02 m/s tolerance) for 4.30 s from t=137.8 s in zone 0 (pedestrian_crossing), peak 0.265 m/s; zone 0 (pedestrian_crossing) peak 0.265 m/s, over the 0.15 m/s limit (+0.02 m/s tolerance) [stream]
```

The tag at the end reports the data behind the verdict:

| Tag | Source |
|---|---|
| `[contact]` | the contact sensors' stream |
| `[stream]` | the `/odom` messages the run recorded itself |
| `[rosbag]` | (Pro) the full-frequency rosbag ([Rosbag metrics](rosbag-metrics.md)) |
| `[ground-truth]` | the robot's true pose: the chassis track on Isaac Sim, or the pose publisher SimSentry adds to a Gazebo robot with wheel odometry |
| `[nav2]` | Nav2's own report, which no world-frame track could check |

With Pro, `max_speed_mps` reads the run's rosbag first, and the `/odom`
stream the run records only when the bag has no speed value. The zone gates
and `min_clearance_m` read the world-frame track: the engine's ground truth
first, then the bag, then the stream.
[Rosbag metrics](rosbag-metrics.md#which-runs-record-a-bag) lists the runs
that record a bag.

A `collisions` PASS on Gazebo, or a FAIL on a seed whose max is above 0, can
end with `no bumper touches the floor at every physics step, so the run
detects lost contact messages that span less than 0.10 s only when the
recorder's queue overflowed`. The run checks that its recorder lost no contact
message. The full check follows a bumper whose collision shape touches the
floor at every physics step, because that bumper's messages must continue with
no step missing. A robot can have no such bumper, for example when the
simulator reports its caster on the floor only at every other physics step.
The run then detects a loss shorter than the 100 steps the contact sensor
stores only when the recorder's queue overflowed. The count is every contact
the recording holds.

A `min_clearance_m` verdict carries the tag of the track it placed the
robot's outline on, and reports the nearest body and the instant.
[Seeds and gates](seeds-and-gates.md) explains how each gate measures and
its tolerances. When `simsentry.yaml` has a `site:` block, the verdict's
expected value reports the site policy and keeps the seed's own value, as in
`max: 1.50 m/s (site policy; seed 1.20)`.

### The `goal_reached` verdict { #goal_reached }

`goal_reached` is Nav2's result, checked against where the robot was on the
world-frame track when the navigation ended. For a reported success, that is
when Nav2 sent its result. For a timeout or an abort, it is the track's last
sample. The track is the engine's ground truth when it recorded one, else a
Pro rosbag, else the odometry stream.

A reported success counts when the robot was within Nav2's own goal
tolerance plus 0.35 m of the goal. Nav2 judges the goal on the pose its
localizer estimates, and the 0.35 m allows for the error in that estimate.
The tolerance is the goal checker's
`xy_goal_tolerance` in the Nav2 parameters the run launched, or Nav2's
default of 0.25 m when the checker sets none.
[Seeds and gates](seeds-and-gates.md) explains the limit.

| Line | Meaning |
|---|---|
| `PASS: the robot was 0.42 m from the goal when Nav2 sent its result, within 0.60 m: general_goal_checker's xy_goal_tolerance 0.25 m, plus 0.35 m for Nav2's localization error [rosbag]` | Nav2 reported success, and the track confirms it |
| `FAIL: Nav2 reported success with the robot 0.83 m from the goal when Nav2 sent its result, more than 0.60 m: general_goal_checker's xy_goal_tolerance 0.25 m, plus 0.35 m for Nav2's localization error [ground-truth]` | Nav2's localizer believed the robot was at the goal, but it was further away than the limit. The Nav Status column shows `goal_unverified`. |
| `FAIL: Nav2 aborted the goal, and the robot ended 0.18 m from the goal [stream]` | Nav2 gave up, and the line says how far short the robot stopped |
| `PASS: Nav2 reported success; no world-frame track was recorded, Nav2's report not cross-checked [nav2]` | no track could check Nav2's success, and `summary.md` notes it |

When the run cannot place Nav2's result on the simulation clock, it checks a
success when the goal client returned, and the line says
`when the goal client returned`. A recorded position never turns a timeout or
an abort into a pass. A track whose source went silent more than 20 s of
simulation time before the run ended cannot check the goal either, and the
line says so. `result.json` keeps the end pose as `end_pose`, the distance as
`end_distance_to_goal_m`, the instant as `end_pose_instant` and the tolerance
as `goal_tolerance_m`.

### When a goal fails

A failed `goal_reached` lists what Nav2 logged during the drive. The run
reads every WARN, ERROR and FATAL line in `nav2_container.log` after Nav2
began navigating. It keeps each distinct line once, in the order Nav2 first
logged it, with a count. Lines that differ only in their numbers count as
one. The list contains at most 12 lines and says how many more the log contains. It
leaves out routine lines that never say why a drive failed. Examples are
`Goal failed` itself, the loop-rate warnings that most passing drives print
too, and the notices about the goal and progress checkers.

```text
Nav2's log during the drive (nav2_container.log in the replay bundle):
  controller_server: Failed to make progress (3 times)
  behavior_server: Collision Ahead - Exiting Spin (2 times)
  behavior_server: spin failed (2 times)
  planner_server: GridBased: failed to create plan with tolerance 0.50. (4 times)
```

On Jazzy, Nav2's result also contains an error code, which comes first, as in
`Nav2's result: error code 208` for a planner that found no path. On Humble
the result is empty. The lines say what Nav2 ran into, not who is at fault.

On Jazzy, a controller failure that Nav2's stock behavior tree does not
retry ends the goal at once, and its line is in the list. One is MPPI's
`Resulting plan has 0 poses in it.`. No pose of the plan fell inside the
controller's costmap window, which happens when the localizer's pose has
jumped away from the plan. Jazzy's stock tree runs its recoveries only after
an unknown failure, a patience timeout, no progress or no valid control.

The failure also says how far off the localizer was at the end of the run.
The run reads AMCL's last pose once after the drive, and compares it with
the world-frame track at the same stamp:

```text
Localization at the end of the run: Nav2 believed the robot was 1.56 m from where it was [amcl_pose against ground-truth]
```

The line states a distance, not a cause: a lost localizer can be why the goal
failed, or a result of what went wrong first. `result.json` keeps it on every
run as `metrics.end_belief_error`. It has no value when the engine, Nav2 or
the actor driver exited during the drive. It also has none when AMCL
published no new pose, because the robot moved less than its `update_min_d`
and turned less than its `update_min_a`.

### Skipped and inconclusive gates

A gate the seed does not set is `SKIPPED` and does not affect the verdict. A
gate the seed sets is also `SKIPPED` when its measurement is missing. Such a
gate is **inconclusive**, and an inconclusive gate is never a pass:

| Measurement missing | Example |
|---|---|
| a source that never answered | `/odom` sent no message, or the robot has no contact sensor |
| a source that stopped | `SKIP: odom samples do not cover the run (last sample 41 s before the run ended), clearance gate inconclusive` |
| a setting the robot needs | `SKIP: the robot's outline is unknown (set robot.footprint), clearance gate inconclusive` |
| a contact recording that lost messages | the line says which bumper's messages were lost, and between which simulation times |
| an actor's pose | the actors' record has no pose for an actor at a sample the clearance gate reads |
| a gap in the world-frame track | two track samples more than 0.5 s apart, so the clearance between them is unknown |
| a gap that allows a lower clearance | every sample is at or over the floor, but the robot could have come under it between two samples ([Seeds and gates](seeds-and-gates.md)) |

A source counts as stopped when it is silent for more than 20 s of
simulation time. Each source backs its own gates:

| Source | Gates |
|---|---|
| `/odom` | `max_speed_mps` |
| the world-frame track: ground truth when the run records it, else a Pro rosbag's `/odom`, else the `/odom` stream | `speed_zone_violation`, `forbidden_zone_entry`, and `min_clearance_m` with the robot's outline |
| the contact stream, each bumper read for itself | `collisions` |
| a Pro rosbag, when it takes over `max_speed_mps` | that gate, judged on the bag's own samples |
| `/scan` | no gate. It gives the raw lidar minimum and the scan coverage in `result.json`. |

A scenario whose only defect is an inconclusive gate is an error,
`gates_inconclusive: <gate> (<reason>)`, with the JUnit element
`<error type="GateInconclusive">`. Its message lists the bundle files that
contain the source, or says what was missing, such as the robot's outline or
part of the actors' record. A scenario that also failed a gate
stays failed, and its failure lists the unmeasured gates under
`INCONCLUSIVE GATES`. The results table counts both, as in
`2/3 gates passed, 1 inconclusive`.

### Failure and error types

A scenario that ran to a verdict and did not pass is a failure. A scenario
with no verdict is an error, and its JUnit type names its cause.
`result.json` records the same cause as `error_kind`.

A `Timeout` is a failure too, and its message reports the bound that ended the
drive. Only the navigation budget running out in simulation time is a verdict
on the drive. The other three bounds end a drive whose simulator stopped or
ran slowly ([A timeout](troubleshooting.md#a-timeout)).

| JUnit element | Means |
|---|---|
| `<failure type="GateFailed">` | the robot failed a gate |
| `<failure type="Timeout">` | the drive ended on a time bound, which the message reports |
| `<error type="InfrastructureError">` | the simulator, Nav2, another process the run started, or the host |
| `<error type="RobotRefused">` | the robot failed a check before the drive, such as the drive probe, or on Isaac Sim a USD that does not load |
| `<error type="ConfigError">` | a file or setting the run was given, such as a missing Nav2 file, a seed that fails `simsentry validate`, or a Pro seed without a license |
| `<error type="SetupTimeout">` | the setup budget ran out before the goal went out, so the robot never drove |
| `<error type="Interrupted">` | the run got SIGINT or SIGTERM before the scenario finished or started. It stopped every process it started and saved a bundle for the scenario. |
| `<error type="GateInconclusive">` | a gate had no measurement (above) |
| `<error type="RobotOutOfEnvelope">` | no route of the seed admits the robot at its planning radius, or a built-in TurtleBot3's start or goal is nearer an obstacle or a forbidden zone than that radius. Found before the simulator starts ([Seeds your robot cannot fit](robot.md#seeds-your-robot-cannot-fit)). |

A drive probe that reached no verdict because its own `/odom` or `/cmd_vel`
subscriber exited is an `InfrastructureError`, not `RobotRefused`. Its message
reports how the subscriber ended and the last line it printed.

An error's message is the first line of its text. The body contains the whole
text and the last phase the scenario completed. Many messages open with a
name, such as `engine_exited:`, `nav2_exited:`, `second_clock:` or
`gate_stream_not_started`. [Troubleshooting](troubleshooting.md) lists each
name with its cause and its fix.

### Gates the robot is not expected to trip

A speed limit above the robot's top speed, or at most 0.02 m/s under it, is
not expected to trip. The gate still runs, and a FAIL on it counts, because a
robot can briefly exceed its commanded top speed, for example coming out of a
turn. `simsentry validate` lists such gates as a WARN, the run logs them,
`summary.md` lists them, and `result.json` keeps them as `unreachable_gates`.

The top speed comes from `robot.top_speed_mps` when set. Without it, the run
reads it from the Nav2 parameters (`max_vel_x` for DWB, `vx_max` for MPPI,
`desired_linear_vel` for Regulated Pure Pursuit), and then from the built-in
robot profile. On Isaac Sim the shipped TurtleBot3 USDs cap every command at
0.26 m/s (waffle) or 0.22 m/s (burger). A robot converted from a URDF is
capped at `robot.top_speed_mps`, or at 0.5 m/s when it is unset. Without
`robot.top_speed_mps`, the top speed the run reads is at most that 0.5 m/s.
So `simsentry validate`, the run log, `summary.md` and `result.json` list
each speed limit above the cap as not expected to trip. Set
`robot.top_speed_mps` to your robot's real top speed. None of this changes a
gate's limit.

## Exit codes

| `simsentry run` exits | When |
|---|---|
| 0 | every scenario passed, or a dry run found every seed file |
| 1 | any scenario failed, timed out or ended in an error, a seed file was left out, the seeds did not load, a `--tags` filter matched nothing, or a host check stopped the run with `Cannot start run:` ([The run refuses to start](troubleshooting.md#the-run-refuses-to-start)) |
| 2 | the installed `simsentry-pro` needs another `simsentry` release ([Both packages at one version](versions.md#both-packages-at-one-version)) |
| 130 | the run got SIGINT or SIGTERM, from Ctrl-C, a canceled CI job or `docker stop`. It stopped every process it started. Both reports list every scenario the run selected: a scenario that finished keeps its verdict, and the others are `Interrupted` errors ([When a job is canceled](ci.md#when-a-job-is-canceled)). |

`simsentry replay` exits like a run of one scenario, and with 1 when the
bundle does not match the release that reads it.

On Isaac Sim the run starts through `/isaac-sim/python.sh`, and that script
changes two rows of the table:

| With `/isaac-sim/python.sh` | What you get |
|---|---|
| exit codes | 0 as above. 1 in place of 2. After a SIGTERM, 1 or 143 in place of 130 (see SIGTERM). SimSentry has not tested Ctrl-C through the script. When the run exits with any code but 0, the script prints `There was an error running python` and exits 1. |
| SIGTERM | The script does not pass the signal on to the run. Send it to the `python3` process the script started: the run stops, and the script exits 1. Or send it to the script's process group: the run stops, and the signal also ends the script, so its caller gets 143 and no message. A SIGTERM sent to the script alone ends it with 143, and the run keeps going. |

So an exit code of 1 from an Isaac Sim run can also mean a release mismatch
or an interrupted run. The run's last message and the reports say which. An
exit code of 143 means the script itself got the SIGTERM. The reports say
whether the run stopped too.

## Replay a failure

### From a GitHub run

1. Open the failed run and download its `replay-bundles` artifact, or run
   `gh run download <run-id> -n replay-bundles`. The template uploads it only
   when the job fails, and keeps it 14 days.
2. Unzip it. Each seed id is a directory at the archive's root.
3. Use the release the run used. The bundle's `metadata.json` reports it in
   `simsentry_version`, `simsentry_pro_version` and `image_build`.
4. Run `simsentry replay --bundle ./<seed_id>`, with the license set for a
   Pro seed.

A GitLab artifact keeps the whole report path, so its bundles are at
`./simsentry-output/replays/<seed_id>`. A local run's bundles are under
`<report>/replays/`.

### What a replay does

```bash
simsentry replay --bundle ./output/replays/wh_nav_bas_017
```

A replay is a fresh run of the bundle's seed, so its measured values and its
gates' verdicts can differ from the first run's. The world and the map are built
again from the seed. The bundle's `world.sdf` and `map.pgm` are there to
inspect, and the replay does not read them. The engine is the one the bundle
records. The robot is `--robot` when given, else the bundle's robot, else
`simsentry.yaml`'s, else the TurtleBot3 Waffle, so a CI failure replays on
the same robot with no local config. The site policy and the robot's top
speed come from your current `simsentry.yaml`, as for any run. So a replay
with another `simsentry.yaml` than the CI run's can judge differently. The
bundle's `result.json` records the policy the first verdict used. A stack that
varies by its own design, such as a controller that samples trajectories
without a fixed seed, can also reach a different verdict.
`simsentry run --reps N` measures how much it varies
([Repetitions](run-options.md#repetitions)).

The replay writes a new bundle to `replay_runs/replays/<seed_id>/` and leaves
the bundle it replays unchanged. Replaying a bundle that is already in that
directory overwrites it.

[Verdict stability](verdict-scope.md#verdict-stability) states how often a shipped
seed's verdict was measured to repeat.

`simsentry replay` first reads the bundle's `metadata.json` and `result.json`.
A bundle that does not match, after a hand edit or from another release,
stops the replay with exit 1, naming the file and the field.
`simsentry replay --list` lists the bundles in the report directory. Add
`--no-headless` to watch the replay in the Gazebo window, on a Linux desktop
with a local display.

### What a bundle holds

| File | What it contains |
|---|---|
| `seed.yaml` | the seed that ran |
| `result.json` | the full result: every verdict, the metrics, the policy and the end pose. On Gazebo it also contains the run's CPU wait reading under `cpu_wait`, with the longest waits of the threads the run started at its own nice value under `same_priority_waits` ([Requirements](requirements.md)). |
| `metadata.json` | the SimSentry releases, the image build, the times and the environment. On Isaac Sim it also reports which scan source ran (`scan_source`) and, behind a `point_cloud` helper, the converter's height band (`scan_band`). |
| `simsentry_run.log` | the scenario's own log at INFO, whatever `-v` was |
| `nav2_params.yaml` and the behavior tree XML | the Nav2 parameters and the tree the run launched |
| `nav2_container.log` | Nav2's log |
| `gzserver.log` or `isaac_child.log` | the simulator's log |
| `world.sdf`, `map.pgm`, `map.yaml` | the generated world and map |
| `odom.log.gz`, `ground_truth.log.gz`, `contacts.log.gz`, `clock.log.gz` | the streams behind the verdicts and the simulation-time budget |
| `scan.log.gz`, and `scan_low.log.gz` on the reference Carter | the scans, one comma-separated line per scan. No gate reads them. |
| `contact_recorder.log` | the contact recorder's own output, on Gazebo |
| `stack_topic_recorder.log` | the output of the `ros2 bag record` behind the checks for a silent `/cmd_vel` and a silent `map` to `odom` transform |
| `host_counters.json` | the host's CPU, memory and IO pressure, the CPU pressure and throttle counts of the run's own cgroup, and each Nav2 thread's page faults and CPU wait. They are read when the goal goes out, when the drive ends and before the run stops Nav2. |
| `laser_scan.log` or `point_cloud.log`, and `laser_scan_low.log` on the reference Carter | on Isaac Sim, the log of the run's scan publisher behind a `laser_scan` or a `point_cloud` helper: the stamp offset, and every 10 simulated seconds and at the end, the frames it read, left out and published ([The lidar](robot-isaac.md#the-lidar)) |
| `stalled_process.txt` and `kit_crash/` | on Isaac Sim, when the run stopped the Isaac child at a limit. The run writes the child's threads, open files and GPU interrupt counts to `stalled_process.txt`, then sends the child SIGABRT. Isaac Sim's crash reporter then writes the main thread's native frames into `isaac_child.log` and the stack trace of every Python thread into `kit_crash/`. |
| `stalled_start/` | on Isaac Sim, when the run restarted Isaac Sim: the log, the crash report and `stalled_process.txt` of the start that did not load the world |
| `pointcloud_to_laserscan.log`, `scan_merger.log` | on Isaac Sim behind a `point_cloud` helper, the converter's log and, when one ran, the scan merger's |
| `rosbag/` | (Pro) the recorded rosbag |

A bundle also contains the log of each process the run started, such as the
costmap filter servers, the scan converter and the goal client. With
`--parallel` above 1 on Isaac Sim, the bundle contains the batch's
`isaac_child.log`.

A bundle saved after the run got a signal contains its recorded streams
uncompressed, in `.gz` files under the same names. On Gazebo the bundle of a
scenario the signal stopped has no `contacts.log.gz`.

## The run log and the work directory

With `-v` the terminal shows each scenario as 18 numbered phases, and error
messages report the phase they ended in. `simsentry_run.log` in the bundle contains
the same lines whatever `-v` was.

| Phase | Step |
|---|---|
| 1 | Validate the seed |
| 2 | Generate the engine's world file |
| 3 | Inject dynamic actors (Pro) |
| 4 | Generate the map |
| 5 | Launch the simulator. A headless Gazebo run starts its virtual display first. |
| 6 | Spawn the robot |
| 7 | Launch `robot_state_publisher` (Gazebo), then start the contact recorder |
| 8 | Launch Nav2, after the costmap filter servers for the seed's zones |
| 9 | Wait for localization |
| 10 | Start the metrics collector |
| 11 | Start the rosbag recorder (Pro) |
| 12 | Start the actor driver (Pro, Gazebo) |
| 13 | Send the navigation goal and wait for it |
| 14 | Stop the rosbag recorder (Pro) |
| 15 | Stop the metrics collector |
| 16 | Read the navigation result |
| 17 | Evaluate the gates |
| 18 | Clean up (always runs) |

When a phase does not apply to the run, its log line says that the run skips it
and why. A free run skips the rosbag recorder, for example, and a run of a seed with no
dynamic actors skips the actor driver. An Isaac Sim run with `--parallel` above
1 logs only phases 16 and 17 for each scenario.

The setup budget covers the phases before the goal. The navigation budget
starts at phase 13.

While a scenario runs, its processes write into a work directory under the
system temp directory. Its name depends on the run:

| Directory | Run |
|---|---|
| `simsentry_run_*` | a sequential Gazebo run |
| `simsentry_pool_*` | `--parallel` or `--reps` on Gazebo |
| `simsentry_isaac_*` | Isaac Sim at `--parallel 1` |
| `simsentry_vectorized_*` | Isaac Sim with `--parallel` above 1 |

The bundle copies what it needs, and the
run removes the directory when it ends. `--keep-work-dir` keeps it. A bundle that
cannot be saved, for example on a full disk, keeps the directory too, and the
log reports where the scenario's files are.

On Gazebo each scenario's processes write their temporary files into a
`child_files_*` directory in the work directory. The run removes that directory when
the scenario ends, also with `--keep-work-dir`.

## Repetitions in the report

On a `--reps` run, each repetition's bundle is under
`_reps/rep_<r>/replays/<seed_id>/`. One of them is copied to
`replays/<seed_id>/`: the first repetition with the first failed gate, or
else the first at the most severe status. Its `result.json` contains the
aggregate result, `bundle_rep` is the repetition the bundle contains, and
`gate_reps` lists the one behind each gate's verdict.
`reps_determinism.json` beside it records every repetition's verdicts and
whether they all agreed, and any disagreement is logged as a warning. A
verdict from another repetition than the bundle's says so, as in
`[stream] in rep 0 (the replay bundle contains rep 1's run)`. The headings over
Nav2's log and the localization line report the repetition their lines come
from in the same way.

Isaac Sim with `--parallel` above 1 writes these bundles to another path,
also on a run without `--reps`. Each environment's bundle is under
`_vectorized_envs/batch_<b>/rep_<r>/attempt_<a>/env_<i>/replays/<seed_id>/`.
A batch is the group of seeds that run in one Isaac Sim process, and an
attempt is one launch of that process for the batch. The determinism file
beside the copied bundle is named `vectorized_determinism.json`.

An interrupted `--reps` run still reports each seed it started. A repetition
that did not finish counts as an `Interrupted` error, so the seed is an error
unless a finished repetition failed a gate.

## Rebuild the reports

The JUnit report and `summary.md` are built from the bundles and from
`replays/left_out.json`, so you can rebuild them without running anything:

```bash
simsentry report --input ./output --format junit
simsentry report --input ./output --format markdown
```

A rebuilt report matches the run's own report byte for byte. By default it
contains the scenarios already in `simsentry_results.xml`. `--all-replays` adds
every bundle in the directory, for an XML that is stale or missing scenarios. A
bundle whose `result.json` does not match what this release reads is left
out, with a warning that reports the file and the field. `--format json`, `html` and `all`
build the [evidence reports](evidence-reports.md) (Pro).
