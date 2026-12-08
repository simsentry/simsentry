# First run

A first run checks the starter suite, runs it on the reference TurtleBot3
and makes one gate fail on purpose. You see a pass, a failure and its replay
before you point SimSentry at your own robot. This page assumes you have
[installed](install.md) SimSentry.

## Check the seeds

```bash
simsentry validate --suite starter --strict
```

`validate` checks each seed without starting a simulator. It prints one row
per seed, with one column per check:

| Column | What it checks |
|---|---|
| Schema | the seed file against the JSON Schema |
| Model | the seed against SimSentry's data model |
| Coherence | that the seed's parts agree:<ul><li>poses and actor paths with the obstacles</li><li>forbidden zones with the start and goal</li><li>the start's and the goal's clearance against the robot's planning radius</li><li>each gate with the route</li><li>each trigger area against the route</li><li>whether the robot can localize along the route</li><li>the time budget with the route's length</li></ul> |
| Envelope | whether the seed's route admits the robot under test at its planning radius ([Seeds your robot cannot fit](robot.md#seeds-your-robot-cannot-fit)) |
| World and Map | that the Gazebo world and the occupancy map build (`--strict` only) |

`validate` ends with `18/18 seeds valid` and exits 0. Below the table, a note
lists each speed limit that is above the robot's top speed, which is
0.26 m/s on the reference TurtleBot3. The robot is not expected to reach
those limits. The note is advisory and fails no seed. `simsentry run` makes
the same checks before it starts the simulator, and a seed that fails one
does not run.

## Run the starter suite

```bash
simsentry run --suite starter
```

The 18 seeds run one after another, and each starts its own Gazebo and
Nav2. By default a run is headless and writes its reports to `./output`.
`--parallel N` runs N seeds at once.
[Requirements](requirements.md) gives the measured run time for
each host size and the number of workers each can take. The
[seed catalog](seed-catalog.md) describes every seed.

## Read the result

The run exits 0 when every scenario passes and 1 when any does not. The
report directory contains:

| Path | What it contains |
|---|---|
| `output/simsentry_results.xml` | the JUnit report, with the measured values and the replay command in each failure |
| `output/summary.md` | a run summary, with each failure's measured value beside its limit |
| `output/replays/<seed_id>/` | the scenario's replay bundle: its seed, world, map, Nav2 parameters, logs and verdicts |

The terminal shows one results row per scenario. Below the table it lists
each failed gate with its replay command, and each error or timeout with the
first line of its message. [Reading a result](results.md) explains every
part of the report.

## Watch a gate fail

The `limits` suite contains one seed, `wh_nav_bas_017`. Its speed ceiling is
0.18 m/s, below the reference TurtleBot3's top speed of 0.26 m/s, so its
`max_speed_mps` gate fails on that robot.

```bash
simsentry run --suite limits
```

The run exits 1, and the terminal reports the failed gate below the results
table:

```text
Failed gates:

  wh_nav_bas_017
    max_speed_mps         over the 0.18 m/s limit (+0.02 m/s tolerance) for 110.33 s from t=18.0 s, peak 0.261 m/s [stream]
    replay: simsentry replay --bundle output/replays/wh_nav_bas_017
```

The line gives how long the robot stayed over the ceiling, when that began,
its peak speed and the source of the reading. [Seeds and gates](seeds-and-gates.md)
explains the tolerance.

## Replay the failure

```bash
simsentry replay --bundle ./output/replays/wh_nav_bas_017
```

A replay runs the scenario again from its bundle, on the engine and the robot
the bundle records. It is a fresh run: it writes a new bundle to
`output/replay_runs/replays/wh_nav_bas_017/` and leaves the one it replays
unchanged. Add `--no-headless` to watch the robot in the Gazebo window. That
needs a Linux desktop with a local display, not a headless container.

## The Pro suites and Isaac Sim (Pro)

With [Pro installed and licensed](install.md), the Pro suites run like the
free ones, alone or together in one run:

```bash
simsentry run --suite pro
simsentry run --suite starter --suite pro
simsentry run --suite limits --suite pro-limits
```

`limits` and `pro-limits` fail by design, as above. Seeds with
[moving people and vehicles](dynamic-actors.md) start them with no extra
flag. Pro also records a rosbag of the drive, on the runs
[Rosbag metrics](rosbag-metrics.md#which-runs-record-a-bag) lists.
[Reading a verdict](results.md#reading-a-verdict) says which gates read it.

The CI templates run Gazebo, and SimSentry has no CI template for Isaac Sim.
Run Isaac Sim on a GPU host set up as [Isaac Sim host](isaac-host.md)
describes, manually or from your own CI job
([Isaac Sim from your own pipeline](isaac-host.md#isaac-sim-from-your-own-pipeline)).
Inside the Isaac Sim container, call SimSentry through Isaac's Python:

```bash
/isaac-sim/python.sh /isaac-sim/kit/python/bin/simsentry run --suite pro --engine isaac
```

The seeds, gates and reports are the same on both engines.
[Requirements](requirements.md) lists the GPUs SimSentry was
measured on.

## Next

[Run options](run-options.md) covers choosing seeds, running them in
parallel or repeated, and the time budgets.
