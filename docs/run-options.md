# Run options

`simsentry run` takes the seeds you select and runs each one through the
simulator. This page covers how to select seeds, the options that change how
they run, and the time budget each scenario has.

## Choose what runs

| To run | Use |
|---|---|
| A built-in suite | `--suite starter` (18 seeds) or `--suite limits` (1 seed) |
| A Pro suite | `--suite pro` (32 seeds) or `--suite pro-limits` (1 seed), with a Pro license |
| A directory of your own seeds | `--suite ./my-seeds`, which loads every `.yaml` and `.yml` file in the directory but not in its subdirectories |
| Several suites as one run and one report | `--suite` once per suite |
| One seed | `--seed <file>`, which cannot be combined with `--suite` |
| Only the seeds with given tags | `--tags narrow,zone_compliance`, which runs each seed that has any of the tags |
| The list of seeds and settings, without running them | `--dry-run` |

```bash
simsentry run --suite starter --suite limits --suite ./my-seeds
```

These rules apply whatever you select:

- A Pro suite without a Pro license stops the run before any seed starts.
- A seed file with a YAML error, or a seed that fails the schema or the
  data model, is left out. The run reports the file and the reason in the
  terminal and in every report, and exits 1 whatever the other seeds did.
- Two seed files with the same `id` stop the run with
  `Error loading seeds: Seed id collision: <id> present in both <dir> and <dir>`
  and exit 1. `simsentry validate` checks each seed first, then prints the
  same error below its table and exits 1. Rename one of the seeds.
- A `--tags` filter that matches no seed runs nothing and exits 1, so a typo
  in a CI job's filter fails the job.

## Options

| Option | What it does | `simsentry.yaml` key |
|---|---|---|
| `--parallel N` | runs N seeds at once (default 1) | `parallel` |
| `--reps N` | runs each seed N times and keeps the worst result (default 1) | `reps` |
| `--timeout S` | replaces every seed's time budget with S seconds | `timeout` |
| `--report <dir>` | writes the reports to that directory (default `./output`) | `report_dir` |
| `--format json` or `all` | (Pro) adds the JSON report, or the JSON and HTML reports | `report_format` |
| `--no-headless` | opens the simulator window, which needs a local display and runs one scenario at a time, so not with `--parallel` | `headless: false` |
| `--engine isaac` | runs on Isaac Sim (Pro) | `engine` |
| `--robot <name>` | tests the named robot; without it, the run tests `robot.model` from `simsentry.yaml`, or the TurtleBot3 Waffle | `robot.model` |
| `--tags a,b` | runs the seeds with any of these tags | none |
| `--keep-work-dir` | keeps the run's work directory with every process's logs | none |
| `--config <file>` | reads that file instead of `./simsentry.yaml` | none |

A robot with a model on one engine only, such as Carter, runs on that engine:

| Case | What the command does |
|---|---|
| no `--engine` | uses the robot's engine, whatever `simsentry.yaml` sets, and prints `Engine: isaac, the only engine carter runs on.` |
| `--engine` selects an engine with no model of the robot | `run` stops before any scenario and prints `carter does not run on gazebo. It runs on isaac only.` |

A flag wins over `simsentry.yaml`, and the file wins over the built-in
default. Your site's speed limits and clearance floor (`site:`) and
`robot.top_speed_mps` are set only in the file.
[`simsentry.yaml`](reference/configuration.md) lists every key.

## Parallel workers

On Gazebo, `--parallel N` runs up to N seeds at once. Each worker has its own
ROS domain, Gazebo port, display and work directory, so no worker sees
another's topics. The results come back in seed order, in the same report
directory as a sequential run. A worker that dies ends its seed as an `error`
that reports the worker and how it ended, and the run goes on. When the host
gives fewer than 2 CPUs to each worker, the run starts fewer workers than
requested ([What each Gazebo worker needs](requirements.md#what-each-gazebo-worker-needs)).

On Isaac Sim (Pro), each seed starts its own simulator at `--parallel 1`.
Above 1, N different seeds share one simulator as separate environments, each
with its own Nav2 stack on its own ROS domain (`ROS_DOMAIN_ID + i` for
environment `i`). GPU memory bounds N, not the CPU count. An Isaac run with
`--parallel` above 1 records no rosbag.
[Requirements](requirements.md) lists the GPUs it was measured on.

## Repetitions

`--reps N` runs every seed N times and reports the worst result. A scenario
fails when any repetition fails a gate, whatever the other repetitions did.
When no repetition fails a gate, the worst status wins, in this order from
worst to best: `error`, `timeout`, `passed`. `goal_reached` must
pass in every repetition, and the reported duration is the longest. Use
`--reps` to measure how much your own stack varies, for example a controller
that samples trajectories without a fixed seed.
[Reading a result](results.md) shows where each repetition's evidence goes.

## Time budgets

Each seed sets a time budget, `constraints.max_runtime_s`, and `--timeout S`
replaces it for every seed. The budget applies twice, on two clocks:

| Phase | Clock | What it covers |
|---|---|---|
| Setup | wall clock | the world, Gazebo, the robot's spawn, Nav2 and localization |
| Navigation | simulation time | the drive, from the goal's dispatch, counted on `/clock` |

The setup budget leaves out the conversion of your robot's description. On
Isaac it also leaves out the simulator's start, and any reset or lidar
warm-up step that blocks for a second or more. The run log marks each of
these `outside the setup budget`. A slow host does not shorten the
navigation budget, because it counts simulated time.

Some setup waits are for a message that arrives only while the simulator
steps:

- each topic stream's first message, on both engines
- a bridge topic's first message, on Isaac Sim
- the drive probe's first `/odom` message, on Isaac Sim and for your own robot on Gazebo

Such a wait ends at its limit only once the limit has passed on the wall
clock and on the simulation clock. The time it runs past its limit is left
out of the setup budget. The run log holds a `Sim wait` line for each such
wait, with its time on both clocks.

Three guards stop a simulator that stalls:

| The simulator | The scenario ends as |
|---|---|
| does not advance its clock for 120 s in one of those setup waits, or in one of the drive probe's measurements | an `error` with `simulator_stopped` ([A scenario error](troubleshooting.md#a-scenario-error)) |
| does not advance `/clock` for 120 s during the drive, on Gazebo and on Isaac Sim at `--parallel 1` | a timeout |
| runs the drive past a wall-clock limit: ten times the budget plus 60 s, or four times the budget plus 60 s on Isaac Sim with `--parallel` above 1 | a timeout |

A scenario that runs out of time reports the bound that ended it, in the
JUnit report and in `summary.md`. A Gazebo server that exits ends its
scenario at once as an `error` with `engine_exited`, not as a timeout.
