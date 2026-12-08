# Evidence reports (Pro)

The evidence reports present a run's results for people and for tools: an
HTML file to share with a reviewer, and a JSON document for dashboards and
audit pipelines. `simsentry report` builds them from the bundles in any
report directory, and `simsentry run` can write them as it runs.

```bash
simsentry report --input ./output --format html
simsentry report --input ./output --format json
simsentry report --input ./output --format all
```

`simsentry run --format json` writes the JSON beside the JUnit report, and
`--format all` writes the JUnit, JSON and HTML reports together. A run that
gets SIGINT or SIGTERM writes neither the JSON nor the HTML report, and
prints the `simsentry report` command that writes them
([When a job is canceled](ci.md#when-a-job-is-canceled)). Both formats
need `simsentry-pro` and a valid license. Without them, `--format json`,
`html` and `all` print a license notice and exit 1. `--format junit` works on
the free package.

## The HTML report

`report.html` is one self-contained file, with no outside CSS or JavaScript,
that prints cleanly.

| Part | What it shows |
|---|---|
| Header | the robot, the engine and the suites, with the error count split into inconclusive gates and robots too wide. On Gazebo it also has the `Workers:` text of `summary.md`, or the retries of a suite that ran its scenarios one at a time ([The run summary](results.md#the-run-summary)). |
| Coverage rollup | the scenarios across warehouse archetypes, floor surfaces and gate types |
| Scenario table | each scenario's status, such as `ERROR: config`, `INTERRUPTED` or `ROBOT TOO WIDE`, with its speed, clearance and collision values and their source tags |
| Gate verdicts | each scenario's verdicts, expandable, with `NOT SET` on a gate the seed sets no threshold for, and with notes on the gates the robot is not expected to trip, on zones the navigation stack was never told about, on a moving actor's contact, on a `map` to `odom` transform late or missing in a passing scenario, and on a restarted Isaac Sim |
| Charts | speed and clearance over time. On a long run the line is the mean of each interval and the band spans the interval's lowest and highest sample. The speed chart comes from the source `max_speed_mps` was judged on, so a run with no rosbag gets a `[stream]` chart. The clearance chart comes from the world-frame track the clearance gate read. |
| Trace matrix | which requirement tags were exercised against which gates, and whether they passed, failed or were skipped, with the most exercised tags first |

A pass on a gate the robot is not expected to trip counts as
`not expected to trip` in the rollup and the matrix. It is counted
separately from the gates the run exercised.

## The JSON report

`simsentry_results.json` is one document with `schema_version: 1`, the
suite's totals and a `scenarios` array:

| Field | What it contains |
|---|---|
| `tests`, `passed`, `failed`, `errors`, `timed_out` | the counts |
| `total_scenario_time_s` | the sum of the scenarios' run times |
| `suite_wall_time_s` | the suite's real elapsed time, or `null` when the run recorded none |
| `cpu_sizing` | on Gazebo, the requested and the actual worker count and the CPU budget they were sized to, or `null` when the run sized no workers |
| `cpu_wait` | on Gazebo, whether the host counts how long a thread waits for a CPU, the worker count the suite started and ended with, each scenario it retried because it was CPU-starved, and whether a retry was CPU-starved too. `null` on Isaac Sim. |
| `scenarios[]` | each scenario's full result: its gate verdicts, and the run's own metrics with the clearance at each sample of the world-frame track. With a rosbag, the metrics also contain the bag's speed samples and track ([Rosbag metrics](rosbag-metrics.md#what-is-measured)). |

Its keys are sorted, and two reports from the same bundles are byte for byte
the same, so a diff between two runs shows only what changed. To list every
seed that did not reach its goal:

```bash
jq '.scenarios[] | select(.nav_status != "succeeded") | .seed_id' \
   output/simsentry_results.json
```
