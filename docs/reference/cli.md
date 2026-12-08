# Command line

`simsentry` is SimSentry's command line: one program with the commands
below, each with its options as the installed CLI prints them. A command
with a `--config` option reads `simsentry.yaml`
([`simsentry.yaml`](configuration.md) gives where it looks and which value
wins). On `run`, `validate`, `doctor` and `replay`, `-v` logs at INFO and
`-vv` at DEBUG, instead of WARNING. `--verbose` is the same option as `-v`.

| Command | What it does |
|---|---|
| [`simsentry run`](#simsentry-run) | Runs a seed or suites, and writes the JUnit report, the run summary and the replay bundles |
| [`simsentry validate`](#simsentry-validate) | Checks seeds without a simulator: the schema, the data model, whether each gate can fire on its route, and whether your robot fits each route |
| [`simsentry doctor`](#simsentry-doctor) | Checks your robot's URDF or USD and its Nav2 file without a simulator. Its findings are advisory. It exits 0 when it ran, and 1 when it finds no `simsentry.yaml` or cannot load it. |
| [`simsentry replay`](#simsentry-replay) | Runs a replay bundle's seed again |
| [`simsentry report`](#simsentry-report) | Rebuilds the reports from a run's report directory |
| [`simsentry generate`](#simsentry-generate) | Writes seeds from the warehouse taxonomy (Pro) |
| [`simsentry isaac-usd`](#simsentry-isaac-usd) | Fetches Carter's USD files, and builds and checks a robot USD for Isaac Sim's bridge (Pro) |
| [`simsentry version`](#simsentry-version) | Prints the installed `simsentry` version, and `simsentry-pro`'s |

::: mkdocs-click
    :module: simsentry.cli
    :command: run
    :prog_name: simsentry run
    :depth: 1
    :style: table

::: mkdocs-click
    :module: simsentry.cli
    :command: validate
    :prog_name: simsentry validate
    :depth: 1
    :style: table

::: mkdocs-click
    :module: simsentry.cli
    :command: doctor
    :prog_name: simsentry doctor
    :depth: 1
    :style: table

::: mkdocs-click
    :module: simsentry.cli
    :command: replay
    :prog_name: simsentry replay
    :depth: 1
    :style: table

::: mkdocs-click
    :module: simsentry.cli
    :command: report
    :prog_name: simsentry report
    :depth: 1
    :style: table

::: mkdocs-click
    :module: simsentry.cli
    :command: generate
    :prog_name: simsentry generate
    :depth: 1
    :style: table

::: mkdocs-click
    :module: simsentry.cli
    :command: isaac_usd
    :prog_name: simsentry isaac-usd
    :depth: 1
    :style: table

::: mkdocs-click
    :module: simsentry.cli
    :command: version
    :prog_name: simsentry version
    :depth: 1
    :style: table
