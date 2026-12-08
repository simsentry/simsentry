# Contributing to SimSentry

SimSentry takes bug reports and feature requests as GitHub issues. Pull
requests are open to the project's collaborators only, so a change you want
starts as an issue.

## Report a bug

A bug report with the failing scenario's replay bundle lets us run the
scenario again and read the data behind each verdict. Attach:

- the replay bundle, `output/replays/<seed_id>/`. It contains the seed, the
  generated world and map, the Nav2 parameters, the logs and the verdicts
  ([First run](docs/first-run.md#read-the-result)).
- the output of `simsentry version`.
- for a run of your own robot, the output of `simsentry doctor` and, if you
  can share it, your `simsentry.yaml`.

## Run the tests

The unit tests mock every subprocess call, so they need Python 3.10 or later
and no ROS 2, Gazebo or Docker:

```bash
git clone https://github.com/simsentry/simsentry.git
cd simsentry/src
pip install -e ".[dev]"
python3 -m pytest tests/ -q
```

The CI workflow checks formatting and lint with ruff 0.15.20, from the
repository root:

```bash
ruff format --check src tools
ruff check src tools
```

To run scenarios end to end, use the dev container
([Install](docs/install.md#in-the-dev-container)) and go on to
[First run](docs/first-run.md).

The documentation site ([simsentry.io/docs](https://simsentry.io/docs/)) is
built with MkDocs from `docs/`. Its command line reference is generated from
the installed package:

```bash
pip install -r docs/requirements.txt -e src    # from the repository root
mkdocs serve                                   # live preview
mkdocs build --strict                          # stops on any warning
```

## Rules the code keeps

- **ROS 2 through subprocesses only.** The package never imports `rclpy`.
  It calls the ROS 2 command line (`ros2 topic`, `ros2 action`,
  `ros2 launch`, `ros2 run`) in subprocesses.
- **Pydantic models everywhere.** Every data structure is a Pydantic model
  with `extra="forbid"`, never a plain dict.
- **Seeds validate against the versioned JSON Schema**
  (`scenario_seed_v1.schema.json`) before Pydantic parses them.
  [Seeds from another release](docs/versions.md#seeds-from-another-release)
  says how a release treats a seed of another format.
- **Python only.** No C++ and no custom ROS 2 packages.
- **`python3`, never `python`,** in commands and scripts.

## License

The free package is MIT licensed ([LICENSE](LICENSE)).
