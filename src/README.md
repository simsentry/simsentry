# SimSentry

**A bad nav change should fail the build. Not the warehouse.**

SimSentry is a verification pack for ROS 2 Nav2 robots. It drives your robot
through simulated warehouse scenarios, and each scenario judges the run with
the gates it sets. Each scenario's verdict goes into a JUnit report that your
CI reads. A failed scenario fails the CI job. Every scenario also saves a
replay bundle, so you can run a failed scenario again locally.

The documentation is at [simsentry.io/docs](https://simsentry.io/docs/).

![A SimSentry run failing the collision and clearance gates with its navigation goal reached, printing the one-command replay for the failure and exiting with code 1. Then the run summary, and the robot's recorded track from the replay bundle, plotted for this demo, with the contacts at a shelf marked](https://raw.githubusercontent.com/simsentry/simsentry/main/docs/assets/simsentry_demo.gif)

## The six gates

| Gate | Fails when the robot |
|---|---|
| `collisions` | touches anything other than the floor |
| `min_clearance_m` | comes closer to an obstacle than the clearance floor |
| `max_speed_mps` | drives faster than the speed ceiling |
| `speed_zone_violation` | drives faster than a speed zone's limit inside that zone |
| `forbidden_zone_entry` | enters a forbidden zone |
| `goal_reached` | does not reach its goal |

The speed ceiling, the zone limits and the clearance floor come from the
scenario. The site settings in `simsentry.yaml` replace them for a whole run.
[Seeds and gates](https://simsentry.io/docs/seeds-and-gates/) says how each
gate measures.

## Quick start

[Install](https://simsentry.io/docs/install/) lists what a ROS 2 Humble
environment needs for SimSentry. In such an environment, install the package,
check the starter suite, run it, then watch a gate fail and replay that
scenario:

```bash
pip install simsentry
simsentry validate --suite starter --strict
simsentry run --suite starter
simsentry run --suite limits
simsentry replay --bundle ./output/replays/wh_nav_bas_017
```

The `limits` suite's one scenario, `wh_nav_bas_017`, sets a 0.18 m/s speed
ceiling, below the reference TurtleBot3's top speed of 0.26 m/s. So its
`max_speed_mps` gate fails, and the run exits 1.
[First run](https://simsentry.io/docs/first-run/) explains each step and its
output.

## In the dev container

The dev container has ROS 2 Humble, Gazebo Classic, Nav2 and the TurtleBot3
packages. It mounts the repository's `src`, `ci`, `docs`, `docker`, `tools`
and `output` folders under `/workspace`:

```bash
git clone https://github.com/simsentry/simsentry.git
cd simsentry
docker compose build simsentry-dev
docker compose run --rm simsentry-dev bash

# inside the container:
cd /workspace/src && pip install -e .
```

## Free and Pro

| Feature | Free | Pro |
|---|:-:|:-:|
| `starter` suite (18 seeds) and `limits` suite (1 seed) | ✓ | ✓ |
| `pro` suite (32 seeds) and `pro-limits` suite (1 seed) | ✗ | ✓ |
| Six gates, the JUnit report and the run summary | ✓ | ✓ |
| Replay bundles | ✓ | ✓ |
| CI templates | ✓ | ✓ |
| Gazebo Classic, with your own robot | ✓ | ✓ |
| Isaac Sim, with your own robot | ✗ | ✓ |
| Moving people and vehicles | ✗ | ✓ |
| Scenario generator | ✗ | ✓ |
| HTML and JSON evidence reports | ✗ | ✓ |
| Rosbag metrics | ✗ | ✓ |
| Email support | ✗ | ✓ |

This repository contains the free package. Pro is a second package, and your
license key unlocks it ([Add Pro](https://simsentry.io/docs/install/#add-pro)).
[Pricing and trials](https://simsentry.io/#pricing) are on the website.

## Where to start

| To | Read |
|---|---|
| Install SimSentry and add Pro | [Install](https://simsentry.io/docs/install/) |
| Run your first scenarios | [First run](https://simsentry.io/docs/first-run/) |
| Gate pull requests in CI | [CI](https://simsentry.io/docs/ci/) |
| Read a report and replay a failure | [Reading a result](https://simsentry.io/docs/results/) |
| Learn the scenarios and the gates | [Seeds and gates](https://simsentry.io/docs/seeds-and-gates/) |
| Test your own robot | [Your own robot](https://simsentry.io/docs/robot/) |
| Check hosts, GPU and run sizes | [Requirements](https://simsentry.io/docs/requirements/) |
| See what SimSentry installs, writes and reaches on the network | [Host and network](https://simsentry.io/docs/host-and-network/) |
| Move to a new release | [Versions and upgrades](https://simsentry.io/docs/versions/) |
| Know what a verdict can and cannot show | [What a verdict shows](https://simsentry.io/docs/verdict-scope/) |
| Find a message and its fix | [Troubleshooting](https://simsentry.io/docs/troubleshooting/) |
| Look up an option | [Command line](https://simsentry.io/docs/reference/cli/) and [`simsentry.yaml`](https://simsentry.io/docs/reference/configuration/) |

## What the repository contains

| Path | What it contains |
|---|---|
| `src/simsentry/` | the `simsentry` package, with the seeds, their JSON Schema and the Nav2 parameters it ships |
| `src/tests/` | the tests |
| `ci/` | the GitHub Actions and GitLab CI templates, and `run-ci.sh`, the script that GitLab CI, Jenkins and any other CI run |
| `docker/` | the Dockerfiles of the dev container and the CI image |
| `docs/` | the documentation sources |
| `docs/provenance.json` | every shipped seed file with its content hash, per suite |
| `tools/` | development tools, which the package does not include |

[CONTRIBUTING.md](https://github.com/simsentry/simsentry/blob/main/CONTRIBUTING.md)
says how to report a bug and how to run the tests. Report a bug on the
[issue tracker](https://github.com/simsentry/simsentry/issues). The
[changelog](https://github.com/simsentry/simsentry/blob/main/CHANGELOG.md)
lists the changes in each release.

## Citing SimSentry

If SimSentry contributes to published work, cite the release you used.
[`CITATION.cff`](https://github.com/simsentry/simsentry/blob/main/CITATION.cff)
in the repository root gives the citation. As BibTeX:

```bibtex
@software{kobiolka_simsentry,
  author  = {Kobiolka, Tim},
  title   = {{SimSentry}: simulation-based verification for autonomous warehouse navigation},
  year    = {2026},
  version = {0.1.0},
  url     = {https://simsentry.io}
}
```

## License

The free package is MIT licensed
([LICENSE](https://github.com/simsentry/simsentry/blob/main/LICENSE)).
SimSentry Pro is a separate package under a commercial license
([Your license](https://simsentry.io/docs/license/)).
