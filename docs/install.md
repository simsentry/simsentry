# Install

SimSentry installs with pip into a ROS 2 Humble environment, or runs in the
repository's dev container. The free package runs every free suite on Gazebo
Classic. Pro is a second package from a private index, and your license key
unlocks it.

## Pick an engine

| | Gazebo Classic | Isaac Sim (Pro) |
|---|---|---|
| Package | `simsentry` | `simsentry` and `simsentry-pro` |
| ROS 2 and Nav2 | Humble | Jazzy |
| Simulator | Gazebo 11 | Isaac Sim 5.1 with Isaac Lab 2.3.2 |
| Physics | ODE | PhysX |
| Lidar | a 2-D ray-cast sensor | an RTX lidar |
| Your own robot | a URDF, with an SDF of your own if you have one | a URDF, which SimSentry converts to USD, or your own USD |
| Hardware | CPU only | an NVIDIA RTX GPU ([which ones](requirements.md)) |
| Where it runs | locally, or in CI from the SimSentry CI image | locally, on a GPU host |

Both engines test the TurtleBot3 Waffle unless you name another robot.
Both run the same seeds and gates, and both write the same reports
and replay bundles. A seed runs on `--engine isaac` without edits. A pass on
one engine does not mean a pass on the other, because the engines resolve
physics, contacts and sensor timing differently. Gazebo is the engine for CI:
it needs no GPU, and the CI templates run it. SimSentry has no CI template
for Isaac Sim. To gate on Isaac Sim, run it from your own CI job on your GPU
host ([Isaac Sim from your own pipeline](isaac-host.md#isaac-sim-from-your-own-pipeline)).

## Install the free package

| Requirement | What |
|---|---|
| Host | Linux x86_64 |
| ROS 2 | Humble, with Nav2 |
| Simulator | Gazebo Classic 11 |
| TurtleBot3 packages | `ros-humble-turtlebot3-gazebo`, for the built-in robot profiles |
| `ros2 bag record` | records the contacts the `collisions` gate counts; in `ros-humble-ros-base` and every larger ROS 2 install |
| DDS | Fast DDS (`ros-humble-rmw-fastrtps-cpp`) |
| tf2 | any build except 0.25.23 |
| Python | 3.10 or newer |
| GPU | none |

The dev container and the CI image contain all of these.
[Requirements](requirements.md) says why the run needs Fast DDS
and cannot use tf2 0.25.23.

### Into an existing ROS 2 environment

```bash
pip install simsentry
simsentry version
```

The suites ship inside the package, so you need no clone of the repository.
`simsentry version` prints the installed release, such as `SimSentry v0.1.0`.

### In the dev container

```bash
git clone https://github.com/simsentry/simsentry.git
cd simsentry
docker compose build simsentry-dev
docker compose run --rm simsentry-dev bash

# inside the container:
cd /workspace/src && pip install -e .
```

The container has ROS 2 Humble, Gazebo Classic, Nav2 and the TurtleBot3
packages. It mounts the repository's `src`, `ci`, `docs`, `docker`, `tools`
and `output` folders under `/workspace`.

With either route, go on to [First run](first-run.md).

## Add Pro

### Get a key

Buy a license or start the 14-day trial at
[simsentry.io](https://simsentry.io/#pricing). Your license key and the
package index host arrive by email. The key is one token: it is your runtime
license and your credential for the private index, so there is no account or
password. Keep it secret. Anyone who has it can install Pro and run it
under your license.

### Install the Pro package

Install the free package first, then `simsentry-pro` from the private index:

```bash
pip install simsentry
pip install --upgrade --extra-index-url "https://__token__:<TOKEN>@<index-host>/simple/" 'simsentry-pro>=0.1'
```

`<TOKEN>` is your key, `<index-host>` comes from the email, and `__token__`
is literal. PyPI stays the main index, and the private index serves only
`simsentry-pro`. pip installs the highest version it finds on either index.
Whoever owns the name `simsentry-pro` on PyPI could therefore publish a release
that pip installs in place of SimSentry Pro. SimSentry owns that name, and the
package it publishes there is a placeholder. Its `simsentry-pro` command says
which messages in pip's output show why SimSentry Pro was not installed, and
points to the install command in your purchase email. The command exits with
status 1. `>=0.1` makes pip skip the placeholder and install the release from
the private index. Run the same line again to update while your license is
active.

Each `simsentry-pro` release needs the `simsentry` release of the same
version ([Both packages at one version](versions.md#both-packages-at-one-version)).

If the install fails, pip's output says why:

| pip prints | It means |
|---|---|
| `No matching distribution found for simsentry-pro>=0.1` | pip found no Pro release it could install |
| `401 Error, Credentials not correct` above that line | the private index did not accept your key |
| `WARNING: Retrying` lines above that line | pip could not reach the private index |

If pip prints neither of the last two lines, write to support@simsentry.io.

On an Isaac Sim host, install both packages into Isaac Sim's own Python, as
[Isaac Sim host](isaac-host.md) shows.

### Activate the key

SimSentry reads the key from the `SIMSENTRY_LICENSE` environment variable,
then from `~/.simsentry/license.key`. The variable wins when both are set.

```bash
export SIMSENTRY_LICENSE=<TOKEN>

# or keep it on the machine instead:
mkdir -p ~/.simsentry && printf '%s' '<TOKEN>' > ~/.simsentry/license.key
chmod 600 ~/.simsentry/license.key
```

In CI, store the key as a masked secret and pass it as `SIMSENTRY_LICENSE`.
Never commit it to a file. [CI](ci.md) shows the setting for each CI system.

### Check the install

```bash
simsentry run --suite pro --dry-run
```

The dry run checks the key and loads the 32 Pro seeds without a simulator,
so it works on any machine, with or without ROS 2. It ends with
`Loaded 32 scenarios. --dry-run is set, so no scenario runs.` and exits 0.
Without a valid key it prints a license notice and exits 1.

### Air-gapped runners

On a runner with no network, install from wheels you download on a
connected machine. Download them in the environment the runner installs
into, so pip takes the wheels for its Python and platform. For the SimSentry
CI image, that is SimSentry's own environment in the image. Run the download
with that environment's `pip` and the image's constraints file, so pip takes
the versions the image pins:

```bash
SIMSENTRY_VERSION=0.1.0
SIMSENTRY_IMAGE=ghcr.io/simsentry/simsentry@sha256:bfcb4bab32439bde5ed837c9e8faa9977c8655abd6dd344dd72d44cad0aa8acd   # the image your pipeline runs
docker run --rm -v "$PWD/wheelhouse:/wheelhouse" "$SIMSENTRY_IMAGE" \
  /opt/simsentry/venv/bin/pip download -c /opt/simsentry/constraints.txt \
  "simsentry==$SIMSENTRY_VERSION" "simsentry-pro==$SIMSENTRY_VERSION" \
  --extra-index-url "https://__token__:<TOKEN>@<index-host>/simple/" -d /wheelhouse
```

Copy the `wheelhouse` directory into the directory the job runs in. There, install
from it with `simsentry-install`, the CI image's command that installs into
SimSentry's own environment at the image's pins:

```bash
simsentry-install --no-index --find-links ./wheelhouse "simsentry==$SIMSENTRY_VERSION" "simsentry-pro==$SIMSENTRY_VERSION"
```

A plain `pip download` outside the image takes the newest release of each
dependency, and the image refuses a release newer than its pin, such as a
newer `cryptography`. [Host and network](host-and-network.md) lists what
SimSentry reads from the network at install and at run time.

[Your license](license.md) covers renewal, expiry, the trial, seats and
refunds.
