# Host and network

SimSentry runs on your host as two Python packages and the simulators they
start. A run reaches no SimSentry server. Each network call a capture of
SimSentry's own runs showed is in the table below, at install and at run
time.

## Network calls

| When | What it reaches | Engine |
|---|---|---|
| installing the free package | the Python package index pip uses | both |
| installing Pro | SimSentry's private index, with your key ([Add Pro](install.md#add-pro)) | both |
| checking the license key | nothing. The key is checked offline, by its signature against a public key in the package. | both |
| a run | no SimSentry server | both |
| a Gazebo run | no outside host. gzserver sends discovery packets on the container's own network ([Gazebo's discovery packets](#gazebos-discovery-packets)). | Gazebo |
| `simsentry isaac-usd fetch` | NVIDIA's asset server, or the assets root `--from` points to | Isaac Sim |
| `simsentry isaac-usd build` and `verify` | NVIDIA's asset server | Isaac Sim |
| a run of Carter or a TurtleBot3 | nothing for the robot: the run reads the files on disk | Isaac Sim |
| a run of your own robot named by an assets root suffix | Isaac Sim's assets root, which is NVIDIA's asset server by default, on every run | Isaac Sim |
| a run, by Isaac Sim itself | nothing, with `PRIVACY_CONSENT` set or unset | Isaac Sim |
| the Isaac Lab image's own entrypoint | `api.ngc.nvidia.com`, from Isaac Sim's streaming app. The container command on [Isaac Sim host](isaac-host.md#start-the-container) does not start it. | Isaac Sim |

The key check works on air-gapped runners. [Air-gapped
runners](install.md#air-gapped-runners) shows how to install there.

### Gazebo's model downloads

A run starts gzserver and the Gazebo viewer with Gazebo's online model
database off (`GAZEBO_MODEL_DATABASE_URI` empty), whatever your environment
sets. If your robot's models are in a database of your own, download them
before the run into a directory on `GAZEBO_MODEL_PATH`.

A run refuses a robot that references a file by an `http://` or `https://` URL,
before Gazebo starts ([Your robot on Gazebo](troubleshooting.md#your-robot-on-gazebo)).
Each Gazebo start keeps Gazebo's Fuel downloads in an empty directory of its
own in the work directory (`IGN_FUEL_CACHE_PATH`). So a run reads no file that
an earlier download left on the host.

### Gazebo's discovery packets

Every Gazebo run's gzserver sends Ignition Transport discovery packets to
224.0.0.7, ports 10317 and 10318. It sends them on every network interface
unless `IGN_IP` sets one. `ROS_LOCALHOST_ONLY=1` does not stop them,
because it covers only ROS 2's traffic. In a job container, they reach the
container's own network.

### ROS 2 traffic

A run's ROS 2 processes talk over Fast DDS on the run's ROS domains. With
`ROS_LOCALHOST_ONLY=1`, that traffic stays on the machine's loopback. Inside
a container with a network of its own, that is the container alone. The CI
templates set it. Without it, the processes can reach other machines on the
same network and domain. The Isaac Sim container on [Isaac Sim
host](isaac-host.md#start-the-container) runs with `--network host` and no
`ROS_LOCALHOST_ONLY`, so each run's ROS 2 discovery goes out of the host's
network interface. [Several jobs on one
machine](requirements.md#several-jobs-on-one-machine) says what to set.

## What a CI install pins

| What | Pinned by |
|---|---|
| the `simsentry` and `simsentry-pro` versions, and the CI image with its ROS 2 and Debian packages | `SIMSENTRY_VERSION` and `SIMSENTRY_IMAGE` in the templates ([How a pipeline names a release](versions.md#how-a-pipeline-names-a-release)) |
| every package the install lines take from PyPI | `docker/constraints.txt`, copied into the image as `/opt/simsentry/constraints.txt` |

The image contains a Python environment for SimSentry at `/opt/simsentry/venv`.
Every SimSentry install line runs `simsentry-install`, which installs into
that environment with its own `pip`, `--no-user` and the constraints file.

Of your job's `PIP_*` variables, only the ones that say how to reach an index
reach that install:

- the index, the extra index, no index and find-links
- the trusted host, the certificate, the client certificate and the proxy
- the timeout, the retries, the resume retries, the keyring and no input
- the cache directory, no cache directory and the config file

The install prints the names of the others. Your job's own `pip` commands
still read them. A pip config file still reaches the install. It can add a
package to SimSentry's environment, for example with `requirement` or
`group`. The pins still cover every package SimSentry requires.

The container's own `pip` pins nothing. Your job's own `pip install` lines
resolve as they would outside the image, and leave SimSentry's environment
unchanged. `ros2` and the Nav2 launch run on the image's system Python, which
your job's own installs can change. In a custom image without
`/opt/simsentry/bin/simsentry-install`, `ci/run-ci.sh` installs SimSentry with
the `pip` on `PATH`.

## What a run writes on your host

A run writes its reports, its run log and a replay bundle for each scenario
into the report directory (`--report`, default `./output`). Each scenario's
processes write their files into a work directory under the system temp
directory. The run removes that directory when it ends, unless
`--keep-work-dir` is set ([The run log and the work directory](results.md#the-run-log-and-the-work-directory)).
Beside these two directories, a run writes into the places below. A CI job in a
fresh container starts with none of them.

| Where | What | A later run reads it | Engine |
|---|---|---|---|
| `/dev/shm` | Fast DDS's shared memory, up to 14 MiB a Gazebo worker while it runs ([Shared memory](requirements.md#shared-memory)) | yes, a file that a killed process left behind. Fast DDS opens a port file it finds under its own port number, and resets a port whose owning process no longer exists. On one host, SimSentry force-killed `gzserver` 168 times, and none of the 160 runs that followed ended in an error. | Gazebo |
| `/dev/shm` | Isaac Sim's files and two files that the run's ROS 2 processes memory-map, up to 16,480 bytes together while a run runs, with and without `--parallel 4`. While they live, the `simsentry run` process and the Isaac child each have a `carb-RStringInternals-<pid>` file and a `sem.carb-RStringInternals-<pid>` file. `sem.carbonite-sharedmemory`, `lttng-ust-wait-8` and `lttng-ust-wait-8-0` stay after the run, 8,224 bytes. Listings of `/dev/shm` every 30 s over 936 runs on four hosts showed no Fast DDS file: the run's own Fast DDS profile uses UDP only on Isaac Sim. | yes, the three files that stay. A process killed with SIGKILL also leaves its two `carb-RStringInternals` files (4,128 bytes), and no later process opened or memory-mapped them. No later run removed them. On one host, SimSentry force-killed the Isaac child in 10 runs of the reference Carter and the `simsentry run` process group in 3, each during the drive, and removed nothing. All 16 runs that followed passed. | Isaac Sim |
| `~/.ros/log` | the log files of the ROS 2 nodes a run starts, under new names each run. Set `ROS_LOG_DIR` to move them. | no | both |
| `~/.gazebo`, `~/.sdformat/sdformat.log` and an empty `~/.ignition/` | the logs of Gazebo and its libraries, emptied at each start | no | Gazebo |
| `/tmp/.X11-unix/` | the virtual display's directory, empty after the run | no | Gazebo |
| `~/.cache/simsentry/isaac_assets` | Carter's USD files and its low lidar's, 23 files, written only by `simsentry isaac-usd fetch` ([Fetch Carter's USD files](isaac-host.md#fetch-carters-usd-files)) | yes, every Carter run | Isaac Sim |
| `~/.cache/simsentry/urdf_cache/` | the USD an Isaac Sim run converts from a robot given as a URDF. `SIMSENTRY_URDF_CACHE_DIR` moves it ([The first runs on a new host](isaac-host.md#the-first-runs-on-a-new-host)). | yes, the next run of that robot | Isaac Sim |
| `/isaac-sim/kit/cache/`, `~/.cache/ov/`, `~/.nv/ComputeCache/`, `/var/tmp/OptixCache_<user>/` and `~/.cache/warp/` | Isaac Sim's caches: shaders, meshes, textures and compiled kernels | yes, the shader caches ([The first runs on a new host](isaac-host.md#the-first-runs-on-a-new-host)). The others are not measured. | Isaac Sim |
| `/tmp/launch_params_*` and `/tmp/tmp*` | the parameter files of ROS 2's launch and of Nav2's launch, under new names each launch | no | Isaac Sim |
| `/tmp/pulse-*` and `~/.config/pulse/` | PulseAudio's directory and the link to it, empty after the run | yes, the link | Isaac Sim |

An Isaac Sim run also writes into the two places below. SimSentry has not
measured whether a later run reads them:

| Where | What |
|---|---|
| `~/.nvidia-omniverse/logs/` | Isaac Sim's logs |
| `~/.cache/matplotlib/` | matplotlib's font list, from the report |

A run writes no Python bytecode into the ROS install. On a custom image
whose ROS install contains none, each run's setup takes about 1.5 s longer.
SimSentry's CI image compiles it when the image is built, with
`python3 -m compileall -q -j 0 /opt/ros/humble`.

A Gazebo run killed with SIGKILL also leaves its work directory under a random
name, `/tmp/simsentry_dds_<random>/gzserver_fastdds_profile.xml` and
`/tmp/.X99-lock`. A later run opens neither the directory nor the profile. It
reads the X lock, and refuses to start while the process that holds the lock
lives.
