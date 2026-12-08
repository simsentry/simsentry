# Isaac Sim host (Pro)

An Isaac Sim host is a Linux machine with an NVIDIA RTX GPU that runs the
Isaac Lab container. You set it up once, then run seeds on it with
`--engine isaac`. SimSentry has no CI template for Isaac Sim, so you start
these runs yourself, manually or from your own CI job
([Isaac Sim from your own pipeline](#isaac-sim-from-your-own-pipeline)). The
seeds, gates and reports are the same as on Gazebo.

## What the host needs

| Requirement | What |
|---|---|
| Host | Linux x86_64 |
| CPU | AVX2 and FMA. Jazzy's `nav2_mppi_controller` stops with SIGILL without them. A Xeon E5 without a v3 or later suffix has neither. |
| GPU | an NVIDIA RTX GPU that no other job uses while SimSentry runs ([the GPUs measured](requirements.md#the-gpu-for-isaac-sim)). An Isaac Sim job on another GPU of the same machine can still stall the simulator ([Two Isaac Sim jobs on one machine](requirements.md#two-isaac-sim-jobs-on-one-machine)). |
| NVIDIA driver | a driver of the 560, 570 or 580 branch, the branches SimSentry was measured on ([the GPUs measured](requirements.md#the-gpu-for-isaac-sim)). Driver 595.x stops Isaac Sim's renderer at boot. |
| Driver install | a full install with the driver's GLX and Vulkan libraries. A headless driver gives the container only `libcuda`, and Isaac Sim then starts with no GPU device. |
| Container runtime | Docker with the NVIDIA Container Toolkit |
| Image | `nvcr.io/nvidia/isaac-lab:2.3.2` (Isaac Sim 5.1, Isaac Lab 2.3.2) |
| SimSentry | `simsentry` and `simsentry-pro`, with a license key |

A headless run needs the GPU as much as a run with a window. The RTX lidar
is rendered, so the renderer works whether or not a window is open.

A **cloud GPU instance** needs no hardware of your own, and most providers
boot a Docker image of your choice. Watch for:

- the cost per hour of uptime
- a disk that is lost with the instance, so script the setup below
- a GPU shared with other tenants ([Requirements](requirements.md#the-gpu-for-isaac-sim)
  says what that did to the runs measured)

A **local Linux workstation** costs nothing per hour and puts no remote shell
between you and the run. Its NVIDIA driver and image are yours to keep up to
date.

## Start the container

```bash
docker run --gpus all --rm -it \
  --network host \
  -e ACCEPT_EULA=Y \
  --entrypoint bash \
  -v "$PWD":/workspace/dev \
  nvcr.io/nvidia/isaac-lab:2.3.2
```

`--entrypoint bash` gives you a shell. The image's own entrypoint,
`/isaac-sim/runheadless.sh`, starts Isaac Sim's streaming app and hands it
any command you add, so no shell starts without it. `ACCEPT_EULA=Y` accepts the license agreement of NVIDIA's image. NVIDIA's own
example also sets `PRIVACY_CONSENT=Y`, which opts in to NVIDIA's data
collection. SimSentry does not need it. SimSentry starts Isaac Sim with Kit's
crash upload turned off, so a crash report stays on the host, in the replay
bundle. The `-v` line makes your working
directory `/workspace/dev` in the container.

Isaac Sim's Python is `/isaac-sim/python.sh`. The image points `pip` and
`python3` at it in interactive shells only, so a script calls
`/isaac-sim/python.sh` by its path.

## Install ROS 2 Jazzy

The Isaac path runs ROS 2 Jazzy's Nav2. The image contains Isaac Sim's own
ROS 2 bridge, but not the `ros2` command line or Nav2. Its `apt` has no ROS 2
repository. Add the repository with the steps of ROS's own
[Ubuntu install page for Jazzy](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html),
without `sudo`, because the container's shell runs as root. Then install
three packages:

```bash
apt update && apt install -y software-properties-common curl
add-apt-repository -y universe
export ROS_APT_SOURCE_VERSION=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest | grep -F "tag_name" | awk -F'"' '{print $4}')
curl -L -o /tmp/ros2-apt-source.deb "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.$(. /etc/os-release && echo ${UBUNTU_CODENAME:-${VERSION_CODENAME}})_all.deb"
dpkg -i /tmp/ros2-apt-source.deb
apt update
apt install -y ros-jazzy-ros-base ros-jazzy-nav2-bringup ros-jazzy-pointcloud-to-laserscan
```

| Package | What SimSentry uses it for |
|---|---|
| `ros-jazzy-ros-base` | the `ros2` command line, `ros2 bag record` and the daemon |
| `ros-jazzy-nav2-bringup` | the Nav2 stack under test |
| `ros-jazzy-pointcloud-to-laserscan` | `/scan`, made from the RTX lidar's point cloud |

With `--rm`, each new container starts from the image again. It needs this
apt step, the pip installs below and the Carter fetch again, so put them in
a setup script. Mount the Carter copy's directory from the host to fetch it only
once.

## Install SimSentry

Install both packages into Isaac Sim's Python:

```bash
/isaac-sim/python.sh -m pip install simsentry
/isaac-sim/python.sh -m pip install --upgrade --extra-index-url "https://__token__:<TOKEN>@<index-host>/simple/" 'simsentry-pro>=0.1'
```

[Install](install.md) explains `<TOKEN>` and `<index-host>`, and how to
activate the key. pip reports a version conflict between `usd-core`, which
`simsentry-pro` uses outside the Isaac Sim process, and NVIDIA's
`nvidia-srl-usd` packages. It also reports that `nvidia-srl-usd-to-urdf`
requires an older `lxml` than the image holds. SimSentry does not use the
`nvidia-srl-usd` packages, so you can ignore both conflicts.

## Set the bridge variables

Isaac Sim's ROS 2 bridge needs three variables. Set them after you source
ROS 2 and before the run starts:

```bash
source /opt/ros/jazzy/setup.bash
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export LD_LIBRARY_PATH=/isaac-sim/exts/isaacsim.ros2.bridge/jazzy/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/isaac-sim/exts/isaacsim.ros2.bridge/jazzy/rclpy:${PYTHONPATH:-}
```

Each line adds to the existing value through its `:${VAR:-}` ending.
`source /opt/ros/jazzy/setup.bash` puts the system ROS 2 libraries on
`LD_LIBRARY_PATH`, and an export that replaces the value removes them.
The Nav2 launch then exits with code 1. `simsentry run` sets
`RMW_IMPLEMENTATION` itself, but `simsentry isaac-usd verify` uses your
shell's value, so keep the export.

In that shell, `ros2 daemon stop` fails with
`ModuleNotFoundError: No module named 'rclpy._rclpy_pybind11'`, because the bridge's Python 3.11
`rclpy` comes first. Run your own `ros2` commands in a shell without the
bridge variables. Between runs you need no cleanup: each run resets the ROS 2
daemon and stops the processes it started. A run killed with SIGKILL, for
example by the kernel's out-of-memory killer, cannot do that. It can leave
ROS 2 processes and Nav2 servers running, and those can break the next run.
Start a fresh container after such a kill. The files such a kill leaves in
`/dev/shm` are listed in
[What a run writes on your host](host-and-network.md#what-a-run-writes-on-your-host).

## Fetch Carter's USD files

The built-in Carter robot runs from a copy of its USD files and its low
lidar's on the host, 23 files and 16.4 MB. Write the copy once on every host
that runs Isaac Sim:

```bash
/isaac-sim/python.sh /isaac-sim/kit/python/bin/simsentry isaac-usd fetch
```

The command reads the files from NVIDIA's asset server and checks each
against the size and sha256 that SimSentry Pro pins. It starts no Isaac Sim
and needs no license key. It keeps a file that already matches, so running it
again changes nothing. A run of a TurtleBot3 or of your own robot does not
need the copy.

| Point | Detail |
|---|---|
| What it contains | Carter's USD, `/Isaac/Samples/ROS2/Robots/Carter_ROS.usd`, and the 18 files it references. NVIDIA's `/Isaac/Sensors/Slamtec/RPLIDAR_S2E/Slamtec_RPLIDAR_S2E.usd` and the 3 files it references, from which the run builds Carter's low lidar ([Carter's low lidar](robot.md#carters-low-lidar)). |
| Where the copy is | `~/.cache/simsentry/isaac_assets/5.1`. `SIMSENTRY_ISAAC_ASSETS_DIR` points to another directory in place of `~/.cache/simsentry/isaac_assets`. Set it for the fetch and for the run. Delete the directory to remove the copy. |
| What a run checks | every file's size and sha256 again, before Isaac Sim starts, so every host runs the same Carter |
| A missing or changed copy | each scenario ends in Phase 1 as a `config` error before Isaac Sim starts, reporting the file and the command. A symlink in the copy counts as changed. |
| Whose files they are | NVIDIA's, under the [NVIDIA Isaac Sim Additional Software and Materials License](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/common/license-isaac-sim-additional.html), which grants use "in systems with NVIDIA GPUs". Fetch them on the host that runs Isaac Sim, and keep the copy out of CI caches and container images. |
| A container that starts clean | it has no copy. Fetch again in each new container, or mount the directory from the host. |
| Another source | `--from` reads the files from another assets root: an `http` or `https` URL, or a local directory with the same layout. A site that serves Isaac Sim's assets from its own Nucleus exports the 23 files to a directory first. |
| NVIDIA's offline asset packs | of the Isaac Sim 5.1.0 packs, only the Complete pack's file list contains `Isaac/Samples/ROS2/Robots/Carter_ROS.usd` ([Local Assets Packs](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_faq.html)). The fetch has not been run against a pack. |
| A file NVIDIA replaces | the fetch stops at that file and reports it, until a SimSentry Pro release pins the new file. A host that already has the copy keeps running. |

## Your own robot named by a suffix or a URL

When your own robot's `robot.isaac_usd_path` is an assets root suffix, such as
`/Isaac/Samples/ROS2/Robots/MyRobot.usd`, every run reads the robot from Isaac
Sim's assets root. By default that root is NVIDIA's asset server, so the host needs
that server for every such run. A robot named by a URL is read from that URL
on every run. [Your own robot on Isaac](robot-isaac.md) covers the
forms of `robot.isaac_usd_path` and what a failed read reports.

## The first runs on a new host

Two steps take longer the first time. Neither counts against a scenario's
setup budget, and the run log marks each with `outside the setup budget`.

| Step | What happens | Log line |
|---|---|---|
| Shader compile | Isaac Sim compiles its RTX shaders in a new host's first runs. On 15 rented hosts, the first run took 17 s to 304 s to start the engine and render its first frames. Later runs took 10 s to 38 s. Each host had started Isaac Sim once before, for a short GPU check. | `Engine started in N s, outside the setup budget` or `The renderer's first frames took N s, outside the setup budget` |
| URDF conversion | a robot given as a URDF is converted to USD on its first run. That took 13 s to 25 s on 5 hosts, and longer on a host's first Isaac Sim start. The result is cached in `~/.cache/simsentry/urdf_cache/`, keyed by the URDF, the files in its mesh directories and the conversion values. `SIMSENTRY_URDF_CACHE_DIR` moves the cache. | `Robot profile resolved in N s, outside the setup budget` |

Then run seeds as [First run](first-run.md) shows for Isaac Sim.

## Isaac Sim from your own pipeline

The CI templates run Gazebo. SimSentry has no CI template for Isaac Sim, and
it has not run Isaac Sim under a CI runner. Your own CI job on the GPU host
runs the steps on this page. It also has to do four things:

| The job has to | Why |
|---|---|
| repeat the setup in each new container | a container started with `--rm` starts from the image again ([Install ROS 2 Jazzy](#install-ros-2-jazzy)). Mount the directory that holds your copy of Carter's USD files from the host. |
| read the reports, not only the exit code | `/isaac-sim/python.sh` exits 1 whenever the run exits with a nonzero code. So its exit code does not distinguish a failed scenario from a version mismatch between `simsentry` and `simsentry-pro` or an interrupted run ([Exit codes](results.md#exit-codes)). |
| send the cancel signal to the run itself | the script does not forward SIGTERM to the run. A SIGTERM sent to the script alone ends the script, and the run keeps running on the GPU. SimSentry has not tested Ctrl-C through the script ([Exit codes](results.md#exit-codes)). |
| run one Isaac Sim job on the machine at a time | on a GPU that another job used at the same time, the reference Carter's runs failed on `collisions`. When Isaac Sim started on another GPU of the same machine, the running simulator stalled ([The GPU for Isaac Sim](requirements.md#the-gpu-for-isaac-sim), [Two Isaac Sim jobs on one machine](requirements.md#two-isaac-sim-jobs-on-one-machine)). |
