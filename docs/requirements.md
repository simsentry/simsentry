# Requirements

A SimSentry host is a Linux x86_64 machine with ROS 2 and the simulator of
the engine it runs. Use this page to size a CI runner, to pick a GPU for
Isaac Sim, and to set up a machine that runs several jobs at once. What a
run sends over the network is on [Host and network](host-and-network.md).

## Supported hosts

SimSentry supports Linux x86_64 hosts, on both engines. Windows and macOS
are not supported hosts. [Install](install.md#install-the-free-package) lists
what a Gazebo host needs, and [Isaac Sim host](isaac-host.md) what an Isaac
Sim host needs.

SimSentry supports ROS 2 LTS releases only: Humble on Gazebo Classic 11, and
Jazzy on Isaac Sim (Pro). Gazebo Classic reached its upstream end of life in
January 2025. SimSentry supports Humble on Gazebo Classic until Humble's end
of life in May 2027.

| Engine | Reference environment | Python |
|---|---|---|
| Gazebo Classic | the repository's dev container and the SimSentry CI image, both on Ubuntu 22.04 | 3.10 or newer |
| Isaac Sim (Pro) | `nvcr.io/nvidia/isaac-lab:2.3.2` | Isaac Sim's own Python 3.11 |

A native install of the same versions is expected to work. Support for any
other setup is best effort.

## The GPU for Isaac Sim

Isaac Sim needs an NVIDIA RTX GPU. The table lists the GPUs and NVIDIA
drivers of the Isaac Sim runs described below it. When each Isaac Sim
process of these runs started, `nvidia-smi` reported 0 % GPU use and at
most 134 MiB of GPU memory in use. The Memory column gives the GPU memory
that `nvidia-smi` reported on each host. These runs used no other GPU or
driver, and no listed model with less memory.

| GPU | Memory | NVIDIA drivers |
|---|---|---|
| RTX 2080 Ti | 22 GB | 570.190 |
| RTX 3060 | 12 GB | 570.133.07, 580.65.06, 580.95.05, 580.173.02 |
| RTX 3060 Laptop | 12 GB | 580.95.05, 580.178.04 |
| RTX 3080 Ti | 12 GB | 580.126.09 |
| RTX 4060 | 8 GB | 570.133.20 |
| RTX 4070 | 12 GB | 560.35.03, 570.181 |
| RTX 4070 Super | 12 GB | 580.126.09 |
| RTX 4080 | 16 GB | 580.178.04 |
| RTX 4090 | 24 GB | 580.178.04 |
| RTX 5060 Ti | 16 GB | 580.126.09, 580.159.03, 580.178.04 |
| RTX 5080 | 16 GB | 580.126.09 |
| RTX 5090 | 32 GB | 580.178.04 |
| RTX A4000 | 16 GB | 580.178.04 |

Nine of these GPUs ran the 3,494 Isaac Sim runs that
[Verdict stability](verdict-scope.md#verdict-stability) counts. The
RTX 4080, RTX 4090, RTX 5080 and RTX 5090 each ran the 52 shipped seeds
once on the reference Carter, the TurtleBot3 waffle and the burger, one
scenario at a time. The RTX 4090 and RTX 5090 then ran the same seeds again
with `--parallel 4`. None of these runs ended in an error. The only
FAILs were the two seeds that fail by design, `bas_017` and `adv_033`
([The suites](seeds-and-gates.md#the-suites)). One run of a seed shows that
the seed runs on that GPU. It does not show how often a verdict varies
there.

`--parallel 4` ran on five of the GPUs: the RTX 3060, RTX 4070 and
RTX 5060 Ti in 1,560 of the runs that Verdict stability counts, and the
RTX 4090 and RTX 5090 once for each seed on each robot. The RTX 4060 host
ran the starter and limits suites only.

NVIDIA's minimum for Isaac Sim 5.1 is a GeForce RTX 4080 with 16 GB, on
driver 580.65.06, the driver NVIDIA tested
([Isaac Sim requirements](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)).
The RTX 4080 in the table is that GPU, on the later driver 580.178.04. Six
of the nine GPUs of the counted runs had less than 16 GB.

On a GPU that another job used at the same time, the reference Carter's runs
failed on `collisions`. On a GPU that its host slowed below its rated clock
frequency, they ended in SimSentry's errors
([A scenario error](troubleshooting.md#a-scenario-error)):

| What the GPU did, on one host each | What the Carter runs did | The result |
|---|---|---|
| a process outside the container held 6,008 MiB of it at 100 % use | the low lidar skipped 45 to 66 % of its render frames, and 19 of 20 runs of one seed failed | a `collisions` FAIL |
| it ran at 423 of 2,100 MHz, with `hw_slowdown` and `hw_power_brake_slowdown` active | 27 of 29 runs ended during the drive | a `stack_input_silent` error |

The run's report does not mention the GPU in either case. `nvidia-smi -q` on
the host shows both: the processes and their memory, and the "Clocks Event
Reasons" section. On hosts whose reference robot runs had no error, at most
131 MiB of the GPU was in use. `SW Power Cap` alone is not the sign, because
it showed on those hosts too.

A run slower than real time is not a fault. On RTX 3060 hosts, Carter's
simulator took 1.01 to 1.81 wall seconds per simulated second, and its runs
had no error.

## What a run needs from ROS 2

### tf2

The run needs tf2 and tf2_ros at any version except 0.25.23. Humble's
0.25.23 packages can deadlock a costmap's transform buffer
([ros2/geometry2#990](https://github.com/ros2/geometry2/pull/990)). Install
0.25.22 or 0.25.24 of both packages. SimSentry's CI image installs 0.25.22.
This command shows the installed build:

```bash
dpkg-query -W ros-humble-tf2 ros-humble-tf2-ros
```

On 0.25.23 a run warns before Nav2 starts, and a transform buffer that
freezes ends the scenario as a `tf2_deadlock` error
([A scenario error](troubleshooting.md#a-scenario-error)).

### Fast DDS

Every ROS 2 process a run starts uses Fast DDS (`rmw_fastrtps_cpp`), on both
engines. The run sets `RMW_IMPLEMENTATION` itself, because its DDS settings
exist only in Fast DDS. When your shell sets another RMW, such as
`rmw_cyclonedds_cpp`, the run replaces it and prints one warning that reports
your value. When rcl cannot load Fast DDS, or `RCL_ASSERT_RMW_ID_MATCHES`
is set to another RMW, every scenario ends as a `ConfigError` that reports the fix
([The run refuses to start](troubleshooting.md#the-run-refuses-to-start)).

A Fast DDS profile of your own, named by `FASTRTPS_DEFAULT_PROFILES_FILE`,
stays in force:

- When it lacks a setting the run needs, the run launches a copy that adds
  it.
- The run log lists the copy and each setting it added.
- Your file on disk is never edited.
- A file that is missing, or that the run cannot read, ends the run as a
  `ConfigError`
  ([The run refuses to start](troubleshooting.md#the-run-refuses-to-start)).

## CPUs, shared memory and run time

### Runner size

How long the suite takes depends more on how many scenarios run at once than
on the core count. The table gives the median wall time of the starter and
limits suites together (19 seeds) on Gazebo, on the TurtleBot3 waffle and
on the burger:

| Cores | Command | Wall time, waffle and burger | `/dev/shm` it needs |
|---|---|---|---|
| 2 | one at a time, as the templates ship, on GitHub's hosted runner | 48 and 54 min | 14 MiB |
| 4 | one at a time | 47 and 54 min | 14 MiB |
| 4 | `--parallel 2` | 23 and 27 min | 28 MiB |
| 8 | `--parallel 4` | 12 and 14 min | 56 MiB |
| 16 | `--parallel 8` | 7 and 8 min | 112 MiB |
| 32 | `--parallel 8` | 7 and 8 min | 112 MiB |

Raise the worker count with the cores. Plan for two cores per worker, up to
eight workers. Read the table as a trend: core count is not the only thing
that differs between two machines. Your own suite's wall time is in the
header line of `summary.md`. [CI](ci.md#workers) says how to set the worker
count in each template.

No run has measured a robot with a camera, so the CPU counts on this page do
not cover one ([Your robot on Gazebo](troubleshooting.md#your-robot-on-gazebo)).

### What each Gazebo worker needs

The run checks the host before any scenario starts:

| Each Gazebo worker needs | When the host has less |
|---|---|
| 2 CPUs | the run starts fewer workers, one for every 2 CPUs, and the suite takes longer |
| about 250 threads, plus 3 for every CPU the container sees, under the container's process cap (`pids.max`, which `docker run --pids-limit` sets) | the run refuses to start |
| 14 MiB of `/dev/shm` ([Shared memory](#shared-memory)) | the run refuses to start |
| a Gazebo master port from 11346 up, outside the host's ephemeral port range | the run refuses to start |
| a ROS domain from 0 to 101 or from 215 to 232 ([Several jobs on one machine](#several-jobs-on-one-machine)) | the run refuses to start |

The run counts the CPUs it may run on, or the container's CPU quota when
that is lower. It then measures for 2 s the CPU time they receive, which
also shows a quota set above the container. A run with one worker is not
checked. A shared memory refusal ends every scenario as a `ConfigError` that
reports the highest `--parallel` that fits. A process cap refusal or a master
port refusal prints one `Cannot start run:` line with the fix. The run then
exits 1 with no report
([The run refuses to start](troubleshooting.md#the-run-refuses-to-start)).

### Shared memory

On the reference robot, each Gazebo worker's Fast DDS processes use up to
14 MiB of `/dev/shm`. A robot stack that starts more ROS 2 processes uses
about 0.6 MiB more for each. Docker gives a container 64 MiB unless told
otherwise, which is enough for four workers.

| Where the run starts | How to raise `/dev/shm` |
|---|---|
| the GitHub template | runs the image with `--shm-size=512m` |
| the GitLab template | remounts the job's `/dev/shm` at 512 MiB. That works on GitLab's hosted `saas-linux` runners, which run privileged. On a runner that is not privileged, set `shm_size` (in bytes) under `[runners.docker]` in its `config.toml`. |
| your own `docker run` | `--shm-size=512m` |
| Docker Compose | `shm_size: 512m` on the service |

A process whose segment still does not fit ends its scenario as a
`ConfigError` ([The run refuses to start](troubleshooting.md#the-run-refuses-to-start)).

### A CPU-starved host

A Gazebo run starts Nav2, the recorders and its other processes at a lower
priority than the simulator. Once a second, it measures how long each of
their threads waited for a CPU. A run is CPU-starved when one of those
threads waited 0.5 s or more in each of 8 seconds within 60 s. Such a run
keeps its result only when all of these hold:

- No other run of the suite was running at the same time. Without `--reps`,
  that is every run at `--parallel 1`, in a suite sized to one worker and in
  a suite of one scenario. With `--reps`, or with more than one worker, it is
  only a run retried after the suite's other runs, even once the suite is
  down to one worker.
- It passed, failed with no stall of the navigation stack, or ran out of its
  navigation budget in simulation time.
- Its localizer's `map` to `odom` transform stayed under AMCL's
  `transform_tolerance` during the drive.

Any other CPU-starved run has no verdict. It ends as a `host_cpu_short`
error, and the scenario is retried:

| What executed at the same time | What the suite does |
|---|---|
| other runs | retries the scenario, and goes on with one worker fewer |
| no other run | retries the scenario after the suite's other runs |

A run under that count is CPU-starved too when all three of these hold:

- The collision gate was skipped because more physics steps passed between
  two messages of one bumper than Gazebo's contact sensor keeps. A bumper
  that touches the floor at every physics step shows that no message was
  lost on its way to the recorder.
- That skipped gate is the only reason the run has no verdict, and no gate
  failed.
- In 3 % or more of the drive, every task of the run's container that could
  run waited for a CPU. The container's own CPU quota did not throttle it.

Such a run also ends as a `host_cpu_short` error and is retried the same
way. The 3 % is about twice the most that 7,619 Gazebo runs on 14 hosts
measured, which is 1.53 %. On a host that does not provide these
measurements, such a run stays inconclusive, and its message says so.

So a suite on a CPU-starved host takes up to its one-worker time, plus its
retries. Set the CI job's time limit for that time. `summary.md` reports the
worker count and the retried runs
([A CPU-starved run](troubleshooting.md#a-cpu-starved-run)).

The kernel has to count each thread's wait (`CONFIG_SCHED_INFO`). The stock
kernels of Ubuntu 22.04 and 24.04, Debian 11 to 13 and GitHub's hosted Ubuntu
runners do. On a host without the count, the suite runs with the requested
worker count and logs this once, in the log and in `summary.md`. Isaac Sim
runs are not checked.

The count does not see a host whose CPUs run slower. Such a host has ended
runs as `nav2_heartbeat_lost` errors the robot did not cause. Lower the
worker count, or give the job more CPUs.
[A scenario error](troubleshooting.md#a-scenario-error) gives each error's
cause and fix.

## Several jobs on one machine

A run at `--parallel N` uses ROS domains `ROS_DOMAIN_ID` to
`ROS_DOMAIN_ID + N - 1`, counted from 0 when the variable is unset
([Parallel workers](run-options.md#parallel-workers)). A different domain
keeps two ROS graphs apart and nothing more. When another run already uses
a Gazebo master port or a display, the run exits with an error that reports
it.

| Setup | What to set | Measured |
|---|---|---|
| two template jobs, each in its own container on CPUs of its own | nothing beyond the CPUs. The templates set `ROS_LOCALHOST_ONLY=1`, which keeps a job's ROS traffic inside its container ([ROS 2 traffic](host-and-network.md#ros-2-traffic)), so both jobs can use domain 42. | 3,000 runs of two such jobs on one machine, each at `--parallel 4` on 8 CPUs of its own, both on domain 42: no run stopped with `second_clock`, and 1 ended in an error in its own Nav2 launch |
| two runs outside containers | its own `ROS_DOMAIN_ID` base for each, far enough apart that their domains do not overlap | not measured |
| two jobs whose containers have no CPUs of their own | nothing makes it safe | not measured |

Two runs on one domain that can reach each other share one ROS graph.
Each spawn request reaches both simulators, and each run receives both
clocks. A run that receives another clock stops with `second_clock`.

The CPU check at the start of a run counts the CPUs its own job may use,
and measures for 2 s the CPU time they receive. A job whose container has no
CPUs of its own counts the whole machine. A job that starts while another
keeps the machine busy measures less, and starts fewer workers. A job that starts
later is not counted, so on a machine too small for both jobs, each can get
too few CPUs. To give each job its CPUs:

- **GitLab:** give each job its own `[[runners]]` entry in the runner's
  `config.toml`, with `limit = 1` and its own `cpuset_cpus` under
  `[runners.docker]`, such as `"0-7"` and `"8-15"`. Set `concurrent` to the
  number of entries. The jobs of one entry share its CPUs.
- **GitHub:** each self-hosted runner runs one job at a time. Add
  `--cpuset-cpus` with that runner's CPUs to the run step's `docker run`.

### Two Isaac Sim jobs on one machine

An Isaac Sim start on one GPU of a machine can stall a simulator that runs on
another GPU of it. Measured on rented machines with several GPUs:

- On one machine (NVIDIA driver 560.35.03), 52 of 58 Isaac Sim starts took
  2 s or more, the longest 31 s. Each started on a GPU with no Isaac Sim
  process for 20 s or more. After a shorter gap the median start took 0.8 s.
- While such a start ran, a simulator on another GPU of that machine stalled
  in 34 of 44 cases, for about as long as the start took.
- Of three other machines that ran two jobs, one showed stalls of about
  2 s, one a weak sign of them, and one none.

During setup, a wait for a message that arrives only while the simulator
steps ends only once its limit has passed on the wall clock and on the
simulation clock. The time such a wait runs over is left out of the setup
budget ([Time budgets](run-options.md#time-budgets)). A stall while Nav2
starts still counts against it. A simulation clock that does not advance for
120 s inside one of these waits ends the scenario as a `simulator_stopped`
error ([A scenario error](troubleshooting.md#a-scenario-error)).

A stall during the drive is left as it is, because the navigation budget
counts simulation time. Of 107 measured runs with a stall of 2 s or more
during the drive, none ended in an error. Of the 97 that had a run of the
same seed and robot without a stall, 96 got that run's verdict.
