# Your own robot

Your own robot is the robot and the Nav2 parameters that `simsentry.yaml`
names in place of SimSentry's reference robot. The seeds describe the
warehouse and the gates, never the robot. So the same seeds judge your robot
as they judge the reference robot, and each verdict is on your robot and its
parameters. You point SimSentry at your URDF and your Nav2 parameters, check
both, and run one seed.
[Your own robot on Isaac Sim](robot-isaac.md) covers what a USD needs (Pro).

## Pick the robot

| `robot.model` | Robot | Engine |
|---|---|---|
| `turtlebot3_waffle` | the TurtleBot3 Waffle, the default and the [reference robot](#the-reference-robot) | Gazebo, Isaac Sim (Pro) |
| `turtlebot3_burger` | the TurtleBot3 Burger | Gazebo, Isaac Sim (Pro) |
| `carter` | NVIDIA's Carter (Pro) | Isaac Sim |
| `custom` | your robot, from the files `simsentry.yaml` names | Gazebo, or Isaac Sim from a USD or a URDF (Pro) |

`--robot <model>` on `simsentry run` and `simsentry validate` replaces
`robot.model`. A minimal file for your own robot:

```yaml
version: 1

robot:
  model: custom
  urdf_path: ./robots/my_robot.urdf

navigation:
  nav2_params: ./config/nav2_params.yaml
```

The [`simsentry.yaml` reference](reference/configuration.md) lists every key,
where each command looks for the file
([Where a command finds it](reference/configuration.md#where-a-command-finds-it))
and how a relative path in it is read.

## Your URDF on Gazebo

SimSentry reads a plain URDF, converts it to SDF with `gz sdf -p` and spawns
the SDF. To use an SDF of your own, set `robot.sdf_path` beside
`robot.urdf_path`, which skips the conversion.

### Flatten xacro first

SimSentry does not run xacro. It refuses a xacro file on both engines before
any simulator starts: by the `.xacro` suffix, and by `${...}`, `$(...)` or
`<xacro:` in a file of any name. Flatten yours with the command the refusal
reports:

```bash
xacro my_robot.urdf.xacro -o robots/my_robot.urdf
```

A xacro that includes files by `$(find <package>)` needs that package built
and sourced first (`colcon build`, then `source install/setup.bash`).
Otherwise `xacro` stops with `PackageNotFoundError`. The xacro's own
arguments go on the same line, such as `use_ros2_control:=false`.

### What SimSentry reads from the URDF

| Part | Read from | `simsentry doctor` check |
|---|---|---|
| Outline | every `<box>`, `<cylinder>` and `<sphere>` collision shape and every STL or OBJ collision mesh, placed through its joint chain and merged into one plan-view polygon | `robot-outline-unknown`, `robot-mesh-unreadable` |
| Lidar origin | the lidar link | `robot-scan-offset-unknown` |
| Spawn height | the same shapes, in the SDF | |
| World pose for the zone and clearance gates | `/odom` from `gazebo_ros_diff_drive` at its default `odometry_source` of 1, the robot's world pose | `diff-drive-odometry-source` |

The outline decides whether the robot fits a seed's route
([below](#seeds-your-robot-cannot-fit)). The clearance gate places the
outline on the robot's world pose and measures its distance to every body
SimSentry put in the world ([Clearance](seeds-and-gates.md#clearance)).

With `<odometry_source>0</odometry_source>`, the plugin publishes wheel
odometry that starts at zero where the robot spawns. SimSentry then adds a
50 Hz ground-truth pose publisher (`libgazebo_ros_p3d`) to the robot for the
run. The zone and clearance gates read it, and their verdicts are tagged
`[ground-truth]`. A robot with no `gazebo_ros_diff_drive` plugin gets the
same publisher. Nav2 still reads your wheel odometry.

### Set the outline yourself

Two keys replace what SimSentry read from the URDF, each on its own. Use
them in these cases:

- a collision mesh is one SimSentry cannot read
- the collision shapes are a rough stand-in for the body
- the lidar link is not at the sensor's origin

```yaml
robot:
  model: custom
  urdf_path: ./robots/my_robot.urdf
  footprint: [[0.25, 0.20], [0.25, -0.20], [-0.25, -0.20], [-0.25, 0.20]]
  scan_offset: {x: 0.15, y: 0.0, yaw: 0.0}
```

| Key | What it is | What reads it |
|---|---|---|
| `robot.footprint` | the body polygon in `base_link`, x forward and y left, in meters | the clearance gate and the route check |
| `robot.scan_offset` | the lidar origin in the same frame, with `yaw` the heading of the lidar's zero ray in radians | On Gazebo, `simsentry doctor` reports it with the outline, and warns with `robot-scan-offset-unknown` when it is not set and the URDF has no lidar link. No gate reads it. On Isaac Sim the scan merger reads it ([The lidar](robot-isaac.md#the-lidar)). |

Each key wins over the value read from the URDF, which wins over the
built-in profile's.

### Collision meshes

SimSentry reads binary and ASCII STL files and OBJ files, with the `scale`
the URDF or SDF gives the mesh. It finds a mesh file by its reference:

| Reference | Where SimSentry looks |
|---|---|
| a plain path | as written. A relative path is read from the URDF's directory, and for the spawn height from the SDF's directory first. |
| `file://` | the path it points to |
| `model://` | `~/.gazebo/models`, then each `GAZEBO_MODEL_PATH` entry in order, as Gazebo does. With `GAZEBO_MODEL_PATH` unset or empty, Gazebo's built-in model directory instead. |
| `package://` | for the outline, the `model://` directories, then the `share` directory of each `AMENT_PREFIX_PATH` entry. For the spawn height, the `model://` directories only, because Gazebo Classic has no lookup for `package://`. |
| `http://` or `https://` | nowhere. The run refuses the robot. |

A run refuses the robot before Gazebo starts in these cases, in this order:

| Refusal | When | `simsentry doctor` check |
|---|---|---|
| `The robot references a file by URL` | the SDF the run spawns references any file by URL. Without `robot.sdf_path`, so does a mesh `filename` or a `<gazebo>` block's `<uri>` in the URDF. | `robot-url-reference` |
| `Gazebo cannot find the robot's collision mesh` | Gazebo would not find a collision mesh's file. No key changes it. | `robot-mesh-missing` |
| `SimSentry cannot measure the robot's ... from its collision meshes` | the outline or the spawn height needs a mesh SimSentry cannot read, such as a DAE file | `robot-mesh-unreadable` |

For a mesh SimSentry cannot read, set the key the error reports:

| Key | What it replaces |
|---|---|
| `robot.footprint` | the outline. No collision shape is measured for it, and the lidar origin still comes from the URDF. |
| `robot.spawn_z_offset` | the meshes SimSentry cannot read in the spawn height. The height leaves them out and adds the offset. |

Converting the mesh to STL works as well, and so does giving the link a box,
cylinder or sphere collision. For a mesh Gazebo cannot find, correct the
path, or put the directory that contains the model or package on
`GAZEBO_MODEL_PATH`.

Reference every file the robot uses by its path. For a file referenced by URL,
save the model's files beside the robot's URDF or SDF and reference each mesh
by its path.
Write an included model's links into the robot's SDF itself, not as an
`<include>` of a local copy. The run starts Gazebo with its online model
database off, so Gazebo downloads no model. A URL the checks above do not
read ends the run as a `ConfigError` with no verdict
([Your robot on Gazebo](troubleshooting.md#your-robot-on-gazebo)).

A contact sensor goes only on the links of the robot SDF's top-level
`<model>`. The links of a nested `<model>`, or of a model an `<include>`
brings in, get none. So the `collisions` gate does not count their contacts,
and their collision shapes are in neither the spawn height nor the mesh
check. In a URDF, a `<gazebo>` block that includes a local model missing
from Gazebo's model path loses that model in the conversion, which reports
no error. The run then has none of that model's links.

## Nav2 parameters

`navigation.nav2_params` names your Nav2 parameters file, and
`navigation.behavior_tree` a behavior tree of your own:

```yaml
navigation:
  nav2_params: ./config/nav2_params.yaml
  behavior_tree: ./config/nav_bt.xml
```

The file replaces `nav2_bringup`'s stock params file. It is not merged with
it. A key your file leaves out takes the node's own default from its code,
which can differ from the stock file's value. So the file configures every
node you want configured. Gazebo runs ROS 2 Humble's Nav2, and Isaac Sim runs
Jazzy's ([Humble and Jazzy](#humble-and-jazzy)). The run draws the seed's
layout into an occupancy map, and Nav2 localizes on it with AMCL
([The map](own-seeds.md#the-map-and-what-the-robot-can-see)).

### What to check in your file

| Key | What to set |
|---|---|
| `use_sim_time` | any value, in every node's block, on Gazebo. Humble's launch sets the value only where the key is, and a block without it runs on the wall clock. |
| `map_server.yaml_filename` | any value, on Gazebo, so Humble's launch can set the run's map there. Without it Nav2 aborts its bringup. `doctor`: `nav2-map-yaml`. |
| `robot_radius` or `footprint` | your robot's. A value too small lets Nav2 plan through gaps the body cannot fit. Nav2 uses `footprint` when both are set, and the gates read neither. `doctor`: `nav2-robot-radius-small`, `nav2-footprint-small`. |
| `max_vel_x` (DWB), `vx_max` (MPPI), `desired_linear_vel` (Regulated Pure Pursuit) | your drive's limit. SimSentry reads it as the robot's top speed unless `robot.top_speed_mps` is set ([Gates the robot is not expected to trip](results.md#gates-the-robot-is-not-expected-to-trip)). |
| `obstacle_max_range` | the same value as `raytrace_max_range`, in the `scan` block of both costmaps. With Nav2's stock 2.5 m and 3.0 m, an unmapped obstacle 2.5 to 3.0 m away is cleared and not marked again until it is within 2.5 m. |
| `inf_is_valid` | `true` in the `scan` block of both costmaps when your lidar reports a ray with no return as infinite, as Gazebo's ray sensor does. Without it, a body that has moved on can keep its marks in the costmap. |
| AMCL's `alpha1` to `alpha4` | a value for your robot's odometry ([AMCL motion noise](#amcl-motion-noise)) |
| the goal checker's `xy_goal_tolerance` | your robot's. SimSentry reads it from the file the run launches, and counts a Nav2 success only within it plus 0.35 m of the goal ([`goal_reached`](results.md#goal_reached)). A goal checker that sets none gets Nav2's default, 0.25 m. |
| `expected_planner_frequency`, `expected_controller_frequency` | lower values when your stack runs slower than the TurtleBot3's |

#### AMCL motion noise

Nav2's stock `alpha1` to `alpha4` of 0.2 draw 0.11 m and 0.11 rad of noise
per particle per 0.25 m update. On exact simulated odometry, such a cloud can reach a wrong pose beside an
unmapped body such as a parked forklift, and the belief then drifts by
chance. The overlays of the [reference robots](#the-reference-robot) set
0.001, for a simulated robot whose odometry is exact and which starts on the
pose AMCL is given. The value was measured only on the reference robots. At
0.001 AMCL rarely corrects a wrong start heading. Given a heading 0.3 rad
off, it settled on the true heading in 9 of 68 replays of recorded Gazebo runs,
and all 68 ended more than 0.5 m off the true pose. At 0.02 it
settled in all 68.

The runs in the table were recorded on Gazebo with both TurtleBot3s, before
the reference tunes and the seeds took their shipped form. The costmaps then
had Nav2's stock 0.22 m robot radius and a 0.40 m inflation radius, and DWB
had no minimum speeds. The overlays now set a 0.38 m radius for the waffle
and 0.28 m for the burger, an inflation radius 0.16 m above each, and DWB
minimum speeds. After those runs, 25 of the 33 Pro seeds changed their
moving actors, and `bas_002` and `bas_009` changed their layout. `adv_003`'s
forklift gained the [lead release](dynamic-actors.md#the-lead-release).

The `adv_003` rows give the belief error in its
cross-aisle segment between the south pallets. There most of a 3.5 m scan
ends on two pallets that are not on the map, and a wrong pose explains the
scan better than the true one.

| Runs | `alpha1` to `alpha4` | Belief error |
|---|---|---|
| 1,211 runs of the 52 seeds. Each run's belief is compared with the true pose from its first odometry sample on, which came at most 3.5 s after the goal was sent. | 0.001 | no belief more than 0.21 m off the true pose |
| `adv_003`: the scans and odometry of 10 recorded runs through the segment, 6 of the burger and 4 of the waffle, played into AMCL 30 times | 0.2, Nav2's stock value | more than 1.0 m off in all 30 |
| `adv_003`: the same 10 runs played into AMCL 90 times | 0.001 | 0.22 m off at most |
| `adv_003`: 182 live runs of the burger, 33 of them through the segment | 0.001 | within 0.16 m in the 33, and no FAIL in the 182 runs |
| `adv_003`: 102 live runs of the burger, 39 of them through the segment with 42 transits | 0.02 | more than 0.3 m off in 35 of the 42 transits; 3 of the 102 runs failed `goal_reached` with the belief 3.9 to 12.3 m off |

On their shipped tunes the three reference robots passed `adv_003` in 146
of 146 runs across both engines.

### Values from your robot's own repository

Look in your robot's bring-up repository for the values to start from: a
navigation configuration with the real footprint polygon and the velocity
and acceleration limits. An EKF configuration there tells you that the
URDF's drive plugin alone does not publish the `odom` to base transform.
Take the values rather than the file. A vendor Nav2 configuration on stock
Nav2 plugins can be used as it is. One on plugins outside the stock `nav2_*`
and `dwb_*` namespaces cannot, because a stock Nav2 install cannot load
them. `simsentry doctor` lists them (`nav2-foreign-plugin`).

### Humble and Jazzy

A file written for Humble's Nav2 can fail on Isaac Sim's Jazzy, even when it
runs on Gazebo. To run one robot on both engines, convert a copy of the file
for Jazzy:

| Part | Humble | Jazzy | To convert |
|---|---|---|---|
| Plugin names | `pkg/Class`, such as `nav2_navfn_planner/NavfnPlanner` | `pkg::Class`, such as `nav2_navfn_planner::NavfnPlanner`. A `/` name fails when the node configures, before any navigation. | switch the names to `::` |
| Default controller | DWB | MPPI. A file that leaves the controller to the defaults gets another controller. | check the controller blocks against Jazzy's stock `nav2_bringup` defaults. A DWB block stays valid once its plugin names are converted. |
| Behavior tree XML | BT.CPP 3 | BT.CPP 4 | run BehaviorTree.CPP's `convert_v3_to_v4.py`, which the Nav2 migration guide points to, and review its output |

To test the Humble file as it is, run it on Gazebo.

The top speed the run reads can differ by engine, so the gates the robot is
not expected to trip can differ too. Set `robot.top_speed_mps` to give one
value ([Gates the robot is not expected to trip](results.md#gates-the-robot-is-not-expected-to-trip)).

### What the run does with the file

- A node that cannot configure from the file makes Nav2 abort its bringup.
  The run ends as a `ConfigError` with the first error Nav2 logged.
- A node's block works keyed `amcl:` or `/amcl:`. `ros2 param dump` writes
  the second form.
- Each node loads from the file what it loads when Nav2 starts with
  `nav2_bringup`. A node's own block wins over a wildcard block such as
  `/**:`.
- Every Nav2 node starts with no namespace. A block under a namespace, such
  as `/robot1/amcl:`, applies to no node, so the run ends before the simulator
  starts, as a `ConfigError` that reports the block. A node name with a
  repeated or trailing slash ends the run the same way.
- Your file on disk is never edited. The run writes its keys into the copy
  it launches, and every replay bundle contains that copy as `nav2_params.yaml`.

| Key | The run writes | Your value | Engine |
|---|---|---|---|
| `amcl.set_initial_pose` | `True` | replaced | both |
| `amcl.initial_pose` | where the robot stands when Nav2 launches ([The drive probe](#the-drive-probe)) | replaced | both |
| `bt_navigator.default_nav_to_pose_bt_xml` | `navigation.behavior_tree`, when you set it | replaced | both |
| `bt_navigator.default_server_timeout` | 1000 ms, the window `nav2_server_timeout` reports ([A scenario error](troubleshooting.md#a-scenario-error)) | kept when it is a larger whole number | both |
| `transform_tolerance` on both costmaps | 10.0 | kept when your file sets it | both |
| `amcl.base_frame_id`, `collision_monitor.base_frame_id` | `robot.base_frame` | kept when your file sets it | Isaac Sim |
| `initial_transform_timeout` on both costmaps | the sim time at Nav2's launch, rounded up to a whole second, plus 20.0, when that is larger than your value or Nav2's stock 60.0 | kept when it is larger. Write it as a float: `90` is left as written, and Nav2 refuses it. | Isaac Sim |

A key your file sets under `/**` counts as set.

#### Filters

A seed with zones adds the costmap filter blocks, unless a `filters` list in
your file already loads a filter of that kind. A filter block that no
`filters` list names is never loaded, so the run writes its own block over
it. [Your site's policy](seeds-and-gates.md#your-sites-policy) covers what
the filters do.

## Check before you run

`simsentry doctor` checks your URDF against your Nav2 parameters: the drive
plugin's topics and transform settings, the frame links, the acceleration
limits and the lidar's range. It reads files only, so it starts no simulator
and needs no ROS 2 install.

```bash
simsentry doctor --config ./simsentry.yaml
```

Part of its output for a small differential-drive robot whose costmaps set
`robot_radius: 0.22`:

```
info    robot-outline
    Robot outline: 0.34 x 0.36 m, bounding radius 0.26 m (footprint from urdf), lidar at (-0.104, 0.000) m yaw 0.00 rad frame 'laser_frame' (from urdf).

warning nav2-robot-radius-small
    local_costmap.local_costmap.ros__parameters.robot_radius = 0.22 is smaller than the robot outline's bounding circle (0.262 m, corner to corner): Nav2 plans paths through gaps the body cannot fit. Raise it to at least 0.262, or set a footprint polygon.

0 error(s), 2 warning(s), 4 info (advisory only; doctor never gates a run).
```

Its findings are advice. It exits 0 whenever it ran, whatever it found, so
do not use it as a CI gate. Each finding has a check id, which
[Troubleshooting](troubleshooting.md) uses. Its Nav2 checks also run for a
built-in robot with your own `navigation.nav2_params`.

Then check the seeds against the robot, and run one seed, such as the
minimal seed from [Writing your own seeds](own-seeds.md#a-minimal-seed):

```bash
simsentry validate --suite starter --strict --config ./simsentry.yaml
simsentry run --seed ./scenarios/seeds/wh_nav_own_001.yaml --config ./simsentry.yaml -v
```

`validate` ends with two notes on the robot under test:

| Note | What it lists | Effect |
|---|---|---|
| `Speed gates` | the speed gates and zones the robot is not expected to trip, with its top speed and where that came from | advice |
| `Robot envelope` | the robot's body size and planning radius, then the seeds it is too wide to drive, or `this robot fits every seed's route` | enforced: a run stops those seeds before the simulator starts |

Both notes depend on the engine, which `validate` and `run` read from
`simsentry.yaml`. A robot with a model on one engine only, such as Carter,
gets that engine ([Options](run-options.md#options)).

## The drive probe

Before Nav2 launches, the run drives the robot briefly to check its drive.
On Gazebo it checks a `custom` robot, unless `robot.drive_preflight: false`
is set. On Isaac Sim it checks every robot, with more readings
([The bridge preflight and the drive probe](robot-isaac.md#the-bridge-preflight-and-the-drive-probe)).

| Step | What it does |
|---|---|
| Idle | measures how fast the robot moves with nothing commanded, over 2 s of sim time |
| Forward | sends a forward `/cmd_vel` at 0.1 m/s until odometry clears about 1.5 cm, and checks that `/odom` moves forward along the robot's heading |
| Turn | turns the robot in place at rising rates to find the slowest turn it makes |

A robot that moves on its own at 0.005 m/s or more is reported in `summary.md`
and the JUnit body, with how far it stood from the start pose. Its own motion
refuses it in two cases, because no drive verdict could be told from it:

- the motion reaches the probe's 0.1 m/s
- under the forward command, its own motion is as large as the motion the
  command caused

A robot whose `/odom` does not move forward under the command is refused too.
Each refusal is a `RobotRefused` error that reports what the probe read
([Your robot on Gazebo](troubleshooting.md#your-robot-on-gazebo)). Every
reading is in the bundle's `result.json` under `drive_probe`.

The check moves the robot off the seed's start pose. So the run then starts
AMCL where the robot stands, read from the engine
([A scenario error](troubleshooting.md#a-scenario-error) lists a failed read).
With no drive probe, AMCL starts on the seed's start pose.

The run then compares the slowest turn with the first turn step your
controller allows from rest:

- `az_max × model_dt` for MPPI on Jazzy, so on Isaac Sim
- `max_angular_accel / controller_frequency` for Regulated Pure Pursuit and
  the rotation shim
- the turn value of `max_accel` divided by `smoothing_frequency` for the
  velocity smoother with `feedback: CLOSED_LOOP`

When the robot's slowest turn is above that step, a turn from rest can
stall, because the controller asks for a turn the robot does not make. The
run logs a warning at launch. A timeout or a missed goal then says in
`summary.md` and the JUnit body that the measured drive limit can explain
it.

## Seeds your robot cannot fit

A seed whose route the robot is too wide to drive would fail `goal_reached`
without saying anything about its navigation. So `simsentry validate` and
every run plan the route at the robot's planning radius first. That radius
is the outline's bounding circle plus 0.04 m. A built-in TurtleBot3 on its
shipped Nav2 tune plans at its costmap circle's radius when that is larger
([Passability](own-seeds.md#passability) gives what the shipped seeds admit).

| Robot | Body | Planning radius on its shipped tune | With `navigation.nav2_params` |
|---|---|---|---|
| TurtleBot3 Waffle | 0.27 x 0.31 m | 0.48 m, from the tune's 0.38 m costmap `robot_radius` | 0.28 m |
| TurtleBot3 Burger | 0.14 x 0.18 m | 0.38 m, from the tune's 0.28 m costmap `robot_radius` | 0.16 m |
| Carter | 0.71 x 0.63 m | 0.47 m, from its outline, because its tune sets a footprint polygon | 0.47 m |

| Finding | When | What happens |
|---|---|---|
| `robot_out_of_envelope` | no route exists at the robot's planning radius, or at any radius | `validate` fails the seed and reports the largest planning radius the layout admits. A run ends the scenario as an error before the simulator starts, and the rest of the suite runs ([Failure and error types](results.md#failure-and-error-types)). |
| `route_detour_for_robot` | the route exists but runs more than 10 % longer than the reference robot's | `validate` warns and reports where the route leaves the seed's corridor. The seed runs, and it then measures a detour rather than the passage it was written for. |

The outline comes from the built-in profile, from the URDF or USD, or from
`robot.footprint`. A robot with no outline skips this check rather than
blocking the run. `validate` and `run` also check the seed's start and goal
against the outline's planning radius, capped at 0.28 m. A start or goal
nearer an obstacle than that fails the seed. A built-in TurtleBot3 on its
shipped tune is also held to its tune's planning radius at the start and the
goal. A pose nearer an obstacle or a forbidden zone than that fails as
`robot_out_of_envelope`.

## In CI

Commit `simsentry.yaml` and every file it names: the URDF, any SDF and the
Nav2 parameters. A file at the repository root is found by itself. Anywhere
else, set `SIMSENTRY_CONFIG` to its path. [CI](ci.md) gives the
line for each CI system.

```
my-warehouse-bot/
├── .github/workflows/simsentry.yml   # the template, which finds simsentry.yaml here
├── simsentry.yaml                    # names the URDF and the Nav2 parameters
├── robots/
│   └── my_robot.urdf                 # the flattened URDF
├── config/
│   └── nav2_params.yaml              # Nav2 tuned for your robot
└── scenarios/seeds/
    ├── wh_nav_own_001.yaml
    └── ...
```

## Robots from public repositories

Before release 0.1.0, SimSentry ran two robots from public repositories on
Gazebo. Each ran the 18 seeds of the `starter` suite five times, one seed at a
time. No run ended in an error or a timeout.

| Robot | URDF | Nav2 parameters | Runs passed |
|---|---|---|---|
| sam_bot, from the Nav2 tutorials (`ros-navigation/navigation2_tutorials`) | the tutorial's, without its depth camera, with four changes: the odometry namespace, the odometry TF flag, the caster's friction and the wheels' acceleration cap | Humble's `nav2_bringup` defaults with `robot_radius: 0.26` | 77 of 90 |
| articubot_one (`joshnewans/articubot_one`) | the repository's, flattened from its xacro with `use_ros2_control:=false sim_mode:=true`, so it drives through its `gazebo_ros_diff_drive` plugin, not ros2_control | Humble's `nav2_bringup` defaults | 84 of 90 |

Both robots also ran `wh_nav_bas_017`, the `limits` suite's seed, and failed
`max_speed_mps` in 5 of 5 runs, as the seed is designed to
([Watch a gate fail](first-run.md#watch-a-gate-fail)).

On both robots, a success that Nav2 reports counts only within 0.60 m of the
goal: the goal checker's `xy_goal_tolerance` of 0.25 m plus 0.35 m
([The `goal_reached` verdict](results.md#goal_reached)). The runs that did
not pass:

| Robot | Seed | Runs | Gates that failed | Nav2's result | Distance from the goal at the end |
|---|---|---|---|---|---|
| sam_bot | `bas_011` | 4 of 5 | `goal_reached` | success | 0.636 to 0.728 m |
| sam_bot | `bas_013` | 2 of 5 | `goal_reached` | success | 0.605 and 0.799 m |
| sam_bot | `bas_013` | 2 of 5 | `goal_reached` | abort | 0.313 and 0.937 m |
| sam_bot | `bas_018` | 3 of 5 | `collisions`, `min_clearance_m` and `goal_reached` | abort | 18.42 to 22.75 m |
| sam_bot | `bas_018` | 2 of 5 | `collisions` and `min_clearance_m` | success | 0.20 and 0.21 m |
| articubot_one | `bas_012` | 1 of 5 | `min_clearance_m` | success | 0.12 m |
| articubot_one | `bas_018` | 5 of 5 | `collisions`, `min_clearance_m` and `goal_reached` | abort | 22.64 m |

In every `bas_018` run, the robot touched the 0.2 m tall lying-person test
piece at the center of the path.

In its five `bas_012` runs, articubot_one came within 0.0989, 0.2879, 0.4148,
0.4578 and 0.4580 m of a rack, against the seed's 0.10 m clearance floor. Only
the 0.0989 m run is below 0.10 m, and it is the run that failed.

[Your robot on Gazebo](troubleshooting.md#your-robot-on-gazebo) gives the
symptom and the fix for each of sam_bot's four URDF changes.

## The reference robot

SimSentry's reference robot is the TurtleBot3 Waffle on Gazebo, with Nav2's
stock parameters and SimSentry's TurtleBot3 overlay: the Nav2 values
SimSentry merges onto the stock ones. The reference robots are both
TurtleBot3s on both engines and Carter on Isaac Sim, each on its overlay. The
shipped seeds' clearance floors rest on their runs
([Clearance floor](own-seeds.md#clearance-floor)). The burger and your own
robot are spawned as their models state them.

The reference waffle differs from the installed model in two values:

| Change | Why |
|---|---|
| `fdir1` along the axle on both wheel collisions | Without it, after a turn near a diagonal of the world's axes, the body did not follow its commands. |
| a yaw inertia of 0.001 kg m² on `base_footprint`, `imu_link` and `camera_link` | SDF gives a link with no inertial a unit inertia, which capped how fast the body could start a turn. |

The TurtleBot3 overlays set these values over Nav2's stock ones:

| Key | Waffle | Burger | Why |
|---|---|---|---|
| costmap `robot_radius` | 0.38 m | 0.28 m | Beside mapped structure, the planned path keeps the outline at least 0.15 m off it. |
| `inflation_radius` | 0.54 m | 0.44 m | Stock 0.55 m puts cost on the middle of every aisle under 1.1 m wide, so the planner detoured around the racking. |
| `obstacle_max_range` | 3.0 m | 3.0 m | The costmap clears an obstacle only where it can mark it again. |
| `yaw_goal_tolerance` | 0.5 rad | 0.5 rad | Stock 0.25 rad is narrower than the heading error the controller settles within, so the robot hunted its final heading. |
| AMCL's `alpha1` to `alpha4` | 0.001 | 0.001 | [AMCL motion noise](#amcl-motion-noise) |
| the velocity caps | 0.26 m/s and 1.0 rad/s | 0.22 m/s and 1.0 rad/s | Each robot's rated speed. The waffle's on Gazebo are Humble's stock caps. |
| `inf_is_valid` | `true` on Gazebo | the same | Gazebo's ray sensor reports a ray with no return as infinite. The key is not measured on Isaac Sim. |
| DWB's `min_speed_xy`, `min_speed_theta` | 0.05 m/s, 0.32 rad/s on Gazebo | the same | Stock 0 lets DWB pick a near-zero turn in place, which kept the robot standing beside a body. |
| DWB's `GoalDist.scale`, `GoalAlign.scale` | 12.0 on Gazebo, half the stock value | the same | The planned line outweighs a local goal behind a rack corner, which pulls the robot into the corner at the stock value. |

Gazebo runs DWB and Isaac Sim runs MPPI, each Nav2 release's default
([Humble and Jazzy](#humble-and-jazzy)). Carter's overlay sets its footprint
polygon, MPPI's footprint check, AMCL's 0.001, and `obstacle_max_range` and
`raytrace_max_range` of 2.5 m. It also adds its low lidar's costmap layers.

### Carter's low lidar

Carter's own lidar loses a low object once the robot is close to it
([A low object on the floor](verdict-scope.md#a-low-object-on-the-floor)).
So on Isaac Sim the run adds a second, low lidar to the reference Carter. It
creates the lidar on the stage at run time and does not save it into the
asset. Your own robot gets no low lidar.

| Part | What the run sets |
|---|---|
| The lidar | an RTX lidar built from NVIDIA's `Slamtec_RPLIDAR_S2E.usd`, read from the copy `simsentry isaac-usd fetch` writes ([Fetch Carter's USD files](isaac-host.md#fetch-carters-usd-files)) |
| Its place | under the chassis, 0.25 m ahead of its center and 0.15 m above the floor, inside the outline's 0.275 m front edge |
| Its near range | `omni:sensor:Core:minDistBetweenEchosM` at the lidar's 0.05 m near range. At the default 0.4 m it returns nothing nearer than 0.4 m. |
| Its scan | a `LaserScan` on `/scan_low`, frame `low_lidar`, published on `/tf_static` as a child of the XT-32's frame. One revolution of 3,200 rays per message at 10 Hz ([The lidar](robot-isaac.md#the-lidar)). |
| The costmaps | Both mark and clear from it, each in a 2-D obstacle layer of its own. |
| The gates | None reads it. The clearance gate measures from the world ([Clearance](seeds-and-gates.md#clearance)). |
| The bundle | the stream as `scan_low.log.gz`, its log as `laser_scan_low.log`, and its coverage as `low_scan_coverage` in `result.json` |

Beside `wh_nav_bas_018`'s 0.2 m piece on the floor, it read the piece's face
at every standoff from 3.0 m down to 0.1 m, and no floor return. Its returns from Carter's own body
all lie inside the outline, more than 95.7 degrees from straight ahead. The
lidar warm-up checks it like the XT-32. A silent `/scan_low` does not hold
the goal back and does not end the run.
