# Your own robot on Isaac Sim (Pro)

A run on Isaac Sim verifies your robot's body, drives, lidar mount and Nav2
parameters, with the same seeds, gates and reports as on Gazebo. The robot is
a USD, either one you point SimSentry at or one SimSentry bakes from your
URDF. An Isaac Sim run needs Pro and a valid license. The Nav2 parameters
work as on Gazebo, on Jazzy's Nav2
([Nav2 parameters](robot.md#nav2-parameters)).

## A minimal file

```yaml
version: 1

engine: isaac

robot:
  model: custom
  isaac_usd_path: ./robots/my_robot.usda
  # base_frame: base_footprint        # the chassis prim and /odom child frame, default base_link
  # contact_exclude_links: [front_skid]

navigation:
  nav2_params: ./config/nav2_params.yaml
```

Check the file first. `simsentry validate` reads the USD without Isaac Sim
([Check the asset before you run](#check-the-asset-before-you-run)):

```bash
simsentry validate --suite starter --config ./simsentry.yaml
```

Then run it on the Isaac host with Isaac Sim's Python
([Set up an Isaac Sim host](isaac-host.md)):

```bash
/isaac-sim/python.sh /isaac-sim/kit/python/bin/simsentry run --suite starter --engine isaac --config ./simsentry.yaml
```

## Give the run your robot

| Your robot is | Set | The run |
|---|---|---|
| a USD that meets [What the USD needs](#what-the-usd-needs) | `robot.isaac_usd_path` | references the USD as it is ([Point at the USD](#point-at-the-usd)) |
| a plain URDF of a two-wheel differential-drive robot | `robot.urdf_path` | bakes a USD from it the first time it sees it ([Point at a URDF](#point-at-a-urdf)) |
| a URDF whose bake values you choose, or a USD you commit and review | `robot.isaac_usd_path`, at the file `isaac-usd build` writes | references that USD ([Build the USD yourself](#build-the-usd-yourself)) |

When both paths are set, the USD wins.

### Point at the USD

`robot.isaac_usd_path` takes four forms:

| Form | Example | How it is read |
|---|---|---|
| URL | `omniverse://localhost/Library/my_robot.usd`, `file:///workspace/robots/my_robot.usd` | as written, and read on every run |
| absolute path | `/workspace/robots/my_robot.usd` | as written, when the file exists at run time |
| assets root suffix | `/Isaac/MyRobots/Custom.usd` | joined at run time to the assets root that `/persistent/isaac/asset_root/default` points to, NVIDIA's asset server by default, and read from there on every run |
| relative path | `./robots/my_robot.usd` | from the directory `simsentry.yaml` is in |

Use a URL for a USD on Nucleus or a web server. Use a local path for a USD
you commit beside the config. An absolute path that is no file on the host is
read as an assets root suffix.

The run reads a URL, or a suffix under a URL root, once before it places the
robot. A path that points to no file, or a read that fails, ends the scenario as
an error ([Your robot on Isaac Sim](troubleshooting.md#your-robot-on-isaac-sim-pro)).

### Point at a URDF

Set `robot.urdf_path` instead of `robot.isaac_usd_path`, and SimSentry bakes
the URDF into a USD the first time it sees it. The bake is
[`isaac-usd build`](#build-the-usd-yourself) with no flag set, and its result
is cached by content. Each value comes from the URDF, from `simsentry.yaml` or
from the build's default:

| Value | Flag | When the flag is unset |
|---|---|---|
| wheel joints, wheel radius, wheel separation | `--wheel-joints`, `--wheel-radius`, `--wheel-separation` | the URDF's `libgazebo_ros_diff_drive` block, which must name one joint per side |
| root link | `--root-link` | the URDF's single root link |
| chassis link | `--chassis-link` | `robot.base_frame` |
| lidar link | `--lidar-link` | the link the URDF's ray sensor is attached to, at the sensor's `<pose>`. Without a ray sensor, the origin of a link whose name contains `scan`, `lidar` or `laser`. |
| casters | `--caster-link`, once per caster | the casters found from the URDF's geometry |
| wheel acceleration limit | `--max-wheel-acceleration` | the block's `max_wheel_acceleration`, in m/s² at the wheel rim. Without it, no limit. |
| linear speed cap | `--max-linear` | `robot.top_speed_mps`, else 0.5 m/s |
| angular speed cap | `--max-angular` | 1.5 rad/s |
| RTX lidar profile | `--lidar-config` | `Example_Rotary_2D`, a single-plane profile |
| lidar near range | `--lidar-near-range` | 0.12 m, written to both near-range attributes ([The near range](#the-near-range)) |

For a robot faster than 0.5 m/s, set `robot.top_speed_mps`. Without it the
baked robot cannot drive faster than that. `simsentry validate` then lists
each speed limit above 0.5 m/s as not expected to trip.

The run log lists every value the bake used. A URDF that leaves a value
unset, such as one with no `libgazebo_ros_diff_drive` block, is refused
before Isaac Sim starts. The error reports the `isaac-usd build` flag that sets
it.

The URDF must be plain, as on Gazebo
([Flatten xacro first](robot.md#flatten-xacro-first)). `simsentry doctor`
checks what the bake reads:

| Check | Finds |
|---|---|
| `diff-drive-missing` | a missing `libgazebo_ros_diff_drive` block, or one without one joint per side, a `wheel_diameter` or a `wheel_separation`. An error, and the run refuses the robot. |
| `diff-drive-joints` | a block that references a wheel joint the URDF does not define. An error, and the run refuses the robot. |
| `urdf-exclude-links` | a link in `robot.contact_exclude_links` that the importer folds into its parent: a link on a fixed joint with no `<inertial>`, unless it is the chassis, the lidar link or a caster, which the bake keeps |
| `robot-mesh-unreadable` | a collision mesh SimSentry cannot read for the outline, such as DAE, which Isaac Sim's importer accepts |

The outline comes from the URDF's collision shapes, as on Gazebo
([Collision meshes](robot.md#collision-meshes)), measured before the bake.
So a collision mesh SimSentry cannot read refuses the run, and
`simsentry validate` exits 1. Set `robot.footprint`, or build a USD and point
`robot.isaac_usd_path` at it.

| Part of the cache | What it is |
|---|---|
| directory | `~/.cache/simsentry/urdf_cache/`, or the directory `SIMSENTRY_URDF_CACHE_DIR` points to |
| key | the URDF's bytes, each mesh it references, the mesh, material and image files under each mesh's directory, and the bake values |
| a new bake | after an edit to a mesh or a texture in place, and after a new `robot.base_frame` or `robot.top_speed_mps` |
| a `package://` mesh | not in the key, so delete the cache directory after editing one in place |
| mesh references it reads | relative paths under the URDF's directory, `package://`, and `file://` pointing to such a path |
| mesh references it refuses | an absolute path, and a path outside the URDF's directory (`../`) |

A bake takes tens of seconds, and minutes when it is the host's first Isaac
Sim start. Its time does not count against the scenario's setup budget. A
host whose home directory starts empty, such as a new container, bakes again.
Point `SIMSENTRY_URDF_CACHE_DIR` at a directory that stays, or commit a built
USD.

### Build the USD yourself

`simsentry isaac-usd build` bakes your URDF into a USD with the drives, the
ROS 2 graphs and the lidar that [What the USD needs](#what-the-usd-needs)
lists. `isaac-usd verify` drives the result under PhysX:

```bash
ISAAC_SIMSENTRY="/isaac-sim/python.sh /isaac-sim/kit/python/bin/simsentry"
$ISAAC_SIMSENTRY isaac-usd build --urdf robots/my_robot.urdf --output robots/my_robot_ros.usd
$ISAAC_SIMSENTRY isaac-usd verify --usd robots/my_robot_ros.usd
```

Both need Isaac Sim's Python with ROS 2 sourced, `simsentry-pro` and a
license. Under a plain `python3` they exit with a message that says so. Both
print the USD contract check for the file afterwards. Both reach NVIDIA's
asset server ([Network calls](host-and-network.md#network-calls)).

`build` imports the URDF and authors:

- velocity-mode drives on the drive wheels
- a low-friction contact on each caster
- the chain from `/cmd_vel` to the wheel drives, and the `/odom` and `/tf` publishers
- the RTX lidar with its helper

It writes one flattened USD. When your URDF's visuals use textures, it
copies them into a directory beside the USD named after it
(`my_robot_ros_materials` in the example), and a new build replaces that
directory. Commit the USD, and the directory when there is one, and point
`robot.isaac_usd_path` at the USD. Nothing is built at scenario time.

Each flag sets one value of the table in [Point at a URDF](#point-at-a-urdf).
The build prints the casters it found, and warns about a drive wheel or
caster mesh it cannot read, such as DAE. Name the casters with
`--caster-link` when it warns or picks the wrong link.

`verify` reports what went wrong when the robot does not drive forward:
`drives_backward`, `no_traction`, `wheels_still` or `no_motion`. It tells
`no_traction` from `wheels_still` by the wheels' spin, which it reads only
with `--wheel-links <left> <right>`. Without the option, a robot that stays
in place reports `no_motion`. `verify` measures motion, not your graph. So an
asset whose lidar helper publishes on the wrong topic still passes `verify`,
and the contract check's `usd-lidar` reports it. A URDF imported with no
bridge graph reports `wheels_still` with `--wheel-links`.

The builder handles a two-wheel differential-drive robot with a rigidly
mounted planar lidar. For four-wheel, mecanum and articulated bases, author
the graphs in Isaac Sim against this page's contract.

## What the USD needs

SimSentry references your USD into the warehouse stage at
`/World/RobotUnderTest`. The table gives the interface Nav2 and the gates
read. An Isaac robot that already runs under ROS 2 has most of it.

| Part | What it must be | Check |
|---|---|---|
| Articulation root | `PhysicsArticulationRootAPI` on the referenced prim or on a single descendant of it | `usd-articulation-root` |
| Chassis | a rigid body named `robot.base_frame`, a direct child of the root | `usd-chassis-prim` |
| Masses | a mass on every rigid body, or a collider PhysX computes one from | `usd-body-mass` |
| Drive | an OmniGraph that subscribes to `/cmd_vel` with `ROS2SubscribeTwist` and drives the wheel joints through an articulation controller | `usd-cmd-vel`, `usd-controller-dt` |
| Odometry | `nav_msgs/Odometry` on `/odom`, child frame `robot.base_frame` | `usd-odom` |
| Transforms | `/tf` with `odom` to `robot.base_frame` and the joint transforms below it | `usd-tf` |
| Lidar | an RTX lidar with a `ROS2RtxLidarHelper` ([The lidar](#the-lidar)) | `usd-lidar` |

SimSentry reads your chassis prim's name from `robot.base_frame`, so you
rename nothing. It also handles your clock and camera publishers:

| Your USD contains | The run |
|---|---|
| a `ROS2PublishClock` node | switches it off and publishes the run's only `/clock`, leaving your file on disk untouched. `simsentry validate` reports the node (`usd-clock-node`). |
| camera publishers | leaves them on. Each active render pipeline costs frame time. `simsentry validate` lists them (`usd-camera-helpers`), and `inputs:enabled` set to false in the USD switches one off. |

### Articulation root

If the articulation root is nested deeper, expose it under a single-step
prim path so the reference resolves to it. Carter's `Carter_ROS.usd` is an
example. The contact recorder watches the rigid bodies under
`/World/RobotUnderTest`, so the reference must reach them
([Your robot on Isaac Sim](troubleshooting.md#your-robot-on-isaac-sim-pro)).

### The chassis and the ground truth

SimSentry reads your robot's world pose from the PhysX solver, not from its
odometry. So drift and a push from an actor show in what it records. It
reads the pose of `/World/RobotUnderTest/<robot.base_frame>` on every
rendered frame. A verdict tagged `[ground-truth]` was judged on that track
([Reading a verdict](results.md#reading-a-verdict)). `robot.base_frame`
defaults to `base_link`. A robot whose chassis prim is `base_footprint` sets
`robot.base_frame: base_footprint`. The same key sets the child frame of
your `/odom`, so the two must share the name.

### The drive

SimSentry sends `geometry_msgs/Twist` on `/cmd_vel` and does not author your
drive graph. Without one, the robot does not move. Each drive wheel joint
needs `UsdPhysics.DriveAPI` in velocity mode: stiffness 0, with damping and
a max force above 0. Isaac Sim's URDF importer leaves the max force at 0, so
a robot imported as it is does not turn its wheels under any command.
`isaac-usd build` sets the drives.

A `DifferentialController` with an acceleration limit
(`inputs:maxAcceleration`, `inputs:maxDeceleration` or
`inputs:maxAngularAcceleration`) needs a fixed `inputs:dt`. Under SimSentry
every graph time output reads 0, `OnPlaybackTick.outputs:deltaSeconds`
included. A controller that takes its `dt` from one skips each step, so the
robot follows `/cmd_vel` late or not at all. Set `inputs:dt` to the time
between the node's runs: 1/60 s for a controller that runs on every tick,
the value `isaac-usd build` sets.

PhysX gives a body with mass 0 and no collider a mass of 1 kg. So a massless
`base_footprint` root makes the robot 1 kg heavier than authored.
`isaac-usd build` gives such a body 0.1 g.

### Odometry, transforms and Nav2's frames

AMCL and the collision monitor localize against `robot.base_frame`. The run
sets their `base_frame_id` from it when your Nav2 file leaves the key unset,
and keeps your value when you set one
([What the run does with the file](robot.md#what-the-run-does-with-the-file)).
So the frame is yours to get right. `simsentry validate` and
`simsentry doctor` compare every `base_frame_id` and `robot_base_frame` in
your Nav2 file with `robot.base_frame`, and warn once per mismatch
(`nav2-base-frame`).

A mismatch shows only at run time, when a node looks up a transform nothing
publishes. Nav2 then aborts its bringup, and the node's own error is in
`nav2_container.log`
([Your robot on Isaac Sim](troubleshooting.md#your-robot-on-isaac-sim-pro)).
Under `--parallel N` above 1, the setup budget can run out first, as an
`infrastructure` error that lists the Nav2 nodes not yet active.

## The lidar

The robot needs an RTX lidar prim and a `ROS2RtxLidarHelper` node that
publishes it. Nav2's costmaps read a `LaserScan` on `/scan`, and no gate
reads it. The run reads either form the helper is set to:

| Helper `inputs:type` | Topic | What the run publishes |
|---|---|---|
| `laser_scan` | `/scan` | `/scan` itself, from the lidar's sensor output, one whole revolution per message, with the lidar's own step and far range. The helper's publisher is switched off. |
| `point_cloud` | `/point_cloud` | `/point_cloud` itself, from the sensor output. The helper's publisher is switched off, and `pointcloud_to_laserscan` flattens the cloud's height band into a `/scan` of 360 rays at 1 degree, out to 100 m. |

Behind a `point_cloud` lidar that rotates slower than the run renders, a scan
merger builds each `/scan` from one revolution's frames. The helper's
`fullScan`, `frameSkipCount` and `useSystemTime` inputs have no effect, and
the run log warns when one is set. SimSentry starts Isaac Sim with the RTX
lidar's auxiliary output set to `BASIC`
(`/app/sensors/nv/lidar/auxOutputType`), so your lidar runs with it too.

A `laser_scan` helper must publish on `/scan`, and a `point_cloud` helper on
`/point_cloud`. A run reads one point-cloud helper.
[Your robot on Isaac Sim](troubleshooting.md#your-robot-on-isaac-sim-pro)
gives the message for each.

The run reads these values from the lidar prim, or from the profile that a
`Camera` prim's `sensorModelConfig` names:

| Value | The run uses it for | When the run cannot read it |
|---|---|---|
| `omni:sensor:Core:scanRateBaseHz` | the rotation rate, so how much of a revolution each frame contains | A `point_cloud` lidar is refused. A `laser_scan` helper keeps its own publisher. |
| `omni:sensor:Core:reportRateBaseHz`, `nearRangeM` and `farRangeM` | the rays and ranges of a `laser_scan` revolution | The helper keeps its own publisher. |
| the channel elevations, from the emitter states | the frame the converter's height band is applied in | A `point_cloud` lidar is refused. |

A solid-state lidar (`omni:sensor:Core:scanType`) also keeps the helper's own
publisher. Such a helper sends what each rendered frame returned, so a lidar
slower than the render gives partial scans. The run log and the `usd-lidar`
check warn then.

#### The near range

An `OmniLidar` prim returns nothing nearer than the larger of
`omni:sensor:Core:nearRangeM` and `omni:sensor:Core:minDistBetweenEchosM`.
The second is 0.4 m when it is not authored. So a lidar that sets only a
near range below 0.4 m still misses every obstacle inside 0.4 m, and Nav2's
costmaps never hold one. Set both attributes. `isaac-usd build` sets both
from `--lidar-near-range`. The `usd-lidar` check and the run log warn when
the echo distance is the larger one. A `Camera` prim used as an RTX lidar,
such as Carter's, takes both values from its profile. The run reads that
profile and warns the same way. The `usd-lidar` check runs outside Isaac Sim
and does not read the profile.

A part of the robot that crosses the scan plane nearer than the near range
is invisible to the scan. A part past it is a permanent return, because RTX
traces render meshes and never leaves out the robot the sensor is on.

#### The height band of a `point_cloud` helper

The converter keeps the cloud from 0.05 m above the floor to 0.05 m above
the robot's top or the lidar's plane, whichever is higher. The run measures
both from the robot as it stands after placement. So a low object the body
can reach stays in `/scan` while one of the lidar's channels reaches it
([A low object on the floor](verdict-scope.md#a-low-object-on-the-floor)).
The run log prints the band, and every bundle's `metadata.json` records it as
`scan_band`.

A lidar with more than one channel gets the band in a level frame at the
lidar. So the floor ahead does not rise into the band when the chassis
pitches. A lidar with one channel elevation, such as the TurtleBot3's, keeps
the band in its own frame, so its scan plane tilts with the chassis. A
tilted single-plane lidar mount is therefore not supported.

When the robot's outline contains the lidar's origin, the merger leaves out
every return nearer than the outline along its bearing, so Nav2 never reads
one. `scan_merger.log` counts them.

## The outline

A robot from a USD has no URDF, so SimSentry measures the outline from the
asset. The outline decides whether the robot fits a seed's route
([Seeds your robot cannot fit](robot.md#seeds-your-robot-cannot-fit)).

| Part | Read from |
|---|---|
| Outline | the convex hull, in the chassis prim's frame, of every collision shape with `PhysicsCollisionAPI` that is not disabled, whatever its purpose. Each shape is read from its own definition and transform, not its authored `extent`. |
| Outline, with no collision shape | the bounding box of the `default`-purpose geometry. `guide` geometry is left out, because Isaac assets carry sensor frustums and debug shapes there that reach hundreds of meters. |
| Lidar origin | the lidar prim, found by its applied schema or type, or else by a name containing `scan`, `lidar` or `laser`. OmniGraph prims are skipped. |

A capsule wheel reaches one radius past each end of its cylinder, and the
outline follows it. `isaac-usd build` makes each cylinder collision a
capsule. A hull of the collision shapes is never smaller than the body that
can touch anything. When your collision shapes do not match the real body,
set the polygon yourself:

```yaml
robot:
  model: custom
  isaac_usd_path: ./robots/my_robot.usda
  footprint: [[0.55, 0.28], [0.55, -0.28], [-0.55, -0.28], [-0.55, 0.28]]
  scan_offset: {x: 0.28, y: 0.0, yaw: 0.0}
```

Each key replaces what was measured, on its own, as on Gazebo
([Set the outline yourself](robot.md#set-the-outline-yourself)). The
clearance gate places `footprint` on the robot's world-frame track and
measures to every body SimSentry put in the world
([Clearance](seeds-and-gates.md#clearance)). `scan_offset` lets the scan
merger leave out returns inside the outline before Nav2 reads `/scan`.

## Check the asset before you run

`simsentry validate` reads your USD and prints a USD contract table, one
line per check. Its findings are advice, like `doctor`'s, and never fail a
seed. The USD is opened in a separate process with the `pxr` bindings, so
the check needs no Isaac Sim install. Without `pxr`, the table says so in
one line (`usd-lint-unavailable`). Part of the output of the `validate` line
in [A minimal file](#a-minimal-file), for SimSentry's TurtleBot3 Waffle USD:

```
USD contract (.../robot_assets/turtlebot3_waffle_ros.usd):
  [INFO] usd-articulation-root
      Articulation root at /turtlebot3_waffle.
  [INFO] usd-chassis-prim
      Chassis prim /turtlebot3_waffle/base_link (robot.base_frame 'base_link') is a rigid body.
  [INFO] usd-cmd-vel
      /turtlebot3_waffle/ActionGraph/SubscribeTwist subscribes to /cmd_vel.
  [INFO] usd-odom
      /turtlebot3_waffle/ActionGraph/PublishOdom publishes /odom for frame 'base_link'.
  advisory only; the contract check never fails a seed
```

The checks listed in [What the USD needs](#what-the-usd-needs) read each part
the table there gives. The others:

| Check | What it reads |
|---|---|
| `usd-rigid-bodies` | the rigid-body links the contact recorder watches, and whether two share a leaf name |
| `usd-clock-node` | a `ROS2PublishClock` node, which a run switches off |
| `usd-camera-helpers` | camera publishers that stay on |
| `usd-exclude-links` | that `robot.contact_exclude_links` lists real rigid bodies, or that links named like wheels exist and the list is empty |
| `usd-outline` | whether the outline could be measured from the asset |
| `usd-asset` | whether the asset could be read. A URL or an assets root suffix resolves only inside Isaac Sim, so it is checked when the robot is placed. |
| `usd-lint-unavailable` | the check did not run, because `simsentry-pro` or `pxr` is missing |

On the Isaac engine, a second block follows, `Nav2 frames`, with the
`nav2-base-frame` check. `simsentry doctor` reports the same checks as
findings, each under its check id. A robot described by a USD alone runs on
Isaac Sim only, so `validate` and `doctor` check it on the Isaac engine
whatever `simsentry.yaml` says. With a `robot.urdf_path` as well, set
`engine: isaac`.

## Placing the robot

SimSentry needs no spawn height for an Isaac robot, and `robot.spawn_z_offset`
is not read. It drops the robot from just above the floor, lets it settle
under physics and starts the run from there. Your odometry takes its
reference while the robot is held level in the air. So on a flat floor
`/odom` reads a constant z of about -1 cm when the chassis prim is authored
level.

The robot is refused, with a message that reports its chassis prim, when it:

- has no chassis prim named `robot.base_frame` (refused before the drop)
- does not fall when released
- does not come to rest within 3 s
- tips over while it settles

[Your robot on Isaac Sim](troubleshooting.md#your-robot-on-isaac-sim-pro)
gives the fix for each.

## The bridge preflight and the drive probe

The spawn first warms your RTX lidar until it produces points
([The Isaac Sim host](troubleshooting.md#the-isaac-sim-host-pro) gives the
message when it never does). A lidar helper needs a render product
connected. One with none is refused as a `RobotRefused` error.

Before Nav2 launches, the bridge preflight checks that `/odom`, `/tf`,
`/scan` and, behind a point-cloud helper, `/point_cloud` publish. SimSentry
publishes `/scan` and `/point_cloud` itself, so a silent one beside a live
`/odom` and `/tf` is SimSentry's error, not your robot's. Then the drive
probe runs on every robot, as on Gazebo
([The drive probe](robot.md#the-drive-probe)). On Isaac Sim it also reads the
wheel joints and the chassis pose from PhysX, so it reports more causes:

| Finding | What it means |
|---|---|
| the chassis went forward while `/odom` went backward | the odometry sign is inverted |
| the chassis stayed still while `/odom` moved | odometry does not follow the chassis |
| a velocity target with still wheels | the joint drives do not turn the wheels. The message reports the drive's stiffness, damping and max force. |
| a velocity target, turning wheels and a still chassis | the robot is held in place, for example by a collider other than the wheels resting on the floor |
| no velocity target on the joints | the drive chain is not wired |
| the wheels turned while the chassis went backward | an inverted drive, or a body that moved against its wheels. The message reports both, because the readings show that the wheels turned but not which way. |

A drive that is inverted along with its odometry reads as correct here,
because the two agree. `simsentry isaac-usd verify` reads the chassis pose
from PhysX and catches that case ([Build the USD yourself](#build-the-usd-yourself)).

## Contacts

The contact recorder samples each articulation link's net contact force on
every physics step and takes out the link's force against the floor. It
counts a collision when what is left exceeds 1.0 N. A contact with the floor
never counts, as on Gazebo. Every link is sampled, wheels and casters
included, so a wheel that strikes a rack counts.

`robot.contact_exclude_links` lists links whose contacts never count,
whatever they touch. The shipped robots list none. List a link only when it
touches a body other than the floor in normal operation, such as a skid that
runs along a guide rail. The names are those of your USD's rigid bodies, and
`usd-exclude-links` reports one that is not. For a URDF, `urdf-exclude-links`
reports a link the importer folds into its parent ([Point at a URDF](#point-at-a-urdf)). The
bundle's `contacts.log` has the Gazebo bumper format.

## Wheel friction

SimSentry binds the floor to a material whose friction comes from the seed's
`surface:`. PhysX combines it with your wheel's material at the contact. By
default it averages the two, so the contact's friction is (wheel + floor) / 2.
A wheel material at friction 0.0 gives the contact half the floor's friction.
Author `physxMaterial:frictionCombineMode` on your wheel's material to change
the rule: `average`, `min`, `multiply` or `max`.

The floor collider is a PhysX plane, so a wheel's floor contact does not
depend on the warehouse's size or where the robot drives. SimSentry authors
no PhysX contact offset on its colliders, and your wheel colliders keep the
offsets your USD authors.

## Reference assets

SimSentry's own TurtleBot3 USDs, `turtlebot3_waffle_ros.usd` and
`turtlebot3_burger_ros.usd` in `simsentry_pro/robot_assets/`, are worked
examples of this contract. Each is one flattened USD built by
`isaac-usd build` from the plain TurtleBot3 URDF. With
`robot.model: turtlebot3_waffle` or `turtlebot3_burger`, or `--robot` with
either name, Isaac Sim runs that USD at the robot's true footprint, with
`collisions` counted.

NVIDIA's `Carter_ROS.usd` is a second example, whose own `ActionGraph`
follows the same node pattern ([Set up an Isaac Sim host](isaac-host.md)
covers fetching its files). The run adds a second, low lidar to the
reference Carter and to no robot of your own
([Carter's low lidar](robot.md#carters-low-lidar)).
