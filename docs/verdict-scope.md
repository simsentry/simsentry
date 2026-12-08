# What a verdict shows

A SimSentry verdict shows what your robot did in a simulated warehouse, on
one engine, against the limits the seed sets. It does not show what the real
robot would do, or what the other engine would give.

## A simulated verdict and a real robot

No published study compares Gazebo or Isaac Sim Nav2 warehouse verdicts with
real robot outcomes, so how well a verdict predicts a real run is not known.
A PASS is evidence for development and CI, not evidence that the robot is
safe to operate
([What is claimed and what is not](technical-basis.md#what-is-claimed-and-what-is-not)).

## Verdict stability

SimSentry owns the world, the map, the actors, the seeds, the run path and
the measurement. It also owns the reference robots with their Nav2 tune. So a
verdict that varies on a reference robot is SimSentry's to fix. Before
release 0.1.0, SimSentry ran the shipped seeds on the reference robots, on
each configuration these docs support. On Gazebo it also ran a test robot
and two robots from public repositories, and on Isaac Sim one of the two
([Robots from public repositories](robot.md#robots-from-public-repositories)).
The table counts the runs that ended in a FAIL the robot did not earn or in a
SimSentry error.

| Engine | Runs | Wrong FAILs and errors | What the count shows |
|---|---|---|---|
| Gazebo | 3,124 | 0 | a rate under about 1 in 1,000 |
| Isaac Sim | 3,494 | 1 | a rate under about 1.4 in 1,000 |

The template jobs on a virtual machine are counted separately: 3,114 runs, and 1
error in a Nav2 launch. Of those runs, 3,000 ran as two jobs at once
([Several jobs on one machine](requirements.md#several-jobs-on-one-machine)).

Of the 3,494 Isaac Sim runs, 5 more ended in an error or a FAIL whose cause
this release fixes, and the count leaves them out: 4 SimSentry errors, and 1
FAIL in which the reference Carter stalled short of its goal on `adv_004`. The run it counts is a FAIL of the reference Carter on
`adv_018`: it drove backward toward its goal for 26.6 m and touched the
transport robot standing at its placed stop.

On Gazebo, the TurtleBot3's simulated lidar adds Gaussian noise with a
0.01 m standard deviation to every range. Gazebo draws new noise in each
run, so the robot gets different scans in two runs of one seed.

Every replay bundle contains the robot's world-frame track and the streams
behind each verdict ([What a bundle holds](results.md#what-a-bundle-holds)).
So a verdict that changed between two runs can be read run by run.

### Your own stack

Your stack can vary by its own design, such as a controller that samples
trajectories without a fixed seed. `--reps N` measures that variation
([Repetitions](run-options.md#repetitions)).

## Engine differences

Both engines run the same seeds through the same gates and write the same
reports and replay bundles. They resolve physics, contacts and sensor timing
differently. So a PASS on one engine does not show a PASS on the other. Run
the engine you gate on.

| What | Gazebo | Isaac Sim | What it changes |
|---|---|---|---|
| `/scan` on the TurtleBot3 waffle | 5 Hz | 30 Hz | Nav2 reads six times as many scans a second on Isaac Sim. No gate reads `/scan`. |
| contacts | the contact sensors' reports, at 50 Hz | a contact force over the robot profile's `contact_force_threshold_n` | one event can give different counts, so compare counts across engines as zero against nonzero |
| moving actors | kinematic bodies: ten times a second the run sets each pose and the path's velocity, and Gazebo moves the actor at that velocity until the next update | kinematic prims set every rendered frame (30 Hz), each one frame (1/30 s) behind its path | a released actor stays at its first waypoint for up to 1/10 s on Gazebo, and up to 1/20 s on Isaac Sim |

On both engines a trigger is timed between two readings of the robot's
position. Both write the same `actor_positions.json`, so the HTML report's
trigger marks read the same. On both engines, a moving actor's first contact
with the robot counts as one collision, and the gates judge the run up to it
([How actors meet the gates](dynamic-actors.md#how-actors-meet-the-gates)).

### The last half meter on Isaac Sim

On Isaac Sim, a reference TurtleBot3 can stand 0.2 to 0.3 m from the goal,
facing the goal's yaw, until a spin recovery runs. Nav2 then accepts the
goal. When that wait runs out the seed's navigation budget, `goal_reached`
fails. The failure then lists `controller_server: Failed to make progress`
among Nav2's log lines. Among the runs that
[Verdict stability](#verdict-stability) counts, 16 TurtleBot3 runs on Isaac
Sim logged that line. Each passed, with 95 s or more of its navigation budget
left.

### A GPU another job uses

On Isaac Sim, when another job uses the GPU at the same time, the low lidar
the run adds to the reference Carter can skip render frames. On one measured
host, a process outside the container held 6,008 MiB of the GPU at 100 %
use. The low lidar skipped 45 to 66 % of its render frames, and 19 of 20
runs of one seed failed on `collisions`. The run does not detect the skipped
frames, so it reports a FAIL, not SimSentry's error. Its report does not
mention the GPU. Give Isaac Sim a GPU that no other job uses
([The GPU for Isaac Sim](requirements.md#the-gpu-for-isaac-sim)).

### A low object on the floor

A lidar mounted high and pointed down loses a low object from `/scan` once
the robot is close. Nav2's costmaps clear along every ray out to their
clearing range, so they then free the object's cells. That range is 3.0 m in
Nav2's stock parameters and 2.5 m on the reference Carter.
On Isaac Sim the run adds a low lidar to the reference Carter for that case
([Carter's low lidar](robot.md#carters-low-lidar)). Your own robot gets no
low lidar.

## Known limits of the model

Each simplification below is a modeling choice. [Where the numbers come
from](technical-basis.md) gives the sources the model is built from, and
[Gaps in the sources](technical-basis.md#gaps-in-the-sources) the values no
source gives.

| Part | The model | A real warehouse |
|---|---|---|
| racking | solid boxes at the true 1.1 m and 2.5 m row depths | sparse at scan height, with an upright every bay and pallet overhangs ([Racking](technical-basis.md#racking)) |
| `ramp_transition` | a flat surface with its own friction, with no slope | a sloped ramp ([Gaps in the sources](technical-basis.md#gaps-in-the-sources)) |
| shelf heights | 4.0 to 6.0 m, a low bay | taller racking, which a 2-D lidar near the floor reads the same way ([Racking](technical-basis.md#racking)) |
| staging depth | 9.0 m, so that a suite fits a CI budget | deeper in newer buildings ([Routes, staging, and docks](technical-basis.md#routes-staging-and-docks)) |
| the lying person test piece | a box with the footprint and height of the B56.5 horizontal cylinder, because the generator has no shapes on a rotated axis | a cylinder ([Obstacle vocabulary](technical-basis.md#obstacle-vocabulary)) |
| vehicles | a forklift is a 2.5 x 1.2 x 2.0 m box from the floor up, so at scan height its side is a long flat face that is not on the map | a 2.5 t counterbalance truck shows its chassis or its tires at scan height. A localizer on Nav2's stock motion noise can take the box's face for mapped racking ([The map and what the robot can see](own-seeds.md#the-map-and-what-the-robot-can-see)). |

The clearance gate measures the robot's outline at each sample of its track
and bounds each gap between two samples. Two cases are outside that bound:

- A robot that leaves the straight line, or the arc between its two
  headings, inside one gap. Over a gap of dt it leaves them by at most
  (a + R * α) * dt^2 / 8. Here a is its acceleration, α its angular
  acceleration and R the outline's reach from its center. From a alone that
  is 0.3 mm at 2 m/s² over 0.034 s, and 6 cm over 0.5 s. At α = 10 rad/s²
  and R = 0.3 m the turn adds 0.4 mm over 0.034 s, and 9 cm over 0.5 s.
- The approach to a moving actor's contact. The judged window ends at that
  contact, so the approach between its last sample and the contact is not
  judged.
