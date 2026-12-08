# Moving people and vehicles (Pro)

A dynamic actor is a person, a forklift or a second robot that a seed places
in the world beside the robot under test. It moves on a script, or stands
parked, and every gate sees it. Actors are a Pro feature. A seed with actors
needs `simsentry-pro` installed and a valid license. Without either, the
scenario ends with an error before the simulator starts, and the message
reports what is missing. To run the scenario without its actors, remove the
seed's `actors.dynamic` block.

This page describes what each actor does in a run, how the gates treat it,
what the reports record and what starts each actor.
[Writing seeds with actors](actor-seeds.md) covers the seed fields, the checks
of `simsentry validate` and the actors' records in the replay bundle.

## The four behaviors

| Behavior | What the actor does |
|---|---|
| `traverse` | After `delay_s`, it travels along `yaw` from `start` for `distance_m` at `speed_mps`, then stops and stays there. |
| `traverse_with_pause` | It travels `enter_m`, holds for `hold_s`, then travels `exit_m` on in the same direction. A seed uses it for a body that blocks an aisle for a while and then clears it. |
| `hold_and_clear` | It moves toward the robot, stops short of it by the robot's own speed, holds, and then clears the lane along `clear_path` ([The held actor](#the-held-actor)). |
| `stationary` | It stands at `start` for the whole run, with its full collision shape. Like a `layout.obstacles` entry it is on neither the map nor a mask, so the robot meets it through its sensors only. |

An actor faces its `yaw` throughout. It moves in a straight line between
waypoints, and after its last waypoint it stays where it stopped.

## How actors meet the gates

| Gate | What an actor changes |
|---|---|
| `collisions` | A contact between the robot and an actor counts like any other contact. |
| `min_clearance_m` | An actor close to the robot lowers the clearance. The distance runs from the robot's outline to the actor's body at the pose its engine applied at that instant, so an actor the robot's lidar cannot see counts too. |
| `forbidden_zone_entry`, `goal_reached` | Nothing directly. An actor that blocks the route can lead to a timeout or a missed goal. |

Actors are in neither the map nor the keepout mask. Nav2 finds them through
its costmaps at run time.

### A contact with a moving actor

A moving actor follows its path whatever the robot does. Both engines move it
as a kinematic body that nothing pushes back
([Engine differences](verdict-scope.md#engine-differences)). On Gazebo it
also passes through racks, walls and other actors on its path, because a
kinematic body takes no contact from a body that cannot move. When it moves
while it touches the
robot, the engine pushes the robot out of its way, and nothing the robot
does decides where the robot goes. So the gates judge the run up to the
actor's first contact with the robot:

| Gate | After the first contact with a moving actor |
|---|---|
| `collisions` | The contact counts as one collision. The count is the number of collisions that started up to and including it. |
| `max_speed_mps`, `speed_zone_violation`, `forbidden_zone_entry`, `min_clearance_m` | They read only the samples from before the contact. |
| `goal_reached` | A goal the robot reached stays a pass. A failed goal has no verdict and reads SKIP, with the actor and the instant. |

A drive that timed out after the contact gets the verdict of these gates,
not a timeout. A SKIP line reads like this:

```text
SKIP: dynamic_actor_0 (human) came into contact with the robot at t=72.3 s, and a moving actor keeps to its path whatever the robot does, so the goal has no verdict (Nav2 aborted the goal, and the robot ended 8.44 m from the goal [ground-truth])
```

The gates do this whether or not the actor was moving at that instant. A
moving actor is at rest before its trigger fires, during its hold and
after its path ends. A robot that drives into it then made the contact
itself. Such a run still fails on the contact, and a goal the robot then
missed reads SKIP, with the miss in the line.

Every seed with a moving actor sets `collisions: {max: 0}`, so such a run
fails on the contact. The JUnit report, `summary.md` and the Pro HTML report
name the actor, its type, the link it touched and the instant. The peak
speed, the clearance and the collision count they print are the ones the
gates judged. The replay bundle keeps the whole run's streams and actor log,
so what happened after the contact can still be watched.

A `stationary` actor stays where the seed put it. A `hold_and_clear` actor
steps closer to the robot only while it stays 0.3 m from the circle around
the robot's outline. A contact with either is the robot's own, like a
contact with a rack, and the gates go on judging the run.

## What the run records

The JUnit report adds a note for each of these, under its label in the
table. `summary.md` gives the same note's text after the seed's id, with no
label. No note changes a verdict.

| Note | What it means |
|---|---|
| `Actor never released` | The robot never entered the actor's trigger area. The note gives how close it came to the area's center. |
| `Actor outside its speed range` | The robot's speed at the release lay outside the speeds at which `simsentry validate` finds the encounter presented ([The speed range](actor-seeds.md#the-speed-range)). The robot may not have met the encounter as the seed describes. |
| `Actor stopped before the robot's lane` | The actor waited short of the lane, and the note gives how long. |
| `Actor waited outside the robot's cleared area` | The actor waited because its next step would have ended deeper inside the robot's cleared area, and the note gives how long. |
| `Actor stop clamped before reaching the robot's line` | A bound held the placed stop, and the note reports it. |

The [Pro HTML report](evidence-reports.md) draws every actor's path and each
trigger area with its firing time. It lists the trigger instants under the
scenario's metrics, and it marks where the robot came closest to an actor.
On a `--reps` run whose floor plan shows another repetition's track, the
plan draws no actors and no closest approach, and it shows no trigger times.

The replay bundle and `result.json` contain every pose the engine applied to
each actor, and each release and hold
([The actors' records](actor-seeds.md#the-actors-records)).

If the actor driver exits with an error while the robot drives, the scenario
ends as an error named `actor_driver_exited`. The actors no longer follow
their paths, so the run cannot show the encounter. A driver that has moved
every actor to its last waypoint exits with status 0, which is no error.
Gazebo keeps moving an actor at its last velocity until an update reaches
it. So the runner also reads the actors' record during the drive. An actor
that gains no new pose for more than 2 s of simulation time ends the scenario
as an error named `actor_record_stalled`. Whenever the driver exits, it first
stops every actor where Gazebo has it
([A scenario error](troubleshooting.md#a-scenario-error)).

## What starts an actor

Every actor stands parked at its `start` pose from the start of the
simulation. Its timeline runs on simulation time from `/clock`, so an
encounter is the same on a fast workstation and on a slow CI runner. One of
three things starts the timeline:

| Start | The timeline starts when | Seed field |
|---|---|---|
| The trigger area | the robot's ground-truth position first enters the area | `trigger: {x, y, radius_m}` |
| The lead release | the robot's time to the actor's track, less the actor's time to the robot's lane, falls to `lead_s` | `trigger.lead_s` |
| Goal dispatch | the runner sends the navigation goal | no `trigger` |

`delay_s` counts from that instant. Seed fields and timelines are the same
on both engines. [Engine differences](verdict-scope.md#engine-differences) gives how
often each engine moves the actors and how it times a release.

### The trigger area

A trigger fires once and never again. Triggers are read only from goal
dispatch, so a robot parked inside an area during bring-up does not fire it.
A robot already inside the area then releases its actor at goal dispatch. An
actor whose area the robot never reaches waits for the whole run.

A robot may plan a route that never enters the area. That is not a failure,
and it changes no verdict. The JUnit report and `summary.md` name the actor
that was never released and how close the robot came to the area's center.

An area fixes where the robot is when the actor starts, not when the robot
reaches the encounter. The actor's walk to the robot's lane takes the same
time for every robot. So a crossing timed for one robot speed reaches a
faster robot late, inside its stopping distance. It has cleared the lane
before a slower robot arrives. The lead release times the actor to the
robot instead.

### The lead release

A trigger with `lead_s` releases a crossing actor by the robot's approach.
The actor starts when the robot's time to the actor's track, less the
actor's own time to the robot's lane, is at most `lead_s`. The robot's time
is taken at its speed at that instant. So the actor enters the robot's lane
`lead_s` before the robot would reach it at that speed.

The robot's time is measured from where the robot is, along the direction of
the planned route where the route meets the actor's track. That is the route
`simsentry validate` checks. So a robot still turning onto its lane is timed
as if it were on it. A robot that drives off the route is still timed along
the route's direction. The driver reads the robot's speed from its
last 0.5 s of ground-truth positions. It releases nothing before it has
0.2 s of them.

The lead holds for the speed at the release. A robot that speeds up
afterward gets less time, and one that slows down gets more.

The area still releases the actor where the rule has no arrival time for the
robot:

- the robot is at rest
- the robot is already past the track
- the line through the robot along the route's direction meets the track
  behind the actor's start
- the robot's lane lies beyond the rule's reach along the actor's track

For an actor that stops in the robot's lane, the reach ends at the
corridor's far face beside the crossing. It is the farthest point along the
actor's track where its body stays clear of that face. It is never short of
the authored stop, and never past the farthest point the stop can be placed
([Where a stopping actor stands](#where-a-stopping-actor-stands)). For any
other actor the reach is the end of its first leg.

An actor whose track the route does not meet, or meets within about 11
degrees of its line, is released by its area alone.

### Where a stopping actor stands

Some actors with `lead_s` stop in the robot's lane: a `traverse_with_pause`
actor at its pause, or a `traverse` whose walk ends on the route. Such a stop
is authored against the planned route. In the shipped seeds, a person or
the transport robot that stops there stands its body 0.10 m across the route
line.

At the release the driver moves the stop along the actor's track to the
robot's own line. That line is the route's direction through the robot's
position at that instant. So the body stands the same way across the line
the robot drives, whatever the robot's width. The walk after a pause keeps
its authored end and its speed, so the stop never moves past that end.
`simsentry validate` measures the authored stop, which is where the stop
stands for a robot on the route.

The move never passes one of these bounds. The run records the bound that
held a stop as `stop_clamp`:

| `stop_clamp` | The stop is held at |
|---|---|
| `start` | the start of the actor's track |
| `end` | the end of its walk |
| `near_face` | an obstacle on the side the actor came from |
| `far_face` | an obstacle on the side it walks to |
| `near_side` | the least width kept on the side the actor came from: the lesser of 0.7 m and that side's authored width, measured between the corridor's faces beside the crossing, with keepout zones counted as closed floor |

### The hold at the robot's lane

Whatever released it, a crossing actor waits short of the robot's lane while
the robot could not stop for it. It waits while it would enter the lane less
than the robot's stopping time before the robot reaches the actor's track,
at the robot's speed then. It also waits while the robot's outline is on the
track, apart from the second case below. The robot is measured by its
outline, so a robot that travels at a slant to the track reaches it with its
side before its front.

The actor's clock pauses while it waits. The actor walks on once the robot
has passed, slowed or turned away. It does not enter the lane on a tick
without a fresh robot pose. The hold applies on every leg of the walk, the walk after a pause
included, from the moment the actor starts that leg. A robot behind the
actor on that leg never holds it, and a robot on the stretch it has yet to
walk does. A leg that ends short of the lane never holds.

The hold does not cover two cases:

- **A robot that travels nearly along the track.** The hold times the robot
  to the track along the robot's heading. At a shallow angle the robot reads
  as far from the track, so the body can start walking along the robot's
  side. The hold stops the body once the robot turns toward the track, which
  can leave it a few centimeters from the robot.
- **The robot's lane over a waiting body.** The hold ends once the robot's
  lane reaches the waiting body, even while the robot's outline is on the
  track. The body then walks on with the robot still on its track.

A contact in either case fails `collisions`, like any contact with a moving
actor.

An actor that travels along the robot's lane, toward the robot or ahead of
it, never waits. Neither does a `hold_and_clear` actor, which stops short of
the robot by its own rule. A wait before the actor first enters the lane
means the robot did not meet the encounter as the seed describes. A wait on
the walk after a pause follows a robot that passed the standing actor.

### The hold at the robot's cleared area

This hold applies on every leg after an actor's first, such as the walk after
a pause. The actor takes no step that ends inside the robot's cleared area
deeper than before the step. The cleared area is the robot's outline, when
it is known, and each Nav2 costmap's footprint with its padding, read from
the Nav2 parameters the run launched. It is placed at the robot's latest
pose. So an actor that stood while the robot drove up beside its track ahead
of it waits until the robot has moved off. It never walks into a robot that
waits for it. The verdict does not change.

### Goal dispatch

Without a trigger the timeline starts when the runner sends the navigation
goal. `delay_s: 90` then means 90 simulated seconds after the robot is told
to go. Such an encounter is fixed in time, so a faster robot meets it at
another point of its route, or has passed before it happens. Every moving
actor in the shipped seeds has a trigger.

If no `/clock` sample arrives within 5 s of the timeline's start, the driver
falls back to wall-clock time. It logs a warning that the encounter's timing
then depends on the host's speed.

## The held actor

A `hold_and_clear` actor is released by its trigger area and moves along its
`yaw` toward the robot. It stops at the first of these:

- the robot's time to it, at the robot's closing speed, falls to
  `stop_lead_s` plus the robot's stopping time
- the gap to the robot is at most 2 s of the actor's own travel, which
  covers a robot at rest
- it has traveled `enter_m`

The robot's stopping time is the time it takes to cover its stopping
distance at its speed. SimSentry takes 0.7 s to react and braking at
3.0 m/s², so the stopping time is 0.7 s plus the robot's speed over
6.0 m/s². The actor holds `hold_s` from its stop. It then moves along
`clear_path` at `speed_mps` and parks at the last point for the rest of the
run.

From its release until it parks, the actor reads the robot's pose on every
tick. It takes a step only on a tick with a fresh pose. It takes it only
when the step leaves it at least 0.3 m from a circle around the robot's
outline, or no closer than before. So it pauses while the robot is in its
way, and it never moves into a robot that waits for it. A seed with such an
actor does not test a body that still moves toward the robot inside
`stop_lead_s` plus the robot's stopping time.

## Replays and parallel runs

A replay runs the bundle's seed through the same pipeline, so the actors are
placed and started again by the same rules. They follow the robot of the
replay, whose path can differ from the recorded one
([Verdict stability](verdict-scope.md#verdict-stability)). Under `--parallel`, each
Gazebo worker and each Isaac Sim environment has its own actors, each timed
from its own goal dispatch.

## The actors in the Pro seeds

The Pro suites use actors in 31 of their 33 seeds. They hold 43 actors:

| Behavior | Actors |
|---|---|
| `traverse` | 7 |
| `traverse_with_pause` | 18 |
| `hold_and_clear` | 9 |
| `stationary` | 9 |

Every moving actor starts from a trigger on the route. Of the 17 that cross
the robot's route, 16 carry `lead_s: 2.0`. The person of `adv_027`, who walks
into the lane and stays, carries `lead_s: 4.0`. At 2 s the reference
TurtleBot3 Burger on Gazebo came to rest in front of the person in 9 of 10
runs and logged a Nav2 progress failure. At 4 s it did so in 0 of 10.

The people and the transport robot that would clear the lane sooner than the
lead stand in it for 3 s, their body 0.10 m across the robot's own line. So
the side they leave free is the side they came from, and they then walk on
away from it. Five people come toward the robot along its lane, stop short of
it and stand 45 s. Four of them walk a track 0.20 m off the route line, their
body 0.10 m over it, and then step aside to a rack face. The fifth, in
`adv_015`, walks on the robot's line and then walks back the way they came.
The
[seed catalog](seed-catalog.md) states each seed's encounter and where its
trigger sits.
