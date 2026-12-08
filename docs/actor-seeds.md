# Writing seeds with actors (Pro)

A seed declares its dynamic actors under `actors.dynamic`: people, forklifts
and other robots that move on a script or stand parked.
[Moving people and vehicles](dynamic-actors.md) shows what each actor does in
a run and how the gates treat it. This page covers the seed fields, the rule
for the `collisions` gate, what `simsentry validate` checks, and the actors'
records in the replay bundle.

## Declaring actors in a seed

Actors live under `actors.dynamic`, beside the robot's start and goal. Each
entry lists a body `type`, a `behavior` and a `start` pose. The other fields
depend on the behavior. This is `wh_nav_adv_003` from the Pro suite. Its
forklift drives 5.5 m up a cross aisle into the robot's lane, 2 s before the
robot would reach it. It holds there for 20 s, then drives 2.75 m on and
stops:

```yaml
actors:
  robot:
    start: {x: -18.93, y: -4.5, yaw: 0.0}
    goal:  {x: 18.93, y: -4.5, yaw: 0.0}
  dynamic:
    - type: forklift
      behavior: traverse_with_pause
      speed_mps: 0.5
      enter_m: 5.5
      exit_m: 2.75
      trigger: {x: 5.12, y: -4.45, radius_m: 1.5, lead_s: 2.0}
      hold_s: 20.0
      start: {x: 8.87, y: -10.0, yaw: 1.5708}
```

| Field | Behaviors | Meaning |
|---|---|---|
| `type` | all | `human` (a cylinder 0.3 m in radius and 1.8 m tall), `forklift` (a box 2.5 by 1.2 by 2.0 m) or `robot` (a cylinder 0.2 m in radius and 0.5 m tall). It sets the model and its collision shape. On Isaac Sim a cylinder is a 28-sided prism within 0.95 mm of its circle. |
| `behavior` | all | `traverse`, `traverse_with_pause`, `hold_and_clear` or `stationary` ([The four behaviors](dynamic-actors.md#the-four-behaviors)) |
| `start` | all | the pose in the world frame: `x` and `y` in meters, `yaw` in radians (0 along +X, pi/2 along +Y). A moving actor travels along its `yaw`. |
| `speed_mps` | all but `stationary` | the speed along its path, above 0 |
| `distance_m` | `traverse` | how far it travels from `start` |
| `enter_m` | `traverse_with_pause`, `hold_and_clear` | how far it travels before its hold. A `hold_and_clear` actor travels at most this far. |
| `hold_s` | `traverse_with_pause`, `hold_and_clear` | how long it holds |
| `exit_m` | `traverse_with_pause` | how far it travels after the hold, `enter_m` by default |
| `stop_lead_s` | `hold_and_clear` | seconds, above 0. The approach stops once the robot's time to the actor falls to `stop_lead_s` plus the robot's stopping time. |
| `clear_path` | `hold_and_clear` | the `{x, y}` points it moves through after the hold, in order. It parks at the last one. |
| `trigger` | all but `stationary` | `{x, y, radius_m}`, an area in the world frame that starts the actor when the robot enters it ([What starts an actor](dynamic-actors.md#what-starts-an-actor)) |
| `trigger.lead_s` | `traverse`, `traverse_with_pause` | seconds, above 0. It releases a crossing actor by the robot's approach ([The lead release](dynamic-actors.md#the-lead-release)). |
| `delay_s` | `traverse`, `traverse_with_pause` | the seconds the actor waits at `start` after it starts, 0 by default |

Each behavior takes its own fields:

| Behavior | Requires | Must not set |
|---|---|---|
| `traverse` | `speed_mps`, `distance_m` | `enter_m`, `exit_m`, `hold_s`, `stop_lead_s`, `clear_path` |
| `traverse_with_pause` | `speed_mps`, `enter_m`, `hold_s` | `distance_m`, `stop_lead_s`, `clear_path` |
| `hold_and_clear` | `speed_mps`, `enter_m`, `hold_s`, `stop_lead_s`, `clear_path`, `trigger` | `distance_m`, `exit_m`, `delay_s`, `trigger.lead_s` |
| `stationary` | only `type` and `start` | every motion field, `trigger` included |

A mismatch fails `simsentry validate`.

### A trigger area with a delay

This person sets off 2 s after the robot enters the trigger area:

```yaml
  dynamic:
    - type: human
      behavior: traverse
      speed_mps: 0.6
      distance_m: 10.0
      trigger: {x: -0.5, y: -7.5, radius_m: 1.5}
      delay_s: 2.0
      start: {x: 1.0, y: -12.0, yaw: 1.5708}
```

## The collision gate on a seed with moving actors

A seed with a moving actor, any `behavior` but `stationary`, must set
`collisions: {max: 0}`. A moving actor that touches the robot can push it,
because the engine moves the actor along its path whatever is in the way. So
the gates judge the run only up to that contact
([A contact with a moving actor](dynamic-actors.md#a-contact-with-a-moving-actor)).
With `max: 0`, that contact fails the run. A seed that allowed a contact would
pass or end in an error, depending on how hard the actor pushed the robot. A
seed with no `collisions` gate, or a higher `max`, fails the schema check when
it loads. The error reads
`gates: 'collisions' is a required property` or
`gates.collisions.max: 0 was expected`. `simsentry validate` fails the seed,
and the CI templates stop the job there. A suite run leaves the seed out,
lists it with its error in every report and exits 1.

## What validate checks

`simsentry validate` checks each actor against the route model:

| Result | When |
|---|---|
| FAIL | The actor's footprint at its `start` pose, its pause or its end point overlaps a rack, wall or obstacle. For a `hold_and_clear` actor the check sweeps its body along the whole approach, from every point it can stop at, and along the clear path. |
| WARN | The actor is near the route only outside the window in which a robot at 0.15 to 2.0 m/s could arrive, with 5 s of slack, after the actor's timeline starts. An actor with `lead_s` gets the speed range check instead. |
| WARN | The trigger area misses the route, so the actor never starts. |
| WARN | The route enters the trigger area at or after the point where the actor's path meets the route, so the actor starts only once the robot is already there. |
| WARN | A crossing actor, or a vehicle that stops in the robot's lane, presents its encounter to only part of the 0.05 to 2.0 m/s range ([The speed range](#the-speed-range)). |
| WARN | A trigger has `lead_s`, but the actor's track does not cross the route, so the area releases the actor. |
| WARN | A `hold_and_clear` actor parks within the robot's radius of the route, or of the route a robot takes when it cannot pass the hold. Both routes end on the goal. |

For a triggered actor the timing window runs from the trigger to the
encounter, which is short. So the timing check depends on the actor's own
`delay_s` and speed rather than on the robot's.

## The speed range

For each robot speed from 0.05 to 2.0 m/s, the check drives the route at
that speed. It asks whether a robot that does not yield would meet the
actor in its lane, with the actor there at least the robot's stopping time
before the robot. For a vehicle that stops in the lane, it asks whether the
vehicle stopped that long before. For a `hold_and_clear` actor it steps the
actor as a run steps it. It asks whether the actor has stopped at least the
robot's stopping time before the robot reaches it.

The finding reports the speeds at which the encounter is presented. It also
reports the speeds at which the actor would come into the lane inside the
robot's stopping distance. At those speeds the actor waits short of the
lane, so the encounter is not presented. `simsentry validate --robot`
measures the range with that robot's outline. An actor that only walks along
the lane, toward the robot or ahead of it, is outside this check.

## Rules for a passable scenario

An actor on a timeline keeps to its path whatever the robot does, apart from
two holds
([The hold at the robot's lane](dynamic-actors.md#the-hold-at-the-robots-lane),
[The hold at the robot's cleared area](dynamic-actors.md#the-hold-at-the-robots-cleared-area)).
These rules keep such an actor from making a scenario no robot can pass. The
[scenario generator](scenario-generator.md) follows all four.

| Rule | What breaking it does |
|---|---|
| Give a `stationary` body a gap of at least 1.4 m beside it. The generator parks bodies long side across the aisle and checks that gap. | The body becomes a wall the robot cannot pass, and every verdict is a timeout. |
| Keep a moving actor's head-on travel inside the robot's arrival window short. The generator caps it at 2.0 m. A `hold_and_clear` actor is outside this rule, because it stops by the robot's time to it. | The same wall, and the same timeouts. |
| Let a `traverse_with_pause` actor's walk after the pause leave the lane, but never walk into it inside the robot's arrival window. | An actor that holds beside the lane and then walks in reaches a robot that has already stopped for it. The run then tests the actor's script, not the robot. |
| Keep a crossing that a robot which does not yield should still meet in the lane longer than the lead, for example with a pause there. | A walking person clears a robot's lane in about a second, so a robot that does not yield passes behind it, and the gate cannot fail it. |

## The actors' records

The replay bundle and `result.json` contain the actors' records:

| Record | What it contains |
|---|---|
| `actor_positions.json` | every pose the engine applied to each actor, 10 a second on Gazebo and 30 on Isaac Sim, as `[t, x, y, yaw, vx, vy, wz, t_apply, t_applied_by]` |
| its `bodies` map | each actor's shape and size |
| its `reads` map (Gazebo) | each reading of an actor's position the driver took, as `[t, x, y]` |
| its `failed_calls` map (Gazebo) | every call on an actor that failed, as `[t, call]` |
| its `slow_ticks` list (Gazebo) | every 10 Hz tick of the driver that ran over its period, as `[t, cycle, clock_age, cpu, wait, calls]` |
| its `thread_schedstat` value | `true` when the kernel gives each thread's CPU figures, `false` when it gives none, and `null` on Isaac Sim |
| its `triggers` map | for each triggered actor: `t_s`, the robot's distance from the area's center as `robot_distance_m`, and the rule that fired it as `release` (`"lead"` or `"area"`), or `null` if it never fired. It adds `robot_speed_mps` once the robot's speed is known, `time_ahead_s` for a lead release, and `line_shift_m`, `stop_shift_m` and `stop_clamp` for a placed stop. |
| its `holds` map | for each `hold_and_clear` actor: where it stopped and why (`"lead"`, `"rest_gap"` or `"enter_end"`), the gap to the robot and the robot's speed and time to it then, when the clear started, when it parked, how many ticks the step rule paused it, and the longest stretch it moved without a fresh robot pose |
| its `lane_entry_holds` map | the seconds each actor waited short of the robot's lane |
| its `cleared_area_holds` map | the seconds each actor waited at the robot's cleared area |
| `result.json`, `actor_releases[]` | for each actor: whether and when it was released and by which rule, `closest_to_trigger_center_m`, `robot_speed_mps`, `time_ahead_s`, `entry_held_s`, `cleared_area_held_s`, `line_shift_m`, `stop_shift_m` and `stop_clamp` |

In a pose entry, `t` is the simulation time Gazebo stamped on its reading of
the actor before the update, or Isaac Sim's frame, in absolute seconds. The
engine applied the pose at some time from `t_apply` to `t_applied_by`. From
then on it moves the actor at `vx` and `vy` in m/s and turns it at `wz` in
rad/s. On Gazebo the driver finds that time from its next reading of the
actor, so the two times are equal. A reading cannot tell when a zero-velocity
update took effect. So after one the driver reads the actor again, and
`t_applied_by` is that reading's time. On Isaac Sim the velocity is zero, and
both times are the frame's.

In a slow tick, `t` is the driver's latest `/clock` sample when the tick
began. `cycle` is the tick's wall seconds, and `clock_age` is how long before
the tick that sample arrived. `cpu` and `wait` are the driver's CPU time and
run-queue wait over the tick, summed over its threads. Each is `null` where
the kernel gives no per-thread figures. `calls` lists each call the tick made
as `[entity, call, wall seconds]`.

`time_ahead_s` is the robot's time to the track less the actor's time to the
lane at the release. `line_shift_m` is how far along the track the robot's
line met it past the route's crossing, negative toward the side the actor
came from. `stop_shift_m` is how far the stop moved from its authored place.
