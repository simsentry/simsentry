# Seeds and gates

A seed is one scenario: a warehouse layout, a start and a goal, the floor
surface, any obstacles, zones and moving actors, and the gates that judge the
run. SimSentry ships 52 seeds in four suites. This page lists the suites,
says how each of the six gates measures, and shows how your site's policy
replaces the limits the seeds ship with.

## The suites

| Suite | Seeds | Package | What it contains |
|---|---|---|---|
| `starter` | 18 | free | the three warehouse archetypes (tight aisle, mixed flow, wide industrial) on six floor surfaces, with every gate |
| `limits` | 1 | free | `wh_nav_bas_017`, a 0.18 m/s speed ceiling that the reference TurtleBot3 fails at its 0.26 m/s |
| `pro` | 32 | Pro | the same archetypes in more depth, with moving people and vehicles, obstacles missing from the map, and more zones |
| `pro-limits` | 1 | Pro | `wh_nav_adv_033`, a 0.18 m/s speed ceiling on a dusty floor, beside a forklift |

Each seed sets only the gates its scenario is about, from one to five of the
six. The seeds per gate:

| Gate | Free seeds (19) | Pro seeds (33) |
|---|---|---|
| `collisions` | 16 | 33 |
| `min_clearance_m` | 9 | 7 |
| `max_speed_mps` | 4 | 7 |
| `speed_zone_violation` | 2 | 6 |
| `forbidden_zone_entry` | 3 | 6 |
| `goal_reached` | 19 | 33 |

The [seed catalog](seed-catalog.md) describes every seed, its intent and the
sources it is derived from.

## The six gates

Each gate gives one verdict per scenario: pass, fail or skip. SimSentry does
not combine them into a score.

| Gate | What it measures | Fails when |
|---|---|---|
| `collisions` | contacts between the robot and anything but the floor, from the robot's contact sensors | the count exceeds the seed's maximum, which is 0 on every shipped seed |
| `min_clearance_m` | the smallest distance from the robot's outline to any body SimSentry put in the world, along the world-frame track | the distance falls below the clearance floor |
| `max_speed_mps` | the robot's planar speed from odometry | the speed stays over the ceiling for 0.20 s |
| `speed_zone_violation` | the robot's speed inside each speed zone's core | the speed stays over the zone's limit for 0.20 s, more often than the seed allows (0 on every shipped seed) |
| `forbidden_zone_entry` | entries of the robot's center into each forbidden zone | the count exceeds the seed's maximum, which is 0 on every shipped seed |
| `goal_reached` | Nav2's result, checked against where the robot was when Nav2 sent it | Nav2 did not reach the goal, or reported success with the robot further from it than the goal checker's `xy_goal_tolerance` plus 0.35 m |

### Collisions

The gate counts each change from clear to contact. A contact with the floor
never counts, on either engine.

One impact that trips several sensors at once is one collision, and so is a
scrape that holds contact for two seconds. Contact counts again only after
the sensor has reported clear for 0.25 s of simulation time. A sensor held
against something reads clear for a few messages while the robot has not
moved away, and that gap does not start a new collision. The gate reads
contact sensors, not distances between poses, so a robot cannot slide along
a wall unnoticed. When the contact data is missing or stops covering the run,
the gate is inconclusive and the scenario is an error, never a pass.

### Clearance

`min_clearance_m` is the closest the robot's outline came to any body
SimSentry put in the world: walls, racks, dividers, seed obstacles and every
actor. The gate measures from where the robot was, not from what its
sensors saw. At each sample of the world-frame track the zone gates read, it
places the outline and measures to each body. The verdict reports the nearest
body and the instant:

```text
FAIL: min clearance 0.043 m, below the required 0.20 m [ground-truth] from the robot's outline to dynamic_actor_0 (robot) at t=123.4 s
```

A lidar sees only what its beams reach. The reference Carter's lidar is
mounted 0.83 m up, with its lowest channel 16 degrees down. A body under about
0.7 m tall is in none of its beams within about 0.45 m of the lidar. Measured
from Carter's own scan, 7 of 22 runs of `wh_nav_adv_015` read above the seed's
0.25 m floor while Carter came 0.043 to 0.228 m from the parked robot. A
return that is not a body, such as the robot's own mast, cannot fail the gate
either.

The outline is the robot's plan-view shape in its base frame. It comes from
the built-in robot profile, from the convex hull of the collision shapes in
your robot's URDF or USD, or from `robot.footprint` in `simsentry.yaml`
([Your own robot](robot.md)). Where a robot's widest points are not its
corners, the hull includes a little space the body does not fill. On the
reference TurtleBot3 waffle that is 0.02 m, so the clearance reads slightly low, never
high.

| Case | What the gate does |
|---|---|
| a wall, rack, divider or seed obstacle | reads it from the world SimSentry generates for the seed, which is the world Gazebo loads. Isaac Sim's world matches it within 0.01 m. |
| a body whose top is at or below floor level | leaves it out, as the floor |
| a moving actor | measures to the pose its engine applied at that instant. The actor stays at each pose until the next. |
| an overlap | reads below zero, which fails any floor |
| no outline is known | skips as inconclusive |
| the actor record is not closed, misses an actor, or has no pose for an actor at a track sample | skips as inconclusive |
| an actor reading whose position is not a finite number | skips as inconclusive, and reports the actor and the time |

An inconclusive gate is never a pass. The scenario is an error
([Skipped and inconclusive gates](results.md#skipped-and-inconclusive-gates)).

The robot moves between two samples of the track, so the gate bounds each
gap. It takes the robot along the straight line between its two sampled
positions, turning once, the short way, between its two headings. A Gazebo
actor moves inside the gap at the velocity in its record.

| Samples and gaps | Verdict |
|---|---|
| a sample under the floor | FAIL, whatever the gaps |
| every sample and every gap's bound at or over the floor, with no two samples more than 0.5 s apart | PASS, reporting the longest gap between samples |
| every sample at or over the floor, but a gap's bound under it, or two samples more than 0.5 s apart | inconclusive, reporting the gap |
| a Gazebo actor that stopped between two of the driver's readings | The record keeps the span in which the engine applied the stop. A sample takes the larger of the two separations, and a gap's bound the smaller. A FAIL needs both under the floor, and a floor between them is inconclusive. |

The bound was tested on 9,000 random gaps of 0.02 to 0.5 s, with robots up to
2 m/s, actors up to 1.5 m/s and turns up to 3 rad. It was never above the
lowest separation found on a fine grid of positions and times. On 17,231
recorded runs of six robots on both engines, each track was thinned to gaps
of about 0.1 to 0.5 s. No thinned track passed while the full track's
minimum was under the seed's floor. A robot that leaves the straight line or
its turn inside one gap is outside the bound
([Known limits of the model](verdict-scope.md#known-limits-of-the-model)).

Every bundle also keeps the nearest return the lidar reported, with nothing
subtracted, as `min_lidar_range_m`. No gate reads it.

### Speed

`max_speed_mps` and `speed_zone_violation` count sustained excursions over a
limit, not single samples. An excursion opens on a sample more than 0.02 m/s
over the limit, and counts once the speed has stayed over the limit for
0.20 s. Odometry jitters around a commanded speed, and Nav2's speed filter
commands 0.02 m/s under a zone's limit. Counting bare crossings would turn a
robot that slows correctly into hundreds of violations. A robot that holds a
zone's limit can still read over it in single samples. They do not last
0.20 s, so the gate does not count them. A verdict always reports the peak,
and a failing one says how long the excursion lasted.

Inside a zone, the limit is the lower of the run-wide ceiling and the zone's
own limit. A zone has a core, where the gate measures, and an approach: a band around
the core's boundary, 2.0 m wide by default (`approach_m`). Nav2's speed
filter applies the limit across the approach too, so the robot has slowed
before it enters the core. The zone's limit therefore holds from the core's
boundary inward.

### Zones

| Zone | Class | How the robot learns of it |
|---|---|---|
| speed zone | `pedestrian_crossing`, `blind_corner`, `ramp`, `dock` or `operating_hazard` | the Nav2 speed costmap filter, which SimSentry adds to the [global costmap](#your-sites-policy) |
| forbidden zone | none; a `label` names each zone | the Nav2 keepout costmap filter |

`forbidden_zone_entry` counts the robot's center crossing into the zone, as
entry events, not time inside. Nav2's inflation layer holds the robot's
believed center an inscribed radius off the zone, so the body can stand inside
the zone while the count stays 0. Measured beside a keepout, Carter's body
stood up to 11.7 cm inside the zone. The TurtleBot3 waffle's stood up to
5.2 cm inside it, on Nav2's stock 0.22 m costmap `robot_radius`.

### The goal

Nav2 judges its goal on the localizer's believed pose, and in repeating
racking that pose can lock onto the wrong aisle. So the gate checks a
reported success against the robot's position on the world-frame track when
Nav2 sent its result. The success counts when the robot was within the goal
checker's `xy_goal_tolerance` plus 0.35 m of the goal. The 0.35 m allows for
the localization error at the goal. The run reads that
tolerance from the Nav2 parameters it launched, and a goal checker that sets
none gets Nav2's default of 0.25 m. How precisely the robot stops stays the
job of your Nav2 goal checker. [Reading a result](results.md#goal_reached)
shows each verdict line.

## Your site's policy

The seeds' speed values are site-policy defaults informed by ISO 3691-4. Its
1.2 m/s restricted-zone threshold is the run-wide ceiling. Its 0.3 m/s cap for
muted detection is the limit inside speed zones.

A seed's clearance floor is the lower of two values. One is its authored
value. The other is the largest 0.05 m step at or below 80 % of the lowest
clearance the three reference robots measured on their usual path. That keeps a
floor every robot the seed admits can hold. A run on another path never sets
a floor. A site that needs the figure
a seed cites sets `site.min_clearance_m`. [Writing your own seeds](own-seeds.md)
gives the rule in full.

The seeds say where a zone belongs and how tight each passage is. Your site sets the
numbers in `simsentry.yaml`:

```yaml
site:
  speed_limit_mps: 1.5                # replaces every seed's ceiling
  speed_zone_limits_mps:              # replaces each zone's limit, by class
    pedestrian_crossing: 0.5
    blind_corner: 0.5
    ramp: 0.8
  min_clearance_m: 0.5                # replaces every seed's clearance floor

navigation:
  speed_filter: true                  # the default; false keeps the zones out of Nav2
```

| Your policy | Setting |
|---|---|
| a speed limit posted in your facility | `site.speed_limit_mps` |
| fleet-manager speed zones, such as MiR speed zones, OTTO speed limits or VDA 5050 `SPEED_LIMIT` zones | `site.speed_zone_limits_mps`, by class. A class you leave out keeps each seed's value. |
| a clearance your site requires between a vehicle and fixed structure, such as the 0.5 m that ISO 3691-4 names | `site.min_clearance_m`, measured from the outline, so one number means the same on every robot |

Your values replace the seeds' values outright: SimSentry never takes the
lower or the higher of the two. Every verdict's expected value records the
replacement and keeps the seed's value, as in
`max: 1.50 m/s (site policy; seed 1.20)`. The robot's top speed never changes
a limit. The `site:` block works the same on both engines.

With `speed_filter` on, SimSentry draws each zone and its approach into a
speed mask for Nav2's speed filter. The mask commands the zone's limit less
0.02 m/s, rounded down to a multiple of 0.02 m/s. A zone whose command is at
or above the robot's top speed is left out of the mask. MPPI and Regulated
Pure Pursuit would otherwise speed the robot up to a limit above their own
top speed. A limit above the robot's top speed is
[not expected to trip](results.md#gates-the-robot-is-not-expected-to-trip),
and the `limits` suite shows a gate that does trip.

For a seed with a speed zone, SimSentry adds two entries to the global
costmap's `filters` list. The `nav2_params.yaml` in the replay bundle shows
both. If a `filters` list in your Nav2 file already contains a speed filter,
SimSentry adds neither entry and leaves that filter to you.

| Entry | Plugin | What it does |
|---|---|---|
| `speed_update_window` | `nav2_costmap_2d::ObstacleLayer` with no observation source | expands the update bounds to cover the robot's footprint in every update cycle, and writes no cost |
| `speed_filter` | `nav2_costmap_2d::SpeedFilter` | publishes the zone's limit on `/speed_limit` when the robot enters the zone's approach |

Nav2 applies a costmap's filters only in an update cycle in which a layer
expands the update bounds, and the speed filter never expands them. On a
costmap without a rolling window, a static layer expands them only after a
new map, a map update or a parameter change. It also expands them after a
service call clears the whole costmap. An inflation layer expands them by
itself only after a footprint or parameter change. So on a global costmap
with only these two layers, the speed filter runs only in the cycles after
such an event. `speed_update_window` expands the update bounds to cover the
robot's footprint in every cycle. The speed filter SimSentry adds then runs
in every cycle, whatever layers the global costmap loads. Nav2 also
recomputes the cells under the robot from the costmap's layers in every
cycle, as it does on any costmap that loads an obstacle layer.
