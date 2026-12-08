# Writing your own seeds

A seed of your own is a YAML file in the seed schema. SimSentry checks it
against the schema when it loads it, runs it like a shipped seed, and judges
it with the gates it sets. This page shows a minimal seed, the families the
shipped seeds belong to, and the rules every shipped seed follows, which
serve your seeds as well.

## A minimal seed

```yaml
id: "wh_nav_own_001"
pack: "warehouse_nav_v1"
seed: 42
layout:
  archetype: tight_aisle
  num_aisles: 4
  aisle_width_m: 1.7
  shelf_height_m: 5.0
  surface: dry_concrete
actors:
  robot:
    start: { x: -8.0, y: -10.0, yaw: 1.57 }
    goal:  { x: 8.0, y: 10.0, yaw: 0.0 }
constraints:
  max_runtime_s: 300
gates:
  collisions: { max: 0 }
  goal_reached: true
tags: ["custom"]
```

The `id` must match the schema's pattern, `wh_nav_` plus three letters, an
underscore and three digits. Pick three letters that neither the shipped
seeds (`bas`, `adv`) nor the generator (`gen`) use, such as `own`. A run
stops when two seed files share an id, and it reports both directories. The seed
describes the scenario, not the robot: the robot under test comes from
`robot.model` in `simsentry.yaml` or from `--robot`. Check the seed before
you run it:

```bash
simsentry validate --seed scenarios/seeds/wh_nav_own_001.yaml --strict
```

It ends with `1/1 seeds valid`. Put your seeds in one directory and run it with
`--suite ./scenarios/seeds`, alone or beside the shipped suites
([Run options](run-options.md)). The [seed catalog](seed-catalog.md) shows
every shipped seed, a good start for a seed of your own.

## Families

Each shipped seed belongs to one family, named on its card. The family's
sources are cited there and listed in
[Where the numbers come from](technical-basis.md).

| Family | Tier | Derived from |
|---|---|---|
| `goal_and_pose` | free + Pro | ISO 18646-2 pose and path-deviation test families; NIST F45.02 defined-area navigation course (a straight corridor followed by a single 90 degree turn) |
| `narrow_passage` | free | ISO 18646-2 narrow-passage test (new in the 2024 edition); ASTM F3244 limited-clearance traversal |
| `static_obstacle` | free + Pro | ASTM F3588 reference objects at B56.5 placements |
| `zone_compliance` | free + Pro | ISO 3691-4 Annex A zone vocabulary (operating, operating-hazard, restricted, confined) |
| `speed_governance` | free + Pro | ISO 3691-4 speed concepts (rated-speed monitoring; the 0.3 m/s muted-detection cap; the 1.2 m/s restricted-zone threshold) as the pack's site-policy defaults; site speed zones as fleet managers draw them (MiR speed zones, OTTO speed limits, VDA 5050 `SPEED_LIMIT` zones) and posted plant speed limits (OSHA); R15.08 surface-conditioned stopping |
| `clearance_envelope` | free + Pro | ISO 3691-4 clearance rule: 0.5 m each side of the operating zone, extending 2.1 m upward |
| `crossing_traffic` | Pro | Francis et al. crossing and intersection scenarios (a pedestrian crosses the robot's path); ASTM F3470 obstacle-avoidance capability (a moving vehicle that crosses the A-UGV path); realized with the `traverse` actor primitive |
| `oncoming_traffic` | Pro | Francis et al. frontal-approach scenario; ASR A1.8 two-way vehicle-route encounter allowance (0.40 m). Lane discipline is a site traffic rule the employer sets under ASR A1.8 section 5, stated on the card; offset-lane oncoming tracks with a stated free corridor |
| `blocked_route` | Pro | Francis et al. pedestrian-obstruction scenario; ASTM F3470 blocked-path capability (navigate an alternate path to the goal); `stationary` actor or obstacle wall with a route-model-verified detour |
| `occluded_emergence` | Pro | NIST occluded-pedestrian corner scenario; Francis et al. blind-corner scenario; `traverse` from behind a rack end, started by a trigger as the robot nears the junction |
| `cart_crossing` | Pro | Francis et al. crossing scenario with the ASTM F3588 cart object as the pushed load |

The encounter families are built from the actor behaviors of
[Moving people and vehicles](dynamic-actors.md). They are scenario designs,
not engine features. [Writing seeds with actors](actor-seeds.md)
lists their seed fields.

## The rules every shipped seed follows

Three rules apply to every shipped seed. Every card has a `Passability`
field, and the 16 seeds with a clearance gate have a `Clearance floor` field.

### Passability

The route from start to goal keeps a continuous free width of at least
1.0 m: a 0.7 m robot plus 0.15 m a side. Where an obstacle blocks an aisle on
purpose, another route meets the rule.

The checks enforce the route itself. `simsentry validate --robot` and every
run plan the route for the robot under test at its planning radius. Both
refuse a seed the robot is too wide to drive. The planning radius is the
outline's bounding radius plus a 0.04 m margin. A built-in TurtleBot3 on its
shipped Nav2 tune plans at the larger radius its tune's costmap
`robot_radius` sets
([Seeds your robot cannot fit](robot.md#seeds-your-robot-cannot-fit)). On a
model of Nav2's costmap, that radius admitted none of 3,000 straight and
corner gaps from 0.55 to 1.10 m wide that the costmap refuses.

| Robot on its shipped tune | Planning radius | Narrowest straight gap the check admits |
|---|---|---|
| TurtleBot3 waffle | 0.48 m | 0.97 m at the best position against the 0.1 m route grid, 1.07 m at any position |
| TurtleBot3 burger | 0.38 m | 0.77 m at the best position, 0.87 m at any position |

No check measures the 0.15 m a side. Every shipped seed admits a planning radius of at
least 0.74 m, which is a robot whose outline fits in a 1.40 m circle. The
figure follows the route, not the narrowest aisle in the layout. The two
lowest are `bas_002` and `bas_009`, whose routes run through their 1.6 m
aisles. Every other shipped seed admits 0.84 m, a 1.60 m circle.

Beside a forbidden zone, a robot needs more than the 0.04 m the route check
adds to a bounding radius. On Carter and the waffle, 0.15 m a side between
the body and the zone was not enough. Carter's body grazed the zone in 3 of
58 runs, and the waffle's controller refused or stalled at a zone corner in
10 of 10. At 0.25 m a side, 60 of 60 Carter runs and 30 of 30 waffle runs
passed. The waffle runs used Nav2's stock 0.22 m costmap `robot_radius`. The
waffle's shipped tune sets 0.38 m, and the route check holds it to that
circle's 0.48 m planning radius beside a zone as beside a shelf. A wider
inflation radius, another costmap `robot_radius` or another controller is not
covered by that measurement. Five
shipped seeds hold a strip beside a forbidden zone narrower than that, off
the route every shipped robot plans: `wh_nav_bas_016`, `wh_nav_adv_018`,
`wh_nav_adv_022`, `wh_nav_adv_025` and `wh_nav_adv_030`.

### Clearance floor

A seed's `min_clearance_m` is measured from the robot's outline, so it means
the same distance on every robot. Its authored value comes from the seed's
geometry and the figure it cites. It must stay reachable by the widest robot
the passability rule admits: at most `(W - 0.7) / 2` for a continuous free
width `W`.

The shipped floor is the lower of two values. One is the authored value. The
other is the largest 0.05 m step at or below 80 % of the lowest clearance the
three reference robots measured on their usual path. A seed's minimum varies between
repetitions by an amount that depends on the seed, so a floor rests on many
runs, never on one. A run on another path than the usual one never sets a
floor, and its cause is a defect to find and remove. The floors are set
again whenever a reference robot or its tune changes. When a shipped floor
is below the figure the seed cites, that figure becomes a site policy, which
a site that needs it sets as `site.min_clearance_m`.

On the built-in TurtleBot3s' shipped tunes, the costmap circle alone keeps
the outline at least 0.15 m from mapped structure at the nearest cell the
robot's center can reach. Beside a body only the lidar sees, it gives no such
margin, because the local costmap clears a body from its cells once the body
is inside the circle.

The table gives the shipped floors and the readings they rest on. Each
reading is the clearance the gate measures from the world. It is the lowest
reading of the three reference robots on their shipped tunes, over both
engines. The Runs column counts the runs of all three robots that the reading
is the lowest of.
The readings come from runs that SimSentry recorded before release 0.1.0.

| Seed | Authored | Floor | Lowest reading | Runs | Lowest reading from | Floor rests on |
|---|---|---|---|---|---|---|
| `bas_002` | 0.10 | 0.10 | 0.436 | 130 | Carter on Isaac Sim | the authored value |
| `bas_006` | 0.15 | 0.15 | 0.365 | 130 | the burger on Gazebo | the authored value |
| `bas_007` | 0.10 | 0.10 | 0.244 | 130 | Carter on Isaac Sim | the authored value |
| `bas_009` | 0.10 | 0.10 | 0.433 | 100 | Carter on Isaac Sim | the authored value |
| `bas_012` | 0.10 | 0.10 | 0.388 | 100 | the burger on Gazebo | the authored value |
| `bas_015` | 0.50 (ISO 3691-4, a site policy) | 0.30 | 0.399 | 130 | the burger on Gazebo | 80 % of the lowest reading |
| `bas_017` | 0.10 | 0.10 | 0.485 | 178 | Carter on Isaac Sim | the authored value |
| `bas_018` | 0.15 | 0.15 | 0.363 | 130 | the burger on Isaac Sim | the authored value |
| `bas_019` | 0.10 | 0.10 | 0.856 | 130 | the burger on Gazebo | the authored value |
| `adv_015` | 0.30 | 0.25 | 0.345 | 100 | the waffle on Gazebo | 80 % of the lowest reading |
| `adv_016` | 0.25 | 0.25 | 1.523 | 100 | Carter on Isaac Sim | the authored value |
| `adv_020` | 0.15 | 0.10 | 0.1875 | 220 | the burger on Gazebo | one step below 80 % of the lowest reading |
| `adv_023` | 0.30 | 0.30 | 0.546 | 98 | Carter on Isaac Sim | the authored value |
| `adv_028` | 0.20 | 0.20 | 0.374 | 120 | the burger on Gazebo | the authored value |
| `adv_029` | 0.30 | 0.20 | 0.269 | 120 | Carter on Isaac Sim | 80 % of the lowest reading |
| `adv_032` | 0.35 | 0.15 | 0.211 | 120 | Carter on Isaac Sim | 80 % of the lowest reading |

`adv_020`'s lowest reading is given to the four decimals the gate records.
80 % of it is exactly 0.15 m, so its floor is set one 0.05 m step lower, at
0.10 m.

On their shipped tunes, no run of a reference robot measured a clearance
under `bas_018`'s 0.15 m floor. On Gazebo, the lowest of 70 TurtleBot3 runs
was the burger's 0.376 m. On Isaac Sim, the lowest of 60 runs of the three
reference robots was the burger's 0.363 m.

No reading under the floor in 70 Gazebo runs shows a rate under about 4 %.
The waffle ran 35 of them, which shows a rate under about 9 % for the
waffle. With the costmaps' stock 0.22 m robot radius, one of 100 runs of
the reference waffle on Gazebo measured 0.136 m from its lidar scan, under this
floor. Its plan kept changing side in front of the seed's centered test
piece until the robot was close to it. That cause is not fixed. The
default Nav2 behavior tree plans again every second, and NavFn keeps no
memory of the previous plan. The reference tune still runs that behavior
tree, so the reference waffle can still read under this floor. The floor is
not lowered for such a run.

### Avoidability (Pro)

Every seed with moving people or vehicles states a behavior that passes. It
is a side corridor past the actor's path, a wait short enough for the
budget, or a detour the route model checked. `simsentry validate` checks
each encounter against the planned route and warns on a breach:

- an actor's trigger area lies on the route ahead of the encounter
- the actor crosses the route when a robot driving at 0.15 to 2.0 m/s could
  be there, give or take 5 s

Every shipped seed passes both checks, so no shipped encounter is impossible
by construction. A seed need not pass on the reference robot, because a
failure the robot owns is what a gate is for.

A seed's verdict on an unchanged robot must not vary from run to run.
[Verdict stability](verdict-scope.md#verdict-stability) states how often the
shipped seeds' verdicts were measured to repeat.

## The map and what the robot can see

The generated map draws deep storage structure as occupied faces around
unknown interiors: occupied cells more than 0.15 m from free space become
unknown. A SLAM map of the same building records the same faces around
unknown interiors. Planning and inflation work as with a solid fill, and
the zone masks stay solid. A seed's obstacles are on neither the map nor a
mask, so the robot must see them.

Before a seed ships or is generated, two checks measure what the reference
lidar can see of the map along the route, at a scan range of 3.5 m. The
route is planned with the forbidden zones blocked.

| Check | Rule |
|---|---|
| Goal anchoring | the goal lies within scan range of mapped structure |
| Route dark stretches | no stretch of route longer than 4.5 m has no mapped structure in scan range |

A goal beyond scan range of mapped structure leaves the goal verdict resting
on dead reckoning. `simsentry validate` reports a breach as a warning,
because a robot with a longer-range lidar can localize where the reference
cannot. The generator redraws such a seed. Both checks are point distances.
They cannot tell whether the structure faces the robot, runs end-on or
repeats along the aisle.
Neither check judges whether a wrong pose explains the scan as well as the
true one, which an object missing from the map can cause.
