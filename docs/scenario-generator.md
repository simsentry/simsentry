# Scenario generator (Pro)

`simsentry generate` draws new seeds from the warehouse taxonomy. Each one is
an ordinary seed file, the same shape as the shipped seeds, which validates
against the seed schema and runs through the same pipeline. It needs Pro and
a valid license. Without them the command prints a license notice and exits
1.

## Generate, check and run

```bash
simsentry generate --taxonomy warehouse_nav --count 20 --output-dir scenarios/generated/ --rng-seed 42
simsentry validate --suite scenarios/generated/ --strict
simsentry run --suite scenarios/generated/
```

| Option | Default | What it does |
|---|---|---|
| `--taxonomy` | required | the taxonomy to draw from: the only taxonomy, `warehouse_nav` |
| `--count` | `1` | the number of seeds |
| `--output-dir` | required | the directory to write into, created if missing (its parent must exist). Files of the same name are overwritten. |
| `--seed-prefix` | `wh_nav_gen` | the prefix of the seed ids, as in `wh_nav_gen_001`. It must be `wh_nav_` plus three letters, the schema's id pattern. |
| `--rng-seed` | none | an integer that makes the draw repeat ([below](#the-same-seeds-again)) |
| `--robot` | `robot.model` from `simsentry.yaml`, else `turtlebot3_waffle` | the robot each file's header note is checked against. It lists the speed gates and zones that robot is not expected to trip, measured against your `site:` block when there is one, and never changes a seed. |
| `--robot-envelope-m` | `0.7` | the size of the robot class the seeds must admit, as the diameter of the circle a robot's outline fits in. At most 1.52 m, the narrowest aisle less the route model's 0.04 m on each side. Unlike `--robot`, it changes what is drawn ([below](#the-robot-envelope)). |
| `--config` | `./simsentry.yaml` | the config file to read |

The command prints the robot and its top speed, or says the top speed is
unknown, then the path of each seed it wrote.

## What each seed draws

| Part | What the generator draws |
|---|---|
| Layout | one of the three archetypes, with equal weight. `tight_aisle` takes a VNA aisle at weight 0.7 and a reach aisle at 0.3, `mixed_flow` a reach aisle and `wide_industrial` a counterbalance aisle, each at a real width of its class. Two to six aisles, one of the six floor surfaces with equal weight, and shelf sizes from bounded ranges. |
| Route | a start and a goal from the archetype's aisle centers, at least 2.0 m apart, with a route the route model can plan |
| Static obstacles | zero to two pieces from the obstacle set (`loaded_pallet`, `standing_leg`, `lying_person`, `test_plate`, `cart`, `ladder`), between 25 % and 75 % of the route, to its left, center or right. A piece stays only if the start and goal stay clear, it overlaps nothing, and a route still passes it. |
| Forbidden zone | at most one, with probability 0.3: 1.5 to 3.0 m a side, on the route, with a detour around it. Each face and corner leaves no gap to the structure beside it, or at least the envelope plus 0.25 m a side (1.20 m at the default). |
| Moving people and vehicles | zero to three, as `traverse` (weight 0.6), `traverse_with_pause` (0.25) or `stationary` (0.15), and as a person, a forklift or a robot (weights 3, 1 and 0.5), at 0.8 to 1.4 m/s along an unused aisle. A moving actor's path must cross the route, and its 1.5 m trigger area sits on the route 2 to 6 m before the crossing. It also gets `lead_s: 2.0`. A person or robot drawn to walk through the lane stops in it for 3 s instead, its body 0.10 m across the route line, then walks on to its drawn end. |
| Speed zones | for each moving actor's crossing, with probability 0.5: a core 3 m along the route and an aisle wide, centered on the crossing. It is a `blind_corner` when racking hides the actor from the robot, else a `pedestrian_crossing`, and its limit is the pack's 0.3 m/s. |
| Gates | `goal_reached` and `collisions: {max: 0}` always. `forbidden_zone_entry: {max: 0}` with a forbidden zone. `min_clearance_m` with probability 0.3, at 0.1 to 0.3 m. `max_speed_mps: {max: 1.2}` with probability 0.2, and always beside a speed zone. `speed_zone_violation: {max: 0}` with a speed zone. |
| Tags and budget | `generated`, the archetype, `adversarial` with actors and `speed_governance` with a speed zone; a 600 s budget |

The 0.25 m a side was set from runs on Carter and the waffle, the waffle on
Nav2's stock 0.22 m costmap `robot_radius`
([Passability](own-seeds.md#passability)). At 0.15 m a side, Carter's body
grazed a keepout face in 3 of 58 runs. The waffle's controller refused or
stalled at a keepout corner in 10 of 10. At 0.25 m, 60 of 60 Carter runs and
30 of 30 waffle runs passed. An actor that cannot
be placed without blocking the route, or whose path never crosses it, is
left out. The speed values are the pack's site policy, and your `site:`
block replaces them at run time
([Your site's policy](seeds-and-gates.md#your-sites-policy)).

## The robot envelope

The seeds are drawn for a class of robots, not for one robot. The class is
every robot whose outline fits in a circle of `--robot-envelope-m`
diameter, 0.70 m by default. The envelope sets:

- the gap a parked actor leaves for the robot
- the forbidden zone's gaps
- how far a side obstacle stands off the route
- how far the start and goal stay from an obstacle or a zone
- whether a route still passes a placed obstacle

Every seed then passes the checks of the route and of the start and goal
that `simsentry validate --robot` runs. So a robot inside the class is never
refused later as too wide.

A wider envelope makes every placement more careful, so a wider class gets
seeds that are easier to drive, not harder. The encounters, the trigger
areas and the speed zones stay on the route planned for the reference
robot, whatever the envelope. That is the route `simsentry validate` checks
the gates against.

Each seed's header gives the largest robot its own layout admits, as the
circle its outline must fit in. The figure follows the seed's route,
obstacles and zones, not its aisle width alone. The narrowest aisle the
taxonomy draws is 1.6 m. In the 20 seeds from `--rng-seed 42`, the figure
runs from 1.43 m, in a layout of 1.6 m aisles, to 3.81 m. The example below
admits 1.68 m in a 1.8 m aisle.

A placed obstacle is checked by the route check alone, at the class's
planning radius. The gap rule above applies to forbidden zones only.

The class's planning radius is half the envelope plus the route model's
0.04 m margin. A built-in TurtleBot3 whose outline fits in the class plans at
the radius its shipped Nav2 tune gives it
([Seeds your robot cannot fit](robot.md#seeds-your-robot-cannot-fit)). When
that radius is larger, the class plans at it:

| `--robot-envelope-m` | The class's planning radius |
|---|---|
| 0.70, the default | 0.48 m, the TurtleBot3 waffle's |
| 0.40 | 0.38 m, the TurtleBot3 burger's |
| 1.20 | 0.64 m, its own |

## When a draw is redrawn

A draw is thrown away and drawn again when it fails a check that
`simsentry validate` makes:

- the schema and the data model
- the layout checks: a pose inside an obstacle, an actor's path through
  structure, a zone over the start or the goal
- the route checks, which refuse:
    - a gate that cannot fire on any route
    - a trigger area the route never enters, or one that lies past its encounter
    - a speed zone core off the route
    - a goal or a stretch of route too far from mapped structure for the reference lidar to localize against
    - a budget shorter than the route takes

A draw is also redrawn when it requested actors and could place none, or when
no route exists for the envelope. After 20 failed draws for one seed, the
command stops with a `GenerationError` that reports the seed and the last
reason.

## The same seeds again

With `--rng-seed N`, the same taxonomy, prefix, count and robot write
byte for byte the same files. `--robot` changes only the header note, never
the seed. Without `--rng-seed`, each run draws differently, and the header
records `rng_seed=unseeded`. Keep the number in your CI configuration, so a
suite you generate again is the suite you reviewed.

## What a seed file contains

Each seed is `<id>.yaml` in the output directory. It opens with up to four
comment lines:

| Line | What it says |
|---|---|
| provenance | the taxonomy, the rng seed and the index it came from |
| passability | the largest robot its route is wide enough for, the robot class it was generated for, and the gap each keepout zone leaves |
| site policy | that its speed limits are defaults, which a `site:` block replaces, when it has any |
| speed gates | the speed gates and zones the robot under test is not expected to trip |

The first seed from `--rng-seed 42`, with many lines left out:

```yaml
# generated from taxonomy 'warehouse_nav' at rng_seed=42, index=1
# Passability: the route is wide enough for a robot whose outline fits in a 1.68 m circle.
# The seed was generated for robots whose outline fits in a 0.70 m circle.
# Each side and corner of a keepout zone touches a rack, wall or obstacle, or is at least 1.20 m from the nearest one.
# The speed limits are defaults. A site: block in simsentry.yaml replaces them at run time.
id: wh_nav_gen_001
pack: warehouse_nav_v1
layout:
  archetype: tight_aisle
  aisle_width_m: 1.8
  num_aisles: 6
  surface: tiles
  speed_zones:
  - x_min: 2.786
    x_max: 4.586
    y_min: -3.834
    y_max: -0.834
    class: blind_corner
    max_speed_mps: 0.3
    label: actor 0 crossing
actors:
  dynamic:
  - type: human
    behavior: traverse_with_pause
    speed_mps: 1.314
    enter_m: 3.886
    hold_s: 3.0
    exit_m: 2.708
    trigger:
      x: 3.686
      y: -5.856
      radius_m: 1.5
      lead_s: 2.0
gates:
  goal_reached: true
  collisions:
    max: 0
  max_speed_mps:
    max: 1.2
  speed_zone_violation:
    max: 0
```

A generated seed has no scenario card (the `# Intent`, `# Family` and
`# Derived from` lines of the shipped seeds) and no catalog row. Add them by
hand when a generated seed joins a library you review.

## Running generated seeds

A directory of generated seeds runs like any directory of seeds.
`simsentry validate --suite <dir> --strict` and `simsentry run --suite <dir>`
take it, and `--tags generated` selects its seeds in a merged run. Both
engines run them.

## Limits

- One taxonomy.
- At most one zone, two obstacles and three actors per seed.
- A fixed 600 s budget.
- Three-digit ids, so `--count` at most 999 per prefix.

The seeds you get can differ from the draw weights, because a draw that fails
a check is drawn again from the start, not repaired.

The generator reads an actor's crossing of the route over its whole walk.
The actor driver reads it over the walk's first leg. Where the two differ, the
trigger area can release an actor that has `lead_s`. The placed stop can also
miss its 0.10 m across the robot's line
([Where a stopping actor stands](dynamic-actors.md#where-a-stopping-actor-stands)).
