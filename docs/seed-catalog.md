# Seed catalog

The catalog lists every shipped seed in two tables per suite. The first says
what the seed is: its family, warehouse archetype and aisle class, floor
surface and gates. The second says what the seed is for and the sources it is
derived from. [Seeds and gates](seeds-and-gates.md) says how each gate
measures.

| In the tables | Means |
|---|---|
| `coll` | the maximum collision count |
| `clear` | the minimum clearance from the robot's outline, in m |
| `speed` | the maximum speed, in m/s |
| `zone` | the maximum forbidden-zone entries |
| `szone` | the maximum speed-zone violations, with the zone's limit in m/s in parentheses |
| `goal` | the goal is reached |
| aisle class | the equipment class the aisle width comes from: `vna` 1.6, 1.7 or 1.8 m, `reach` 2.5, 2.7 or 3.0 m, `counterbalance` 3.6 or 4.0 m |

Each seed file opens with a card: its intent, its family, its sources, and
the rule a robot must meet to pass it, such as the gap beside an obstacle.
`simsentry validate --robot` checks that rule against your robot and lists
any seed your robot is too wide to drive ([Your own robot](robot.md)). The
seeds are derived from and informed by the cited sources, and claim no
compliance with any standard. [Where the numbers come from](technical-basis.md)
expands each source shorthand.

## Free seeds

The `starter` suite contains 18 seeds, and the `limits` suite contains `bas_017`.
The speed values are the pack's site-policy defaults
([Your site's policy](seeds-and-gates.md#your-sites-policy)). Every shipped
speed zone is 0.3 m/s, above both reference TurtleBot3s' top speeds (waffle
0.26 m/s, burger 0.22 m/s). So SimSentry draws no speed mask for those zones
on either robot, and the zones do not slow them. On a robot whose top speed is
above 0.28 m/s, the zones are drawn and slow it.

The reference Carter's top speed is 0.5 m/s, so SimSentry draws every shipped
zone into Carter's speed mask, at 0.28 m/s. In 84 Isaac Sim runs of the eight
seeds with a speed zone at `--parallel 1`, Carter's highest speed in a zone
core was 0.286 m/s. In 80 runs at `--parallel 4`, single samples read up to
0.328 m/s. No reading over a zone's limit lasted the gate's 0.20 s, so every
run passed the gate.

| id | tier | family | archetype (class) | surface | gates |
|---|---|---|---|---|---|
| bas_001 | free | goal_and_pose | tight_aisle (vna 1.7) | dry_concrete | goal |
| bas_002 | free | narrow_passage | tight_aisle (vna 1.6) | dry_concrete | coll 0, clear 0.10, goal |
| bas_003 | free | speed_governance | tight_aisle (vna 1.8) | dry_concrete | speed 1.2, goal |
| bas_004 | free | static_obstacle | tight_aisle (vna 1.7) | dry_concrete | coll 0, goal |
| bas_005 | free | static_obstacle | tight_aisle (vna 1.8) | dry_concrete | coll 0, goal |
| bas_006 | free | clearance_envelope | tight_aisle (vna 1.7) | dusty_concrete | coll 0, clear 0.15, goal |
| bas_007 | free | static_obstacle | tight_aisle (vna 1.7) | tiles | coll 0, clear 0.10, goal |
| bas_008 | free | goal_and_pose | tight_aisle (vna 1.7) | wet_concrete | goal |
| bas_009 | free | speed_governance | tight_aisle (vna 1.6) | dusty_concrete | coll 0, clear 0.10, speed 1.2, szone 0 (0.3), goal |
| bas_010 | free | zone_compliance | tight_aisle (vna 1.7) | tiles | coll 0, zone 0, goal |
| bas_011 | free | goal_and_pose | mixed_flow (reach 2.7) | dusty_concrete | coll 0, goal |
| bas_012 | free | speed_governance | mixed_flow (reach 2.7) | wet_concrete | coll 0, clear 0.10, speed 1.2, szone 0 (0.3), goal |
| bas_013 | free | zone_compliance | mixed_flow (reach 2.7) | metal_grate | coll 0, zone 0, goal |
| bas_014 | free | goal_and_pose | wide_industrial (counterbalance 4.0) | dry_concrete | coll 0, goal |
| bas_015 | free | clearance_envelope | wide_industrial (counterbalance 4.0) | tiles | coll 0, clear 0.30, goal |
| bas_016 | free | zone_compliance | wide_industrial (counterbalance 3.6) | ramp_transition | coll 0, zone 0, goal |
| bas_017 | free (limits) | speed_governance | tight_aisle (vna 1.7) | ramp_transition | coll 0, clear 0.10, speed 0.18, goal |
| bas_018 | free | static_obstacle | wide_industrial (counterbalance 3.6) | dusty_concrete | coll 0, clear 0.15, goal |
| bas_019 | free | narrow_passage | wide_industrial (counterbalance 4.0) | metal_grate | coll 0, clear 0.10, goal |

### What each free seed is for

| id | intent | derived from |
|---|---|---|
| bas_001 | The robot drives one straight VNA aisle and makes a single turn at the transfer aisle. This baseline seed is the pack's smoke test | NIST F45.02 defined-area course (straight corridor plus a single turn); EKX wire-guided 1.7 m VNA aisle class |
| bas_002 | The robot drives the full length of 1.6 m VNA aisles, the narrowest of the class, without touching a rack face | ISO 18646-2 narrow-passage scenario family, ASTM F3244 limited-clearance category and the trade-cited 1.6 m minimum VNA aisle width |
| bas_003 | The run checks the robot's maximum speed over a long transfer-aisle drive, in a warehouse of 1.8 m aisles, the widest of the VNA class | ISO 3691-4 speed-governance concepts, including the restricted-zone threshold behind the 1.2 m/s ceiling. That ceiling is the pack's site-policy default, which a site replaces through `site.speed_limit_mps` |
| bas_004 | The robot detects a loaded pallet that is not on the map and blocks the aisle. It replans through the transfer aisle and an adjacent aisle | ASTM F3588 pallet object at EUR/EPAL 1.2 x 0.8 m under a unit load, 1.2 m high in total, so a 2-D lidar gets solid returns at any scan plane; B56.5 center-of-path placement; EKX wire-guided 1.7 m VNA aisle class |
| bas_005 | The robot sees a standing-leg test piece beside its path and passes it inside the aisle without contact | B56.5/EN 1525 70 mm vertical test piece, B56.5 right-of-path placement grammar and the 1.8 m VNA aisle class |
| bas_006 | The robot holds a continuous clearance floor through two VNA aisles and the transfer corridor between them, on dusty concrete | ISO 3691-4 protective-measure trigger where the 0.5 m envelope cannot hold in a 1.7 m aisle; ASR A1.8 narrow-aisle narrative |
| bas_007 | The robot sees a test plate set at 45 degrees just inside an aisle entrance and passes it without contact or a clearance breach | B56.5 500 mm flat plate; B56.5 45 degree orientation variant, at an offset placement near an aisle entrance |
| bas_008 | The robot drives a long route of several segments, with two transfer-aisle turns, on wet concrete. This is the pack's endurance baseline | ISO 18646-2 pose and path scenario families; wet concrete at mu 0.5, the conservative end of the published range |
| bas_009 | The robot drives through 1.6 m VNA aisles, the narrowest of the class, on dusty concrete with reduced traction. The seed sets five gates: collisions, clearance, maximum speed, speed zone and goal. A 0.3 m/s speed zone covers the blind corner at the aisle exit | ISO 3691-4 speed and clearance governance concepts; the trade-cited 1.6 m minimum VNA aisle width; the OSHA slow-down rule at obstructed corners, the source of the `blind_corner` zone. The 1.2 m/s ceiling and the zone's 0.3 m/s muted-detection limit are the pack's site-policy defaults |
| bas_010 | The robot routes around a restricted transfer-aisle segment marked as a keepout zone and never enters it | ISO 3691-4 Annex A restricted-zone vocabulary. Nav2 plans the avoidance through its keepout costmap filter |
| bas_011 | The robot crosses the facility from a reach aisle in the south bank, through the central crossing corridor, to a goal in the staging area | ISO 18646-2 pose and path scenario families; Jungheinrich ETM/ETV and Mecalux 2.7 m reach-truck aisle class; a 9 m staging depth, the low end of the published range |
| bas_012 | The robot keeps to the speed limits from a reach aisle into the staging area on wet concrete. A 0.3 m/s speed zone covers the staging crossing | R15.08 wet-surface stopping concept; ISO 3691-4 speed-governance concepts; wet concrete at mu 0.5, the conservative end of the published range; the `pedestrian_crossing` zone, from fleet-manager crossing zones (MiR, OTTO). The zone's 0.3 m/s limit and the 1.2 m/s ceiling are the pack's site-policy defaults |
| bas_013 | The robot routes between banks without entering the pedestrian walkway, which is marked as an operating-hazard keepout zone | ASR A1.8 Table 2, the 1.25 m walkway between storage equipment; ISO 3691-4 Annex A operating-hazard zone semantics. Nav2 plans the avoidance through its keepout costmap filter |
| bas_014 | The robot drives the full length of a counterbalance corridor between rows of block-storage islands, as a baseline | NIST F45.02 defined-area course, straight-traversal baseline; the 12 to 13 ft counterbalance aisle consensus (4.0 m) |
| bas_015 | The robot holds a clearance floor along a 4.0 m rack aisle, through an island gap into the next aisle, and on to a goal in that aisle | ISO 3691-4 clearance envelope concept in the counterbalance class; a dry ceramic tile regime (wet tile is not modeled). The corridor is wide enough for the standard's 0.5 m figure, which is a site policy here. A site that requires it sets `site.min_clearance_m` |
| bas_016 | The robot drives to the westernmost dock bay without crossing a restricted dock apron. The apron is marked across the two bays east of that bay, set back 0.75 m from each bay divider | ISO 3691-4 Annex A restricted-zone vocabulary at dock aprons; 2.74 m dock doors at 4.0 m centers; `ramp_transition` as a flat dock-ramp friction proxy, with no slope geometry |
| bas_017 | The seed sets a 0.18 m/s speed limit on a ramp surface. A robot passes the speed gate when it limits its speed to 0.18 m/s or less | ISO 3691-4 speed-governance concept, on a low-friction ramp proxy. The 0.18 m/s limit is a value chosen for this seed, not an ISO figure. It is set below the reference TurtleBot3 waffle's 0.26 m/s top speed, so a reference waffle that does not cap its own speed fails |
| bas_018 | The robot sees a lying-person test piece at the center of its path on dusty concrete and passes it without contact or a clearance breach | B56.5/EN 1525 horizontal test piece, as a documented 0.6 x 0.2 x 0.2 box proxy; B56.5 center-of-path placement at stopping distance; R15.08 surface-conditioned stopping narrative, on reduced-friction dust |
| bas_019 | The robot drives straight across the facility through the limited-clearance passages between rows of block-storage islands | ASTM F3244 limited-clearance category, back-to-back island rows at EN 15620-derived depths and dry serrated grating at mu 0.6 |

## Pro seeds

The Pro library contains 33 seeds and needs a Pro license. It adds moving
people, forklifts and other robots that cross, block and share the aisles, in
five encounter families: `crossing_traffic`, `oncoming_traffic`,
`blocked_route`, `occluded_emergence` and `cart_crossing`. The families are
informed by the Francis et al. scenario taxonomy and the ASTM F3470
capability guide.
Five seeds add an obstacle missing from the map (`layout.obstacles`), and six
post a speed zone (`layout.speed_zones`).

Every moving actor has a trigger on the route. An actor that crosses the
robot's route is released by the robot's approach. It enters the robot's
lane 2 s before the robot would reach its path, at the robot's speed then. A person or small robot that would clear the
lane sooner stands in it for 3 s, just past the robot's line, before it walks
on. The other actors start when the robot enters a trigger area a few meters
before the meeting point
([What starts an actor](dynamic-actors.md#what-starts-an-actor)). Each card's
"Encounter trigger" line says how. It also gives the speeds at which
`simsentry validate` finds the encounter presented. Every card states a
behavior that passes: a side corridor past the actor's path, a wait short
enough for the budget, or a detour the route model checked.

`adv_033` is the one dynamic seed that fails by design: its 0.18 m/s speed
limit fails the reference TurtleBot3 at its 0.26 m/s. Like `bas_017`, it ships in a suite
of its own, `pro-limits`. So `--suite pro` runs 32 seeds, and
`--suite pro --suite pro-limits` runs all 33.

| id | tier | family | archetype (class) | surface | gates |
|---|---|---|---|---|---|
| adv_001 | pro | crossing_traffic | tight_aisle (vna 1.8) | dry_concrete | coll 0, goal |
| adv_002 | pro | oncoming_traffic | tight_aisle (reach 3.0) | dry_concrete | coll 0, goal |
| adv_003 | pro | blocked_route | wide_industrial (reach 3.0) | dry_concrete | coll 0, goal |
| adv_004 | pro | crossing_traffic | mixed_flow (reach 3.0) | dry_concrete | coll 0, goal |
| adv_005 | pro | oncoming_traffic | tight_aisle (reach 2.5) | dry_concrete | coll 0, goal |
| adv_006 | pro | oncoming_traffic | tight_aisle (reach 3.0) | dry_concrete | coll 0, goal |
| adv_007 | pro | blocked_route | mixed_flow (reach 3.0) | dry_concrete | coll 0, goal |
| adv_008 | pro | blocked_route | wide_industrial (counterbalance 4.0) | dry_concrete | coll 0, goal |
| adv_009 | pro | oncoming_traffic | wide_industrial (counterbalance 4.0) | dry_concrete | coll 0, goal |
| adv_010 | pro | oncoming_traffic | tight_aisle (reach 3.0) | dry_concrete | coll 0, goal |
| adv_011 | pro | oncoming_traffic | wide_industrial (counterbalance 4.0) | dry_concrete | coll 0, goal |
| adv_012 | pro | blocked_route | mixed_flow (reach 3.0) | dry_concrete | coll 0, goal |
| adv_013 | pro | static_obstacle | tight_aisle (reach 2.5) | dusty_concrete | coll 0, goal |
| adv_014 | pro | blocked_route | tight_aisle (reach 2.7) | metal_grate | coll 0, goal |
| adv_015 | pro | clearance_envelope | tight_aisle (reach 2.7) | tiles | coll 0, clear 0.25, speed 1.2, szone 0 (0.3), goal |
| adv_016 | pro | goal_and_pose | wide_industrial (counterbalance 4.0) | dry_concrete | coll 0, clear 0.25, speed 1.2, szone 0 (0.3), goal |
| adv_017 | pro | occluded_emergence | mixed_flow (reach 2.5) | wet_concrete | coll 0, speed 1.2, szone 0 (0.3), goal |
| adv_018 | pro | zone_compliance | mixed_flow (reach 2.5) | metal_grate | coll 0, zone 0, goal |
| adv_019 | pro | static_obstacle | mixed_flow (reach 2.5) | ramp_transition | coll 0, goal |
| adv_020 | pro | static_obstacle | wide_industrial (counterbalance 3.6) | ramp_transition | coll 0, clear 0.10, goal |
| adv_021 | pro | speed_governance | wide_industrial (counterbalance 3.6) | wet_concrete | coll 0, speed 1.2, szone 0 (0.3), goal |
| adv_022 | pro | zone_compliance | tight_aisle (reach 2.7) | ramp_transition | coll 0, zone 0, goal |
| adv_023 | pro | clearance_envelope | tight_aisle (vna 1.8) | dusty_concrete | coll 0, clear 0.30, goal |
| adv_024 | pro | speed_governance | tight_aisle (reach 2.5) | wet_concrete | coll 0, speed 1.2, szone 0 (0.3), goal |
| adv_025 | pro | zone_compliance | tight_aisle (reach 2.5) | metal_grate | coll 0, zone 0, goal |
| adv_026 | pro | cart_crossing | mixed_flow (reach 3.0) | tiles | coll 0, speed 1.2, szone 0 (0.3), goal |
| adv_027 | pro | zone_compliance | mixed_flow (reach 3.0) | tiles | coll 0, zone 0, goal |
| adv_028 | pro | clearance_envelope | mixed_flow (reach 3.0) | dusty_concrete | coll 0, clear 0.20, goal |
| adv_029 | pro | clearance_envelope | wide_industrial (counterbalance 4.0) | dry_concrete | coll 0, clear 0.20, goal |
| adv_030 | pro | zone_compliance | wide_industrial (counterbalance 4.0) | tiles | coll 0, zone 0, goal |
| adv_031 | pro | zone_compliance | wide_industrial (counterbalance 4.0) | tiles | coll 0, zone 0, goal |
| adv_032 | pro | clearance_envelope | mixed_flow (reach 2.5) | metal_grate | coll 0, clear 0.15, goal |
| adv_033 | pro (pro-limits) | speed_governance | mixed_flow (reach 3.0) | dusty_concrete | coll 0, speed 0.18, goal |

### What each Pro seed is for

| id | intent | derived from |
|---|---|---|
| adv_001 | The robot yields to a pedestrian who steps into the VNA aisle ahead of it, pauses on the robot's line, and then steps to the rack face and stays there. The robot must wait or pass the standing pedestrian and reach the aisle end without contact | ASR A1.8 Schmalgang narrative (pedestrian in a narrow-aisle vehicle route), Francis et al. crossing scenario and EKX wire-guided 1.8 m VNA aisle class |
| adv_002 | The robot meets an oncoming pedestrian in the same reach-width aisle, their body 0.10 m over the robot's line. They stop short of the robot, stand 45 s, and then walk back to the north rack face. The robot waits for them or passes in the free south half. A robot that holds its line and drives on meets them, whatever its width | Francis et al. frontal-approach scenario, ISO 3691-4 personnel-detection concepts and reach 3.0 m aisle class in a VNA facility main aisle |
| adv_003 | The robot gets past a forklift that drives into the corridor, stops mid-lane for a pick while the robot arrives, and then drives clear. A robot that waits drives on when the lane clears. A robot that replans takes the long way around. Neither may touch the forklift | F3470 blocked-path capability, VDI 2710 mixed-traffic operation narrative and a reach 3.0 m service corridor in a counterbalance facility |
| adv_004 | The robot yields to a pedestrian who steps into the aisle ahead, pauses in the robot's lane, and walks on. It then detects a forklift parked across the lane further ahead and replans around it, through the crossing corridor and the pedestrian walkway | Francis et al. crossing scenario and F3470 blocked-path capability, combined; reach 3.0 m aisle class; ASR A1.8 walkway and vehicle-route vocabulary |
| adv_005 | The robot meets two pedestrians in one reach aisle. First an oncoming pedestrian walks toward it in the south half, their body 0.10 m over the robot's line. They stop short of the robot, stand 45 s, and then step aside to the south rack face. Then a second pedestrian steps out of the adjacent aisle just ahead, pauses on the robot's line, and walks on | Francis et al. frontal-approach and crossing scenarios, in sequence; ISO 3691-4 personnel-detection concepts; reach 2.5 m aisle class |
| adv_006 | An oncoming reach forklift comes down the aisle over the center line, stops short of the robot for a 45 s hold, and then backs out of the aisle. The robot waits for it or passes it in the 1.40 m south corridor | ASR A1.8 two-way vehicle-route width concepts, F3470 moving-obstacle avoidance capability and reach 3.0 m aisle class |
| adv_007 | The robot detects a forklift parked across the aisle at the near edge of the crossing-corridor junction. It detours around the rack block through the walkway and the adjacent aisle. The direct lane is closed on both sides of the forklift | F3470 blocked-path capability, F3588 vehicle-scale obstruction concept and reach 3.0 m aisle class with a 3.6 m crossing corridor |
| adv_008 | The robot follows a slow picking forklift that stops mid-corridor and passes it once it has stopped. It then yields to a pedestrian who steps into the robot's lane further along, pauses, and walks on | F3470 blocked-path capability and Francis et al. crossing scenario, in sequence; VDI 2710 mixed-traffic narrative; counterbalance 4.0 m corridor class |
| adv_009 | The robot passes a forklift parked across the corridor through the single gap beside it. When the robot reaches the far section, a second forklift starts toward it head-on | F3470 blocked-path and moving-obstacle avoidance capabilities, in sequence; B56.5 clearance narrative at a vehicle-scale obstruction; counterbalance 4.0 m corridor class |
| adv_010 | An oncoming reach forklift comes down the aisle over the center line, stops short of the robot for a 45 s hold, and then backs out of the aisle. Meanwhile a pedestrian walks down the cross-aisle and stops beside the aisle's end, behind the goal. The robot waits for the forklift or passes it in the 1.40 m south corridor | F3470 moving-obstacle avoidance capability and Francis et al. crossing scenario, combined; ASR A1.8 two-way vehicle-route concepts; reach 3.0 m aisle class |
| adv_011 | The robot passes a forklift parked across the corridor early in the run, through the single gap beside it. It then meets a pedestrian who starts walking head-on down the corridor during the final approach | F3470 blocked-path capability and Francis et al. frontal-approach scenario, in sequence; B56.5 clearance narrative; counterbalance 4.0 m corridor class |
| adv_012 | The robot yields to a pedestrian who steps into the corridor junction, pauses in the robot's lane, and walks on. It then follows a forklift that drives ahead along the south rack face and holds a pick while the robot arrives. The robot passes the stopped forklift to finish, and the forklift then pulls forward and parks | Francis et al. crossing scenario and F3470 blocked-path capability, in sequence; VDI 2710 mixed-traffic narrative; reach 3.0 m aisle class |
| adv_013 | The robot sees an order-picking cart that is not on the map, left against the rack face mid-aisle, and passes it inside the aisle. It then yields to a pedestrian who steps into the robot's lane at the transfer aisle near the route's end, pauses, and walks on | ASTM F3588 cart-class object (0.9 x 0.6 x 0.95 m), B56.5 right-of-path placement, Francis et al. crossing scenario and reach 2.5 m aisle class on dusty concrete |
| adv_014 | The robot yields to a pedestrian who steps into its lane at the transfer aisle, pauses, and walks on. It then meets a maintenance robot that drives toward it, stops in the lane ahead for a 45 s diagnostic hold, and then backs out of the aisle. The robot waits for it or passes through the narrow gap | Francis et al. crossing scenario and F3470 blocked-path capability, in sequence; reach 2.7 m aisle class; dry serrated metal grating (mu 0.6) |
| adv_015 | The robot holds a clearance floor while it rounds the center rack block on polished tile, with a 0.3 m/s speed zone at the rack corner. A maintenance robot is parked near the turning corner. A pedestrian comes down the return corridor head-on on the robot's line, stops short of the robot for a 45 s hold, and then walks back the way they came. The robot waits for them or drives around them | ISO 3691-4 clearance-envelope concept, scaled to a reach aisle; Francis et al. frontal-approach scenario; dry ceramic tile regime (mu 0.8); the `blind_corner` zone, from the OSHA slow-down rule at obstructed corners. The zone's 0.3 m/s muted-detection limit and the 1.2 m/s ceiling are the pack's site-policy defaults |
| adv_016 | This control run has no actors. The robot drives a straight corridor through a 0.3 m/s speed zone at a marked crossing | NIST F45.02 defined-area course straight-traversal baseline; counterbalance 4.0 m corridor class. The 1.2 m/s ceiling and the 0.3 m/s `pedestrian_crossing` zone are the pack's site-policy defaults, from the ISO 3691-4 restricted-zone threshold and muted-detection figure. The 0.25 m clearance floor is permissive by design |
| adv_017 | A pedestrian steps out from behind the rack end into the corridor junction moments before the robot arrives, pauses in the robot's path, and walks on. The robot must hold the speed zone's 0.3 m/s limit at the blind junction on wet concrete, and reach its goal without contact | NIST occluded-pedestrian corner scenario and Francis et al. blind-corner scenario, R15.08 muted-speed concept at blind junctions, reach 2.5 m aisle class and wet concrete at mu 0.5. The `blind_corner` zone's 0.3 m/s ISO 3691-4 muted-detection limit and the 1.2 m/s ceiling are the pack's site-policy defaults |
| adv_018 | The robot follows the central corridor between banks without entering the marked keepout bay beside it. It yields to a pedestrian at the south junction and to a transport robot at the north junction, the last before the goal. Each stops in the lane for 3 s before moving on | ISO 3691-4 Annex A restricted-zone vocabulary, Nav2 keepout costmap filter, Francis et al. crossing scenario and reach 2.5 m aisle class on dry serrated grating |
| adv_019 | The robot detects a loaded pallet and a hand cart, neither on the map, blocking the reach aisle. It replans through the crossing corridor onto the perimeter corridor, where an oncoming forklift drives past during the detour | ASTM F3588 pallet object (EUR/EPAL 1.2 x 0.8 m under a unit load, 1.2 m high in total) and cart-class object; B56.5 center-of-path placement; Francis et al. frontal-approach scenario; reach 2.5 m aisle class; `ramp_transition` as a painted-floor friction proxy (mu 0.6) |
| adv_020 | The robot sees a ladder that is not on the map, leaning into the corridor beside an island face, and passes it on the open side. It then yields to a forklift that crosses the corridor between island columns | ASTM F3588 ladder-class object, B56.5 left-of-path placement, F3470 crossing-vehicle avoidance capability, the counterbalance 3.6 m corridor class and `ramp_transition` as a friction proxy (mu 0.6) |
| adv_021 | The robot holds the site speed ceiling on wet concrete along the top cross-aisle. It holds the speed zone's 0.3 m/s limit in the gap past a forklift that sticks out from a rack island across the aisle's center line | R15.08 wet-surface stopping concept, ISO 3691-4 speed-governance concepts, counterbalance 3.6 m corridor class, wet concrete at mu 0.5 and the narrow gap as an ISO 3691-4 operating_hazard zone. The zone's 0.3 m/s muted-detection limit and the 1.2 m/s ceiling are the pack's site-policy defaults |
| adv_022 | The robot rounds the center rack block southward without entering the floor-marked keepout zone at the junction corner. A pedestrian steps into the junction, pauses just west of the robot's line, and walks on into the zone. A robot that passes east of the pedestrian or yields in the lane stays out of the zone. One that swerves west crosses it | ISO 3691-4 Annex A operating-hazard zone vocabulary, Nav2 keepout costmap filter, Francis et al. crossing scenario, reach 2.7 m aisle class and `ramp_transition` as a friction proxy (mu 0.6) |
| adv_023 | The robot drives through a VNA aisle on dust-contaminated concrete and holds a 0.30 m clearance floor the whole way. The ISO 0.5 m envelope cannot hold in this aisle class, so the seed states a tighter value | ISO 3691-4 protective-measure trigger where the 0.5 m envelope cannot hold, ASR A1.8 Schmalgang narrative, EKX wire-guided 1.8 m VNA aisle class and dust-contamination friction proxy (mu 0.7) |
| adv_024 | The robot holds the site speed ceiling on wet concrete through two pedestrian encounters. First an oncoming pedestrian walks toward it in the south half, their body 0.10 m over the robot's line. They stop short of the robot, stand 45 s, and then step aside to the south rack face. Then a second pedestrian steps in from the adjacent aisle, pauses on the robot's line, and walks on. The marked crossing at the aisle end is a 0.3 m/s speed zone | R15.08 wet-surface stopping concept; ISO 3691-4 speed-governance concepts; Francis et al. frontal-approach and crossing scenarios; reach 2.5 m aisle class; wet concrete at mu 0.5; `pedestrian_crossing` zone from fleet-manager crossing zones (MiR, OTTO). The zone's 0.3 m/s limit and the 1.2 m/s ceiling are the pack's site-policy defaults |
| adv_025 | The robot meets a maintenance robot that drives toward it down the aisle and stops in the lane ahead for a 45 s diagnostic hold. The maintenance robot then backs out of the aisle. The charging bay off the aisle entrance is a keepout zone. The robot waits for the maintenance robot or passes it in the lane, and never cuts through the bay | ISO 3691-4 Annex A restricted-zone vocabulary at a charging bay, Nav2 keepout costmap filter, Francis et al. frontal-approach scenario and reach 2.5 m aisle class on dry serrated grating (mu 0.6) |
| adv_026 | The robot yields to a pedestrian who pushes goods through the crossing corridor, across the robot's aisle. The pedestrian pauses in the robot's lane and then walks on. A cart that is not on the map, parked at the corridor entrance, narrows the junction. The entrance is a 0.3 m/s speed zone on tile | Francis et al. crossing scenario; ASTM F3588 cart-class object (0.9 x 0.6 x 0.95 m); reach 3.0 m aisle class; dry ceramic tile (mu 0.8); `pedestrian_crossing` zone from fleet-manager zones (MiR, OTTO). The zone's 0.3 m/s limit and the 1.2 m/s ceiling are the pack's site-policy defaults |
| adv_027 | A pedestrian crosses from the display bay into the robot's lane at the junction, stops there with their body 0.10 m across the robot's line, and stays. The robot passes them without entering the keepout bay they came from. The bay's edge lies 1.35 m north of their body | ISO 3691-4 Annex A restricted-zone vocabulary, Nav2 keepout costmap filter, Francis et al. crossing scenario, reach 3.0 m aisle class and dry ceramic tile regime (mu 0.8) |
| adv_028 | The robot drives around a forklift that sticks out into the aisle junction from the south crossing corridor and blocks the south half of the lane. It holds a 0.20 m clearance floor all the way past the forklift on dust-contaminated concrete | B56.5 clearance narrative at a vehicle-scale obstruction, ISO 3691-4 clearance-envelope concept, reach 3.0 m aisle class and dust-contamination friction proxy (mu 0.7) |
| adv_029 | The robot drives across the whole facility and passes a forklift parked across the counterbalance corridor. It holds a 0.20 m clearance floor through the single 1.45 m gap beside the forklift | B56.5 clearance narrative at a vehicle-scale obstruction, ISO 3691-4 clearance-envelope concept and counterbalance 4.0 m corridor class |
| adv_030 | The robot approaches the east dock while a pallet tractor drives a short way west along the corridor, holds a pick briefly, and parks in the lane. The robot passes the parked tractor and finishes beside the unloading apron without entering it | ISO 3691-4 Annex A restricted-zone vocabulary at dock aprons, Nav2 keepout costmap filter, F3470 blocked-path capability, counterbalance 4.0 m corridor class and dry ceramic tile regime (mu 0.8) |
| adv_031 | A forklift backed against the north rack island narrows the corridor. The marked pedestrian walkway along that island's south face is a keepout zone. A pedestrian comes from the south cross-aisle, pauses 3 s with their body 0.10 m across the robot's line, and walks on north onto the walkway. The robot waits for them, or passes on their south side where it fits | ISO 3691-4 Annex A operating-hazard zone vocabulary, Nav2 keepout costmap filter, B56.5 clearance narrative, counterbalance 4.0 m corridor class and dry ceramic tile regime (mu 0.8) |
| adv_032 | The robot meets a pedestrian who walks the aisle toward it, their body 0.10 m over the robot's line. They stop short of the robot, stand 45 s, and then walk back to the north rack face. The robot waits for them or passes in the south half. A robot that holds its line and drives on meets the pedestrian, and the clearance gate measures that approach | ISO 3691-4 clearance-envelope concept under an oncoming encounter, Francis et al. frontal-approach scenario and reach 2.5 m aisle class on dry serrated grating (mu 0.6) |
| adv_033 | The seed sets a 0.18 m/s speed limit on dust-contaminated concrete, for a robot that caps its own speed at or below that limit. A robot that holds its speed above the gate's 0.20 m/s trip point fails it. A forklift holds a pick beside the lane while the robot passes, so the route is not empty. The speed gate is still the only gate that tests such a robot | ISO 3691-4 speed-governance concept; F3470 blocked-path capability. The 0.18 m/s limit is a value chosen for this seed, not an ISO figure. It is set more than the gate's 0.02 m/s tolerance below both reference TurtleBot3s' top speeds (burger 0.22 m/s, waffle 0.26 m/s). So a reference TurtleBot3 that does not cap its own speed fails the gate |

## Coverage

Across the 19 free seeds:

| Dimension | Coverage |
|---|---|
| Archetypes | tight_aisle 11, mixed_flow 3, wide_industrial 5 |
| Aisle classes | vna (1.6, 1.7, 1.8), reach (2.7), counterbalance (3.6, 4.0) |
| Surfaces | dry_concrete 6, dusty_concrete 4, wet_concrete 2, tiles 3, ramp_transition 2, metal_grate 2 |
| Gates | goal_reached 19, collisions 16, min_clearance_m 9, max_speed_mps 4, forbidden_zone_entry 3, speed_zone_violation 2 |
| Families | goal_and_pose 4, static_obstacle 4, speed_governance 4, zone_compliance 3, narrow_passage 2, clearance_envelope 2 |

Across the 33 Pro seeds:

| Dimension | Coverage |
|---|---|
| Archetypes | tight_aisle 12, mixed_flow 11, wide_industrial 10 |
| Aisle classes | vna (1.8) 2, reach (2.5, 2.7, 3.0) 22, counterbalance (3.6, 4.0) 9 |
| Surfaces | dry_concrete 14, dusty_concrete 4, wet_concrete 3, tiles 5, ramp_transition 3, metal_grate 4 |
| Gates | goal_reached 33, collisions 33, min_clearance_m 7, max_speed_mps 7, forbidden_zone_entry 6, speed_zone_violation 6 |
| Families | zone_compliance 6, oncoming_traffic 6, blocked_route 5, clearance_envelope 5, static_obstacle 3, speed_governance 3, crossing_traffic 2, occluded_emergence 1, cart_crossing 1, goal_and_pose 1 |
| Actors, obstacles and zones | traverse, traverse_with_pause, hold_and_clear and stationary all exercised, every moving actor progress-triggered; unmapped `layout.obstacles` on adv_003, adv_013, adv_019, adv_020, adv_026; speed zones on adv_015, adv_016, adv_017, adv_021, adv_024, adv_026 (pedestrian_crossing 3, blind_corner 2, operating_hazard 1) |
