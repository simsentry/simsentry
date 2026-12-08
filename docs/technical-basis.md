# Where the numbers come from

Every number the world generator and the shipped seeds use comes from a cited
source, or is labeled as derived or simplified. This page gives those
sources: the equipment classes behind the aisle widths, the racking, route
and dock dimensions, the floor friction values, the obstacle pieces, and the
reasons the gates are defined as they are. The [seed catalog](seed-catalog.md)
and each seed's card cite the sources by shorthand, and the
[shorthand key](#shorthand-key) maps each one to its entry. To cite SimSentry
itself, see the [repository page](https://github.com/simsentry/simsentry#citing-simsentry).

## What is claimed and what is not

Scenario parameters are **derived from** and **informed by** the cited
standards and datasheets. SimSentry is a development and CI verification
tool, not a safety-rated product. It does not perform or replace risk
assessment, conformity assessment, or functional-safety certification, and
simulation results (including passing verdicts) are not evidence that a
robot is safe to operate in the physical world.

For performance standards, results are not "ISO 18646-2 compliant" or
"ASTM F3244 compliant". ISO 18646-2 itself states the boundary for its own
scope: "The performance criteria ... are not intended to be interpreted as
the verification or validation of safety requirements."

## Aisle classes

Aisle widths come from a closed vocabulary of real material handling
equipment classes. Difficulty never comes from shrinking an aisle below its
class; it comes from designed obstacles, zones, and surfaces, so difficulty
is robot-relative while dimensions stay absolute.

| Class | Widths (m) | Basis |
|---|---|---|
| `vna` (very narrow aisle, turret truck) | 1.6 / 1.7 / 1.8 | Jungheinrich EKX spec sheet (EKX 410 to 516): working aisle width Ast 1,689 mm rail-guided, 1,740 mm wire-guided, the same value for 48 x 40 in and 48 x 48 in pallets; 1.6 to 1.8 m is the trade-cited VNA band (STILL: aisles as narrow as 1.6 m; Cat Lift Trucks: typically 1,500 to 1,800 mm) |
| `reach` (reach truck) | 2.5 / 2.7 / 3.0 | Jungheinrich ETV/ETM 2-series spec sheet: Ast 2,626 to 2,734 mm across ETV 210 to ETV 216 (40 x 48 in pallet); Mecalux warehouse manual: about 2.68 m (2.7 rounded); 2.5 to 3.0 m trade band |
| `counterbalance` (sit-down forklift) | 3.6 / 4.0 | 12 to 13 ft in the Conger and BigRentz planning guides; Toyota's worked example (right-angle stacking width + load length + 12 in) lands at 146 in. 3.6 m sits at the lower edge of the band, 4.0 m at the upper |

The normative way aisle width is stated is the Ast dimension on the
VDI 2198 type sheet that forklift datasheets follow; Toyota Material
Handling Europe publishes the Ast formulas, including the 200 mm safety
clearance term.

Archetype to class binding:

- **Free starter pack: strict.** `tight_aisle` uses vna widths, `mixed_flow`
  reach, `wide_industrial` counterbalance. Every free aisle width is a
  datasheet-class value.
- **Pro pack and generator: the archetype sets the default class, other
  real combinations are permitted** (parallel-row racking served by reach
  trucks is the most common real layout). Widths outside the vocabulary are
  never permitted; the generator samples discrete class values only.

## Racking

| Value | Used as | Basis |
|---|---|---|
| Single-frame rack depth 1.1 m | Perimeter row depth; seed `shelf_depth_m` default | EUR pallet stored 1.2 m side deep on a 1.1 m frame (Tufferman and BITO catalog bays: 1,100 mm deep for 800 x 1,200 mm pallets), 50 mm overhang per face; US practice is the same shape, 42 in frames for 48 in pallets with a 3 in overhang per face, 36 to 48 in stocked (OKE Storage, MMH Online) |
| Back-to-back interior row 2.5 m | Interior rows derive as 2 x frame depth + 0.3 m gap | Two 1.1 m frames plus a 0.3 m back-to-back gap: US row spacers run 8 to 12 in, the 12 in size being NFPA 13's nominal 6 in longitudinal flue plus 3 in of pallet overhang per frame (Speedrack West); comparable US double-deep rows run 96 to 100 in, 2.44 to 2.54 m (Unracking). The 0.3 m gap is a fixed constant so the default frame yields exactly 2.5 m |
| Bay module 2.7 m | Segment length increment; minimum `shelf_length_m`; default segment 5.4 m (two bays) | Beam clear entry 2,700 mm = 3 EUR pallets (800 mm) + 4 x 75 mm clearances (SEC Storage: 2,700 mm clear entry for three EUR 1 pallets; BITO catalog bay: 2,700 mm beams for up to three pallets, 1,100 mm deep) |
| Load-to-upright clearance 75 mm (100 mm above 6 m) | Bay-sizing input (not modeled as geometry) | EN 15620 clearance tables for truck-operated racking: 75 mm between load and upright and between adjacent loads at the beam heights modeled, larger values above 6 m; the SEMA Code of Practice reproduced by SEC Storage states the same 75 mm, 100 mm above 6 m |
| Shelf height 4.0 to 6.0 m (seeds), 5.0 default, 8.0 schema ceiling | `shelf_height_m` | Honest low-bay simplification: Grade-A European logistics buildings specify 10 to 12 m eaves (Savills European I&L market view) and EN 15620 tabulates clearances for beam heights up to 13 m, so real selective racking runs well above the modeled band. Cosmetic to a 2-D lidar scanning at 0.132 m (TB3 waffle reference); matters for Isaac visuals |
| Wall height 10 m | Perimeter walls | Grade-A EU eaves floor value (Savills) |
| Pallet footprint 1.2 x 0.8 m | Obstacle vocabulary; bay math | EUR/EPAL pallet, 800 x 1,200 x 144 mm (EPAL load-carrier datasheet; built to the EPAL Technical Regulations) |

Racking is modeled as solid boxes at these dimensions, not sparse uprights
([Known limits of the model](verdict-scope.md#known-limits-of-the-model)).

## Routes, staging, and docks

| Value | Used as | Basis |
|---|---|---|
| Transfer/cross aisle 4.0 m (`tight_aisle`) | Cross aisles and end margins | Jungheinrich EKX transfer aisle (Ast3, 48 x 40 in pallet): theoretical 3,627 to 4,023 mm rail-guided and 3,853 to 4,450 mm wire-guided across the EKX 514 to 516 range; the sheet gives the practical width as a further 500 mm (rail) or 1,000 mm (wire). 4.0 m is the rail-guided theoretical ceiling |
| Pedestrian walkway 1.25 m (`mixed_flow` inner cross aisle) | Walkway between storage rows | ASR A1.8 (German workplace traffic-route rule) Table 2: 1.25 m between storage equipment |
| Crossing corridor 3.6 m (`mixed_flow`) | Two-way vehicle route between banks | ASR A1.8 section 4.3 route-width formula territory (vehicle width + 2 x 0.50 m edge clearance + 0.40 m encounter allowance); no direct norm value, marked derived; coincides with the counterbalance aisle floor |
| Staging depth 9.0 m (`mixed_flow`, `wide_industrial`) | Open area between racking and the dock wall | Low end of the published 30 to 50 ft (9 to 15 m) dock-to-first-rack band: 30 ft in older buildings, 50 to 60 ft (15 to 18 m) in newer ones (Precision Integrators). The low end is a deliberate choice to bound world size for CI |
| Dock bays: 10 over 40 m (4.0 m centers), dividers projecting 2.5 m | `wide_industrial` north wall | Dock doors 9 ft (2.74 m) wide at a 12 ft (3.66 m) minimum center-to-center (Steelco); 4.0 m is the round value above the minimum |
| Perimeter margins 2.7 m (`mixed_flow`) / 4.0 m (`tight_aisle`, `wide_industrial`) | Free corridor between outer racking and walls | Perimeter routes sized as transit corridors of the archetype's aisle class (derived) |
| North and south perimeter margins 0 m (`tight_aisle` with `outer_rows_against_walls`: `bas_002`, `bas_009`) | Outermost rows against the walls, so routes through the rack block use its aisles | A scenario choice for the run through 1.6 m aisles that the two cards' Intent lines name, not a value from a warehouse source |
| Block-storage islands 5.4 x 2.5 m, 4 columns (`wide_industrial`) | Floor-stored full-pallet blocks | Bay-multiple length x back-to-back row depth (derived from the racking constants) |

Derived world envelopes at the shipped values:

- `tight_aisle` is 32.2 m wide by roughly 20 m (3 aisles) to 33 m (6 aisles). With `outer_rows_against_walls` it is 8.0 m less deep: 12.0 m for `bas_002` (3 aisles) and 16.1 m for `bas_009` (4 aisles).
- `mixed_flow` is 33.1 m by roughly 38 m.
- `wide_industrial` is a fixed 40 m by roughly 39 m at 3 aisles.

Free seeds stay within 3 to 6 aisles (`tight_aisle`), 2 to 3 per bank
(`mixed_flow`), and 2 to 4 (`wide_industrial`), with one exception:
`wh_nav_bas_003` runs 8 aisles, for rated-speed monitoring across a long
transfer-aisle drive.

## Surface friction

Values are Gazebo ODE (mu, mu2) and USD Coulomb (static, dynamic); the pair
members are kept equal so the two engines cannot diverge silently.

| Surface | mu | Basis and caveat |
|---|---|---|
| `dry_concrete` | 0.85 | Top of the published rubber-on-concrete static band 0.6 to 0.85 (standard engineering references). Label: clean dry concrete, soft rubber, upper bound |
| `dusty_concrete` | 0.7 | About 0.8 x dry, an assumed ratio: no rubber-tire-on-dusty-concrete coefficient was found, and the published sand-contamination pendulum data spans a 2 to 31 percent loss depending on coverage; see [Gaps in the sources](#gaps-in-the-sources) |
| `wet_concrete` | 0.5 | Inside the published wet band 0.45 to 0.75, conservative end |
| `tiles` | 0.8 | Dry ceramic regime: rubber-slider measurements on dry ceramic tiles span 0.59 to 0.95 (Sudol et al. 2021). The card labels it dry tile; wet tile, where ANSI A326.3 sets a 0.42 DCOF minimum for interior floors walked on when wet, is explicitly not modeled |
| `ramp_transition` | 0.6 | Between wet and dry concrete; label: painted or smooth-troweled ramp surface. No slope geometry; see [Known limits of the model](verdict-scope.md#known-limits-of-the-model) |
| `metal_grate` | 0.6 | Between the wet and dry locked-wheel tire friction measured on serrated open steel grating (friction numbers 30 to 50 wet and about 100 dry, i.e. mu 0.30 to 0.50 and about 1.0; FDOT bridge-deck study), a conservative value for grating that is rarely clean and dry. Pedestrian slip data for raised-pattern floor plate sits in the same region (NYK Polka Plate: wet BPN 53 to 67 per ASTM E303, CSR 0.65 to 0.74 per JIS A 1451). No warehouse-wheel-on-grating coefficient exists; see [Gaps in the sources](#gaps-in-the-sources) |

[Your own robot](robot.md) describes the two changes SimSentry makes to the
reference TurtleBot3 waffle's installed Gazebo model when it spawns it.

## Obstacle vocabulary

Free and Pro seeds place unmapped static obstacles (`layout.obstacles`) from
a fixed vocabulary whose dimensions come from the standard test pieces and
reference objects; the Pro generator's obstacle templates draw from the same
table.

| Label | Primitive | Dimensions (m) | Source |
|---|---|---|---|
| `loaded_pallet` | box | 1.2 x 0.8 x 1.2 | EUR/EPAL pallet (144 mm) under a unit load, 1.2 m total height (derived; unit-load heights vary, any value well above the scan plane serves); ASTM F3588 pallet reference object |
| `standing_leg` | cylinder | diameter 0.07 x 0.4 | B56.5 / EN 1525 vertical test piece (a standing person's leg) |
| `lying_person` | box | 0.6 x 0.2 x 0.2 | B56.5 / EN 1525 horizontal test piece, cylinder diameter 0.2 x 0.6; modeled as a box with the same footprint and height at scan level because the generator has no rotated-axis primitives, and documented as such |
| `test_plate` | box | 0.5 x 0.02 x 0.5 | B56.5 500 mm square flat plate, placed at 0 or 45 degrees; EN 1525 specifies only the two cylinders |
| `cart` | box | 0.9 x 0.6 x 0.95 | ASTM F3588 cart-class object (derived dimensions, order of magnitude) |
| `ladder` | box | 0.5 x 0.15 x 1.8 | ASTM F3588 ladder-class object (derived dimensions) |

Placement follows the B56.5 section 8.11.1.2 grammar quoted on the seed
cards:

- pieces at stopping distance ahead of the path
- left-most, center, or right-most of path
- plate and human-profile pieces at 0 and 45 degrees

Obstacles are deliberately absent from the occupancy map and keepout mask: a
pallet left in an aisle is not on the facility map, and the robot must
perceive it. This is the point of the static-obstacle scenario family.

Because perception is the mechanism, every vocabulary object's top must
clear the reference 2-D scan plane (0.132 m, the TB3 waffle lidar height)
with margin: an object grazed edge-on by the scan plane returns
intermittently, costmap marks flicker instead of holding, and the planner
oscillates between the through route and the detour. A bare 0.144 m EUR
pallet sits 12 mm above the reference plane and is excluded from the
vocabulary for exactly this reason; the loaded pallet stands in for it.

## Gaps in the sources

| What | The value used | The gap |
|---|---|---|
| the gap between back-to-back racks | 0.3 m | US row spacer practice: NFPA 13's nominal 6 in longitudinal flue plus the pallet overhang. No EU number for the gap was found. |
| dusty concrete friction | 0.7, an assumed 0.8 of the dry value | No coefficient for rubber tires on dusty concrete was found. Pendulum tests on sand-dusted asphalt lost 2 to 4 % at light coverage and 27 to 31 % at heavy coverage (Pan et al. 2021). |
| metal grate friction | 0.6 | The only published tire friction on serrated grating is a locked-wheel bridge deck study at road speed: about 1.0 dry, 0.30 to 0.50 wet. 0.6 lies between them. |
| floor flatness | not modeled | The reference in use is the Concrete Society's TR34, which classes floors DM1 to DM3 by racking height, with a cross-aisle slope of 1.3 to 2.5 mm/m between the truck's front wheels. |
| rack run length between cross aisles | the seed's segment count | No standard sets a number. Egress rules and transfer aisle needs bound it in practice. |
| an AGV's largest ramp slope | none, because `ramp_transition` is flat | ISO 3691-4's public text gives no number. Gradient enters it only as a braking condition the manufacturer declares. |
| how well a simulated verdict predicts a real one | none | No published study compares Gazebo or Isaac Sim Nav2 warehouse verdicts with real robot outcomes. The evidence for simulation in CI is bug class data: 10 of 228 ArduPilot bugs studied, about 4 %, needed hardware to show. One study of object-goal navigation compared both kinds of stack (Gervet et al. 2023). Modular pipelines built on a map succeeded as often on real robots as in simulation. An end-to-end learned policy fell from 77 % to 23 % success. |

## Why the gates are defined this way

Six gate types, each evaluated to a tri-state verdict (pass, fail, skip)
with no composite score. Per-gate verdicts without a single number follow
the current evaluation literature: composite driving scores are documented
as unstable and incentive-distorting (the CARLA leaderboard moved penalty
schemes between versions after exponential penalties incentivized early
stopping), and the social-navigation evaluation guidelines find no single
metric of reference and recommend reporting a battery of individual metrics
with distributional information.

### Collision counting, stated precisely

Published benchmarks disagree on what a collision count is, six ways:

- any collision fails the run (BARN, SocNavBench)
- raw event counts (Arena, SEAN)
- success below two collisions (Arena-Bench)
- geometric penalties (CARLA 1.0)
- linear penalties (CARLA 2.1)
- at-fault-only zeroing, with a single at-fault object collision halving the
  score (nuPlan)

None of them defines the count as contact-transition events versus
time-in-contact.

### Clearance

The nearest published relative is MRPB's obstacle-distance metric, which is
map-derived. SimSentry's gate measures against the world itself, which
includes unmapped obstacles and dynamic actors. ISO 3691-4 states its 0.5 m
envelope between the vehicle's contour and fixed structure, and the gate
follows that convention ([Clearance](seeds-and-gates.md#clearance)).

### Zones and speed

The protective field and the speed zones divide the work. The
speed-dependent protective field of the safety scanner owns the unannounced
human: its length follows the stopping distance at the current speed, the
braking distance plus the distances covered during the scanner's and the
safety controller's response times, so a field-equipped robot stops for a
person it can see. Zones cover the places where poor sightlines defeat the
field. Two kinds matter: ISO 3691-4's operating hazard zone (a zone of
inadequate clearance or one that cannot be protected by personnel detection,
where truck speed follows Tables A.1 and A.2), and the speed zone a fleet
manager draws at a crossing or a blind corner. OSHA states the second as the
driver's rule ("slow down, stop and sound horn at intersections, corners, and
wherever your vision is obstructed"), beside posted plant speed limits. Both
are set by the site in absolute m/s and hold from the zone boundary inward
(VDA 5050: "The speed limit shall already be reached upon entering the
zone").

The 2.0 m default of a zone's approach (`approach_m`) is sized against
a manufacturer deceleration figure: the OMRON LD-60/90 platform ships a
default translational deceleration of 2.0 m/s^2 (acceleration 1.0 m/s^2;
its emergency-stop deceleration cannot be lowered below 2.0 m/s^2). Slowing
from the 1.2 m/s ceiling to a 0.3 m/s zone over 2.0 m needs 0.34 m/s^2, a
sixth of that default; from a 2.0 m/s cruise it needs 0.98 m/s^2, half of
it. The approach therefore asks for a service slowdown well inside a normal
drive profile, never an emergency-grade brake, and a seed can widen it per
zone.

No published mobile-robot benchmark gates on a velocity-over-limit metric;
the anchors are ISO 3691-4's speed vocabulary and the autonomous-driving
precedent of speed compliance as a first-class metric (nuPlan).

## Methodology precedents

The seed library's structure follows the scenario-based validation grammar
established in autonomous driving. Seed templates with parameter ranges are
logical scenarios and sampled seeds are concrete scenarios (the PEGASUS
functional-logical-concrete abstraction, now the ISO 34501 scenario
vocabulary that ISO 34502's evaluation framework builds on). Each seed has a
scenario card stating intent, formal definition, and traceability (the
scenario-card practice from the social-navigation evaluation guidelines). The
shipped packs are frozen and versioned while the generator produces fresh
instances (the BARN corpus precedent). `--reps` lets you
measure how much a stack of your own varies, as the statistical
reinforcement-learning evaluation literature warns that small-N point
estimates are unreliable.

## Shorthand key

The scenario catalog cites sources by these shorthands; each maps to an entry
in the Sources list below.

| Shorthand | Refers to | Source |
|---|---|---|
| NIST | NIST safety test-method paper for industrial vehicles used near humans (Bostelman, Norcross, Falco, Marvel, SPIE 2013): the B56.5 test pieces and placement grammar, the occluded-pedestrian corner scenarios | [NIST publication](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=913625) |
| NIST F45.02 | NIST F45.02 defined-area navigation course (Bostelman, Hong, Legowik, SPIE 2016): a straight corridor followed by a 90 degree turn | [PMC copy](https://pmc.ncbi.nlm.nih.gov/articles/PMC5497475/) |
| Francis et al. | Francis et al., social robot navigation evaluation guidelines (ACM THRI 2025): the scenario taxonomy (frontal approach, pedestrian obstruction, intersection, blind corner, crossing) and the scenario-card format | [ACM DL](https://dl.acm.org/doi/10.1145/3700599) |
| F3470 | ASTM F3470-20, Standard Guide for A-UGV Capabilities: crossing-vehicle avoidance and blocked-path alternate routing | [ASTM](https://store.astm.org/f3470-20.html) |
| ISO 3691-4 | ISO 3691-4:2023, Industrial trucks, driverless trucks and their systems: zone vocabulary, clearance envelope, speed governance | [iso.org](https://www.iso.org/standard/83545.html) |
| ISO 18646-2 | ISO 18646-2:2024, Service robots, navigation: pose and path test families | [iso.org](https://www.iso.org/standard/82643.html) |
| B56.5 | ANSI/ITSDF B56.5, driverless automatic guided industrial vehicles: test pieces and placement grammar, as described in the NIST document | [NIST publication](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=913625) |
| EN 1525 | EN 1525:1997, Safety of industrial trucks, driverless trucks and their systems (withdrawn, superseded by ISO 3691-4): the two cylinder test pieces | [iTeh Standards](https://standards.iteh.ai/catalog/standards/cen/a65b5285-13b7-45dd-8a12-0fe541879ba9/en-1525-1997) |
| R15.08 | ANSI/A3 R15.08-1-2020 (R2026), Industrial mobile robots, part 1: stopping distance declared against load, speed and travel surface | [ANSI webstore](https://webstore.ansi.org/standards/ria/ansiriar15082020) |
| ASTM F3244 | ASTM F3244-21, navigation in a defined area: the limited-clearance category | [ASTM](https://store.astm.org/f3244-21.html) |
| ASTM F3588 | ASTM F3588-22, Standard Guide for Set of Objects used with A-UGVs: the pallet, cart and ladder objects | [ASTM](https://store.astm.org/f3588-22.html) |
| ASR A1.8 | ASR A1.8 Verkehrswege (BAuA): walkway widths, Table 2 | [BAuA](https://www.baua.de/DE/Angebote/Regelwerk/ASR/pdf/ASR-A1-8.pdf) |
| VDI 2710 | VDI 2710-5, acceptance specification for AGV systems | [VDI](https://www.vdi.de/en/home/vdi-standards/details/vdi-2710-blatt-5-acceptance-specification-for-automated-guided-vehicles-agvs) |
| EN 15620 | EN 15620, steel static storage systems: tolerances, deformations and clearances; the SEMA Code of Practice values via SEC Storage | [iTeh Standards](https://standards.iteh.ai/catalog/standards/cen/d6a00fe1-0d72-4dc1-a3fe-2c8d204c9eea/en-15620-2021), [SEC Storage](https://sec-group.co.uk/knowledge-hub/sec-storage-guide-to-pallet-information-for-racking-design/) |
| EUR/EPAL | EPAL Euro pallet, 1,200 x 800 x 144 mm | [EPAL datasheet](https://www.epal-pallets.org/eu-en/load-carriers/epal-euro-pallet) |
| EKX | Jungheinrich EKX 410 to 516 turret truck spec sheet: VNA working and transfer aisle widths | [spec sheet](https://www.fallsway.com/hubfs/jungheinrich-ii-ekx514-516k-516-spec-english.pdf) |
| Jungheinrich ETM/ETV | Jungheinrich ETV/ETM 2-series reach truck spec sheet: reach-truck aisle widths | [spec sheet](https://www.logisnextamericas.com/globalassets/migration-blocks/jungheinrich/product-listing/reach-trucks/etv-etm-210-216/jungheinrich-ii-etv-etm-214-216-spec-sheet-english.pdf) |
| Mecalux | Mecalux warehouse manual: reach-truck aisle widths and racking clearances | [reach trucks](https://www.mecalux.com/warehouse-manual/forklifts/reach-truck) |
| OSHA | OSHA Powered Industrial Trucks eTool: the driver's slow-down rule at intersections, corners and obstructed sightlines; posted plant speed limits | [pedestrian traffic](https://www.osha.gov/etools/powered-industrial-trucks/workplace/pedestrian-traffic), [traveling and maneuvering](https://www.osha.gov/etools/powered-industrial-trucks/operating-forklift/traveling-maneuvering) |
| MiR | MiR250 User Guide, map zones: speed zones capped by the planner's maximum allowed speed | [user guide, p.113](https://www.manualslib.com/manual/1941073/Mir-Mir250.html?page=113) |
| OTTO | OTTO Motors Fleet Manager traffic controls: drawn zones, speed limits, stop signs | [zone restrictions for AMRs](https://ottomotors.com/blog/ama-zone-restrictions-for-amrs/) |
| VDA 5050 | VDA 5050 version 3.0.0: `SPEED_LIMIT` zones and the edge `maximumSpeed`, both in m/s | [specification](https://github.com/VDA5050/VDA5050/blob/main/VDA5050_EN.md) |
| ELOKON | ELOshieldSPEED: vehicles braked to a stipulated speed on entering a defined zone, the original speed resumed on exit | [ELOshield](https://www.elokon.com/en-EN/intralogistics/eloshield-proximity-detection) |
| OMRON LD | OMRON LD-60/90 platform user's manual, motion limits: default translational deceleration 2.0 m/s^2 | [manual](https://files.omron.eu/downloads/latest/manual/en/i611_ld-60_90_90x_user_manual_users_manual_en.pdf) |

## Sources

Standards and regulations:

- ISO 3691-4:2023, Industrial trucks, driverless trucks and their systems:
  <https://www.iso.org/standard/83545.html>. The zone terms, the 0.3 m/s
  muted-detection cap and the clause 4.8.2 stop-before-contact wording are
  quoted from the TUV Rheinland whitepaper on the 2020 edition:
  <https://www.tuv.com/content-media-files/master-content/services/industrial-services/pdf/tuv-rheinland-automatic-guided-vehicles-whitepaper-en_neu.pdf>;
  the 0.5 m by 2.1 m clearance envelope and the 1.2 m/s threshold from the
  Sirris and GT Engineering summaries:
  <https://www.sirris.be/en/inspiration/how-guarantee-safe-operation-agv-and-amrs-systems-part-2-road-toward-safety>,
  <https://www.gt-engineering.it/en/insights/machinery-safety/norma-iso-3691-4-2020-gt-engineering/>
- EN 1525:1997, Safety of industrial trucks, driverless trucks and their systems
  (withdrawn, superseded by ISO 3691-4):
  <https://standards.iteh.ai/catalog/standards/cen/a65b5285-13b7-45dd-8a12-0fe541879ba9/en-1525-1997>.
  Cited for the cylinder test-piece lineage only; the geometry used here,
  including the flat plate, is the B56.5 description in the NIST document
  below. EN 1525's own two pieces and their force limits are quoted in
  NISTIR 8029: <https://nvlpubs.nist.gov/nistpubs/ir/2015/NIST.IR.8029.pdf>
- ISO 18646-2:2024, Service robots, navigation:
  <https://www.iso.org/standard/82643.html>
- ANSI/ITSDF B56.5 test pieces and placement grammar, via NIST:
  <https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=913625>
- ANSI/A3 R15.08-1-2020 (R2026), Industrial mobile robots:
  <https://webstore.ansi.org/standards/ria/ansiriar15082020>
- ASTM F3244-21 (navigation, defined area): <https://store.astm.org/f3244-21.html>
- ASTM F3470-20 (A-UGV capabilities): <https://store.astm.org/f3470-20.html>
- ASTM F3588-22 (set of objects used with A-UGVs): <https://store.astm.org/f3588-22.html>
- EN 15620:2021, steel static storage systems, tolerances, deformations and
  clearances: <https://standards.iteh.ai/catalog/standards/cen/d6a00fe1-0d72-4dc1-a3fe-2c8d204c9eea/en-15620-2021>;
  the SEMA Code of Practice clearance values as reproduced by SEC Storage:
  <https://sec-group.co.uk/knowledge-hub/sec-storage-guide-to-pallet-information-for-racking-design/>
- ASR A1.8 Verkehrswege (BAuA):
  <https://www.baua.de/DE/Angebote/Regelwerk/ASR/pdf/ASR-A1-8.pdf>
- OSHA Powered Industrial Trucks (Forklift) eTool, pedestrian traffic and
  traveling and maneuvering (29 CFR 1910.178(n)):
  <https://www.osha.gov/etools/powered-industrial-trucks/workplace/pedestrian-traffic>,
  <https://www.osha.gov/etools/powered-industrial-trucks/operating-forklift/traveling-maneuvering>
- VDA 5050 version 3.0.0, interface for the communication between AGVs
  and a master control (`SPEED_LIMIT` zones, edge `maximumSpeed`):
  <https://github.com/VDA5050/VDA5050/blob/main/VDA5050_EN.md>
- ANSI A326.3 tile DCOF: <https://webstore.ansi.org/standards/tca/ansia3262021>
- EPAL Euro pallet datasheet: <https://www.epal-pallets.org/eu-en/load-carriers/epal-euro-pallet>
- VDI 2198 type sheets for industrial trucks:
  <https://www.vdi.de/richtlinien/details/vdi-2198-type-sheets-for-industrial-trucks>
- VDI 2710-5 acceptance rules for AGV systems:
  <https://www.vdi.de/en/home/vdi-standards/details/vdi-2710-blatt-5-acceptance-specification-for-automated-guided-vehicles-agvs>
- NFPA 13 flue-space rules, as summarized by Risk Logic:
  <https://risklogic.com/flue-spaces-in-racks-nfpa-13-vs-fm-global-data-sheet-8-9>
- Concrete Society TR34 defined-movement floor classes, as summarized by
  FACE Consultants: <https://face-consultants.com/tr34-defined-movement-4th-edition/>

Manufacturer datasheets and planning guides:

- Jungheinrich EKX 410 to 516 spec sheet (VNA Ast values, transfer aisles):
  <https://www.fallsway.com/hubfs/jungheinrich-ii-ekx514-516k-516-spec-english.pdf>
- Jungheinrich ETV/ETM 2-series reach truck spec sheet (Ast aisle widths), via the North American distributor:
  <https://www.logisnextamericas.com/globalassets/migration-blocks/jungheinrich/product-listing/reach-trucks/etv-etm-210-216/jungheinrich-ii-etv-etm-214-216-spec-sheet-english.pdf>
- Toyota Material Handling aisle width guide:
  <https://toyota-forklifts.eu/guides/aisle-width-guide/>
- Mecalux reach trucks: <https://www.mecalux.com/warehouse-manual/forklifts/reach-truck>
- VNA trade band: STILL <https://www.still.co.uk/forklift-trucks/new-forklifts/very-narrow-aisle-trucks.html>,
  Cat Lift Trucks <https://www.catlifttruck.com/blog/very-narrow-aisle-vna-applications-everything-you-need-know>
- Counterbalance aisle guides:
  <https://www.toyotaforklift.com/resource-library/blog/warehousing-operations/calculating-forklift-aisle-width-minimums>,
  <https://www.conger.com/forklift-width/>,
  <https://www.bigrentz.com/blog/forklift-aisle-width-requirements-osha-standards-and-planning-guide>
- Racking catalogs and frame-depth guides: BITO
  <https://shop.bito.com/en-gb/p/paletten-komplettregale-800-kg-palettengewicht-unmontiert-p_13043/111033/586757>,
  Tufferman <https://www.tufferman.co.uk/products/3x-pallet-racking-bays-1100mm-deep-holds-euro-pallets-800w-x-1200d-mm-blue-orange>,
  OKE Storage <https://www.okestorage.com/pallet-racking-depth-guide/>,
  MMH Online <https://mmhonline.com/most-common-pallet-rack-upright-depth/>,
  Speedrack West row spacers <https://www.speedrackwest.com/resources/learn-warehouse-racking/pallet-racking-row-spacers-guide>,
  Unracking double-deep dimensions <https://www.unracking.com/news/double-deep-pallet-racking-dimensions-and-forklift-requirements.html>
- NYK Polka Plate (raised-pattern floor plate slip resistance):
  <https://www.nyk.co.jp/en/pdf/products/patterned/POLKA_PLATE_(English).pdf>
- MiR250 User Guide (en) 07/2020 v.1.2, map zones (speed zones, planner
  maximum allowed speed): <https://www.manualslib.com/manual/1941073/Mir-Mir250.html?page=113>
- OTTO Motors, zone restrictions for AMRs (Fleet Manager traffic controls):
  <https://ottomotors.com/blog/ama-zone-restrictions-for-amrs/>
- ELOKON ELOshield / ELOshieldSPEED zone speed reduction:
  <https://www.elokon.com/en-EN/intralogistics/eloshield-proximity-detection>
- OMRON LD-60/90 Platform User's Manual (I611), motion limits and
  emergency-stop deceleration floor:
  <https://files.omron.eu/downloads/latest/manual/en/i611_ld-60_90_90x_user_manual_users_manual_en.pdf>
- SICK, sizing the protective field of an industrial autonomous vehicle
  (stopping-distance composition):
  <https://www.sick.com/ch/en/the-perfect-size-of-the-protective-field-on-an-industrial-autonomous-vehicle/w/blog-size-protective-field-industrial-autonomous-vehicle>
- AGV Network, AGV safety guide (protective-field sizing, the 0.3 m/s
  limit where PL d cannot be achieved):
  <https://www.agvnetwork.com/automated-guided-vehicles-safety-systems>
- Nav2 Speed Filter configuration page and tutorial (documentation
  sources; the tutorial enables the filter on the global costmap and
  states that the plugin must never be enabled on both costmaps at once):
  <https://github.com/ros-navigation/docs.nav2.org/blob/master/docs/configuration_and_development/configuration_guide/core_servers/costmap_2d/costmap_filters/speed_filter.md>,
  <https://github.com/ros-navigation/docs.nav2.org/blob/master/docs/tutorials/general_tutorials/navigation2_with_speed_filter/navigation2_with_speed_filter.md>

Market data and layout practice:

- Savills European industrial and logistics market view (Grade-A eaves):
  <https://www.savills.co.uk/research_articles/229130/386469-0>
- Dock door geometry: <https://www.steelcobuildings.com/warehouse-loading-dock-design-layout-door-spacing-and-truck-court-planning/>
- Staging depth, older versus newer buildings:
  <https://www.precisionintegrators.com/blog-posts/staging-area-design-reducing-bottlenecks-at-receiving-and-shipping>
- Friction reference table (rubber on concrete):
  <https://www.teachengineering.org/content/nyu_/activities/nyu_heavy/nyu_heavy_activity1_coftable.pdf>
- Dry rubber-slider friction on ceramic tiles (Sudol et al., Materials 2021):
  <https://pmc.ncbi.nlm.nih.gov/articles/PMC8624764/>
- Sand-contamination pendulum friction on asphalt (Pan et al., Materials 2021):
  <https://pmc.ncbi.nlm.nih.gov/articles/PMC8509564/>
- Locked-wheel tire friction on serrated open steel grating (Zimmer, Texas
  Transportation Institute for FDOT, 2002):
  <https://fdotwww.blob.core.windows.net/sitefinity/docs/default-source/materials/pavement/research/reports/fcpe/2002_a-method-for-friction-testing-of-open-grated-steel-bridge-decks.pdf>

Evaluation literature:

- NIST, Development of Standard Test Methods for Unmanned and Manned
  Industrial Vehicles Used Near Humans (Bostelman, Norcross, Falco, Marvel,
  SPIE 2013): <https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=913625>
- NIST, Mobile Robot and Mobile Manipulator Research Towards ASTM Standards
  Development (Bostelman, Hong, Legowik, SPIE 2016; the F45.02 defined-area
  course): <https://pmc.ncbi.nlm.nih.gov/articles/PMC5497475/>
- BARN benchmark and challenge: <https://arxiv.org/abs/2008.13315>,
  <https://arxiv.org/abs/2208.10473>
- MRPB 1.0 metrics: <https://arxiv.org/abs/2011.00491>
- SPL and success rules (Anderson et al.): <https://arxiv.org/abs/1807.06757>
- Social-navigation evaluation guidelines, scenario taxonomy and scenario
  cards (Francis et al., ACM THRI 2025): <https://dl.acm.org/doi/10.1145/3700599>
- Sim-to-real predictivity and the sliding exploit (Kadian et al.):
  <https://arxiv.org/abs/1912.06321>
- Classical-stack transfer (Gervet et al., Science Robotics):
  <https://arxiv.org/abs/2212.00922>
- Bug classes catchable in simulation: Timperley et al., "Crashing
  Simulated Planes is Cheap", ICST 2018 (10 of 228 ArduPilot bugs needed
  hardware): <https://www.cs.cmu.edu/~clegoues/docs/timperley-icst18.pdf>;
  ROBUST, the 221-bug ROS dataset (no simulation-versus-hardware count of its
  own): <https://arxiv.org/abs/2404.03629>
- Statistical evaluation practice (Agarwal et al., Statistical Precipice):
  <https://arxiv.org/abs/2108.13264>
- Nav2 MPPI seed control: a feature request closed without action
  (<https://github.com/ros-navigation/navigation2/issues/4217>); the
  controller's noise generator default-constructs its random engine with no
  seed parameter
- PEGASUS method and scenario abstraction (Menzel, Bagschik, Maurer):
  <https://www.pegasusprojekt.de/en/pegasus-method>,
  <https://doi.org/10.1109/IVS.2018.8500406>
- CARLA leaderboard penalty evolution: <https://leaderboard.carla.org/>;
  nuPlan closed-loop score: <https://www.nuscenes.org/nuplan>
