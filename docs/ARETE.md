# Alpenglow Arête GT3

The Arête is the game's own GT3 car: the entry of the fictional Alpenglow Works. It copies no real car. Like the RB17 it is made by code when the game starts, from the modules in [src/world/cars/arete/](../src/world/cars/arete/). Its weight, power and aerodynamics are worked out from the design, and it runs without a balance of performance, as the 296 GT3 in the game does.

## The design

One line makes the car: the **ridge** (an *arête* is a sharp mountain ridge). It starts at the headlamp, goes over the front wheel, falls through the door, climbs over the rear wheel and ends at the corner of the tail. The rules that follow from it:

- **Planes that meet in creases.** The skin is taut between the ridge, the low crease and the roof rail. It turns within a few millimetres at a crease and nowhere else.
- **Openings end in a blunt point.** The front opening, the light panel and the slot in the bumper are the same shape.
- **Race parts grow out of the skin.** The louvres over the front wheels are scales pressed up out of the fender. The bonnet's outlet is one deep recess whose rear wall rolls out level with the skin. The roof inlet is cut in.
- **The tail stands on its tyres.** It narrows in plan, the deck dips between the haunches, and the lower corners are cut away behind the wheels.

The first body was too boxy and read as a 1980s car. The references for the present one were the newest cars of the class (Toyota GR GT3, Lamborghini Temerario GT3, Ferrari 296 GT3 Evo, Corvette Z06 GT3.R), the Toyota above all for how its race parts belong to the body.

| | |
| --- | --- |
| Layout | two seats, engine behind them, rear-wheel drive, no hybrid, no moving aero |
| Wheelbase | 2.700 m, axles at `s = -1.350` and `1.350` |
| Track, front / rear | 1.716 / 1.716 m |
| Width | 2.05 m, without mirrors |
| Height | 1.15 m at the roof |
| Weight | 1,245 kg with oil and water, 1,340 kg with driver and 15 kg of fuel |
| Engine | 5.0 l V8 without turbos, 467 kW (635 CV) at 8,500 rpm, 580 N m at 6,500 rpm |

## Which file makes what

All parts use the car frame `[s aft, w right, h up]`, in metres or, where a file says so, in millimetres.

| File | Contents |
| --- | --- |
| [arete.js](../src/world/cars/arete.js) | `buildAreteCar()`, which puts the car together for `tools/bake.mjs`; `ARETE_META` is in [coded.js](../src/world/cars/coded.js) |
| `form.js` | the form: the lines of nose, doors, tail, front face and canopy, and the sheets through them |
| `cuts.js` | cut lines on a sheet, and the panels between them |
| `body.js` | the panels of the skin and how their edges are rolled |
| `shell.js` | what fills the openings: front duct, bonnet recess, scales, roof inlet, lamps, side intakes |
| `aero.js` | splitter, floor, diffuser, dive planes, wing. `AERO` holds the numbers the wind tunnel varies, `STANCE` the ride height |
| `rear.js` | engine cover, light panel, bumper, exhausts, rain light |
| `wheels.js` | wheels, brakes, suspension links, wheel houses |
| `cabin.js`, `fittings.js` | the cabin; mirrors, wiper, fin, service points |

`tools/arete/dump.mjs` writes the mesh for Blender (`render.py`: clay and stripes). [test/arete.test.mjs](../test/arete.test.mjs) checks size, triangles, engine and that nothing inside comes through the skin.

## Weight

`node tools/arete/mass.mjs --table` lists the parts with their weight, place and size, plus 5 % for what a design gains by the time it races. The sum is 1,244 kg with oil and water. With the driver and 20 kg of fuel it is 1,344 kg, 43.9 % of it on the front wheels, its centre of gravity 0.415 m up. The parts' weights are estimates from published parts and cars of the class, not weighed.

## Engine

4,994 cc (102 × 76.4 mm). The torque follows from the mean effective pressure: 14.6 bar at 6,500 rpm and 13.2 bar at 8,500, what naturally aspirated racing engines of this kind reach (Porsche's 4.2 l flat six: 15.1 bar). At 9,000 rpm the pistons move at 22.9 m/s in the mean, as a Corvette Z06's do.

It has its own voice in [src/audio/kernel.js](../src/audio/kernel.js) (`ENGINES[80]`): the flat-plane firing order of the game's other V8, without a turbine between the valves and the air.

## Aerodynamics

`tools/arete/tunnel/` is a wind tunnel written for this car: a lattice-Boltzmann solver in Metal that runs on the Mac's graphics chip. `tools/arete/cfd.mjs` lays half the car on 10 million cells, 15 mm wide next to the skin, over a moving road with turning wheels, and with radiator, side coolers, wheel houses and engine bay open to the air. A run takes about three minutes.

```bash
zsh tools/arete/tunnel/build.sh /tmp/tunnel
```

```bash
node tools/arete/cfd.mjs /tmp/tunnel /tmp/run --settle 3 --average 3
```

`--look` only lays the car on the cells and says where a closed room leaks. Do that after every change of the skin and at every ride height: a gap one cell wide spoils the result. `--set '{"wing":{"angle":8}}'` varies a number of `AERO`.

What the tunnel decided:

| Change | Downforce ClA (m²) | On the front | Drag CdA (m²) |
| --- | --- | --- | --- |
| The shape as it is, wing at 5° | 2.62 | 44 % | 1.14 |
| The same, without the collar under the front louvres | 2.74 | 45 % | 1.16 |
| And before the last clean-up of the nose | 2.77 | 46 % | 1.15 |
| Wing at 2.5° | 2.30 | 58 % | 1.08 |
| Wing at 8° | 2.40 | 55 % | 1.09 |
| 18 mm strip on the wing's trailing edge instead of 10 mm | 2.44 | 52 % | 1.07 |
| The boxier body before it, wing at 5° | 3.17 | 45 % | 1.29 |

The first three rows are one shape but for small details, and differ by 5 %; the average moves by about 2 % between the halves of a run. The wing gives most at 5°; steeper, flatter or with a taller strip the car loses downforce, and its front share rises to 52 to 58 %. The tapered tail costs 13 % of the boxier one's downforce and saves 11 % of its drag. The splitter stays 60 mm above the road or higher; lower, its gap is too few cells for the solver.

### How far to trust it

The tunnel ranks shapes; its absolute numbers are rough. Two checks:

- **Ferrari 296 GT3**, the game's mesh of it: CdA 1.12 m² against a published 1.15 to 1.2, but ClA only 1.69 m² against a published 3.1 to 3.2. That mesh has a simplified floor, so how much of the gap is the mesh and how much the solver is not known.
- **Ahmed body** (`ahmed.mjs`): at 6 mm cells the drag coefficient comes out at 0.48 with a 25° rear slope and 0.40 with 35°, against about 0.285 and 0.26 in experiments. It gets the order of the two right and both far too high.

The Arête's downforce is therefore an estimate. It is more likely too low than too high, and it lies below the published figure of the 296.

It does not settle two things:

- **The front's share.** On cells of 12.5 mm the same shape gives ClA 2.79 and CdA 1.06, but 61 % of the downforce on the front instead of 44 %. The flow at the tail has two states, and small changes tip it from one to the other. The wing's three worse settings also show the front-heavy one, so part of that ranking may be the change of state rather than the wing.
- **Ride height.** 10 mm higher, the downforce falls by 14 % and the front's share rises to 59 %, which looks like the same change of state. With only the tail 10 mm higher the run failed (ClA 7.2, not a possible result). The game uses the class's figures (`rideSens`, `pitchSens`), which come from the published work on the 296.

## In the game

The values are in [src/sim/arete.js](../src/sim/arete.js), over those of the GT3 class. Tyres, brakes, springs and the driver's aids are the class's. The downforce and drag are the tunnel's, rounded up from 2.62 to 2.7 and from 1.14 to 1.15 m².

**Balance.** The front's share of the downforce is 44 %, its share of the weight, so the balance stays the same as the speed rises. The roll bars follow the usual set-up rule: the front takes 5 points more of the load transfer than its share of the weight. The class's 296 follows the same rule. Before, its stiffer front bar lifted the inside front wheel and it understeered. Both cars still slide the front first when the lock is wound on slowly, and turn in when the driver lifts off, about as much as the 499P does.

| Laps, the same AI driver alone at its best | Arête GT3 | 296 GT3 |
| --- | --- | --- |
| Spa | 2:13.7 | 2:14.1 |
| Nürburgring, 24-hour layout | 7:54.5 | 7:54.8 |
| Le Mans | 3:48.9 | 3:50.8 |
| Arvenne | 1:35.4 | 1:35.6 |

Both run without a balance of performance. The Arête is 25 kg lighter and has 35 CV more; the 296 has more downforce and 130 N m more torque.
