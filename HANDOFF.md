# Handoff, 2026-12-01

## State

**Game.** [Alpenglow.html](Alpenglow.html) is the whole game in one file: a WebGPU racing game with four circuits (Val d'Arvenne, Sarthe, Spa, Nürburgring). It is built, not edited in place: plain ES modules in `src/` (currently 118 modules) are bundled by [tools/build.mjs](tools/build.mjs). Edit `src/`, run `npm run build` (`npm run check` verifies freshness), and run `npm test` (43/43 Node tests passing across 7 test files including `physics.test.mjs`).
- Unified fastest-slick spec across both classes (no Race/Qualifying `setup` split).
- **F1 2030 (`f1`):** calibrated 700 kg / 3.40 m wheelbase / 2.1 L turbo V8 (`F1_2030` in [src/sim/params.js](src/sim/params.js)), `100 + 100 kW` MGU-K split (`Shift` / `A` Push-to-Pass), and FIA Straight Mode zones across all 5 circuits (`F` / `D-pad ↑` toggle; `Backspace` / `R3` hotlap flashback). See [docs/F1-2030.md](docs/F1-2030.md).
- **RB17 / LMH (`lmh`):** real `v²` closed-wheel aero (`ClA 7.65` / `CdA 1.24`, L/D `6.17`, `CdALow 0.94`), asymmetric low-drag hysteresis on straights, and RB17 cockpit glazing `interiorCut` fix in [src/render/cars.js](src/render/cars.js).
- **Per-class Driving Aids:** separate `f1` and `lmh` tuning tables (`aidsConfig` in [src/sim/aids.js](src/sim/aids.js)) and independent `assistsByClass` storage in [src/ui/settings.js](src/ui/settings.js).
- A single-player web build uses the same source with `--single-player` (no Multiplayer, no embedded server) and an optional `--carassets <file>` catalogue.
- Multiplayer: the Node race server (`server/`, `npm run serve`) runs network races for up to 20 drivers. See [docs/MULTIPLAYER.md](docs/MULTIPLAYER.md).

**Cars.** Registered in [src/world/carassets.js](src/world/carassets.js); the `CarModel` format is documented in [src/world/carslot.js](src/world/carslot.js):
- **Ferrari SF-26 (F1, [src/world/cars/ferrari_sf26.js](src/world/cars/ferrari_sf26.js)):** simplified geometry. Re-importing at full detail requires an F1 importer path (`tools/import_car.py` targets the 499P's Assetto Corsa scene).
- **Ferrari 499P (LMH, [src/world/cars/ferrari_499p.js](src/world/cars/ferrari_499p.js)):** full-detail MattDoesBlender FBX built via [tools/import_car.py](tools/import_car.py) (~330k body triangles; 5.01 × 2.005 m on a 3.10 m wheelbase, 0.3% from the FBX as authored). Articulated rear wing flap (part 1), steering wheel (2), left door with inner panel (3) and gas strut (6, 7), and brake uprights (11, 15, 19, 24). Cockpit textures come from the FBX with other makers' marks blurred; paint is one plain colour until a `--livery` mask is authored, and suspension arms are static.
- **Red Bull RB17 (Track hypercar, PR #5, [src/world/cars/rb17.js](src/world/cars/rb17.js)):** procedural pure-JavaScript NURBS, trimmed B-spline, and analytic CAD generator on a 3.150 m wheelbase across 19 modules in `src/world/cars/rb17/`, with active aero flaps, steering, per-corner upright/wishbone suspension articulations, headlamp covers, canopy glazing, and weather-reactive rear safety light (~60% complete: exterior unfinished, interior/rigging not done). See [docs/RB17.md](docs/RB17.md) for the module map, coordinate frame, rig channels, and active `tools/rb17/` verification commands.
- **Alpenglow Prototype ([src/world/carslot.js](src/world/carslot.js)):** procedural stand-in built by `prototypeCar()` / `buildStandInCar()`.

**Starts and drivers.** All four start modes (`standing`, `rolling`, `formation`, `lemans`) are implemented end-to-end:
- Menu selection (`startLM` in [src/ui/settings.js](src/ui/settings.js) and [src/ui/ui.js](src/ui/ui.js)) enables the Le Mans start for LMH fields and displays it disabled for F1 and mixed fields.
- 20 animated drivers (`src/world/people/`: MakeHuman CC0 body in `driverbody.js`, VTX Austrian GP 2018 helmet in `helmetdata.js`, per-driver stature/build in `profiles.js`, 2-bone IK and sprint/boarding choreography in `rig.js` + `rigmath.js`) stand across the track, sprint on lights out (human WASD + `E` door interaction with jump-start DSQ in [src/sim/race.js](src/sim/race.js)), open and shut the 499P door (`door` rig channel), and pull away.
- The Le Mans start camera (`CarCamera` in [src/game/camera.js](src/game/camera.js)) supports `chase` and `eye` views (`C` toggle, free mouse pan) during boarding and blends smoothly into the driving camera.

## Decisions the user has made

- One version of the game in the repository; git history replaces checkpoint copies.
- The repository carries the imported SF-26 and 499P (credited in [README.md](README.md)) alongside the procedural RB17 and Alpenglow Prototype.
- The 499P is the MattDoesBlender FBX (sculpted underfloor, full cockpit), not the derivative with the flat floor.
- Textures and liveries: clean boundaries filled flat, no blur, no masks resampled from another asset; fine details of the real design (thin secondary stripes) must survive.
- Moving parts follow the model's own hardware (hinges, struts) rather than being forced to match a photograph.
- Later, not now: choices at the Le Mans start (such as not fastening belts) should affect the race.

## Open

- 499P livery mask (`--livery` input for `tools/import_car.py`).
- Ferrari SF-26 at full detail.
- Future Le Mans start choices (e.g. belt/cockpit prep) affecting race behaviour.
- Whether LMH physics should adopt the real 499P's 3.15 m wheelbase instead of 3.10 m: the model's axles are 3.09 m apart as authored, so 3.15 m would shift the wheels ~3 cm off their arches at each end.

## Running it

Serve the repository root (`python3 -m http.server 8642 --bind 127.0.0.1`) or run `npm run serve`, and open `http://localhost:8642/Alpenglow.html` in a browser with WebGPU. On localhost the page exposes `window.__ag` developer hooks (defined in [src/devhooks.js](src/devhooks.js), installed by [src/main.js](src/main.js)).
