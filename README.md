# Alpenglow

A WebGPU racing game in one offline file, [Alpenglow.html](Alpenglow.html). Open it in current Chrome, Edge or Safari; for network play see [docs/MULTIPLAYER.md](docs/MULTIPLAYER.md).

## Playing

- **Circuits:** Val d'Arvenne, Sarthe, Spa-Francorchamps, and the Nürburgring (Nordschleife and 24h).
- **Cars:** Formula 1, Le Mans Hypercar (LMH), GT3 (the Ferrari 296 GT3 and the Alpenglow Arête GT3), and the Red Bull RB17 track car.
- **Garage and circuits:** every car in a lit studio, to turn and zoom, with the figures it is driven on; every circuit as a relief of its real outline and heights, with your best lap, the time of day and the weather. Both come from the title or a race's setup (`src/ui/browse.js`).
- **Starts:** standing, rolling, formation lap, or (for LMH fields) Le Mans start (greyed out for F1 and GT3 cars, and for mixed fields with either).
- **Season, "The Long Day":** six rounds that follow one day from first light to a full moon, against the same rivals, with points, a drivers' and a teams' table, and a grid set by qualifying (`src/game/season.js`).
- **Qualifying:** one flying lap alone before each round, in the dry and with no rewinds, against the rivals' laps. The grid is the laps, quickest first; set no lap and you start last (`src/game/qualifying.js`).
- **Rivals:** the nineteen other drivers each race to a style that stays theirs: late brakers, hard chargers, metronomes, rain masters, tyre whisperers, one-lap specialists, defenders, shadows and wild cards. It shows in how they attack and defend, how they go in the rain, how long their tyres last and where they qualify, and the engineer has a word about each when they are near (`src/game/rivals.js`).
- **Time trial:** one car and a flying lap, four medals set by the rivals' own pace in that car (Bronze to Alpenglow), and your best lap kept with its trace so the delta runs from the first metre (`src/game/trial.js`).
- **Race length:** sprint, standard or long, or **Last light**: ten minutes into the dusk, where the leader's lap after the time is up is the last (`src/sim/race.js` `duration`).
- **Driver's card:** starts, wins, clean races, best laps per circuit and car, and a licence that climbs from Valley to Alpenglow (`src/game/profile.js`). A race engineer calls the weather coming, the state of the tyres, the gaps and each lap on the radio (`src/game/engineer.js`).
- **Tyres:** one set for the race, chosen before the start: Soft, Medium or Hard, Intermediates for a damp track, Wets for standing water. Each tyre has its own temperature, tread and dirt; the rivals choose theirs by the race's length, their pace and the forecast, and slow as their set goes off. The engineer picks yours unless you do (`src/sim/compound.js`).
- **Driving model:** realistic starting aids, torque-based traction control, automatic hybrid deploy (F1: 100 kW continuous from 5.5 MJ plus push-to-pass), and one AI model across all classes. The Ferrari 499P runs without Balance of Performance: the race car's own body, tyres and class minimum weight, its V6 without the power cap (900 cv, as in the F80) and its electric front axle at any speed; what is not published is rounded up a little (`src/sim/params.js` `LMH`). The GT3 car runs at its homologated power and weight, with no balance of performance, no hybrid and fixed wings; `src/sim/params.js` says which of its figures are published, which come from a study and which are estimates.

### Cockpit instruments

Cycle cameras with **C**. In the cockpit, press **M** or **D-pad up** to switch between the race and brake pages. The four temperature readings follow the corners of the car, front pair above rear pair.

- In the **296 GT3**, **EST L** shows estimated litres used this stint. The qualifying page hides speed and fuel. The separate timer shows distance to the line, then compares elapsed time and speed with a reference lap at the same point. The rear display shows closing speeds and warns of a predicted pass with a red arrow.
- In the **499P**, the small panel beside the rear video lights up for race control messages. **SOC** is battery charge. **REF MJ LEFT** counts positive work at the driveshafts against the 896 MJ Le Mans 2025 reference. Braking can charge the battery. **MJ OVER REF** shows any excess without cutting power.

The [instrument notes](docs/ARCHITECTURE.md#cockpit-instruments) cover the controls, sensor models and reference materials. Fuel, pressure and energy readouts are estimates. They leave the car setup and race rules unchanged.

### Graphics

Open **Settings → Graphics**. Auto aims for 60 fps by default. Set **Auto target** to 90, 120 or Display for a faster screen. The target guides detail and resolution while the game runs uncapped. Fixed presets ignore it. Enable **FPS counter** for the in-race frame rate and scene resolution below the lap timer. **FSR** works at native resolution and reconstructs detail when Auto lowers the render scale. The [performance notes](docs/PERFORMANCE.md) explain what changes and how to compare two builds with the same race and camera.

## Working on it

The source uses plain ES modules and Node.js 22 or later. The committed `Alpenglow.html` runs offline with no runtime dependencies. `tools/build.mjs` compresses the code and embeds each required runtime asset from `src/assets/` once.

`tools/bake.mjs` generates the procedural models and reads the scans from `tools/cars/`. It packages each model with the detail levels built by meshoptimizer. The RB17 control nets live with the generator and stay out of the game bundle. Only models with changed inputs need rebuilding. Playwright supports the browser checks.

```sh
npm ci           # development tools for rebuilding and testing
npm run build    # stale models -> src/assets/, src/ -> Alpenglow.html
npm run check    # fails if a baked model or Alpenglow.html is out of date
npm test         # node --test suite in test/
npm run serve    # race server on http://localhost:8642
```

CI runs `check` and `test` on pushes to `main` and pull requests. On localhost, developer hooks attach to `window.__ag` (`src/devhooks.js`).

### Layout & tools

| Folder | Contents |
| --- | --- |
| `src/sim/`, `src/core/`, `src/audio/` | Physics, tyres, aids, hybrid, AI, race control, math/binary/sun, procedural WebAudio |
| `src/world/`, `src/assets/` | Circuits, track/terrain, trackside, cars, Le Mans drivers; their binary assets |
| `src/render/`, `src/gpu/` | WebGPU renderer and device helpers, including [lighting and water simulation](docs/LIGHTING.md) and [performance checks](docs/PERFORMANCE.md) |
| `src/game/`, `src/ui/` | Flow, cameras, input, menus, HUD |
| `src/net/`, `server/` | Multiplayer client, Node race server, macOS LaunchAgent (`server/macos/install.sh`) |
| `test/`, `tools/`, `docs/` | `node --test` suite, build/benches/importers, [Architecture](docs/ARCHITECTURE.md), [Multiplayer](docs/MULTIPLAYER.md) & [RB17](docs/RB17.md) guides |

[tools/README.md](tools/README.md) lists the tools and says how the shipped data was made. [Circuit reconstruction](tools/reconstruction/README.md) covers the surveyed circuits.

## Credits

Circuit surveys use SPW (Wallonia), IGN (France), © GeoBasis-DE / LVermGeoRP 2026 [Daten bearbeitet] and © OpenStreetMap contributors. See the [source products, licences and onboard references](tools/reconstruction/README.md#references).

Imported models were rigged, re-shaded, and stripped of third-party marks (also listed in **Settings › Credits**):
- **2026 Ferrari SF-26:** Dave Love ([@Tyler_Dave](https://sketchfab.com/Tyler_Dave)), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ([source](https://sketchfab.com/3d-models/2026-ferrari-sf-26-e5ca6cecdc42449283f4bed27360f2a7)) -> `src/world/cars/ferrari_sf26.js`.
- **Ferrari 499P:** [MattDoesBlender](https://sketchfab.com/MattDoesBlender), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) ([source](https://sketchfab.com/3d-models/499p-e0fc76e9baa444768f0b2bd10ca30baf)) -> `src/world/cars/ferrari_499p.js` (same licence).
- **Ferrari 296 GT3:** [MattDoesBlender](https://sketchfab.com/MattDoesBlender), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), non-commercial ([source](https://sketchfab.com/3d-models/ferrari-296-gt3-20-lives-nd-verstappencom-1fe4983aa1e648f39436d09e6af9ec23)) -> `src/world/cars/ferrari_296gt3.js` and `tools/cars/ferrari_296gt3.bin`, baked into `src/assets/ferrari_296gt3.bin` (same licence). Only the shape is the model's: its textures, logos and sponsors are left out, and the materials and paint are drawn in code (`src/render/carlivery.js`).
- **Alpenglow Arête GT3:** an original design, procedural (`src/world/cars/arete/`; see [docs/ARETE.md](docs/ARETE.md)).
- **Red Bull RB17:** procedural (`src/world/cars/rb17/`; see [docs/RB17.md](docs/RB17.md)).
- **Drivers:** the body under the overall is [MakeHuman](https://github.com/makehumancommunity/makehuman)'s base, rig and morphs ([CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)); overall, gloves' cuffs, boots, helmet, head restraint and harness are procedural (`src/world/people/`).
- **GT3 aerodynamics:** downforce and drag from M. Uderzo and E. Ugolini, [Ferrari 296 GT3 aerodynamic characterization through 3D scanning and CFD simulations](https://hdl.handle.net/10589/234326), Politecnico di Milano, 2025.
- **Surfaces:** asphalt, concrete, rock, turf, gravel, bark, leaf litter, snow, soil, steel and wood are procedural, painted by the GPU at load (`src/render/materials.js`).
- **Fonts:** Archivo, bundled under OFL (`src/ui/fonts/OFL.txt`).
