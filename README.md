# Alpenglow

A WebGPU racing game in one offline file, [Alpenglow.html](Alpenglow.html). Open it in current Chrome, Edge or Safari; for network play see [docs/MULTIPLAYER.md](docs/MULTIPLAYER.md).

## Playing

- **Circuits:** Val d'Arvenne, Sarthe, Spa-Francorchamps, and the Nürburgring (Nordschleife and 24h).
- **Cars:** Formula 1, Le Mans Hypercar (LMH), GT3 (the Ferrari 296 GT3 and the Alpenglow Arête GT3), the Red Bull RB17 track car, and the Alpenglow Prototype.
- **Garage and circuits:** every car in a lit studio, to turn and zoom, with the figures it is driven on; every circuit as a relief of its real outline and heights, with your best lap, the time of day and the weather. Both come from the title or a race's setup (`src/ui/browse.js`).
- **Starts:** standing, rolling, formation lap, or (for LMH fields) Le Mans start (greyed out for F1 and GT3 cars, and for mixed fields with either).
- **Season, "The Long Day":** six rounds that follow one day from first light to a full moon, against the same rivals, with points, a drivers' and a teams' table, and a grid set by qualifying (`src/game/season.js`).
- **Qualifying:** one flying lap alone before each round, in the dry and with no rewinds, against the rivals' laps. The grid is the laps, quickest first; set no lap and you start last (`src/game/qualifying.js`).
- **Rivals:** the nineteen other drivers each race to a style that stays theirs: late brakers, hard chargers, metronomes, rain masters, tyre whisperers, one-lap specialists, defenders, shadows and wild cards. It shows in how they attack and defend, how they go in the rain, how long their tyres last and where they qualify, and the engineer has a word about each when they are near (`src/game/rivals.js`).
- **Time trial:** one car and a flying lap, four medals set by the rivals' own pace in that car (Bronze to Alpenglow), and your best lap kept with its trace so the delta runs from the first metre (`src/game/trial.js`).
- **Race length:** sprint, standard or long, or **Last light**: ten minutes into the dusk, where the leader's lap after the time is up is the last (`src/sim/race.js` `duration`).
- **Driver's card:** starts, wins, clean races, best laps per circuit and car, and a licence that climbs from Valley to Alpenglow (`src/game/profile.js`). A race engineer calls the weather coming, the state of the tyres, the gaps and each lap on the radio (`src/game/engineer.js`).
- **Tyres:** one set for the race, chosen before the start: Soft, Medium or Hard, Intermediates for a damp track, Wets for standing water. Each tyre has its own temperature, tread and dirt; the rivals choose theirs by the race's length, their pace and the forecast, and slow as their set goes off. The engineer picks yours unless you do (`src/sim/compound.js`).
- **Driving model:** realistic starting aids, torque-based traction control, automatic hybrid deploy (F1: 100 kW continuous from 5.5 MJ plus push-to-pass), and one AI model across all classes. The GT3 car runs at its homologated power and weight, with no balance of performance, no hybrid and fixed wings; `src/sim/params.js` says which of its figures are published, which come from a study and which are estimates.

### Graphics

Open **Settings → Graphics**. Auto aims for 60 fps by default. Set **Auto target** to 90, 120 or Display for a faster screen. The target guides detail and resolution while the game runs uncapped. Fixed presets ignore it. Enable **FPS counter** for the in-race frame rate and scene resolution below the lap timer. **FSR** works at native resolution and reconstructs detail when Auto lowers the render scale. The [performance notes](docs/PERFORMANCE.md) explain what changes and how to compare two builds with the same race and camera.

## Working on it

Plain ES modules in `src/` bundled by `tools/build.mjs` into committed `Alpenglow.html` (Node.js 22+, zero runtime dependencies, Playwright for browser checks). Binary assets (car and driver meshes, LiDAR terrain, survey data, RB17 control nets) live in `src/assets/` and are read with `assetBytes(name)` (`src/core/assets.js`); the build embeds each one once as printable base-85 text and deflates only the code. The procedural RB17 and its LODs are built in a Web Worker at boot (`src/world/cars/rb17worker.js`), from the same packed code the page runs.

```sh
npm run build    # src/ -> Alpenglow.html
npm run check    # fails if Alpenglow.html is out of date
npm test         # node --test suite in test/
node tools/lenscheck.mjs    # Chrome checks for lens water, cockpit masks and road impacts
node tools/glasscheck.mjs   # GPU wiper and water checks in Chrome
node tools/spraycheck.mjs   # GPU spray continuity check in Chrome
node tools/menucheck.mjs    # hover, layout, loading progress, pause and resume
node tools/graphicsbench.mjs Alpenglow.html --levels=high --view=chase
node tools/graphicsbench.mjs Alpenglow.html --levels=high --view=grid --dry --work
npm run serve    # race server on http://localhost:8642
```

CI runs `check` and `test` on pushes to `main` and pull requests. On localhost, developer hooks attach to `window.__ag` (`src/devhooks.js`).

### Layout & tools

| Folder | Contents |
| --- | --- |
| `src/sim/`, `src/core/`, `src/audio/` | Physics, tyres, aids, hybrid, AI, race control, math/binary/sun, procedural WebAudio |
| `src/world/`, `src/assets/` | Circuits, track/terrain, trackside, cars, Le Mans drivers; their binary assets |
| `src/render/`, `src/gpu/` | WebGPU renderer and device helpers, including [lighting and water simulation](docs/LIGHTING.md), [rendering checks](docs/RENDER_AUDIT.md) and [performance checks](docs/PERFORMANCE.md) |
| `src/game/`, `src/ui/` | Flow, cameras, input, menus, HUD |
| `src/net/`, `server/` | Multiplayer client, Node race server, macOS LaunchAgent (`server/macos/install.sh`) |
| `test/`, `tools/`, `docs/` | `node --test` suite, build/benches/importers, [Architecture](docs/ARCHITECTURE.md), [Multiplayer](docs/MULTIPLAYER.md) & [RB17](docs/RB17.md) guides |

Each tool documents its flags at the top of the file:
- **Build & dev:** `build.mjs`; `devserver.mjs` (local server + `/__save` -> `shots/`); `smoke.mjs` (Playwright browser race); `screens.mjs` (trackside sheets of the surveyed circuits, software WebGPU); `outlines.mjs` (writes the circuits' outlines after a change to a track).
- **Sim benches (no browser):** `headless.mjs` (timed hash + `--lap` AI times); `aidbench.mjs` & `gripbench.mjs` (using `skidpad.mjs`).
- **Multiplayer:** `bots.mjs` (AI clients); `netlag.mjs` (remote lag/stutter bench).
- [Circuit reconstruction](tools/reconstruction/README.md) covers raw survey inputs, geometry, pit roads, materials, tests and the four `*_circuit.bin` assets.
- [RB17 tools](docs/RB17.md) live in `tools/rb17/`. Model importers include `import_car.py`, `import_fbx.py`, `import_gt3.py` (shape only: `liveryfit.mjs` compares the paint drawn in code with the original's) and `import_driver.mjs`; `tailor_driver.mjs` cuts and drapes the drivers' overall.

## Credits

Circuit surveys use SPW (Wallonia), IGN (France), © GeoBasis-DE / LVermGeoRP 2026 [Daten bearbeitet] and © OpenStreetMap contributors. See the [source products, licences and onboard references](tools/reconstruction/README.md#references).

Imported models were rigged, re-shaded, and stripped of third-party marks (also listed in **Settings › Credits**):
- **2026 Ferrari SF-26:** Dave Love ([@Tyler_Dave](https://sketchfab.com/Tyler_Dave)), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ([source](https://sketchfab.com/3d-models/2026-ferrari-sf-26-e5ca6cecdc42449283f4bed27360f2a7)) -> `src/world/cars/ferrari_sf26.js`.
- **Ferrari 499P:** [MattDoesBlender](https://sketchfab.com/MattDoesBlender), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) ([source](https://sketchfab.com/3d-models/499p-e0fc76e9baa444768f0b2bd10ca30baf)) -> `src/world/cars/ferrari_499p.js` (same licence).
- **Ferrari 296 GT3:** [MattDoesBlender](https://sketchfab.com/MattDoesBlender), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), non-commercial ([source](https://sketchfab.com/3d-models/ferrari-296-gt3-20-lives-nd-verstappencom-1fe4983aa1e648f39436d09e6af9ec23)) -> `src/world/cars/ferrari_296gt3.js` and `src/assets/ferrari_296gt3.bin` (same licence). Only the shape is the model's: its textures, logos and sponsors are left out, and the materials and paint are drawn in code (`src/render/carlivery.js`).
- **Alpenglow Arête GT3:** an original design, procedural (`src/world/cars/arete/`; see [docs/ARETE.md](docs/ARETE.md)).
- **Red Bull RB17:** procedural (`src/world/cars/rb17/`; see [docs/RB17.md](docs/RB17.md)).
- **Drivers:** the body under the overall is [MakeHuman](https://github.com/makehumancommunity/makehuman)'s base, rig and morphs ([CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)); overall, gloves' cuffs, boots, helmet, head restraint and harness are procedural (`src/world/people/`).
- **GT3 aerodynamics:** downforce and drag from M. Uderzo and E. Ugolini, [Ferrari 296 GT3 aerodynamic characterization through 3D scanning and CFD simulations](https://hdl.handle.net/10589/234326), Politecnico di Milano, 2025.
- **Fonts:** Archivo, bundled under OFL (`src/ui/fonts/OFL.txt`).
