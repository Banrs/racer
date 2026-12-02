# Alpenglow

A WebGPU racing game with four circuits (Val d'Arvenne, Sarthe, Spa, Nürburgring). The source is plain ES modules in `src/`; `tools/build.mjs` bundles them (together with offline Archivo fonts and the embedded race server) into `Alpenglow.html`, a single self-contained standalone HTML file that runs with no server and no network access.

Building, checking, testing, and serving have **zero build or runtime npm dependencies** — plain Node.js >= 22 runs everything directly without `npm ci` (`playwright` is an optional devDependency used only for the manual browser smoke test `tools/smoke.mjs`). Because `Alpenglow.html` is committed, rebuild it after editing `src/`:

```sh
npm run build        # src/ -> Alpenglow.html (or: node tools/build.mjs)
npm run check        # semantic check: fails if Alpenglow.html is stale
npm test             # Node test suite (test/*.test.mjs)
npm run serve        # starts the race server on http://localhost:8642
```

Open `Alpenglow.html` in a browser with WebGPU, or serve the repository root:

```sh
python3 -m http.server 8642 --bind 127.0.0.1   # then open http://localhost:8642/Alpenglow.html
```

`node tools/headless.mjs [circuit]` runs a race without a browser (the simulation in `src/sim/` and `src/world/track/track.js` never touches the DOM or GPU).

See [HANDOFF.md](HANDOFF.md) for current project status and open items, and [docs/MULTIPLAYER.md](docs/MULTIPLAYER.md) and [docs/RB17.md](docs/RB17.md) for subsystem documentation.

## Repository layout

- `src/` — Browser ES modules (`tools/build.mjs` bundles modules from `src/main.js` into `Alpenglow.html`):
  - `src/main.js`, `src/index.html`, `src/devhooks.js` (`window.__ag` dev, capture and GPU profiling hooks)
  - `src/core/`, `src/gpu/`, `src/audio/`, `src/net/`, `src/sim/`, `src/game/`
  - `src/render/` (WebGPU pipeline, including `cars.js` and `carlod.js` for CPU LOD decimation)
  - `src/ui/` (`ui.js`, `settings.js`, `menu.js`, `minimap.js`, `onboard.js`, `styles.js`, and offline Archivo latin/latin-ext fonts in `fonts/`)
  - `src/world/` (`carassets.js`, `carslot.js`, `geom.js`, plus `terrain/`, `track/`, `trackside/`, `vegetation/`, `circuits/`, `cars/`, and `people/` with `rig.js` + `rigmath.js`)
- `server/` — Node.js multiplayer race server (`main.mjs`, `room.mjs`, `server.mjs`, `standalone.mjs`, `ws.mjs`, `macos/install.sh`)
- `tools/` — Build, headless sim, multiplayer test tools (`bots.mjs`, `netlag.mjs`, `smoke.mjs`), asset importers (`import_car.py`, `import_fbx.py`, `import_driver.mjs`, `import_helmet.py`), and `tools/rb17/`
- `test/` — `node --test` suite (`car-lod.test.mjs`, `driver.test.mjs`, `meshindices.test.mjs`, `net.test.mjs`, `packing.test.mjs`, `race.test.mjs`, `rb17-lights.test.mjs`, `render-polish.test.mjs`, `server.test.mjs`, `start.test.mjs`)
- `docs/` — [Multiplayer guide](docs/MULTIPLAYER.md) and [Red Bull RB17 guide](docs/RB17.md)

## Cars and credits

Alpenglow is moving in a **procedural-first** direction — generating cars directly in pure JavaScript (starting with the Red Bull RB17 and Alpenglow Prototype). The two imported Ferraris (499P and SF-26) are temporary in the catalogue until replaced by procedural models. `src/world/carassets.js` registers the catalogue; `prototypeCar()` (backed by `buildStandInCar()`) in `src/world/carslot.js` builds the prototype, and the `carslot.js` header documents the `CarModel` format. `node tools/build.mjs --carassets <file>` builds with an alternative catalogue.

Each imported model is modified for Alpenglow (rigging, procedural materials, other makers' marks removed):

- **2026 Ferrari SF-26** by Dave Love (Sketchfab [@Tyler_Dave](https://sketchfab.com/Tyler_Dave)), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): [model](https://sketchfab.com/3d-models/2026-ferrari-sf-26-e5ca6cecdc42449283f4bed27360f2a7). Simplified geometry in [src/world/cars/ferrari_sf26.js](src/world/cars/ferrari_sf26.js).
- **499P** by [MattDoesBlender](https://sketchfab.com/MattDoesBlender), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/): [model](https://sketchfab.com/3d-models/499p-e0fc76e9baa444768f0b2bd10ca30baf). Full detail, with cockpit and a left door that opens. Its livery mask is not made yet: the paint is one plain colour. The modified model in [src/world/cars/ferrari_499p.js](src/world/cars/ferrari_499p.js) is shared under the same licence.
- **Red Bull RB17** — generated procedurally in pure JavaScript on a 3.150 m wheelbase from the silver final-design studio references (~60% complete: exterior unfinished, interior/rigging not done). See [docs/RB17.md](docs/RB17.md) and [src/world/cars/rb17.js](src/world/cars/rb17.js).
- **Racing drivers** (`src/world/people/driverbody.js`) built via `tools/import_driver.mjs` from [MakeHuman](https://github.com/makehumancommunity/makehuman) base mesh, default rig, weights and male athletic morph targets (MakeHuman Team, [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)), dressed in an FIA 8856-2018 racing suit, gloves, boots and balaclava with per-driver stature and build variation (`src/world/people/profiles.js`).
- **F1 Helmet Austrian GP 2018** by VTX (Sketchfab [@VTX_car](https://sketchfab.com/VTX_car)), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): [model](https://sketchfab.com/3d-models/f1-helmet-austrian-gp-2018-4c655f55a60a4600a21a90f47edae638). Imported via `tools/import_helmet.py` into `src/world/people/helmetdata.js` with exact authored topology preserved, floating brow strip and sponsor overlays removed, and parts mapped to Alpenglow zones.

The game's Settings › Credits page lists them too.

### Importing a car

`tools/import_car.py` writes a car file from an FBX (it was written for the 499P's scene; its header lists what it expects). It needs Python 3 with numpy, scipy and Pillow, and Blender 4 or newer:

```sh
python tools/import_car.py <car.fbx> <textures dir> <existing car .js> <out .js> \
       --blender <blender executable> --wheelbase 3.10 [--livery mask.png] [--preview sheet.png] [--open 1]
```

- The existing car file supplies the names, credits, cameras and livery colours.
- `--wheelbase` sets the size. 3.10 m is what the LMH physics uses, and 0.3% from the 499P as authored.
- `--livery` is the livery mask: an RGBA image, one channel per livery colour, laid out on the FBX's own paint texture coordinates. Without it the paint is plain.
- `--preview` renders a sheet of views without the game; `--open 1` draws it with the door open.

## Starts

The Start setting (`startF1` for Formula 1 / mixed fields, `startLM` for Le Mans Hypercar fields) offers a standing start, a rolling start, a formation lap, and a Le Mans start for LMH fields (`start: 'lemans'`: cars in echelon along the pit wall, 20 animated drivers sprinting across the track, opening and closing the 499P doors, climbing into their cockpits, and pulling away).

## Multiplayer

`Alpenglow.html` carries its own race server: Multiplayer › Host a race gives the one command to run (Node.js 22+ only). `npm run serve` starts it from the repository; [docs/MULTIPLAYER.md](docs/MULTIPLAYER.md) covers hosting on a LAN, over Tailscale and on a Mac, plus the wire protocol and testing tools.
