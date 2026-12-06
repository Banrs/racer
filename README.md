# Alpenglow

A racing game for the browser, built on WebGPU. The whole game is one file, [Alpenglow.html](Alpenglow.html), which runs offline with no install.

## Playing

Open `Alpenglow.html` in a browser with WebGPU (current Chrome, Edge or Safari). To race with friends, see [docs/MULTIPLAYER.md](docs/MULTIPLAYER.md).

**Circuits:** Val d'Arvenne, Sarthe, Spa-Francorchamps, and the Nürburgring as both the Nordschleife and the 24h layout.

**Cars:** two classes, Formula 1 and Le Mans Hypercar (LMH), plus the Red Bull RB17 track car.

**Starts:** standing, rolling, a formation lap, or, for LMH fields, a Le Mans start. In a Le Mans start the drivers sprint across the track and climb into cars parked along the pit wall. The option shows greyed out for F1 and mixed fields.

**Driving model:**
- Driving aids start from realistic values.
- Traction control works on torque.
- Hybrid energy is deployed automatically.
- The F1 car follows the regulation model: 100 kW always available from a 5.5 MJ store, plus push-to-pass.
- One AI model drives both classes across a wide range of difficulties.

## Working on it

The source is plain JavaScript modules in `src/`. `tools/build.mjs` bundles them into `Alpenglow.html`, which is committed, so rebuild after every change to `src/`. Everything runs on Node.js 22 or later; the game and server have no package dependencies (the browser smoke test needs Playwright, below).

```sh
npm run build    # src/ -> Alpenglow.html
npm run check    # fails if Alpenglow.html is out of date
npm test         # the test suite in test/
npm run serve    # the race server, on http://localhost:8642
```

CI runs `check` and `test` on pushes to `main` and on pull requests. On localhost the page exposes developer hooks as `window.__ag` (see `src/devhooks.js`).

### Where things are

| Folder | What it holds |
| --- | --- |
| `src/sim/` | Physics, tyres, driving aids, hybrid energy, AI and race control. No browser needed. |
| `src/world/` | Circuits, track and terrain building, trackside, cars and the people at the Le Mans start |
| `src/render/` | The WebGPU renderer |
| `src/game/`, `src/ui/` | Game flow, cameras, input, menus and HUD |
| `src/net/`, `server/` | Multiplayer client and the Node race server |
| `test/` | `node --test` suite |
| `tools/` | Build, benches and importers (below) |
| `docs/` | [Multiplayer](docs/MULTIPLAYER.md) and [RB17 model](docs/RB17.md) guides |

### Tools

Each tool explains its options in its first lines.

- **Build and smoke test:** `build.mjs`; `smoke.mjs` (browser race, needs Playwright).
- **Simulation benches, no browser:**
  - `headless.mjs`: a timed race with a repeatability hash.
  - `ailap.mjs`: AI lap times.
  - `aidbench.mjs` and `gripbench.mjs`: driving-aid behaviour, run on the flat test pad in `skidpad.mjs`.
- **Multiplayer:** `bots.mjs` (AI network drivers); `netlag.mjs` (measures remote-car lag).
- **Importers:**
  - `import_car.py` and `import_fbx.py`: FBX cars, using Blender.
  - `import_driver.mjs`: the driver body.
  - `import_helmet.py`: the helmet.
  - `pack_spa_profile.mjs`: the Spa track survey.
- **RB17 model checks:** in `tools/rb17/` (see [docs/RB17.md](docs/RB17.md)).

## Credits

The imported models were changed for Alpenglow: rigged, given procedural materials, and stripped of other makers' marks. The game's Settings › Credits page lists them as well.

- **2026 Ferrari SF-26** by Dave Love ([@Tyler_Dave](https://sketchfab.com/Tyler_Dave)), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): [source model](https://sketchfab.com/3d-models/2026-ferrari-sf-26-e5ca6cecdc42449283f4bed27360f2a7). Simplified geometry in `src/world/cars/ferrari_sf26.js`.
- **Ferrari 499P** by [MattDoesBlender](https://sketchfab.com/MattDoesBlender), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/): [source model](https://sketchfab.com/3d-models/499p-e0fc76e9baa444768f0b2bd10ca30baf). Full detail, with an opening door. It is painted one plain colour. The modified model, `src/world/cars/ferrari_499p.js`, is shared under the same licence.
- **Red Bull RB17:** generated in code (`src/world/cars/rb17/`), about 60 % complete. See [docs/RB17.md](docs/RB17.md).
- **Drivers:** built from the [MakeHuman](https://github.com/makehumancommunity/makehuman) base mesh, rig and morph targets (MakeHuman Team, [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)). They are dressed in FIA-standard race suits, and each driver has their own height and build.
- **F1 Helmet Austrian GP 2018** by VTX ([@VTX_car](https://sketchfab.com/VTX_car)), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): [source model](https://sketchfab.com/3d-models/f1-helmet-austrian-gp-2018-4c655f55a60a4600a21a90f47edae638).
- **Fonts:** Archivo, bundled for offline use.
