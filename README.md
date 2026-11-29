# Alpenglow

A WebGPU racing game with four circuits (Val d'Arvenne, Sarthe, Spa, Nürburgring). The source is plain ES modules in `src/`; `tools/build.mjs` bundles them into `Alpenglow.html`, a single file that runs with no server. The built file is committed, so after editing `src/` rebuild it:

```sh
npm run build        # src/ -> Alpenglow.html
npm run check        # fails if Alpenglow.html is stale
npm test             # the race, start and network tests (Node only)
```

Open `Alpenglow.html` in a browser with WebGPU, or serve the folder:

```sh
python3 -m http.server 8642 --bind 127.0.0.1   # then open http://localhost:8642/Alpenglow.html
```

`node tools/headless.mjs [circuit]` runs a race without a browser (the simulation in `src/sim/` and `src/world/track.js` never touches the DOM or GPU).

`HANDOFF.md` records where the work stands and what is open.

## Cars

The car catalogue includes two imported Ferraris, the original Alpenglow Prototype and the native Red Bull RB17. `src/world/carassets.js` registers the cars. `buildStandInCar()` in `src/world/carslot.js` builds the prototype and the header documents the car format. `node tools/build.mjs --carassets <file>` builds with an alternative catalogue.

Each model is modified for Alpenglow (rigging, procedural materials, other makers' marks removed):

- **2026 Ferrari SF-26** by Dave Love (Sketchfab [@Tyler_Dave](https://sketchfab.com/Tyler_Dave)), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): [model](https://sketchfab.com/3d-models/2026-ferrari-sf-26-e5ca6cecdc42449283f4bed27360f2a7). Simplified geometry.
- **499P** by [MattDoesBlender](https://sketchfab.com/MattDoesBlender), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/): [model](https://sketchfab.com/3d-models/499p-e0fc76e9baa444768f0b2bd10ca30baf). Full detail, with the cockpit and a left door that opens. Its livery is not made yet: the paint is one plain colour. The modified model in `src/world/cars/ferrari_499p.js` is shared under the same licence.
- **Racing drivers** (`src/world/people/driverbody.js`) built via `tools/import_driver.mjs` from [MakeHuman](https://github.com/makehumancommunity/makehuman) base mesh, default rig, weights and male athletic morph targets (MakeHuman Team, [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)), dressed in an FIA 8856-2018 racing suit, gloves, boots and balaclava with per-driver stature and build variation (`src/world/people/profiles.js`).
- **F1 Helmet Austrian GP 2018** by VTX (Sketchfab [@VTX_car](https://sketchfab.com/VTX_car)), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): [model](https://sketchfab.com/3d-models/f1-helmet-austrian-gp-2018-4c655f55a60a4600a21a90f47edae638). Imported via `tools/import_helmet.py` into `src/world/people/helmetdata.js` with exact authored topology preserved, floating brow strip and sponsor overlays removed, and parts mapped to Alpenglow zones.

The game's Settings › Credits page lists them too.

The game generates the **Red Bull RB17** in JavaScript from the silver final-design studio references. The section handoff records the measurements and photographic review for checkpoint `85484da70a`. [RB17 handoff](src/world/cars/rb17/HANDOFF.md) · [Native generator](src/world/cars/rb17.js)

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

The Start setting offers a standing start, a rolling start, a formation lap, and a Le Mans start for LMH fields (`start: 'lemans'`: cars in echelon by the pit wall, 20 animated drivers sprinting across the track, climbing into their cockpits as the 499P doors swing open and shut, and pulling away).

## Multiplayer

The game file carries its own race server: Multiplayer › Host a race gives the one command to run (Node.js only). `npm run serve` starts it from the repository; `docs/MULTIPLAYER.md` covers hosting on a LAN, over Tailscale and on a Mac.
