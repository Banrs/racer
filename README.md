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

The cars are imported models in `src/world/cars/`, listed in `src/world/carassets.js`, plus the original Alpenglow Prototype, built in code (`buildStandInCar()` in `src/world/carslot.js`, whose header documents the car format: zones, rigged parts, anchors). `node tools/build.mjs --carassets <file>` builds with a different `world/carassets.js`.

Each model is modified for Alpenglow (rigging, procedural materials, other makers' marks removed):

- **2026 Ferrari SF-26** by Dave Love (Sketchfab [@Tyler_Dave](https://sketchfab.com/Tyler_Dave)), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): [model](https://sketchfab.com/3d-models/2026-ferrari-sf-26-e5ca6cecdc42449283f4bed27360f2a7). Simplified geometry.
- **499P** by [MattDoesBlender](https://sketchfab.com/MattDoesBlender), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/): [model](https://sketchfab.com/3d-models/499p-e0fc76e9baa444768f0b2bd10ca30baf). Full detail, with the cockpit and a left door that opens. Its livery is not made yet: the paint is one plain colour. The modified model in `src/world/cars/ferrari_499p.js` is shared under the same licence.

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

`assets/rb17/` is the RB17 study (Python and Blender), which will supply that model. Its own `README.md` covers the build.

## Starts

The Start setting offers a standing start, a rolling start and a formation lap for both classes. The race also has a Le Mans start for LMH fields (`start: 'lemans'`: cars in echelon by the pit wall, each held until its driver's timetable runs out, the 499P's door opening and shutting on it). It is not in the menu yet, because the drivers are not drawn.

## Multiplayer

The game file carries its own race server: Multiplayer › Host a race gives the one command to run (Node.js only). `npm run serve` starts it from the repository; `docs/MULTIPLAYER.md` covers hosting on a LAN, over Tailscale and on a Mac.
