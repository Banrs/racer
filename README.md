# Alpenglow

A WebGPU racing game with four circuits (Val d'Arvenne, Sarthe, Spa, Nürburgring). The source is plain ES modules in `src/`; `tools/build.mjs` bundles them into `Alpenglow.html`, a single file that runs with no server. The built file is committed, so after editing `src/` rebuild it:

```sh
npm run build        # src/ -> Alpenglow.html
npm run check        # fails if Alpenglow.html is stale
```

Open `Alpenglow.html` in a browser with WebGPU, or serve the folder:

```sh
python3 -m http.server 8642 --bind 127.0.0.1   # then open http://localhost:8642/Alpenglow.html
```

`node tools/headless.mjs [circuit]` runs a race without a browser (the simulation in `src/sim/` and `src/world/track.js` never touches the DOM or GPU).

The car catalogue includes two imported Ferraris, the original Alpenglow Prototype and the native procedural Red Bull RB17. The catalogue lives in `src/world/carassets.js`. `node tools/build.mjs --carassets <file>` builds with an alternative catalogue.

Car models, each modified for Alpenglow with rigging, procedural materials and liveries, and simplified geometry:

- **2026 Ferrari SF-26** by Dave Love (Sketchfab [@Tyler_Dave](https://sketchfab.com/Tyler_Dave)), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): [model](https://sketchfab.com/3d-models/2026-ferrari-sf-26-e5ca6cecdc42449283f4bed27360f2a7)
- **499P** by [MattDoesBlender](https://sketchfab.com/MattDoesBlender), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/): [model](https://sketchfab.com/3d-models/499p-e0fc76e9baa444768f0b2bd10ca30baf). The modified model in `src/world/cars/ferrari_499p.js` is shared under the same licence.

The game's Settings › Credits page lists them too.

The **Red Bull RB17** is generated in JavaScript and selectable in the game. The silver final-design studio photographs establish its shape. The earlier Blender studies and source photographs are archived in `assets/rb17/`. [Current RB17 handoff](HANDOFF.md) · [Native generator](src/world/cars/rb17.js)

Multiplayer: the game file carries its own race server: Multiplayer › Host a race gives the one command to run (Node.js only). `npm run serve` starts it from the repository; `docs/MULTIPLAYER.md` covers hosting on a LAN, over Tailscale and on a Mac.
