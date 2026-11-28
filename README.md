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

Every car uses the placeholder model from `buildStandInCar()` in `src/world/carslot.js`. A real model replaces it with `setCarModel()` before the game boots; `node tools/build.mjs --carassets <file>` builds with a `world/carassets.js` kept outside this repository.

`assets/rb17/` is the RB17 study (Python and Blender), which will supply that model. Its own `README.md` covers the build.

Multiplayer: the game file carries its own race server: Multiplayer › Host a race gives the one command to run (Node.js only). `npm run serve` starts it from the repository; `docs/MULTIPLAYER.md` covers hosting on a LAN, over Tailscale and on a Mac.
