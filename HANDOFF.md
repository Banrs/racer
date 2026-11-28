# Handoff, 2026-11-26

The next step is to plan the RB17 work with the user.

## State

**Game.** `Alpenglow.html` is the whole game in one file: a WebGPU racing game with five circuits. It is built, not edited in place: the source is plain ES modules in `src/` (moved into this repository on 2026-11-28, unbundled from the built file), bundled by `tools/build.mjs` into the module registry the file contains (`__m["world/carslot.js"]`, `__m["ui/ui.js"]`, …). Edit `src/` and run `npm run build`.
- Every car here is the placeholder from `buildStandInCar()` in `world/carslot.js`, listed as "Alpenglow Prototype". The car-slot contract is documented in that module's header comment. A model installed with `setCarModel()` before the game boots takes the prototype's place.
- The published artifact https://claude.ai/artifact/73TFK36s5VUpnMx1JkZsPM is built from the same source with `--single-player` (no Multiplayer, no embedded server).
- Multiplayer (2026-11-28, PR #3): a Node race server (`server/`, `npm run serve`) runs network races for up to 20 drivers; each driver's browser simulates its own car. `docs/MULTIPLAYER.md` covers hosting (LAN with mkcert, Tailscale, a Mac login agent), the design and the known limits. `npm test` and CI (`.github/workflows/ci.yml`, with a headless-browser smoke test) cover it; solo play is unchanged (headless pose hashes match the earlier build).
- Settings → "Onboard HUD" (on by default) switches the T-cam and cockpit graphics: the broadcast tag and instrument strip, the cockpit read-outs and the steering-wheel display.

**RB17.** `assets/rb17/` is a procedural Python/Blender study: a bicubic NURBS master with editable subdivision cages, built into a four-wheel GLB. It is at revision r05 (commit `cb40af7`, "r05b-secondary-final"), with the old Codex-era agent instructions removed in `818d077`.
- It builds and passes its checks: 0 tyre clearance hits, 403,728 triangles and 238,244 vertices against the adapter's 500,000 / 250,000 budget, 5.128 × 2.032 × 1.090 m.
- It is not in the game yet. `model/pack_alpenglow.py` turns the GLB into `rb17-alpenglow.js`, `model/check_alpenglow.mjs` verifies it, and `assets/rb17/model/README.md` ("Installing in the game") covers the install call. The adapter was written against game revision `1795413046-5420`. Since then the car slot has only gained optional fields (cockpit and T-cam eye points, the wheel display, shift lights, material zones 9 and up), so rerun the check against the current `Alpenglow.html` before integrating.
- `assets/rb17/model/README.md` lists the source files and commands. The old render, photo-comparison and web-inspection tools were removed; the studio camera in `model/studio.py` is a fixed front three-quarter view.

## Decisions the user has made

- r05 is the baseline. Revisions r06–r16 were discarded: in the user's judgement none improved on r05.
- Any photo of the 2026 final-design RB17 may be used as a reference, not only the Top Gear studio set.
- The repository carries two imported car models, one per class: the Ferrari SF-26 (F1, CC BY 4.0) and the Ferrari 499P (LMH, CC BY-SA 4.0), in `src/world/cars/`, credited in README.md. Other models stay out of the repository (the claude.ai artifact is built with its own set through `--carassets`). The RB17 study will add its own model.
- One version of the game in the repository; git history replaces checkpoint copies.
- The earlier behavioural rules (accuracy targets, review gates, process instructions) were removed on purpose.

## Open questions for the user

- Which approach to take for the RB17 shape.
- Which photos to gather, and whether they stay out of git like the current `references/`.
- How the user wants to review progress, and what "ready for the game" means.
- Tyre package. r05 has 350 / 380 mm tyres, Ø696 / 710 mm, no camber. In the discarded work the user supplied 31/71-18 front and 34/73-18 rear slicks and camber of about −3.5° front and −1.5° rear. Confirm before changing `model/package.py`.
- Whether anything from the discarded work comes back. The camera survey (cameras solved from 91 marks on the studio plates) and a least-squares section fitter existed only in r06–r16; they are not in git.

## Setup

From `assets/rb17/`, with Blender 5.3, Node 22 or later, and Python 3 with NumPy (rhino3dm for `master_surface.py`):

```sh
npm ci
blender -b --python-exit-code 1 -P model/build.py -- --output output
python3 model/verify.py output/rb17.glb output/model-report.json
python3 model/pack_alpenglow.py output/rb17.glb output/rb17-alpenglow.js
node model/check_alpenglow.mjs output/rb17-alpenglow.js output/rb17.glb > output/abi.json
```

`output/`, `references/`, `revisions/`, `node_modules/` and `.py313/` are not in git. The build takes a few seconds.

To run the game, serve the repository root (`python3 -m http.server 8642 --bind 127.0.0.1`) and open `http://localhost:8642/Alpenglow.html` in a browser with WebGPU.
