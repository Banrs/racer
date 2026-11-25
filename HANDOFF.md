# Handoff, 2026-11-25

The next step is to plan the RB17 work with the user. Nothing below is agreed method; the user decides the approach.

## State

**Game.** `Alpenglow.html` is the whole game in one file: a WebGPU racing game with four circuits. Its code is a module registry inside the file (`__m["world/carslot.js"]`, `__m["ui/ui.js"]`, …), edited in place; there is no build step.
- Every car is the placeholder from `buildStandInCar()` in `world/carslot.js`. The car-slot contract is documented in that module's header comment. A model replaces the placeholder with `setCarModel()` before the game boots.
- Settings → "Onboard HUD" (on by default) switches the T-cam and cockpit graphics: the broadcast tag and instrument strip, the cockpit read-outs and the steering-wheel display.
- The published artifact https://claude.ai/artifact/73TFK36s5VUpnMx1JkZsPM (version 11) is this same file.

**RB17.** `assets/rb17/` is a procedural Python/Blender study: a bicubic NURBS master with editable subdivision cages, built into a four-wheel GLB. It is at revision r05 (commit `cb40af7`, "r05b-secondary-final"), with the old Codex-era agent instructions removed in `818d077`.
- It builds and passes its checks: 0 tyre clearance hits, 403,728 triangles and 238,244 vertices against the adapter's 500,000 / 250,000 budget, 5.128 × 2.032 × 1.090 m.
- It is not in the game yet. `model/pack_alpenglow.py` turns the GLB into `rb17-alpenglow.js`, `model/check_alpenglow.mjs` verifies it, and `assets/rb17/model/README.md` ("Alpenglow handoff") describes the install call. The adapter was written against game revision `1795413046-5420`. Since then the car slot has only gained optional fields (cockpit and T-cam eye points, the wheel display, shift lights, material zones 9 and up), so rerun the check against the current `Alpenglow.html` before integrating.
- `assets/rb17/README.md` and `model/README.md` date from the Codex baseline. Their commands work; they mention Blender 4.3, but 5.3 is what was used.

## Decisions the user has made

- r05 is the baseline. Revisions r06–r16 were discarded: in the user's judgement none improved on r05.
- Any photo of the 2026 final-design RB17 may be used as a reference, not only the Top Gear studio set.
- The game keeps the placeholder car until the RB17 is ready. No third-party or copyrighted car models go in the repository.
- One version of the game in the repository; git history replaces checkpoint copies.
- The earlier behavioural rules (accuracy targets, review gates, process instructions) were removed on purpose.

## Why r06–r16 stalled (context, not rules)

- Each revision fitted the model's outer silhouette to the photos and nudged control points to close the gap. On this car the likeness is mostly inside the outline: the sidepod lip and undercut, the fender crests, the nose blade, the duct rims. Silhouette numbers improved while the car still looked wrong.
- Features were traced one at a time, often seeded from the model's own projection, so traces could lock onto the model's error or onto a reflection.
- Edits moved one control at a time; the coupled sections rippled into lumps and cage self-intersections. In places the built paint was 40–74 mm away from the master surface, so master edits did not reach the visible car.
- Passing was judged by the agent against tolerances near the camera uncertainty, on downscaled images.

## A proposal from the last session (discuss, not agreed)

1. Collect more 2026 RB17 photos with varied lighting (studio set, Goodwood, press, video frames). A real edge stays on the same 3D line across photos; a highlight moves with the lights.
2. Before editing the model, build a 3D network of the car's feature lines (fender crests, sidepod lip and undercut, nose blade, bonnet and duct rims, canopy frame, panel gaps, arch lips, wing edges). Trace each line by machine on full-resolution crops, triangulate it from two or more photos, and check it against a photo not used to build it.
3. The user reviews the network drawn over each photo before any geometry changes.
4. Fit the r05 master to the network in one least-squares solve over all section controls, with a smoothness term. Outlines enter as tangency constraints.
5. Cut openings and details from the network's rim lines. Review each step as a side-by-side render from the matched camera.

Optional: a learned surface-normal estimate from the photos, compared with the model's rendered normals, to flag concave-versus-convex errors such as the sidepod undercut.

## Open questions for the user

- Which approach: the proposal above, a variant, or something else?
- Which photos to gather, and whether they stay out of git like the current `references/`.
- How the user wants to review progress, and what "ready for the game" means.
- Tyre package. r05 has 350 / 380 mm tyres, Ø696 / 710 mm, no camber. In the discarded work the user supplied 31/71-18 front and 34/73-18 rear slicks and camber of about −3.5° front and −1.5° rear. Confirm before changing `model/package.py`.
- Whether anything from the discarded work comes back. The camera survey (cameras solved from 91 marks on the studio plates) and a least-squares section fitter existed only in r06–r16; they are not in git. Copies are on the user's Mac only.

## Setup

From `assets/rb17/`, with Blender 5.3, Node 22 or later, and Python 3 with NumPy (Pillow, SciPy and rhino3dm for the photo and Rhino tools):

```sh
npm ci
blender -b --python-exit-code 1 -P model/build.py -- --output output
python3 model/verify.py output/rb17.glb output/model-report.json
python3 model/pack_alpenglow.py output/rb17.glb output/rb17-alpenglow.js
node model/check_alpenglow.mjs output/rb17-alpenglow.js output/rb17.glb > output/abi.json
python3 tools/fetch_references.py    # Top Gear studio plates and two daylight photos into references/
```

`output/`, `references/`, `revisions/`, `node_modules/` and `.py313/` are not in git. The build takes a few seconds.

To run the game, serve the repository root (`python3 -m http.server 8642 --bind 127.0.0.1`) and open `http://localhost:8642/Alpenglow.html` in a browser with WebGPU.
