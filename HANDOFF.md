# Handoff, 2026-11-29

## State

**Game.** `Alpenglow.html` is the whole game in one file: a WebGPU racing game with four circuits. It is built, not edited in place: the source is plain ES modules in `src/`, bundled by `tools/build.mjs`. Edit `src/`, then `npm run build`; `npm test` runs the Node tests.
- The published artifact https://claude.ai/artifact/73TFK36s5VUpnMx1JkZsPM is built from the same source with `--single-player` (no Multiplayer, no embedded server) and its own car set (`--carassets`).
- Multiplayer: a Node race server (`server/`, `npm run serve`) runs network races for up to 20 drivers. `docs/MULTIPLAYER.md` covers hosting, the design and the known limits.

**Cars.** Two imported models, one per class, in `src/world/cars/`; the car format is documented in the header of `src/world/carslot.js`.
- Ferrari SF-26 (F1): still the simplified mesh. Its full-detail source is the same file as before, so a re-import would need a new importer path (the tool below was written for the 499P's FBX).
- Ferrari 499P (LMH): the full-detail MattDoesBlender FBX, written by `tools/import_car.py` (README, "Importing a car"). About 330,000 body triangles; the game builds its lower levels of detail from it at load.
  - Size: 5.01 × 2.005 m on a 3.10 m wheelbase, 0.3% from the FBX as authored, so its tracks and wheel radius equal the LMH physics.
  - Moving parts: the rear wing flap (1), the steering wheel (2), the left door with its inner panel (3) and gas strut (6, 7), the brake uprights (11, 15, 19, 24). The door turns on the model's own two hinge blocks, 74° up and forward; the strut stays on both mounts.
  - Cockpit textures come from the FBX's own files, with other makers' marks blurred.
  - **No livery.** The FBX has no painted skin. The paint is one plain colour until a mask is made and passed to the importer as `--livery`. The suspension arms do not move.

**Starts.** The Start setting (`startF1`, `startLM`) gives a standing start, a rolling start or a formation lap for either class. The race also runs a Le Mans start (`start: 'lemans'` in `src/sim/race.js`, see "LE MANS START" there):
- `car.board` is each driver's timetable, `race.boardStage(car)` the stage they are in, `race.doorOpen(car)` the door's position (the `door` rig channel).
- Not done: the drivers themselves (figure, race suit, helmet, the run and the climb in), a camera for the start (the chase camera sits inside the pit fence while the cars stand in echelon), the menu entry. When it goes in the menu it must show disabled for F1 and mixed fields, not be missing.

**Red Bull RB17.** The current build is `5f9fa9cc0d` (November 30, evening). The native silver car retains its 3.150 m wheelbase. Its top is one solved skin with three steep banks; the latest pass refits the headlamp, makes the leading edge tangent to the deck all round, and cuts the flat flow channel beside the engine cover into the rear bay. The original native checkpoint is `d79d34b`; `7e0ae26` and `4b406f1` are the two preceding wing shapes. [Generator](src/world/cars/rb17.js) · [Current findings and reproduction commands](src/world/cars/rb17/HANDOFF.md) · [Local photo comparisons](tools/rb17/out/visual-refit/index.html) · [Reference catalogue](tools/rb17/reference-2026.json)

## Decisions the user has made

- One version of the game in the repository; git history replaces checkpoint copies.
- The repository carries the imported SF-26 and 499P, credited in README.md, alongside the procedural RB17 and the Alpenglow Prototype.
- The 499P is the MattDoesBlender FBX (sculpted underfloor, full cockpit), not the derivative with the flat floor.
- The 499P's livery, and the driver figure with its suit and helmet, are being made separately; neither is in this branch.
- Textures and liveries: clean boundaries filled flat, no blur, no masks resampled from another asset; fine details of the real design (the thin secondary stripes) must survive.
- Moving parts follow the model's own hardware (hinges, struts) rather than being forced to match a photograph.
- Later, not now: choices at the Le Mans start (such as not doing up the belts) should affect the race.

## Open

- 499P livery mask; SF-26 at full detail.
- Drivers for the Le Mans start, then its camera and menu entry.
- Whether the LMH physics should take the real car's 3.15 m wheelbase: the model's axles are 3.09 m apart as authored, so the wheels would sit about 3 cm off their arches at each end.

## Running it

Serve the repository root (`python3 -m http.server 8642 --bind 127.0.0.1`) and open `http://localhost:8642/Alpenglow.html` in a browser with WebGPU. On localhost the page exposes developer hooks as `window.__ag` (see "developer hooks" in `src/main.js`).
