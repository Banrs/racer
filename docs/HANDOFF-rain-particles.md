# Handoff: real-density rain, cloud ripple, ground and tyre particles (2026-12-09)

## Done (committed locally on main, not pushed)

**The rain is now at real drop density near the camera** (`src/render/rain.js`, rewritten).
- **Generated every frame, only in view.** Drops are no longer simulated in boxes around the camera; they come from a stateless field each frame.
  - Six size classes, 0.5 to 6 mm. Each falls at its own Gunn-Kinzer terminal velocity and drifts with the wind.
  - Each class's drops are fixed points in a frame that moves at that velocity, cut into 2 m cells.
  - A cell holds the Marshall-Palmer count of its class. Each drop is placed by a `pcg4d` hash of the cell and the drop's index.
- **Real density near the camera.**
  - Out to `d_full`, every real drop of 0.5 mm and up is drawn. Beyond it, a share of `(d_full/d)^4` is drawn with gain `sqrt(1/share)`.
  - `d_full` is chosen each frame to fill 75% of the tier's cap: low 150k, medium 400k, high 800k, ultra 1.5M.
  - The planned count is corrected by a read-back of how much of the view really holds drops (`fill`, about 0.45).
  - At 10 mm/h on High this draws every drop within about 8.5 m, 600k in all.
- **Compute passes** (`FIELD` shader): `fieldReset`, `cells` (frustum test per candidate cell), `scan` (one-workgroup prefix sum), `emitDrops` (indirect: binary-search the cell, cull, light, append), `clampDraw`.
- **Culled drops:** those under the ground, under roofs (`rainOcc`), and in a car's rain shadow. The shadow test is a backward ray from the drop through the car box: the clear wedge behind a car at speed.
- **Wake deflection:** drops are deflected by the airflow field in proportion to their inertia.
- **Drawn after the upscaler.** `Rain.drawPost` runs through the `post.onAfterAA` hook, after FSR and motion blur and before the lens water.
  - It draws at display resolution, unjittered, with a manual depth test against render-resolution depth.
  - Under the legacy TAA setting it still draws with the transparents (`Rain.draw`, reactive mask).
  - The reason: FSR was averaging the streaks over its history, and making rain reactive would have switched accumulation off over the whole screen.
- **Two physics fixes in the streak model:**
  - The eye's pupil now follows adaptation luminance (Moon & Spencer). It was a fixed 8 mm, about 2.7 mm on an overcast day. Near drops had been blurred about 3 times too much.
  - The exposure is the game camera's shutter times the frame time (`renderer.shutter` 0.5, so 1/120 s at 60 fps). It was the eye's 1/40 s, which double-counts the blur the eye adds on top of the display's frame rate.
- **Splashes:** a separate 16k-drop sim box (`SIM`) still lands drops for splashes. Its drops are not drawn.
- **Cost** at 1080p on High: field 0.13 ms plus post draw 0.79 ms, standing on the grid.
- **Verified:** standing on the grid (fine slanted streaks over the car, road and stands) and chase and T-cam at 270-280 km/h (no hyperdrive). 107/107 tests pass.

## Not yet verified (do before pushing)
- **Night**, under floodlights and headlamps. `rainLight` moved into the field pass and the pupil now opens at night.
- **Closed cockpit** with glass (Le Mans car) and the **legacy TAA** path (`Rain.draw`).
- Rain at **50 mm/h** (storm), and on **Ultra**: `fill` feedback and cap overflow.

## Open: "cloud ripple" (user: "cloud ripple sucks")
- **The artifact:** diagonal fine stripes over the sky only, cut off sharply by mountains and trees. They build up over a few dozen frames of fast camera motion (T-cam and chase at 200+ km/h). There are none in paused captures, and the rain is not involved (A/B with rain off).
- **Suspect:** the screen-cloud temporal resolve, `src/render/clouds.js`, the `resolve` entry around line 982.
  - Medium quality traces a quarter of the pixels each frame (`QUALITY.medium` trace step 2, `BAYER2`). Non-new pixels keep reprojected history at `w = 0`, resampled with Catmull-Rom (`histCR`) and clamped each frame.
  - The stripe period is about one trace pixel.
  - Under slow sky motion (under 2 px a frame) `panBoost` does not shorten the history (`maxN` up to 64), so the error accumulates.
- **Next experiments:**
  1. Force trace step 1, i.e. `QUALITY[mode][3] = 1`, and see whether the stripes go. Check which cloud mode the session is on first (`renderer.clouds.mode`).
  2. Bilinear instead of `histCR` for history.
  3. Give non-new pixels a small weight toward the bilinearly upsampled trace when the camera moves.
- **Repro:** `devRace(7, 1, 'rain', true)`, then set `game.race.player.aiActive = true` (the start procedure clears it), `sim(12)`, `game.camera.mode = 3` (T-cam). Tick 60 frames, then `film(...)` and crop the sky.

## Not started: ground and tyre particles (user: "grass, sand, lockup etc look fake and artificially induced")
Emitters are in `src/game/game.js` around lines 660-745; the particle kinds are in `src/render/particles.js`. Reading the code turned up these likely causes:
- **Opacity floors.**
  - Tyre smoke: `op = min(0.45, 0.11 + qSmoke*2.2)` in `media()`.
  - Dust: `0.10 + q*0.52`.
  - Every puff is at least 10-11 per cent opaque, however little rubber or soil there is.
  - The far source does the same: `0.03 + tot*0.25`.
- **Puff counts per frame, not per second:** `2 + ceil(k*lod)` puffs every frame. So the density depends on frame rate.
- **Random debris velocities:** stones, cuttings and clods (`emit` case 6) leave in a random cone: `e.v*(0.25..0.55) + rt*±2.5 + up*(1.5..6)`.
  - Their speed is not tied to the tyre's tangential velocity or its slip.
  - Their rate is `(5|6)*sp` per second whether the tyre is rolling or sliding. A rolling tyre on grass throws little; a sliding or spinning one digs.
- **Lockup smoke switches on as a step:** `slip > 1.3` gates it, and the frictional power `mu*Fz*v_slip` does not set it.
- **Hot-smoke buoyancy:** 1.35 m/s, which may be too much.
- **Volume resolution:** puffs render into the froxel volume (`fx-splat`), half the volumetric grid's resolution. They may read blobby at close range.
- **Start** by capturing a car on grass, in gravel, and locking up (dry) to see what looks wrong before changing any physics.

## Housekeeping
- **Standing authorisation:** the user allows commit and push of rain and weather work to GitHub main once it is judged photoreal and physically correct. The remote is named `github`, not `origin`.
- **Bundler rules:** LF line endings, and single-line `import { … } from '…';`.
- **The dev page serves the built `Alpenglow.html`:** run `npm run build` before testing.
- **Captures:** set `renderer.post.tweak.rateUp/rateDown = 500` so exposure settles at once.
