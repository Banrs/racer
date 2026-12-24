# Handoff: real-density rain, cloud ripple, ground and tyre particles (2026-12-09)

> A dated note, kept for its evidence. Some functions and numbers in it have changed since: [ARCHITECTURE.md](ARCHITECTURE.md) and the code are current.

## Done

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

## Verified since
- **Night** (floodlights, rain-light glow in the spray), **closed cockpit** (RB17: no drops inside the canopy), **legacy TAA**, **storm at 50 mm/h** and **Ultra** (4.3M candidates a frame, 75 per cent of the cap, no validation errors).

## Fixed: "cloud ripple" (it was the rain, not the clouds)
- **Cause:** the streak beading. Every drop of 0.7 mm and up was modulated 35 per cent along its streak by its lowest shape mode, at one depth for all. At speed about a hundred streaks overlap each sky pixel, and their beads, at nearly the same spacing in the image, summed into a regular grating (an FFT peak at 11-14 px, 57 times the mean). It showed when `d_full` grew (more near streaks), which is why it tracked the fill feedback.
- **Fix (`rain.js` streak):** beading now only past 1 mm across (smaller drops are round and damp within a few cycles), up to 10 per cent, at a random amount per drop (Beard & Kubesh: a few per cent of axis ratio).
- **Also:** the fill feedback is gentler (gain 0.2, floor 0.2), which ends the 0.21-0.42 swings. Emission is now a 2D indirect dispatch (rows of 65535 workgroups), so Ultra no longer truncates cells at 4.19M candidates. `MAX_CELLS` is 131072.

## Done: ground and tyre particles (`game.js _effects`, `particles.js`)
- **Smoke:**
  - It comes from the sliding power `|F| v_slip`, past the peak of grip, through a tread surface temperature.
  - That temperature is a slow band heat plus a contact-patch flash: `2 q sqrt(t/pi)/e`, where t is the time each bit of tread spends in the patch.
  - So a lock smokes within milliseconds, a drift builds, and a tyre at the limit through a corner never smokes.
  - It is 1.2e-4 m^2 of cross-section per joule, and none when wet.
- **Ground:**
  - Debris and dust come from the power the tyre spends in the ground. In gravel that is the plough plus the slip; on turf it is the slip plus a fifth of the rolling loss, since rolling only flattens grass.
  - Each stone or clod parcel stands for many (`E_STONE/4`). Under a pixel it covers that many times a single stone's share.
- **Throw:** debris leaves along the tread tangent at `v + wR` from a few degrees past the bottom of the wheel, and a quarter is ploughed aside.
- **Puffs:**
  - Smoke and dust carry physical cross-sections like the spray. The opacity floors are gone, and so is the old fog, which gained material as it grew.
  - They spread by the wake's turbulence, and dust settles.
  - Their phase is blended 40 per cent isotropic to stand for multiple scattering.

## Housekeeping
- **Standing authorisation:** the user allows commit and push of rain and weather work to GitHub main once it is judged photoreal and physically correct. The remote is named `github`, not `origin`.
- **Bundler rules:** LF line endings, and single-line `import { … } from '…';`.
- **The dev page serves the built `Alpenglow.html`:** run `npm run build` before testing.
- **Captures:** set `renderer.post.tweak.rateUp/rateDown = 500` so exposure settles at once.
