# Procedural Red Bull RB17: handoff

**Branch**: `model/rb17-solo-r57` (local `rb17-solo-r57`).
**Goal**: a pure-JavaScript generator under `src\world\cars\rb17\` that looks like the real car, about 400k to 500k triangles assembled (a loose guide), wired into `Alpenglow.html`.

## 1. Rules that are fixed

1. **Pure JS generator.** No `.blend` or `.glb` in the shipped car. Every module must pass `tools/build.mjs`: each `import` on one line at column 0, one single-line `export { ... };` as the last line, no `</script` string.
2. **Scale.** Wheelbase 3.150 m (`sFront = -1.575`, `sRear = +1.575`). The photo cameras were fitted at 3.185 m; camera locations are scaled by `3.150 / 3.185`.
3. **Frames.** Car frame `[s, w, h]` (s aft from the wheelbase midpoint, w right, h up), emitted as MODEL `[x = w, y = h, z = s]`. The photo cameras' vehicle space is the same as `[s, w, h]`.
4. **Tyres.** Michelin 31/71-18 front, 34/73-18 rear; outer sidewall a few millimetres inside the fender lip (`halfTrackF = 0.8365`, `halfTrackR = 0.8215`).
5. **The photographs are the reference, not R57.** See section 2.
6. **Tolerance (user).** Judged in millimetres, worst case, not means: 5 to 10 mm worst case is acceptable. A creeping drift or a whole-area offset is what matters most. Overall shape and clean surfaces come before RMS.
7. **QA.** Never sign off on one view or on a number. Square-on photographs (001 front, 004 side, 005 plan) are measured; the oblique ones are also read by eye, side by side with a render through the same camera.
8. **Diffuser (user).** Do not copy R57's. Match photos `009_0.jpg` and `006_0.jpg`: twin cathedral tunnels, three nested arched shells per side, open floor void with a thin keel.

## 2. What was found out about R57 and the cameras

R57 (`assets\rb17\solo\model\rb17-r57.glb`) has the photographs' outlines on the fenders, but its surfaces are lumpy and **between the suspension bays its nose is 20 to 40 mm too low**: it has none of the raised centre panel. Measured, with two or three photographs agreeing to 1 to 3 mm:

| Where | Photographs | R57 and the old generator |
|---|---|---|
| Nose panel shut-line, `s -2.37 .. -1.38`, `w 0 .. 0.29` | h 0.48 .. 0.645 | 21 to 41 mm lower all along |
| Centre line at the roundel, shut-line front, housing front, emblem | h 0.405, 0.483, 0.603, 0.640 | 10, 32, 21, 27 mm lower |
| Side outline of the nose, `s -2.4 .. -2.2` | (it is the centre line) | 21 mm lower |
| Fender crest in the side view | | within 2 to 5 mm |
| Bay's front rim | | within 3 mm |

Cameras: `rbat_plan` (005), `rbat_front` (001), `tg02_high_front` (002), `rbat_side` (004) and `tg10_low_front_detail` (010) agree with each other to a few millimetres on lines triangulated from two of them and projected into a third. `tg11_rearward_detail` (011) and `tg03_front34` (003) have not been checked that way; use them by eye.

Two traps met on the way:
- The strongest luminance step near an outline is often not the outline (a lamp, the slot under the fender cap). `silcheck.py` therefore walks in from the backdrop and takes the first sustained departure from it.
- A line running toward the camera cannot give heights by the vertical-line method of `measure.py` (bay's outboard rim, fender lip in 001 and 002). Use the side photograph for those.

## 3. How the forebody is built now

- **Deck** (`package.js upperDeckH`): a height field lofted through eleven rails (`cad.js RailLoft`, `tools\rb17\loft.py`). A rail is a plan line and a height, both uniform cubic B-splines of `s` with 24 coefficients; the section across the car is the C2 cubic spline through the rails. The rails follow the car's lines: centre, nose-panel shut-line, bay inboard rim, bay middle, bay outboard rim, inner wall, shoulder, cap, lip, edge, beyond. Fitted by `tools\rb17\fit_deck.py` to, in order of trust: lines measured in the photographs (`tools\rb17\photo-curves.json`), outline rays of the side photograph, and R57 with a smooth correction added (R57 carries almost no weight between the bays). Fender rails are held to plain arches (third-difference penalty), which keeps R57's lumps out. Python and JS agree to 0.004 mm.
- **Fender cap and slot** (`forebody.js`): the cap is the deck, cut at the lip; its edge is a 5 mm face. Under it the shoulder is a second loft (`FIT.loft.low`). Along the cap's outboard side the step is pinned to what the side photograph shows (`FIT.gapStep`: 7 mm at `s -1.75` to 15 mm at `-1.43`) and the shoulder falls into a dark throat under the lip; behind the rear corner the slot closes onto painted surface.
- **Bay**: the traced outline is the dark edge; the skin is cut back by a roll that is tight at the front and outboard (4.5 mm) and full inboard and aft (17 mm), `emitTrimFlange` now takes a radius function.
- **Headlamp**: outline traced in photo 002 and laid on the skin (`onskin.py`; 1.4 mm mean against the trace in 010, 2.4 mm against 001), stored as `FIT.lampOutline`. A tub 11 mm deep with gloss-black walls and floor, six projector blocks (bright-metal sides, lit face) filling the pod, a shallow channel with a light bar along the brow. No cover: the game has no clear material.
- **Greenhouse front** (`package.js`, `greenhouse.js`): canopy now starts at `GH_S0 = -1.918` with the wiper housing's half-round nose (46 mm radius); windscreen front brought forward to the pivot at `s -1.642`, following the canopy base 18 mm in; emblem, pivot fairing, and a wiper that follows the glass from the pivot to `s -0.90` (arm about 20 mm off the glass, blade below a knuckle at `-1.18`). The side photograph shows the wiper 20 to 28 mm proud of the glass, which is where those numbers come from.
- **Mirrors**: resized and moved from the three square-on photographs (head 140 x 52 mm, `w 0.92 .. 1.06`, `h 0.81`, swept 16 degrees). **Not yet rendered or checked.**
- Skirt (brow lip, cheek, leg, fender wall), keel, front wing, bay structure: unchanged from before.

## 4. State

`node tools/rb17/audit.mjs`: 340,904 triangles, 0 defects at the last run (before the final refit of this session; rerun it).

Looked at in renders next to the photographs and judged better than before: overall nose volume, bay opening in 002 and 010, headlamp in 001, 002 and 010, canopy front in 002.

**Not right yet, in order of how much it shows:**
1. **Skirt is still the lumpy R57 fit.** The outer shoulder and wall over the wheel have wavy reflections, and at the nose the deck now sits up to 10 mm above the skirt's top row and is bent down to it. Plan: refit the saved station grid (`out\fit\fore_fit.npz`, key `grid`) with heavier smoothing along the flank, and lift its top rows by the deck's correction (`out\fit\deck_loft.npz`, keys `corr_s`, `corr_w`, `corr`, written by `fit_deck.py`).
2. **Fender slot from the side** still does not read like photo 004 (a thin bright edge over a crisp dark slot from `s -1.75` all the way aft). Heights along the aft run of the lip were not measured: the automatic reading fails where the canopy is the backdrop.
3. **Nose-panel shut-line** is measured (`photo-curves.json`, `shut`) but not modelled; it is the main character line of the nose.
4. Cowl line (glass base) traces are poor and unused; the deck aft of `s -1.38` near the canopy rests on the correction's run-on.
5. A stray dark triangle shows on the fender just behind the lamp (near the lip's forward end).
6. Mirrors, the render's new tone settings, and the last refit are unchecked. Front-view outline of the fender cap was not measured (the `fore_front` window cuts it off).
7. Checkpoint 1 comparison sheets (`tools\rb17\out\cp1\`) are out of date.

Then Checkpoint 2 as before: `sidepod.js`, `rear.js` (rule 8), integration (`rb17.js`, `src\world\carassets.js`, `node tools/build.mjs`, `--check`, tests, headless run; `src\sim\params.js` has an uncommitted `wheelbase: 3.185`, the car is 3.150). Use the same method there: measure lines and outlines in the photographs first, loft through rails, R57 only to fill in.

## 5. Tools (`tools\rb17\`, outputs in the git-ignored `tools\rb17\out\`)

Python is `assets\rb17\solo\.venv\Scripts\python.exe` (bpy 5.3, numpy, scipy, Pillow, OpenEXR, scikit-image). In PowerShell quote comma lists (`--check "002,010"`).

```
node tools/rb17/audit.mjs [--verbose] [--strict]      counts, degenerate / flipped / bad normals, parts showing above the paint
node tools/rb17/dump.mjs                              mesh buffers for the renderer
node tools/rb17/features.mjs                          construction curves as 3D polylines (out/dump/features.json)
python tools/rb17/render.py --views fore,close        photo | studio | outline | clay | zebra per view (views.py)
python tools/rb17/sheet.py OUT.jpg "label=a.jpg,b.jpg"  side-by-side sheets (one row per sheet reads best)

python tools/rb17/photo.py crop VIEW X0 Y0 X1 Y1 [--features]   photo crop with a native-pixel grid, curves on top
python tools/rb17/photo.py trace [prefix]             run photo-traces.json (seeded edge following, or dark-region outlines)
python tools/rb17/measure.py FEATURE --views "001,002" [--write]   heights of a plan line from other photographs
python tools/rb17/tri.py FEATURE A B --check C        a closed outline triangulated from two photographs
python tools/rb17/onskin.py FEATURE VIEW --check "..." --write NAME   a traced line laid on the generator's skin
python tools/rb17/silcheck.py VIEW [--only-above H]   model outline against the photograph's, in mm, binned, worst first
python tools/rb17/fit_deck.py                         fit the loft, write loft / gapStep / lampOutline into fitdata.js
python tools/rb17/fit_fore.py                         the old R57 fit: still the source of skirt, lipReturn, gap edge, bay, louvres
```

`fit_fore.py` rewrites the whole of `fitdata.js` and does not know the loft lines: run `fit_deck.py` after it.

Views: whole photographs `front`, `high_front`, `front34`, `side`, `plan`, `nose_detail`, `rearward_detail`; the forebody through each camera `fore_side`, `fore_front`, `fore_high`, `fore_q34`, `fore_plan`, `fore_low`, `fore_rear`; close-ups `cowl`, `lamp`, `lamp_hf`, `lamp_front`, `corner`, `gap`, `bay`, `capedge`, `capside`, `ws_hf`, `ws_plan`, `ws_side`.
