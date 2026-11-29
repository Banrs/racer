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

## 1a. The user's corrections so far: read before touching anything, do not repeat these

The user marks up the sheets in `tools\rb17\out\cp1\` (open `index.html`; photograph left, model right, same camera). Regenerate them after every change that shows (commands in section 5) and ask for the next round of marks rather than guessing.

1. **Compare with the photographs, never with R57.** R57 has "its own major issues" (section 2).
2. **Shape and clean surfaces first.** "No use keeping within 10 px if it looks like an ugly, wavy mess with wrong contours." Waviness has to go over the whole body, not in one spot.
3. **Tolerance in millimetres, worst case.** 5 to 10 mm worst case is fine; creeping drifts and whole-area offsets are the real errors.
4. **Oblique photographs are for the eye**, several views together; outline numbers only from the square-on ones.
5. **Headlamp.** The six projector blocks are *square to the ground* (upright boxes looking straight out), not square to the skin. They are a little smaller than the pod's width suggests, and the tub is deep. The light strip tapers *only at the blocks' end*, where it grows out of the pod; it does not overlap the pod, and it does not taper at its far tip (look at photos 002 and 010).
6. **Fender slot.** There is *no black section* under the cap's edge. The lower surface simply runs on beneath the cap and the cap casts a shadow on it. The slightly darker thing seen in the slot in photo 004 is a carbon-fibre strut (not modelled yet).
7. **Wiper.** It lies on the convex screen and follows it (the first version curved the wrong way); its housing is the carbon tongue with a half-round nose ahead of the glass.
8. Best modelling method even when harder; no short-term shortcuts.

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
- **Nose panel's shut-line**: the measured line (`FIT.shutLine`) drawn as a dark hairline 0.5 mm proud of the skin; the skin is not cut (a 2 mm slot is finer than the deck's grid can trim).
- **Skirt** (brow lip, cheek, leg, fender roll and wall): still R57's station grid, refitted by `tools\rb17\fit_skirt.py`: its roll rows are lifted by the deck's correction so its top row is the deck's edge again, and the net is smoothed more along the flank and brow than at the front corner.
- Keel, front wing, bay structure: unchanged from before.

## 4. State

`node tools/rb17/audit.mjs --strict`: 340,966 triangles, 0 defects.

Side photograph 004, upper outline of nose and fender, photograph minus model by 200 mm bins from `s -2.6` to `-1.4`: -6.0, -2.3, -2.8, -1.1, -2.6, -0.7 mm (before this work it ran from +21 at the nose to -8 at the crest). The first bin holds the noisy tip.

Smoothing as committed: deck `fit_deck.py --lam3 1.2e-2` (fender 4.6 mm rms off R57's lumpy surface, measured lines within 10 mm worst), skirt `fit_skirt.py` flank 7, brow 3, corner 1.5 (flank 2.9 mm rms, 19 mm worst off R57's stations). **This last, heavier smoothing was not looked at in zebra or clay renders**; do that first (`render.py --views fore --panels studio,clay,zebra`).

Looked at in renders next to the photographs and judged better than before: overall nose volume, bay opening in 002 and 010, headlamp in 001, 002 and 010, canopy front and wiper housing in 002, shut-line in 002.

Known defect: a small black triangle on the fender just behind the lamp, at the forward start of the cap's lip (about `s -1.96, w 0.885`), visible in the lamp sheets.

**Not right yet, in order of how much it shows:**
1. **Fender slot from the side** still does not read like photo 004 (a thin bright edge over a crisp dark slot from `s -1.75` all the way aft). Heights along the aft run of the lip were not measured: the automatic reading fails where the canopy is the backdrop.
2. **Outer shoulder and wall over the wheel** still carry some of R57's waviness; `fit_skirt.py --flank` trades it against fidelity to R57's stations (at 3: 2 mm rms, 13 mm worst). The right fix is the deck's method: measure the wall's lines in 001, 004 and 005 and loft through them.
3. Cowl line (glass base) traces are poor and unused; the deck aft of `s -1.38` near the canopy rests on the correction's run-on. The shut-line's continuation aft of `s -1.42` and the short cross lines to the bay and to the canopy are not drawn.
4. Mirrors were only seen small in two renders; front-view outline of the fender cap was not measured (the `fore_front` window cuts it off); the greenhouse outline in 001 and 004 was checked only along the centre line (within 2 mm from `s -0.8` to `-0.05`).
5. Lamp blocks are plain lit faces with bright-metal sides; the photographs show faceted lenses.
6. Checkpoint 1 comparison sheets (`tools\rb17\out\cp1\`) are out of date.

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
python tools/rb17/fit_deck.py                         fit the loft; write loft / gapStep / lampOutline / shutLine into fitdata.js
python tools/rb17/fit_skirt.py                        refit the skirt from fit_fore's station grid, lifted with the deck
python tools/rb17/fit_fore.py                         the old R57 fit: source of the skirt's station grid, gap edge, bay, louvres
```

Order after any change to the deck's data: `fit_deck.py`, then `onskin.py lamp 002 --write lampOutline` (it lays the lamp on the skin just fitted), then `fit_deck.py` once more or its `update_fitdata()`, then `fit_skirt.py`. `fit_fore.py` rewrites the whole of `fitdata.js` and knows none of these lines: run the others after it. Only the lines named in `SKIN_LINES` of `fit_deck.py` are taken as measurements of the skin; a line laid on the skin (`lampOutline`) must never be, or the fit chases itself.

Views: whole photographs `front`, `high_front`, `front34`, `side`, `plan`, `nose_detail`, `rearward_detail`; the forebody through each camera `fore_side`, `fore_front`, `fore_high`, `fore_q34`, `fore_plan`, `fore_low`, `fore_rear`; close-ups `cowl`, `lamp`, `lamp_hf`, `lamp_front`, `corner`, `gap`, `bay`, `capedge`, `capside`, `ws_hf`, `ws_plan`, `ws_side`.
