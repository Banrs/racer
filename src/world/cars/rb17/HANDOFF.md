# Procedural Red Bull RB17: handoff

**Branch**: `model/rb17-solo-r57` (local `rb17-solo-r57`).
**Goal**: replace the Blender-built RB17 (`assets/rb17/solo/`, "R57", 675k triangles, 18.7 MB GLB) with a pure-JavaScript generator under `src/world/cars/rb17/`, about 400k to 500k triangles assembled (a loose guide, the hero car may use what it needs), wired into `Alpenglow.html`.

## 1. Rules that are fixed

1. **Pure JS generator.** No `.blend` or `.glb` in the shipped car. Every module must pass `tools/build.mjs`: each `import` on one line at column 0, one single-line `export { ... };` as the last line, no `</script` string.
2. **Scale.** Wheelbase 3.150 m (`sFront = -1.575`, `sRear = +1.575`). R57 and its photo cameras are at 3.185 m; everything taken from them is scaled by `3.150 / 3.185`.
3. **Frames.** Authoring car frame `[s, w, h]` (s aft from the wheelbase midpoint, w right, h up), emitted as MODEL `[x = w, y = h, z = s]`. The photo cameras' vehicle space (X aft, Y right, Z up) is the same as `[s, w, h]`.
4. **Tyres.** Michelin 31/71-18 front (710 mm OD, 347 mm section) and 34/73-18 rear (730 mm OD, 375 mm section). The outer sidewall sits a few millimetres inside the fender lip: `halfTrackF = 0.8365` (sidewall 1.010 m, lip 1.014 m), `halfTrackR = 0.8215` (sidewall 1.009 m, lip 1.020 m). The outboard suspension hardpoints in `package.js` follow the track.
5. **Gates.** Checkpoint 1 (package, wheels, forebody, greenhouse, suspension, cockpit) is confirmed by the user before Checkpoint 2 (`sidepod.js`, `rear.js`, integration) starts.
6. **QA.** Never sign off on one view or on a metric. Look at studio, clay and zebra renders through the photo cameras, next to the Top Gear photographs `001` to `016`, and at close-ups of every area that was worked on.
7. **Diffuser (user's note).** Do not copy R57's diffuser. Match photos `009_0.jpg` and `006_0.jpg`: twin cathedral tunnels from the crash structure out to the inner tyre faces, rising to about 60 % of tyre height, three nested arched shells per side with open slots between them, open floor void under the spine with a thin keel.

## 2. How the forebody is built now

R57 is lumpy but it sits on the photographs: its outlines (lamp, bay, cowl, leg, endplate, gap) land on photo 001 to within the line width. So it is used as a measured reference, and the generator's smooth surfaces are **fitted to it** rather than drawn by hand.

- `tools/rb17/fit_fore.py` ray-casts R57 and writes `fitdata.js` (generated, do not edit):
  - `deck`: upper skin height `h(s, w)`, a uniform bicubic B-spline field (40 mm knots, mirror-symmetric, penalised smoothing: that is what removes R57's lumps). In the fender gap's span it follows the crown's upper layer.
  - `deckLow`: the same skin, but following the shelf beneath the crown in the gap's span.
  - `skirt`: one B-spline surface `P(t, p)` hanging from the deck's edge all the way round: brow lip, cheek, leg, fender roll and outer wall. `t` runs along the plan silhouette from the nose tip aft, `p` from the deck edge down (roll rows, then wall rows).
  - `lipReturn`: ahead of the wheel opening, the lip turning under and running inboard.
  - traced outlines: suspension bay, lamp cover, louvres, the gap's lip line, the wall's real lower edge.
- `package.js` exposes `upperDeckH(s, w)`. The greenhouse stands on it forward of `s = -0.88` (edge height and, for the cowl tongue, centre line), so the tongue is flush by construction.
- `forebody.js`:
  - `addDeck`: the deck as a trimmed height field. Over its last 70 mm it is bent to meet the skirt's first row in position and slope (`lockTerm`); the skirt's first rows are shaded with the deck's normal. Fender gap: the upper layer stops at the lip, the shelf (`deckLower`) runs on 30 mm beneath it out to the skirt, and a rolled lip closes the upper layer's edge. The step opens from nothing over the first 60 mm.
  - `addSkirt`: skirt, lip return, wheel-opening flange (true circle plus the tail's traced edge), intake closure.
  - `addHeadlamps`: the lens is the deck surface itself cut out of the paint, so it is flush. Six LED cells sunk 3 mm behind a chamfer, a light bar along the strip, and a paint band between lens and skirt (the strip of paint there is too thin for the deck's grid).
  - keel, front wing, endplate and stay, bay structure: Antigravity's, lightly adapted.
- `cad.js` gained `UniformField` and `CarMesh.tidy()` (drops zero-area triangles, winds every triangle with its normals).

Lessons that cost time:
- A trimmed patch loses any strip thinner than about 1.5 grid cells (holes). Give thin strips their own band surface.
- Distance to a polyline has facets; anything built on it prints creases. Use a spline and a Gauss-Newton foot point.
- Never smooth a position lock, only the slope.
- Smoothing along the car is only safe when rows mean the same thing at every station (roll rows, wall rows).
- PowerShell mangles quotes and pipes: put scripts in files, use `git archive -o file.tar`.

## 3. State

| Module | Triangles | State |
|---|---|---|
| `forebody.js` | 119,410 | Rebuilt as above. All six annotated defects addressed. |
| `greenhouse.js` | 75,580 | Antigravity's. Cowl tongue now flat-fronted and flush (photo 002). Mirrors are still simple pods (photo 011 shows a ring on a swan neck). |
| `wheels.js` | 4 x 23,756 + 13,024 | Antigravity's, on the new track. |
| `suspension.js`, `cockpit.js` | 15,008 / 12,224 | Antigravity's. |
| assembled | 330,270 | `node tools/rb17/audit.mjs`: 0 defects. |

Not done in Checkpoint 1, known: nose character lines are softer than the photographs (the fit smooths them); no panel shut-lines; front wing and keel are still Antigravity's reading of R57; the fender tail behind the front wheel meets `s = -0.88` with a plain cut that `sidepod.js` has to continue.

## 4. Checkpoint 2

1. Extend `fit_fore.py` (or a sibling) to the whole car: the deck field aft of `s = -0.62`, and skirts for the sidepod and rear haunch. `scan.py section` and `scan.py map` show R57 against the generator at any station.
2. `sidepod.js`: shoulder and flank with six swept louvres and one aft slot, wheel-exit turning wall and the fender tail's continuation, undercut, floor, strakes, stay rods (photos 003, 004, 005, 011).
3. `rear.js`: haunch, rear suspension bay, J-hook crown slot and micro-louvres, rear arch, gull wing with endplates and active flap (`PKG.PART.REAR_FLAP = 1`), swan-neck pylons, light strips, the diffuser of rule 7, crash pod and rain light (photos 004, 005, 006, 008, 009, 013). R57's open points are in `assets/rb17/solo/README.md`.
4. Integration: `addSidepod` and `addRear` in `rb17.js`, register `RB17_META` and `buildRB17Car()` in `src/world/carassets.js`, `node tools/build.mjs`, `node tools/build.mjs --check`, tests, a headless browser run. `src/sim/params.js` currently has an uncommitted `wheelbase: 3.185`; the car is 3.150.

## 5. Tools (`tools/rb17/`, outputs in the git-ignored `tools/rb17/out/`)

Python is the venv of `assets/rb17/solo` (`assets\rb17\solo\.venv\Scripts\python.exe`: bpy 5.3, numpy, scipy, Pillow, OpenEXR, scikit-image). The photographs come from `assets/rb17/solo/fetch_originals.py . --group silver-studio`.

```
node tools/rb17/audit.mjs [--verbose] [--strict]     triangle counts, degenerate / flipped / bad normals, parts showing above the paint
node tools/rb17/dump.mjs                             mesh buffers for the renderer
python tools/rb17/render.py --views cp1,close        photo | studio | outline | clay | zebra sheets per view (views.py)
python tools/rb17/render.py --glb assets/rb17/solo/model/rb17-r57.glb --views corner   the same views of R57
python tools/rb17/scan.py section --s -1.6 -1.4      R57 (cyan) against the generator (red) in section; also --w, --h, --radial
python tools/rb17/scan.py map --dir above --box ...  height maps and a deviation map
python tools/rb17/extract.py topmap | curves         top-down ray map of R57's forebody and the traced outlines
python tools/rb17/fit_fore.py                        refit and rewrite fitdata.js
python tools/rb17/pick.py VIEW X Y                   what is at a pixel of a view (position, normal, object, zone)
python tools/rb17/wire.py S0 S1 W0 W1                plan wireframe by zone
python tools/rb17/sheet.py OUT.jpg "label=a.jpg,b.jpg" ...   side-by-side sheets
node tools/rb17/debug.mjs forebody "names" "expr"    evaluate an expression against a module's private names
```

Calibrated cameras: `front` (001), `high_front` (002), `front34` (003), `side` (004), `plan` (005), `rear_lq` (006), `rear_q` (007), `rear_uq` (008), `rear` (009), `nose_detail` (010), `rearward_detail` (011). Close-ups: `cowl`, `lamp`, `corner`, `corner_far`, `gap`, `bay`, `crown_plan`, and the free cameras `gapstart`, `tail`, `front_low`.
