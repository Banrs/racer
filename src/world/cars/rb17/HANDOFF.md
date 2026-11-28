# Procedural Red Bull RB17 — Session Handoff

**Branch**: `model/rb17-solo-r57` (`/home/antigravity/Banrs/racer`)  
**Goal**: Replace the legacy Blender-cage RB17 (`assets/rb17/solo/`, 18.7 MB / 675k-tri GLB) with a **100% pure-JavaScript Class-A procedural CAD geometry generator** (bicubic NURBS / trimmed B-splines / analytical surfaces under `src/world/cars/rb17/`), targeting **400,000–500,000 assembled triangles**, fixing all subdiv defects/ripples/ridges/scale errors, and wiring it cleanly into `Alpenglow.html`.

---

## 1. Locked User Decisions & Workflow Rules

1. **Architecture**: Pure JS procedural generator in `src/world/cars/rb17.js` + submodules in `src/world/cars/rb17/`. Zero `.blend`/`.glb` blobs. Must strictly satisfy `tools/build.mjs` bundler rules:
   - Every `import` MUST be a **single line** at column 0: `import { a, b } from './x.js';`
   - At most ONE `export { ... };` on a **single line** at the very end of the file.
   - No `</script` string anywhere.
2. **Dimensions & Scale (LOCKED)**:
   - **Wheelbase**: `3.150 m` (`sFront = -1.575`, `sRear = +1.575`) — verified against Top Gear studio side plate `004_0.jpg` (`3.145 m` geometric mean) and user's `3.150 m` datum (R57's `3.185 m` was oversized; scale factor from R57 = `3.150 / 3.185 = 0.989011`).
   - **Overall Envelope**: Length `~5.033 m` (`s ∈ [-2.595, +2.438]`), Width `~2.040 m` (`w ∈ [-1.020, +1.020]`), Height `~1.100 m`.
   - **Coordinate System**: Authoring Car Frame `[s, w, h]` (`s` aft from wheelbase midpoint, `w` right, `h` up) → Alpenglow MODEL frame `[x = w, y = h, z = s]` (`det = +1`) → R57 glTF Y-up `[X = s, Y = h, Z = -w]` (`det = +1`, matches `assets/rb17/solo/photo-cameras.json` scaled by `3.150 / 3.185`).
3. **Tyres (CRITICAL — tread vs section width + outward stance!)**:
   - Michelin `31/71-18` Front: OD `710 mm` (`R = 0.355 m`), tread `315 mm`, **section width `347 mm` (`±0.1735 m`)**, `13.0 × 18` rim.
   - Michelin `34/73-18` Rear: OD `730 mm` (`R = 0.365 m`), tread `340 mm`, **section width `375 mm` (`±0.1875 m`)**, `14.0 × 18` rim.
   - **OPEN ACTION (User Feedback)**: After shrinking front tyre width from R57's inflated `389 mm` to true `347 mm`, **move `halfTrackF` outward** so the front tyre's **outer sidewall stays flush** with the front fender wheel arch (matching Top Gear `001_0.jpg`, `002_0.jpg`, `010_0.jpg` — see crop `/tmp/rb17_ref/crops/front_corner_tyre_01.jpg`). Currently `0.820 + 0.1735 = 0.9935 m` is ~20–24 mm too tucked inside the `1.017 m` fender arch! Moving `halfTrackF` outward to `~0.834–0.838 m` puts `w_outer ≈ 1.008–1.012 m` (~5–9 mm inside arch lip). Also visually verify rear stance (`halfTrackR = 0.818 m` → `w_outer = 1.0055 m` vs `~1.012–1.015 m` arch/endplate in `/tmp/rb17_ref/crops/rear_diffuser_tyre_09.jpg`) and update `PKG`, `SUSP_PTS` outboard hubs/uprights, and wheelhouse arches consistently.
4. **Confirmation Gates & QA Discipline**:
   - **Confirm Checkpoint 1** (Package/Scale + Wheels/Brakes + Forebody + Greenhouse/Spine + Suspension + Cockpit) with the user AFTER fixing all 6 annotated issues below and re-validating visually, **BEFORE** starting Checkpoint 2 (`sidepod.js` + `rear.js` + Alpenglow integration).
   - **Do NOT trust single-view vision, outline tracing, or purely algorithmic metrics** — ALWAYS visually inspect multi-angle Studio Silver + Clay + Zebra + close-up crops side-by-side against the real Top Gear studio photos (`001`–`016`).
   - **Subagents**: Use subagents for independent modeling sections, **always with `Model: 'inherit'`**.

---

## 2. Current Codebase State (`src/world/cars/`)

All files below are untracked new files on branch `model/rb17-solo-r57` (`git status -s` shows only `src/world/cars/rb17.js` and `src/world/cars/rb17/`).

| File | Size | Tris (assembled) | Audit Status | `build.mjs` Status | Notes |
|---|---|---|---|---|---|
| `src/world/cars/rb17/cad.js` | 46 KB | — | Verified | **FIX**: collapse multi-line `export {` at L1093 to 1 line | Full NURBS/B-spline, analyticSurface, SDF, exact-root Marching-Quads trim, `G^1` rolled flanges, Bishop sweep, revolve, wing loft, `CarMesh`. |
| `src/world/cars/rb17/package.js` | 7.7 KB | — | Needs track stance update | **FIX**: collapse multi-line `export {` at L238 to 1 line | Locked `3.150 m` `PKG`, tyre/arch/brake specs, `PKG.PART`, `SUSP_PTS`, shared master seams (`greenhouseEdge`, `greenhouseSpineH`, `forebodyAftSection`, `rearCrest`, `frontArchPoint`, `rearArchPoint`). |
| `src/world/cars/rb17/wheels.js` | 53 KB | `23,756 × 4` + `13,024` liners/brakes | `0` degen, `0` badN, `0` flipped | Compliant | Circular spinning Michelin tyres, 10 sculpted concave carbon spokes, 16 3D centre-lock pockets, ventilated `ZONE.DISC` rotors, 6-piston calipers, wheelhouse liners (`0` poke-throughs). Check front/rear track shift if `halfTrackF/R` changes. |
| `src/world/cars/rb17/suspension.js` | 7.5 KB | `15,008` | `0` degen, `0` badN, `0` flipped | Compliant | Front/rear aero carbon double wishbones, pushrods, track/toe links, rear driveshafts, inboard rockers/dampers, tagged `SUSP_FL/FR/RL/RR`. |
| `src/world/cars/rb17/cockpit.js` | 14 KB | `12,224` | `0` degen, `0` badN, `0` flipped | Compliant (fixed!) | Monocoque tub, stepped floor (footbox step fixed), dash brows, 5-dial vertical aluminium rotary switch spine, dual CFRP seats + harnesses, rigged butterfly steering wheel with `ZONE.DISPLAY` + `ZONE.SHIFTLED`. |
| `src/world/cars/rb17/greenhouse.js` | 60 KB | `74,404` | `0` degen, `0` badN, `0` flipped, `0.0000 mm` master seams | Compliant | Crisp shark fin (`46°` trailing sweep) & snug wiper done; **MUST FIX Annotation 0** (windscreen lower cowl contour — remove painted spear, add flat-fronted carbon tongue). |
| `src/world/cars/rb17/forebody.js` | 51 KB | `~97,800` | **12 degen, 12 badN, 0 flipped** (interrupted mid-polish) | Verify single-line import/export | **MUST FIX Annotations 1, 2, 3, 4, 5** (headlamp flush lens + recessed LEDs, remove outer fender seam, fix outer lower nose corner, sculpt true two-layer overhanging fender arch gap, eliminate ALL clipping/poke-throughs & the 12 degen/badN tris). |
| `src/world/cars/rb17.js` | 4.4 KB | `307,552` total CP1 | Assembles CP1 (`forebody`, `greenhouse`, `wheels`, `suspension`, `cockpit`) | Compliant | Leaves ~`140k–190k` tris budget for Checkpoint 2 (`sidepod.js` + `rear.js`) to hit `400k–500k` hero target. |

---

## 3. User-Annotated Checkpoint 1 Defects (MUST FIX BEFORE CHECKPOINT 1 SIGN-OFF)

The user directly annotated 6 crops on `/tmp/rb17_qa/cp1_renders/studio_06_nose_close.png`. Every single one was cross-verified against full-resolution crops of the official Top Gear studio photos saved in `/tmp/rb17_ref/crops/`:

1. **Annotation 0 — `"contour wrong"` (Windscreen lower cowl & wiper base)**
   - **Ref photo**: `/tmp/rb17_ref/crops/cowl_wiper_02.jpg` & `/tmp/rb17_ref/crops/nose_headlamp_10.jpg`
   - **Defect**: Our `greenhouse.js` / `forebody.js` had a raised silver-painted triangular spear poking forward/up into the windscreen base around the wiper pivot.
   - **True RB17 Geometry**: Windscreen glass bottom is a wide, smooth continuous U-curve. At `w = 0`, a **flush, flat-fronted trapezoidal dark-carbon cowl tongue** (`~0.16 m` wide across its flat front edge, flaring with smooth concave fillets into the lower windscreen surround) sits flush with the silver nose skin. Inside that carbon tongue sits the small recessed dark oval wiper pivot escutcheon (`~4 cm × 6 cm`), with the vertical wiper arm rising cleanly at `w = 0`. Silver nose clamshell flanks it smoothly on both sides with a crisp panel shut-line sweeping around the suspension bay.

2. **Annotation 1 — `"lights should be inside the housing, which is flush"` (Headlamps & DRL)**
   - **Ref photo**: `/tmp/rb17_ref/crops/front_corner_tyre_01.jpg` & `/tmp/rb17_ref/crops/nose_headlamp_10.jpg`
   - **Defect**: Our 6 white LED cubes protruded proud above a flat grey patch on the fender.
   - **True RB17 Geometry**: Model a **deep dark recessed internal headlamp cavity** tucked *below* the Class-A fender surface, housing **5 stacked angled glowing LED optic crystals (`ZONE.HEADLIGHT`)**, completely covered by a **100% FLUSH crystal-clear glass cover (`ZONE.GLASS`)** matching the exact Class-A fender curvature. The continuous razor-thin white LED **DRL bar** sits recessed in a crisp dark flush groove along the nose brow (`w ≈ 0.14` outward) and sweeps continuously around the corner right into the outer headlamp housing.

3. **Annotation 2 — `"seam, unwanted"` (Outer front fender flank)**
   - **Ref photo**: `/tmp/rb17_ref/crops/front_corner_tyre_01.jpg` & `/tmp/rb17_ref/crops/nose_headlamp_10.jpg`
   - **Defect**: Hard diagonal/horizontal seam running from the outer headlamp tip across the silver outer fender flank toward the wheel arch (join between `masterSurf` and outer cheek patch in `forebody.js`).
   - **True RB17 Geometry**: One bone-smooth, continuous `C^2` roll from the fender crown over the flush headlamp lens and straight down the vertical outer fender cheek to the wheel arch lip — ZERO seam or ridge.

4. **Annotation 3 — `"artificial position of item"` (Outer lower nose brow corner & front wing endplate)**
   - **Ref photo**: `/tmp/rb17_ref/crops/front_corner_tyre_01.jpg` & `/tmp/rb17_ref/crops/nose_headlamp_10.jpg`
   - **Defect**: Pinched/curled floating black flap & twisted silver tongue awkwardly protruding at the outer lower nose corner.
   - **True RB17 Geometry**: The silver nose brow curves smoothly outward around the outer headlamp corner and transitions seamlessly downward into a clean vertical silver cheek leg / front tyre fairing beside the wide open front intake mouth. Outside the lower front tyre stands a crisp **vertical dark-carbon front-wing endplate** curving at the bottom into an outward-flared horizontal footplate, tied to the painted fender leg by a tiny horizontal black carbon mounting stay pin.

5. **Annotation 4 — `"this has regressed, this gap used to be better"` (Front fender crown wheel-arch bleed gap)**
   - **Ref photo**: `/tmp/rb17_ref/crops/fender_gap_11.jpg` & `/tmp/rb17_ref/crops/front_corner_tyre_01.jpg` (also inspect R57's geometry in `assets/rb17/solo/`!)
   - **Defect**: Our `forebody.js` rendered a pinched hairline slit across a single flat fender crown.
   - **True RB17 Geometry**: This is a **true two-layer overhanging aerodynamic pressure-relief slot**! The outer wheel-arch eyebrow (`w ≈ 0.90..1.017`) is a separate lower/outer arch surface hugging the tyre and curving inward into a dark shadow recess; above it, the main upper fender crown overhangs with a crisp rolled outboard edge, creating a wide, clean, sculpting dark tunnel gap starting as a sharp slit just above the outer headlamp tip (`front_corner_tyre_01.jpg`), opening generously over the front wheel crown, and sweeping gracefully inward behind the arch near the mirror base (`fender_gap_11.jpg`).

6. **Annotation 5 — `"clipping?"` (Front fender poke-throughs)**
   - **Confirmed mathematically**: `wheelhouse`, `suspension`, `cockpit`, `greenhouse` have `0` pokes; **`forebody.js` itself** had `222` non-PAINT vertices (`CARBON`/`GLASS`/`HEADLIGHT`/`METAL`) poking above the painted front fender surface (and visible slivers poking right through the far fender crown in `studio_06_nose_close.png`).
   - **Fix**: Eliminate all internal-part poke-throughs in `forebody.js` (headlamp cavity, inner liner/duct/suspension-bay backing), deduplicate front wheelhouse liner if `forebody.js` overlaps `wheels.js`, fix the 12 `degen`/`badN` tris from the interrupted subagent pass, AND add an automated non-PAINT-above-PAINT clipping check to `/tmp/rb17_qa/audit_mesh.mjs`.

---

## 4. Checkpoint 2 Critical Notes (Build AFTER User Confirms Checkpoint 1)

### A. Rear Diffuser Warning (CRITICAL USER NOTE!)
> *"check the diffuser - it has regressed between r57 and before, now its way too small of an opening and morphed without cutouts. Please visually check everything and align with real photos before confirming completion."*

- **DO NOT** blindly copy R57's diffuser dimensions from `rear_spec.json`!
- Reference our newly extracted full-res Top Gear diffuser crops directly:
  - `/tmp/rb17_ref/crops/rear_diffuser_tyre_09.jpg` (straight rear elevation)
  - `/tmp/rb17_ref/crops/rear_diffuser_06.jpg` (low rear 3/4)
- **What the real RB17 diffuser looks like in `009_0.jpg` & `006_0.jpg`**:
  - **Massive twin cathedral-arch Venturi tunnels** spanning from the central crash structure (`|w| ≈ 0.04`) all the way out near the inner rear tyre faces (`|w| ≈ 0.64`), rising up to **`~60–65%` of rear tyre height (`h ≈ 0.50–0.56 m`)**, sweeping down almost to ground (`h ≈ 0.03 m`) with inward-curled lower vertical tunnel feet and a **deep, unobstructed open floor void** visible beneath the central spine (with a razor-thin vertical central keel skeg).
  - Stacked **concentrically above** the primary cathedral arch are **TWO huge suspended curved carbon extractor arches** separated by wide, clean, fully open aerodynamic slots (3 nested arched shells total per side, with outer curved tips extending slightly past the inner tyre face).
  - Central triangular FIA carbon crash pod + glowing vertical `ZONE.RAINLIGHT` sits cleanly at the twin-arch apex (`w = 0`), beneath the split-oval dorsal exhaust.

### B. Remaining Modules to Build in Checkpoint 2
1. **`src/world/cars/rb17/sidepod.js`** (~70k–85k tris):
   - Reference `/tmp/rb17_ref/sidepod_spec.json` AND Top Gear photos `003`, `004`, `005`, `011`.
   - Seam-locked (`0.000 mm`) to `forebodyAftSection(t)` at `s = -0.88`, `greenhouseEdge(s)`, and `rearCrest(s)`.
   - Continuous Class-A painted sidepod shoulder & sloping flank with **6 cleanly trimmed swept louvres + 1 aft/upper slot**, `G^1` rolled lips, recessed internal carbon radiator duct & vanes, dramatic sculpted carbon front wheel-exit wake/turning wall (`003`, `004`, `011`), deep undercut/underwash tunnel, full double-Venturi floor undertray + outer floor edge strakes + sidepod stay rods + arched rear wheel deflectors.
2. **`src/world/cars/rb17/rear.js`** (~80k–95k tris):
   - Reference `/tmp/rb17_ref/rear_spec.json` (for exterior haunch envelope — fix ALL R57 Open Points!) AND Top Gear photos `004`, `005`, `006`, `008`, `009`, `013` (especially `rear_diffuser_tyre_09.jpg` & `rear_diffuser_06.jpg` for the diffuser!).
   - ONE bone-smooth Class-A rear haunch/clamshell (ZERO vertical crease at `s = 1.10`, ZERO ripples beside bay/vent, smooth leading flank, crisp shoulder crest peaking at `h = 0.836` at `s = 0.65`, sleek saddle `h = 0.767` at `s = 1.25`, crown `h = 0.820` over rear wheel at `s = 1.55`, `w_max = 1.020`).
   - Trimmed straight-sided rear suspension bay with tight corners & `G^1` rolled lip, J-hook rear crown relief slot + 5 small inboard micro-louvres (`tg_studio_12_013_0.jpg`), rear wheel arch matching `rearArchPoint(theta)`.
   - Full-width gull/M-profile rear wing mainplane wrapping seamlessly into curved vertical carbon endplates, rigged active trailing flap (`PKG.PART.REAR_FLAP = 1`), inner/outer swan-neck pylons, upper wing outer red LED tail strips + lower transverse horizontal red taillight blades (`ZONE.TAILLIGHT`), massive twin-tunnel 3-arch Venturi diffuser + FIA crash pod + `ZONE.RAINLIGHT`.
3. **Alpenglow Integration**:
   - Wire `addSidepod` & `addRear` into `src/world/cars/rb17.js`.
   - Register `RB17_META` + `buildRB17Car()` in `src/world/carassets.js` (note: `src/render/cars.js` natively supports missing `textures`, and `src/ui/ui.js` groups `class !== 'f1'` under `'Le Mans'`).
   - Verify `node tools/build.mjs` + `node tools/build.mjs --check`, run test suite, and verify live rendering/driving (exterior + chase + cockpit cameras, steering OLED display, shift lights, active aero) in headless Playwright Chromium.

---

## 5. Persisted QA Toolchain & Reference Assets (in `/tmp`, outside git)

- **Official Top Gear High-Res Studio Photos (`001`–`016`)**: `/tmp/rb17_photos/references/raw/topgear_studio/`
- **Reference Contact Sheets**: `/tmp/rb17_ref/sheets/{sheet_front_side,sheet_plan_rear,sheet_details_1,sheet_details_2}.jpg`
- **High-Res Detail Crops (for User Annotations & Diffuser)**: `/tmp/rb17_ref/crops/{cowl_wiper_02,nose_headlamp_10,fender_gap_10,fender_gap_11,front_corner_tyre_01,rear_diffuser_tyre_09,rear_diffuser_06}.jpg`
- **Scaled-to-3.150m 3D Reference Dossiers**: `/tmp/rb17_ref/{hardpoints_3150,forebody_spec,greenhouse_spec,sidepod_spec,rear_spec}.json`
- **Blender 5.3.0 Headless**: `/home/antigravity/.local/bin/blender` (ALWAYS run ONE Blender process at a time to avoid CPU contention; Workbench Clay ~5 s for 6 views, Zebra 2-spp 0-bounce ~35 s, calibrated Studio Silver 12-spp denoised ~60 s).
- **One-Shot Checkpoint 1 Validation Command**:
  ```bash
  node /tmp/rb17_qa/audit_mesh.mjs && \
  node /tmp/rb17_qa/export_glb.mjs /tmp/rb17_qa/cp1.glb && \
  /home/antigravity/.local/bin/blender -b -P /tmp/rb17_qa/render_qa.py -- /tmp/rb17_qa/cp1.glb /tmp/rb17_qa/cp1_renders all forebody && \
  python3 /tmp/rb17_qa/make_sheet.py /tmp/rb17_qa/cp1_renders 01_front,02_high_front,03_front34,04_side,05_plan,06_nose_close
  ```
  (Also add a close-up camera matching `fender_gap_11.jpg` and `cowl_wiper_02.jpg` to `render_qa.py` so every annotated area is verified at close range, not just full-car shots!)

---

## 6. Exact Next-Session Starting Checklist

1. Collapse multi-line `export {` in `cad.js` (L1093) and `package.js` (L238) to single lines (`build.mjs` compliance).
2. Measure exact front & rear outer tyre sidewall position vs fender arch in `tg_studio_01_001_0.jpg` and `tg_studio_09_009_0.jpg`, update `PKG.halfTrackF` (outward!) / `PKG.halfTrackR` + `SUSP_PTS` + wheelhouse arch clearances in `package.js` / `wheels.js` / `suspension.js`.
3. Add automated non-PAINT-above-PAINT clipping detector to `/tmp/rb17_qa/audit_mesh.mjs`.
4. Fix **Annotation 0** in `greenhouse.js` (+ cowl handoff in `forebody.js`) against `cowl_wiper_02.jpg`.
5. Fix **Annotations 1, 2, 3, 4, 5** + `12` degen/badN tris in `forebody.js` against `front_corner_tyre_01.jpg`, `nose_headlamp_10.jpg`, `fender_gap_11.jpg`, and R57's fender gap.
6. Run the full Checkpoint 1 audit + 6-view + close-up renders (Studio, Clay, Zebra, Side-by-Side Photo), visually inspect EVERY view and close-up crop, then **present Checkpoint 1 to the user for confirmation**.
7. Upon Checkpoint 1 sign-off, build `sidepod.js` and `rear.js` (with photo-accurate massive twin-arch 3-element diffuser!) via parallel `Model: 'inherit'` subagents, validate all 8 views + diffuser close-ups, confirm Checkpoint 2 with the user, and integrate/verify in `Alpenglow.html`.
