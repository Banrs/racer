# Nürburgring survey: handoff (phase 1 = planform, NOT finished)

Written 2026-12-09 by the agent that started it. Self-contained: you need nothing from my conversation.

## 1. Goal

Rebuild the real planform of the Nürburgring for the Alpenglow game (WebGPU racer, repo root
`D:\Coding\ClaudeCode\game2`, this worktree `.claude\worktrees\map-geometry-accuracy-b2c573`), for two layouts:

* `nordschleife`: closed Nordschleife loop T13 -> ... -> Hohenrain -> T13, official 20.832 km.
* `24h`: GP-Strecke + Nordschleife, official 25.378 km (GP S/F -> T1 -> Variante 24h (bypasses Mercedes-Arena) ->
  Ford-Kurve -> Müllenbach / Goodyear-Kehre -> Michael-Schumacher-S -> NGK-Schikane -> Anbindung -> T13 -> Nordschleife
  -> Hohenrain -> Anbindung zum GP -> S/F). Layout reference in the game: `src/world/circuits/nurburgring_layout.js`.

Phase 1 deliverable: both track edges to within 1 px (1 px = 0.25 m as for Spa; the DOP pixel is 0.20 m, report both),
visibly smooth (the user: "the track is obviously not that wiggly"), then the centreline = smooth medial line of the
measured edges with separate per-side widths (one-sided width changes live in the widths, not in centreline jogs).
Shared sections measured once (the 24h layout must reuse the Nordschleife geometry on the shared part).
Outputs: `SURVEY_DATA/nurburgring/planform_nordschleife.npz` and `planform_24h.npz` written by `planform.finish()`
(keys `centre, wl, wr, EL, ER` + verification arrays).

User rules (verbatim intent): "DO NOT MAKE MISTAKES, be diligent." "Do not use orthographic or point clouds in
isolation; you MUST verify" (every edge must be cross-checked between the 2023 orthophoto and the 2025 LiDAR, and by
eye). "±1.5 m is not good enough, it must be 1 px." OSM is only a search guide. "You don't need a continuous trace for
sections that could be easily mapped with a spline" (junction mouths etc. may be spline-bridged).

Process rules from the coordinator: only create new files `tools/survey/nurburgring_*.py`,
`tools/survey/anchors/nurburgring_guides.json`; do not edit shared modules (`common.py, fine.py, edges.py,
centreline.py, fitspline.py, raster.py, strips.py, spw.py, planform.py, lap.py, surface.py, export_survey.py,
runoff.py`) or any `spa_*` / `sarthe_*` file (if a shared change is unavoidable, Spa's output must stay
byte-identical and it must be reported). No git commits, nothing under `src/`, LF line endings everywhere, at most 4
threads for heavy numeric work, long jobs in the background.

## 2. Data (all EPSG:25832 = ETRS89 / UTM 32N)

| what | path | notes |
|---|---|---|
| DOP20 RGB 2023, LVermGeoRP | `D:\Coding\ClaudeCode\game2-archive-survey-2026\research_data\nurburgring\dop20\dop20rgb_32_*_2_rp_*.jp2` (2.0 GB) | 0.20 m, leaf-on (heavy canopy shade in Fuchsröhre, Kesselchen, Hatzenbach...), stated sigma 0.5 m; read on demand in 250 m windows (no cut copy exists despite the docstring in nurburgring_sources.py). Only this vintage exists at 20 cm (historical RLP flights are 40 cm, not used). |
| LiDAR 2025 (Laserpunkte), LVermGeoRP | `...\research_data\nurburgring\lidar\*.laz` (17 GB, 1 km tiles) | flown 20-21 Mar 2025, leaf-off, ~13 ground pts/m2, class 2 ground; RIEGL reflectance (dB), pulse width |
| DGM1 2025 | `...\research_data\nurburgring\dgm1\dgm1_32_<E>_<N>_1_rp_2025.tif` (422 MB) | 1 m terrain, used only for along-surface lap length |
| OSM | `...\research_data\osm\nurburgring.json` | raceway ways, search guide only |
| LiDAR corridor blocks (derived) | `D:\Coding\ClaudeCode\game2-survey-v3\nurburgring\lidar\<E>_<N>.npz` (563 MB) | ground points within 40 m of both OSM laps, 250 m blocks: dx,dy (uint16 cm), z f32, refl int16 (0.01 dB), inten, strip, ret, scan, pw (uint16 0.1 ns), ud |

`SURVEY_DATA` = `common.DATA` = `D:\Coding\ClaudeCode\game2-survey-v3`; everything Nürburgring is under
`D:\Coding\ClaudeCode\game2-survey-v3\nurburgring\` (`ND` in the scripts).

Frame: `common.Frame` local transverse Mercator, origin `ORIGIN = (50.3339987, 6.9452952)` (lat, lon) in
`nurburgring_sources.py` = OSM node 3099078401 (raceway=start-finish) on the GP pit straight. PROVISIONAL: the painted
S/F line is ~1 m from it; refine to (painted S/F line x track midline) and update ORIGIN/ORIGIN_NOTE before export.
Local x = east, y = north (metres).

## 3. Method (as built)

1. **Route** (`nurburgring_sources.py`): explicit OSM way slices `(way, from_node, to_node)` in driving order
   (`NS_ROUTE`, `N24_ROUTE`; every junction asserted). OSM lap lengths: NS 20785.7 m, 24h 25356.9 m. On the shared
   part NS station ~= 24h station - 4065. NS station 0 = T13 (`NS_START`), 24h station 0 = GP S/F.
2. **LiDAR cut** (`nurburgring_lidar.py`): LAZ -> corridor blocks (done).
3. **Rasters** (`nurburgring_raster.py`): `DopMosaic(frame, shift=None)` (JP2 windows, optional registration shift,
   optional `.stale` mask) and `LidarMosaic(frame, attr='refl'|'reflin'|'pw'|'inten')` = normalised convolution of the
   points (0.1 m cells, Gaussian sigma 0.1 m, weight threshold `minw` 0.02-0.03 = supported cell).
4. **Coarse edges** (`nurburgring_coarse.py`, +-1 m): reflectance / pulse-width classes across the OSM reference,
   `edges.boundary_scores` + `edges.viterbi_edge` per side, robust spline, reference re-centred but tied within 4 m of
   OSM. Output `planform_coarse_<layout>.npz` (ref, EL, ER, osm, dl, dr, evl, evr, zl, zr).
5. **Fine edges** = shared `planform.finish()` with Nürburgring measurement code installed at run time
   (`nurburgring_fine.install()` monkey-patches `fine.measure_all` / `fine.fit_layers`; fine.py is NOT edited):
   * LiDAR (linear reflectance, profiles averaged along the edge, sigma 1.5 m): white paint = reflectance ridge (peak
     within ~0.03 m of the DOP line centre on Hatzenbach test: LiDAR-DOP line median +0.02 L / -0.06 R, IQR +-0.035)
     -> 'line'; otherwise first rise half-max -> 'step' (lies ~0.15-0.2 m inside a line centre when the paint is not a
     ridge). Rise threshold `max(0.05, 4*noise, RISE_REL*asphalt)`, RISE_REL = 1.0 (added AFTER the lidaronly runs,
     to ignore lighter asphalt patches; untested at full-lap scale).
   * DOP: `fine.measure` white-line centres, canopy/shadow mask, steps only where the LiDAR has no points (bridges).
   * Layers: LiDAR line 1.0, DOP line 1.0, LiDAR step 0.35 (only where no line within +-6 m), DOP step 0.2 (LiDAR blind
     only). Robust adaptive Whittaker spline (`fine.adaptive_fit`, 40 m wavelength shortened where needed).
   * Leave-one-source-out fits give the independent checks (`indep_<source><L|R>`).
   * Special zone hook exists: `install(zones=f)` with `f(E, side) -> per-station mode`; mode `'fall'` measures the
     first DARKENING (Karussell concrete bowl -> gutter) instead. NOT yet wired into `run_finish` (call is
     `nfine.install()` without zones) and no zone definitions exist yet.
6. **DOP -> LiDAR registration** (`nurburgring_register.py`): from a LiDAR-only fine pass, DOP line minus LiDAR fit at
   stations where both see the line, robust spline (80 m) of a lateral shift per centre station, applied as a 2-D
   native shift in `DopMosaic(shift=dop_shift())`. Sections resurfaced after the 2023 flight (`STALE_NS`, stations of
   `planform_coarse_nordschleife.npz['ref']`) are measured but not fitted for the DOP (`stale_mask`).
7. **Centreline**: shared `planform.centre_from_edges` (medial line, 30 m smoothing, 12 m in tight corners,
   `fix_hairpins`), widths = ray hits along the final normals; `edge_order_check` = fold check.

## 4. What is done, with numbers

Done and on disk (`ND` = `D:\Coding\ClaudeCode\game2-survey-v3\nurburgring\`):

* `osm_nordschleife.npz`, `osm_24h.npz`, `lidar\` blocks, `planform_coarse_{nordschleife,24h}.npz`
  (logs `coarse_ns.log`, `coarse_24h.log`).
* `planform_lidaronly_{nordschleife,24h}.npz` (logs `lidaronly_ns.log`, `lidaronly_24h.log`): LiDAR fit only, DOP
  measured but not fitted, no guides, no zones, BEFORE RISE_REL. This is an intermediate product, not the deliverable.
  * NS: 20786 m plan; along surface (DGM1) 20836.2 m vs official 20832 (+4.2 m). Folds: 0 backward steps, 0 jumps.
    Widths median 7.79 m (4.57-14.42).
  * 24h: 25357 m plan; along surface 25417.6 m vs official 25378 (+39.6 m, UNEXPLAINED; route checked against the game;
    NGK chicane way 124 m vs alternative 136 m; check the GP route choice/official measuring line). Folds 0; one
    hairpin fix at 24h stations 349-505 (GP T1). Widths median 7.88 (4.56-20.64).
  * Independent check, DOP line vs LiDAR-only fit (NS): L n 7218 median |d| 0.073 m p95 0.213, within 0.20 m 93.8 %,
    within 0.25 m 96.5 %; R n 7291 median 0.075 p95 0.194, 95.4 % / 96.8 %. (planform.finish's own printout, all
    sources pooled: L p50 0.082 p95 0.262 within 0.25 m 94.3 %; R 0.083 / 0.275 / 93.7 %; 24h L 95.2 %, R 94.3 %.)
  * Coverage NS: LiDAR line 45-47 % of stations, DOP line 50-54 %, any line 73-76 %, no line within 6 m on ~6 %, no
    line within 30 m on 0.5-0.7 %; any measurement ~97 %.
* Registration (`register_{nordschleife,24h}.npz`): NS shift |p50| 0.069 m p95 0.140 max 0.508; raw unregistered DOP vs
  LiDAR |p50| 0.072 p95 0.186 (96 % within 0.2 m); single-station residual about the field |p50| 0.028 p95 0.104.
  24h: shift |p50| 0.073 p95 0.145 max 0.473; raw |p50| 0.083 p95 0.181; residual |p50| 0.026 p95 0.093.
  In the stale zones the repainted lines agree with 2023 to ~0.03 m except Pflanzgarten where the DOP width is 0.14 m
  narrower (real change). TODO: exclude stale zones from the registration samples (`ok &= ~stale` in `build`).
* Real changes 2023 -> 2025 (darker = newer asphalt in the LiDAR, matched to the works timeline), NS coarse stations:
  Fuchsröhre 3990-4960 (2023/24), Adenauer Forst 4995-5175 (2024/25), Kesselchen/Klostertal right-hander 11120-11375
  (2024/25, "180 m"), Eiskurve-Pflanzgarten 14460-15625 (2024/25, 1.15 km). Candidates 13700-14100, 17450-17650 show
  darker asphalt but no DOP-LiDAR offset (not masked). GP pit exit (resurfaced 2023/24) NOT located yet
  (`STALE_24H = []`).
* Full-lap review of the LiDAR-only NS result: contact sheets
  `ND\review\planform_lidaronly_nordschleife\sheet_00000.png ... sheet_20400.png` (150 m strips, DOP over LiDAR
  reflectance, green = left edge, red = right edge, offsets from the centreline in m). All 35 sheets inspected.
  The 24h GP part has NOT been reviewed.

### Problems found in the LiDAR-only NS result (centre stations of planform_lidaronly_nordschleife.npz)

Each needs a guide (snap polyline in `anchors/nurburgring_guides.json`) and/or a zone, then re-run and re-check:

| stations | side | problem | intended fix |
|---|---|---|---|
| 11950-12115 | L | Karussell: edge sits on the asphalt/concrete boundary; the drivable concrete bowl (~3.5-4 m) lies inside, ending at a dark gutter. Bowl has square ends at ~11950 and ~12110. View: `ND\review\zone_karussell.png`, `zone_karussell_z.png` | decided: edge = track-side boundary of the gutter (inner edge of the concrete); snap guide along the gutter + zone 'fall'; short held transitions at the square ends (document as decision) |
| 16930-16992 | L | Mini-Karussell: concrete banking between asphalt and a gutter + red/white kerb; current edge cuts across the concrete. View `ND\review\zone_minikar.png` (native ~E 356395-356425, N 5580305-5580390) | same treatment as Karussell |
| 13490-13600, 13720-13810, 14395-14445, 17440-17560, 13290-13340, 15180-15225 | L | a lighter (older) asphalt strip ~1 m wide between the dark asphalt and the white edge line; the LiDAR step stopped at the strip, ~1 m inside the paint. Views `ND\review\spots_lighter.png` | white line is the edge; either guides, or the generic fix below |
| 6165-6205 | R | same pattern (Kallenhard exit): lighter strip then a white line ~1.2-1.8 m beyond the fit. View `ND\review\zone_spotA.png` | same |
| 7880-7945 | R | Breidscheid: fit ~1.5 m inside the kerb (coarse wrong; gradual asphalt brightening). View `ND\review\zone_breid7915.png` | snap guide on the kerb's inner edge (native ~E 354179-354235, N 5582510-5582536) |
| 7375-7450 | R | the painted edge line bulges out by up to 1.5 m (paved widening bounded by the continuing white line); the fit cuts straight across with no measurement. View `ND\review\spots_abd.png` | snap guide along the bulged white line |
| 19060-19125 | R | junction mouth (access road, Döttinger Höhe); red edge bulges into it. View `ND\review\zone_jM.png` | spline bridge between the edge before and after, measurement held |
| 19340-19450 | R | lay-by separated by a DASHED white line; fit follows the lay-by's outer edge. View `ND\review\zone_jN.png` | snap guide on the dashed line (it is the edge) |
| 20455-20505 | L | Hohenrain: paved service area joins on the left; edge wanders +2.5 m into it. View `ND\review\zone_jO.png` | spline bridge / hold |
| 20660-20700, 0-60, 100-140 | both | T13: LiDAR has no ground under the gantry/bridge, junction with the 24h link | check on the final; guides as needed |
| 1845-1890, 3995-4000, 7950-7975, 17818-17855, 19745-19755 | both | bridges over the track: no LiDAR ground; DOP steps only ('step_gap') | verify on the final |
| 160-220 | R | bulge near a DOP seam (Sabine-Schmitz exit) | check on the final |

Generic fix proposed for the "lighter strip" pattern (not implemented): in `nurburgring_fine.measure_all`, extend the
LiDAR profiles outward (own U1 = 2.6 m instead of fine.U1 1.6) and, in the first pass only, let the outward search for
the first rise reach +2.0 m. With RISE_REL = 1.0 the lighter asphalt (+2..+2.5 dB, x1.6-1.8) is no rise, the paint
(x5-8) is; a kerb or concrete (x2.5+) still stops the search at its inner edge. A measurement of the strip/paint ratios
was started and interrupted; do it first (script idea: profiles of `lidar_source(fr)` along `EL/ER` of the lidaronly
npz at the stations above, median ratio to the inboard asphalt). Alternatively raise `nurburgring_coarse.ASPH_DB`
(1.6 dB) to ~3 dB and re-run coarse (changes everything; full re-review needed).

## 5. Not done

* `anchors/nurburgring_guides.json` does not exist. Format = `anchors/spa_guides.json` / `sarthe_guides.json`
  (`"crs": "EPSG:25832"`, guides `{side: L|R, name, runs: [{mode: snap, pts: [[E,N],...]}]}` in travel order;
  `mode` other than snap = taper between parallel lines). `planform.splice` replaces the edge between the guide's
  nearest end stations WHATEVER the distance: guides for GP-only sections must not be passed to the NS run (filter per
  layout in `run_finish`, e.g. write a per-layout temporary JSON). Zones ('fall', 'hold' = no measurement) can ride in
  the same JSON as an extra key per guide (`load_guides` ignores unknown keys); `run_finish` must build the zone
  function and pass it to `nfine.install(zones=...)` (and `measure_all` needs a 'hold' branch: all measurements NaN).
* The final runs (`python -W ignore -u nurburgring_planform.py nordschleife final`, then `24h final`): not run.
  `planform_nordschleife.npz` / `planform_24h.npz` do not exist.
* Shared-section identity: the 24h run measures the shared part again from its own coarse edge. Either verify
  max |dE| between the layouts on the shared part (target < 0.05 m) or build the 24h edges by splicing the NS edges in
  (preferred: measure once).
* Smoothness metric like Spa (deviation of the edge offsets from a 30 m-smoothed copy; report p95/max): not computed.
  `nurburgring_check.py` has a curvature-dominated metric that is not meaningful.
* 24h GP part: not reviewed; GP junctions (pit exit/entry, Variante, Müllenbach links, NGK, Anbindungen, T13) need
  guides; GP pit-exit stale zone to locate; 24h LiDAR-only right-edge gaps at 24h stations 221-243, 414-437, 486-542,
  1275-1292, 2408-2425, 2526-2561, 3943-3959, 4018-4033, 4096-4112, 24832-24853 and left 2502-2519, 3856-3884,
  21610-21699 (plus shared-part ones) to check.
* Rays/fold views at tight corners (Karussell, Aremberg, Hatzenbach, Goodyear-Kehre, Mini-Karussell, Sabine-Schmitz),
  ORIGIN refinement, the +39.6 m 24h length discrepancy.
* Phase 2 (do not start before phase 1 is accepted): lap (stations, S/F, sectors), surface/elevation and camber from
  the LiDAR/DGM1, review strips, kerbs logged BY HAND on close-up ortho strips and checked against real onboard
  footage (the user rejected automated kerb detection), run-off, barriers, export (`export_survey.py` pattern of Spa),
  and the real Nordschleife bridges the game lacks (bridges over the track at the stations listed above plus any
  others: read them from the LiDAR gaps / DOP; the game's `src/world/trackside` keeps footbridges only where real,
  see commit 8e5414b).

## 6. Scripts and how to run them (from `tools/survey`, Python with numpy/scipy/rasterio/laspy/PIL)

| order | command | output |
|---|---|---|
| 1 | `python nurburgring_sources.py` (module; `osm_lap(frame(), layout)`) | route checks; `osm_<layout>.npz` |
| 2 | `python -u nurburgring_lidar.py` (RAYON_NUM_THREADS=4, resumable via `.done_` markers) | `ND\lidar\*.npz` (done) |
| 3 | `python -W ignore -u nurburgring_planform.py <nordschleife|24h> coarse` (~10 min) | `planform_coarse_<layout>.npz` |
| 4 | `python -W ignore -u nurburgring_planform.py <layout> lidaronly` (~14 min NS) | `planform_lidaronly_<layout>.npz` |
| 5 | `python -W ignore nurburgring_register.py <layout>` (both layouts; seconds) | `register_<layout>.npz` + stats |
| 6 | `python -W ignore -u nurburgring_planform.py <layout> final` | `planform_<layout>.npz` (the deliverable) |
| 7 | `python -W ignore nurburgring_check.py <npz>` | coverage, independent checks, gaps, width jumps |
| 8 | `python -W ignore nurburgring_len3d.py <npz>` | plan and along-surface lap length |
| 9 | `python -W ignore nurburgring_review.py <npz> [s0 s1] [L=120] [per=4] [dop,refl|dopreg,refl]` | `ND\review\<stem>\sheet_*.png` |
| - | `python -W ignore nurburgring_spots.py <npz> <name> s0:s1 ... --ppm=16 --D=8 --src=dopreg,refl` | `ND\review\spots_<name>.png` |
| - | `python -W ignore nurburgring_view.py <name> E0 N0 E1 N1 [mpp] [npz|-] [dop,dopreg,lidar,lidarw]` | `ND\review\zone_<name>.png` (native grid, labels = edge station indices) |

Other modules: `nurburgring_raster.py` (mosaics), `nurburgring_fine.py` (measurements, layers, install),
`nurburgring_coarse.py`, `nurburgring_strip.py` (straightened strips), `nurburgring_register.py` (registration, stale
zones). Every run of `planform_*` takes the lidaronly/register files as inputs: after changing the LiDAR measurement,
re-run 4 -> 5 -> 6 in that order.

npz keys from `planform.finish`: `centre (n,2)` local m at 1 m spacing, `wl, wr` widths along the centre normals,
`EL, ER` edges (1 m), `zL/zR` fine corrections, `waveL/R`, `fixedL/R`, `EinL/R` (edge before correction), `oL/R`
normals, per source `lidar_line?, lidar_step?, lidar_clipped?, dop_*?`, `indep_lidar?, indep_dop?` (leave-one-out
residuals, m, + = outward), plus `ref, osm, mode, layout`.

## 7. Pitfalls

* `planform.splice` is unconditional (see above); guides must be in travel order and start/end on good edge ~10 m
  either side of the problem.
* Fine stage only moves an edge within +-1.2 m (pass 1) then +-0.6 m of the coarse/guide edge: anything further off
  needs a guide.
* LiDAR has no ground points on bridge decks and under gantries (black in the reflectance panels); the DOP is leaf-on:
  canopy shade hides long stretches (Fuchsröhre, Kesselchen, Hatzenbach, Wehrseifen...). There the result rests on one
  source; say so.
* LiDAR 'step' at a non-ridge paint line lies ~0.15-0.2 m inside the line; it is only used where no line is near.
* Use linear reflectance (`attr='reflin'`) for fine measurement; dB biases half-max points inward.
* Several earlier script files had CRLF endings; all `nurburgring_*.py` are LF now. Keep it that way.
* Weight thresholds: a 0.1 m cell gets ~0.13 Gaussian weight at 13 pts/m2; use minw ~0.02-0.03, not 0.15.
* `nurburgring_sources.py` docstring mentions cut DOP .npy tiles: they do not exist; the DOP is read from the JP2s.
  `register.stale_zones` docstring says native, the polylines are local.
* Scratch experiments (not needed) were in the session scratchpad: tcoarse/tfine/tlin/tdip/talign/trel.py.

## 8. Exact next steps

1. Quantify the lighter-strip ratios (section 4), implement the outward-extended first-pass LiDAR search (or the
   coarse ASPH_DB change), test on spots_lighter / spotA stations with the scratch approach (measure + fit a 1-2 km
   section only), check the Hatzenbach line agreement does not degrade.
2. Write `anchors/nurburgring_guides.json` for the table in section 4 (+ GP junctions for 24h), with zones; wire zones
   and per-layout guide filtering into `nurburgring_planform.run_finish`; add the 'hold' mode.
3. Exclude stale zones from registration; locate the GP pit-exit stale zone; re-run lidaronly (both) -> register ->
   final (both).
4. Full-lap contact sheets of both finals (NS whole lap; 24h GP part + T13 links), zone views and fold/rays views at
   the tight corners; fix and iterate.
5. Numbers for the report: per source, per edge independent checks (within 0.20 and 0.25 m, median, p95),
   registration, Spa-style smoothness, folds, plan + along-surface lengths vs 20.832 / 25.378 km, shared-section
   identity, every guided spot with its review image.

## Street-level and race-day evidence (cloud session)

Added 2026-12-09 by a cloud session that had no SURVEY_DATA (no DOP, no LiDAR). Nothing below is a measurement: it says
WHICH feature is the race edge, so that the guides can be drawn on the DOP/LiDAR. Every finding, with lat/lon, station
and the image links, is in `anchors/nurburgring_raceday.json` (30 findings).

Sources looked at:

* Mapillary street-level images (2018-04, 2019-04, 2023-05/06 cycling and Touristenfahrten, 2026-04/06/07).
* The official Porsche 911 Turbo S (992.2) Nordschleife lap from September 2025 (Dailymotion `x9q6aew`).
  * It is a 20.832 km lap from T13, with speed shown on screen.
  * Stations come from the speed read by template matching and integrated over time, pinned to the two bridges over
    the track (3998 and 19752). The timing line falls at NS s ~20746. Expect ±30 m between the anchors.
* The 24H Nürburgring 2024 Q2 onboard (dusk, 720p, Dailymotion `x8zd91y`).
* OSM through API map calls; all three Overpass instances failed.
* One corner-guide text (oversteer48).

Panoramax near the circuit has only a 2024-09 MTB ride 12–40 m off the track. It was not used.

Stations are `s_osm`: along `osm_lap(frame(), 'nordschleife')` from NS_START. The handoff's planform stations agree with
them to about 10 m:

| point | handoff station | `s_osm` |
|---|---|---|
| Breidscheid native point | 7915 | 7917 |
| Mini-Karussell | 16960 | 16953 |

### Q1: where the race edge is at the known error spots

| NS stations | side | race edge (what the guide should snap to) | confidence |
|---|---|---|---|
| Karussell 11950–12110 | L | See below. | high |
| Mini-Karussell 16930–16992 | L | See below. | high |
| 13290–13340, 13490–13600, 13720–13810, 14395–14445, 15180–15225, 17440–17560 | L | The white line, as assumed in section 4 (details below). | medium |
| Kallenhard 6165–6205 | R | The white line. | high |
| Breidscheid 7880–7945 | R | The kerb's inner edge, or the white line inside the kerb from about 7925 on (details below). | medium |
| 7375–7450 (Wehrseifen) | R | The white line (details below). | medium |
| 19060–19125 | R | A spline bridge along the continuing white line, as planned. | medium |
| 19340–19450 | R | The dashed white line, as planned. | medium |
| 20455–20505 (Hohenrain) | L | A spline bridge across the service-area mouth (details below). | low |

**Karussell, 11950–12110.** Images at s ≈ 11951, 11972, 12018, 12048 and 12091 (2018/2019) show this cross-section,
from the inside out:

* grass;
* a raised concrete edging stone;
* a narrow concrete gutter (~0.3 m);
* a **white edge line**;
* a **dark asphalt strip ~1.0–1.5 m wide**;
* the light concrete bowl;
* the main asphalt.

The 2025 onboard shows the same at mid-bowl. The edge is that white line, which is the track-side edge of the narrow
gutter.

This corrects the decision in section 4. That decision put the edge at the inner edge of the concrete, but the dark band
inside the concrete is drivable asphalt, not the gutter. The edge lies one strip width further in.

Before the bowl, at about 11951, block paving outside the line is not track. Zone 'fall' must stop at the line (or
the gutter step), not at the first darkening after the concrete.

**Mini-Karussell, 16930–16992.** The 2026, 2023 and 2019 images show the same build, with a red/white kerb in place of the
gutter: grass, kerb, white line against the kerb, dark asphalt strip ~1.5–2 m, concrete, asphalt. The edge is the white
line at the kerb, beyond both the concrete and the strip.

**Lighter-strip spots.** At 13290–13340, 13490–13600, 13720–13810, 14395–14445, 15180–15225 and 17440–17560 (L), every
image shows a continuous white line with grass, or a red/white kerb, right outside it. No line or step separates the paler
band from the dark asphalt. The images cannot resolve the ~1 m strip itself, so its width must come from the LiDAR. The
generic outward-search fix in section 4 points the right way.

**Kallenhard, 6165–6205 (R).** Outside the white line: grass ~3–4 m, then a red/white painted wall. There is no paving
beyond the line.

**Breidscheid, 7880–7945 (R).** From about 7870 to 7900 a red/white kerb lies directly on the asphalt (2025 onboard). From
about 7925 to the bridge there is a white line, then a red/white kerb, then a paler paved apron, then the bannered wall.
The edge is the kerb's inner edge, or the white line where one is painted inside the kerb. The apron is the "gradual
brightening" and is not track.

**Wehrseifen, 7375–7450 (R).** The white line runs along the outside. Behind it, near the painted parapet of a
forestry-track underpass (OSM w41454323, crossing at s ≈ 7408), there is grass and then a paved widening. The imagery
cannot measure the 1.5 m bulge: take it from the line on the LiDAR/DOP, and never from the paving.

**19060–19125 (R).** The guardrail has an overlapped access gap, and the edge line runs on past it.

**19340–19450 (R).** The 2025 onboard shows the dashed line. In 2023, cones stood on it.

**Hohenrain, 20455–20505 (L).** The guardrail ends (orange end piece) at the gap to the service area. A solid white line
crosses the lane diagonally near 20475 (2026). Read it on the DOP before writing this guide; what it separates is unknown.

### Q2: bridges and gantries over the Nordschleife

Over the track (the game has none; `bridges: []` in `nurburgring.js`):

| NS `s_osm` | what | evidence |
|---|---|---|
| 3998 (deck ~3995–4002) | Forestry-track concrete beam bridge at the end of Aremberg, just before the Fuchsröhre. YOKOHAMA banners in 2025; graffiti on the abutments. | OSM w41795617 (bridge=yes, layer=1) and w682962264; 2025 onboard; corner guide ("finishes under the bridge") |
| 19752 (deck ~19750–19756) | Forestry-track beam bridge on piers at Antoniusbuche, on the Döttinger Höhe (the "Bilstein bridge"); banner. | OSM w29898554 and w683289897; 2025 onboard; corner guide |
| ~20700–20715 (±15 m) | Steel truss gantry over the track and the side lanes, just after the L 93 underpass. | Mapillary 2023 and 2026; 2025 onboard; not in OSM |

**Correction to sections 4 and 5.** Three of the five "bridges over the track" are the track crossing OVER a road. The
LiDAR gap there is the bridge deck, which is not ground class, not a shadow:

| NS `s_osm` | place | road below | raceway way |
|---|---|---|---|
| 1840–1904 | Quiddelbacher Höhe | B 257 | w41395681 |
| 7957–7974 | Breidscheid bridge | B 257 | w41395647 |
| 17822–17850 | start of Döttinger Höhe | L 92 | w41395652 |
| 20669–20690 | Hohenrain/T13 | L 93 | w41395668 |
| 101–135 | T13 | K 73 | w41395673 |

The evidence for these:

* OSM tags the raceway segment bridge=yes, layer=1 and leaves the road below without a layer tag.
* The 2025 onboard shows nothing overhead at 1807–1862, 7902–7957 and 17776–17831.
* The corner guide describes Quiddelbach and Breidscheid as corners "over the bridge" and "of the bridge itself".

In the game these are decks with parapets and a road underneath.

Underpasses (OSM tunnels, nothing overhead) are at 6969, 7408, 8404, 9996, 14356, 16603 and 18740 (the K 20 road
tunnel). The LiDAR gap at NS 0–60 has no bridge or gantry in OSM or the imagery; its cause is unknown.

### Q3: the 24h GP part (stations along the OSM 24h lap from the GP S/F node)

* **Variante 24h.** It leaves the GP inside the T1 hairpin at node 290934238 (s ≈ 413) and rejoins at 368405665
  (s ≈ 558).
  * OSM way 31010602 says "FIXME: Verbindung zur Strecke geschätzt", so OSM is useless at both junctions.
  * The 2024 onboard crosses a very wide paved area after T1. The edges here are white lines inside paved run-off, so a
    LiDAR step will find the paving instead.
  * The right-edge gaps at 414–437 and 486–542, and the T1 hairpin fix at 349–505, sit on these junctions. They need
    guides from the painted lines, with the Arena mouths spline-bridged.
* **Paved run-off on the whole GP part.** The 2024 onboard (t ≈ 30–98 s) shows asphalt and green-painted asphalt behind
  the white lines and red/white kerbs at almost every corner. On the GP part, take every edge from the line layer and
  never from a step.
* **Müllenbachschleife.** It is part of the 24h layout. The lengths agree: 25.378 − 20.832 = 4.546 km is the GP minus
  the Arena, with the Müllenbach loop. Its junction mouths need bridging:
  * the Sprintstrecke short-cut w1149161209 (joins at s ≈ 804 and 2447);
  * the old Müllenbachschleife w32894541 (961 and 2308);
  * rallycross ways (1261–2167);
  * the NGK bypass w1149161211 (3749–3873).
* **Links at T13.**
  * GP to NS: the link leaves the Sprintstrecke at s ≈ 4023 and joins the T13 way at s ≈ 4121 (NS ≈ 50).
  * NS to GP: it leaves at s ≈ 24765 (NS ≈ 20694, at the L 93 bridge and the T13 gantry) and joins the GP straight at
    s ≈ 24906.
  * The "Boxengasse an T13" pit-lane ways run alongside both links.
  * The right-edge gaps at 4018–4033, 4096–4112 and 24832–24853 are at these junctions.
* **Structures on the GP part.**
  * The BMW-Brücke is a covered footbridge over the pit straight at s ≈ 25164 (OSM w34444288; a "BMW M POWER" banner
    in 2024).
  * There is a start-light gantry near S/F; its position was not measured.
  * A lattice "RAVENOL" gantry stands after the Variante; its station is unknown (roughly 600–1000).
  * The track crosses over the B 258 at s ≈ 679–722 (OSM w790945811).
* **Second start line in OSM.** Node 370477491 "Start-Ziel" lies about 244 m before the ORIGIN node. Which line the 24h
  race times from is unknown.

### What the guides should say (summary)

* Karussell and Mini-Karussell: snap to the inner white line beyond the dark strip, and stop zone 'fall' there.
* The six lighter-strip spots, Kallenhard and Wehrseifen: snap to the white line.
* Breidscheid: snap to the kerb's inner edge, or the line inside it.
* 19340–19450: snap to the dashed line.
* 19060–19125 and the Hohenrain mouth: spline-bridge with the measurement held.
* GP part: line-only edges, with guides at the Variante, Müllenbach, NGK and T13-link junctions.

### Still unknown

* The exact positions of all the above, which only the DOP/LiDAR can give.
* Whether the Wehrseifen line really bulges by 1.5 m.
* What the diagonal line at Hohenrain separates.
* The stations of the T13 gantry (±15 m), the RAVENOL gantry and the start-light gantry.
* The cause of the NS 0–60 LiDAR gap.
* The GP pit-exit resurfacing zone (nothing in the imagery locates it).
* The 24h timing line.
* Race-day temporary structures other than the gantries above.

## Progress (cloud worker, phase 1)

Started 2026-12-09 ~15:45 UTC in a cloud container (4 CPU, 15 GB RAM, shared with the Le Mans worker). Updated as the
work goes; the newest state is at the end of each list.

### Environment and data restore

* `SURVEY_DATA=/home/user/survey-data` (ND = `/home/user/survey-data/nurburgring`),
  `SURVEY_ARCHIVE=/home/user/survey-archive` (raw downloads under `research_data/`). `nurburgring_sources.py` now reads
  `SURVEY_ARCHIVE` (default unchanged: the D: archive).
* Network only through the session's gate (`netgate.py`); threads 2 (`OMP/OPENBLAS/MKL/RAYON_NUM_THREADS=2`).
* GeoBasis-RLP directories: DOP20 `https://geobasis-rlp.de/data/dop20rgb/current/jp2/dop20rgb_32_<E>_<N>_2_rp_2023.jp2`
  (2 km, 2023 is the current vintage there); LiDAR `.../data/las/current/las/lpolpg_32_<E>_<N>_1_rp.laz` (1 km, no year
  in the name; metadata `.../las/current/metadata/lpolpg_32_<E>_<N>_1_rp_meta.xml` says "Erfassung 2025-03-22"; GPS
  time of tile 356_5581 = 2025-03-20; point format 1 + extra bytes Amplitude, Pulse width, Reflectance, Deviation);
  DGM1 `.../data/dgm1/current/tif/dgm1_32_<E>_<N>_1_rp_2025.tif`.
* OSM: the API multi-fetch `ways.json?ids=` answered 400 (the parameter is `ways=`), `way/<id>/full.json` one by one
  hit a 429 after 2 ways (gate stopped it); Overpass private.coffee and kumi.systems answered with a server error
  (their database was down), overpass-api.de reset the connection. Retried later as the coordinator directed (below).
* `nurburgring_lidar.py`: reads each LAZ in 5 M-point chunks (~0.8 GB RSS; a 51 M-point tile takes ~21 s), takes file
  arguments, and also writes the ground points 40-150 m from the OSM laps to `ND/lidar_ring/` (same format; run-off
  for phase 2) besides the 40 m pipeline blocks in `ND/lidar/`. Raw LAZ tiles are deleted after each cut is checked;
  `ND/lidar_tiles.txt` lists the tiles (name and point counts) so they can be fetched again.
* OSM: built from 4 API requests at 16:27 (1x `ways.json?ways=` with the 76 route ways, 3x `nodes.json?nodes=` with
  1425 nodes); the 2 ways fetched earlier match. Route assertions pass; OSM laps NS 20785.7 m, 24h 25356.9 m (the same as
  the first survey's OSM copy). `ND/osm_<layout>.npz` (keys `lap`, `osm` = smoothed reference) written.
* Tiles: LAZ 32 (1 km, ±150 m corridor of both OSM laps; list in `ND/lidar_tiles.txt` as they are cut); DOP 13 (2 km:
  350_5580, 352_5576..5582, 354_5576, 354_5578, 354_5582, 356_5578..5582, 358_5580, 358_5582; also enough for phase-2
  strips 70 m out). DGM1/DOM1 are fetched by the separate terrain agent (archive `dgm1/`, `dom1/`: read only here).

### ORIGIN (done, before any planform run)

`ORIGIN = (50.33400854, 6.94529323)` (ETRS89) = E 353773.663 N 5577787.081 = local (0, 0): midpoint of the painted GP
start line between the two edge lines it meets (pit-wall side E 353768.238 N 5577792.750, grandstand side E 353779.088
N 5577781.412; 15.69 m; the line is square to the edges within 0.2 deg), read on the 2025 LiDAR with
`nurburgring_trace.py` (straight-line fits: residual sd 0.05 / 0.03 / 0.02 m). The DOP 2023 gives the same point within
0.16 m (its misregistration). 1.10 m from the old ORIGIN (OSM node 3099078401). The grid boxes lie behind this line.
A second painted transverse line with grid boxes crosses the straight ~244 m earlier at OSM node 370477491 "Start-Ziel"
(~E 353945 N 5577952): not used (which line the 24h race times from is still unknown).

### Karussell (read on the data)

Straightened strip along the OSM lap (`review/strip_kar_osm.png`) and cross-section profiles: the inner white edge
line runs CONTINUOUSLY through the Karussell, ~4.6 m left of the OSM line. Between the bowl's square ends (OSM stations
~11950 and ~12100) the concrete bowl (2.8 m, LiDAR -5 dB, DOP bright) and a dark asphalt strip (0.8-0.9 m, -9.8 dB) lie
between the main asphalt and the line; before and after the bowl the main asphalt runs up to the line. Beyond the line:
a darker hard gutter, then grass. So the left edge = the line everywhere (no jump at the bowl ends); the ordinary
first-rise search stops at the concrete, hence a guide traced on the line + zone mode 'kline' (`nurburgring_fine.measure_kline`:
inboard reference = the strip just inside the line, search +-0.45 m of the guide) over OSM 11940-12110.
Trace check (unregistered DOP): LiDAR - DOP median -0.02 m, |d| p50 0.13, p95 0.68 (the worn line in places: each
source about the combined line p50 0.05-0.07, p95 0.21-0.23 after dropping jumps).

### Code changes so far (all in `nurburgring_*.py`)

* `nurburgring_fine.py`: zone modes `hold` (not measured; run-wise measurement with PAD = 12 so filters never see held
  stations), `line` (no steps), `kline` (above), `fall` (kept, unused), `climb` (session 2, below); lighter-strip fix:
  in the first pass, where nothing rises within +-1.2 m, the LiDAR search continues outward to REACH = 2.6 m (profiles
  to 3.2 m), flagged `ext`.
* `nurburgring_planform.py`: guides and zones from `anchors/nurburgring_guides.json` filtered per layout (`layouts`
  key; the layout's guides are written to `ND/guides_<layout>.json` for `planform.finish`); the 24h run takes the
  shared part from the Nordschleife run of the same mode (held guides = NS edges from SHARED_MARGIN = 40 m past node
  65385942 to 40 m before node 65385912, plus `hold` zones).
* `nurburgring_register.py`: stale zones as native end points (`STALE`, station numbers change with every coarse run),
  excluded from the registration samples; `dop_shift` uses the NS table where the layouts share the track.
* `nurburgring_check.py`: Spa-style smoothness (per-side width minus its 30 m (FWHM) smoothed copy), `--own` (stats on
  the stations the run measured itself).
* New: `nurburgring_trace.py` (trace a line/step in both sources), `nurburgring_guides_build.py` (writes the guides
  JSON from traced specs), `nurburgring_asphalt.py` (stale-zone survey), `nurburgring_rays.py` (fold view).

### Lighter-strip fix (measured, implemented, unit-tested)

Kallenhard (OSM 6165-6205 R) median cross profile: the "lighter strip" is a GRADIENT, not a step: dark asphalt -9.4 dB
rises steadily over ~3 m to x2.4 (linear), then the white line peaks at only x4 (x1.9 over the asphalt next to it,
pulse width 5.67 ns), then the verge x2.8. So (i) from the coarse edge (~1.8-2.3 m inside the line) the first rise is
the gradient and the 0.45 m peak search ends still rising (old result: a step ~0.4 m inside the line, or nothing beyond
the 1.2 m window); (ii) with the edge on the line, the inboard reference is the lighter asphalt and RISE_REL = 1.0
rejects the faded paint (no LiDAR line at all). Fix in `measure_lidar`:
* first pass: where nothing rises within +-1.2 m, search on outward to REACH = 2.6 m (profiles to 3.2 m);
* where the peak search ends still rising, climb the (0.2 m-smoothed) profile to its first local maximum (first pass:
  up to REACH; second pass: LINE_CLIMB = 0.9 m) and take it if it is a NARROW ridge (dip > DIP_MIN and, 0.3 m before
  the peak, at least half the dip lower: paint, not the far side of a kerb) -> kind 2;
* a ridge (never a step) needs only RISE_REL_LINE = 0.5 x the inboard level -> kind 4.
Synthetic tests: gradient lines 0.65-2.55 m out found within 0.01 m; a kerb plateau and a plain line unchanged. Real
Kallenhard, starting 1.5 m right of OSM: pass 1 finds the line at 68 % of stations (by climbing), pass 2 at 100 %, at
-3.55 m (vs OSM); DOP line -3.61 m; LiDAR - DOP (unregistered) median -0.04 m, |d| p95 0.13 m.

### Data restored (17:34)

All 32 LAZ tiles cut and their raw files deleted: `ND/lidar/` 563 MB (the same size as the first survey's blocks),
`ND/lidar_ring/` 1.2 GB; `ND/lidar_tiles.txt` lists the tiles with point counts. DOP: 13 JP2 tiles (1.8 GB) in
`SURVEY_ARCHIVE/research_data/nurburgring/dop20/`. OSM json in `.../osm/nurburgring.json`.

### Spots read on the data before the coarse run (guides in `nurburgring_guides_build.py`)

* Wehrseifen 7375-7450 R (`review/strip_wehr.png`): the white line bulges from -5.0 to -6.4 m (from OSM) round the
  parapet in BOTH sources (the evidence's "1.5 m bulge" is real). Snap guide on the bulged line.
* Breidscheid 7840-7943 R (`review/strip_breid.png`): white line at -5.4 m; the 2023 DOP shows the red/white kerb only
  from ~7918, outside the line (the kerb-evidence file puts the Breidscheid kerb on the LEFT); inside the line the LiDAR
  asphalt is lighter from -3.5 m (the gradient again). Snap guide on the line. Bridge deck 7943-7975: no LiDAR ground.
* Hohenrain 20420-20540 L (`review/strip_hohen.png`): a white line runs on along the left past the paved service
  area (+4.8..+5.2 m from OSM, then +4.0..+4.2 m). Snap guide on it (not a hold: the line is there in both sources).
* Mini-Karussell (`review/strip_minik.png`, profiles): same build as the Karussell; slabs ~OSM 16911-16975 at
  +0.5..+3.1 m, dark strip +3.3..+4.1 m, then the white line + red/white kerb band (inner edge +4.15 m in the slab section,
  +4.35 m after), grass from +5.1 m. In the LiDAR the line against the kerb is a step, not a ridge (measure_kline
  takes the LiDAR half-max there). Guide at the kerb's inner edge + zone 'kline' over OSM 16905-16982.

### Session 2 (2026-12-09 23:27 UTC on, after a machine restart; data and scratchpad survived)

Station numbers below are on the smoothed OSM laps (`osm_ref`, = the `osm` key of `planform_coarse_<layout>.npz`),
the axis of `nurburgring_guides_build.py`. The coarse `ref` is a different polyline (NS 20776 vs 20771 m, 24h 25349 vs
25337 m): strips on `ref` are offset by up to ~12 m in station; read guide offsets on `osm`.

More NS spots (strips on `osm`):
* Döttinger Höhe 19095-19122 R (`review/strip_doett1o.png`): the solid edge line runs straight on at -5.3 m across the
  access-road mouth in both sources; the coarse edge sagged to -7.8 m into the mouth. Traced guide + zone `line`.
* Döttinger Höhe lay-by 19365-19445 R (`review/strip_doett2o.png`): the edge line goes on at -5.2..-5.3 m, dashed over
  19387-19440; the coarse edge followed the lay-by's outer rim (-8.25 m). Traced guide + zone `line` (no step at the rim).
* Lighter strip, 2 of the 7 listed spots NOT fixed by the generic fix (the lighter band is a plateau there, so its inner
  edge is accepted as a step): 13540-13590 L (fit sagged to +2.5 m, line at +3.7..+3.9) and 14390-14446 L (fit +2.4,
  line +4.0 -> +5.0). Traced guides (`review/strip_l135.png`, `strip_pfl.png`). The other five (13290-13340,
  13720-13810, 15180-15225, 17440-17560 L, Kallenhard 6165-6205 R) sit on the line in the lidaronly run
  (`review/spots_lighter.png`).

24h GP part, reviewed on the coarse run (`review/tmp_coarse24/sheet_*.png`, plan views `zone_t1var/t1m/t13/t13g.png`,
strips `strip_gpA..G.png`):
* A, T1 approach 166-309 R: a solid pit-exit blend line leaves the edge at ~166 (-8.5 m), runs to -0.2..-1.4 m
  (242-309) and ends at a transverse line at ~309; a dashed line goes on at ~-8.5 and the pit-exit lane lies between.
  DECISION (precedent: Spa La Source pit-exit separator, Le Mans pit exit "the edge moves where the separation line
  ends"): the R edge follows the blend line, then tapers out to the edge line (-8.2 m) by ~335 in a `hold` zone. The
  track is ~7 m wide over 242-309 and widens to ~15 m at T1 entry. Alternative (pit-exit lane counted as track) not used.
* B, Variante 24h merge 478-540 R: the GP from the Arena joins from the right; the coarse edge is a smooth bridge from
  the Variante's right line to the GP's west kerb, crossing the GP's east kerb at ~500. `hold` zone (keeps the bridge).
* C, 1150-1305 R: white edge line at -5.2..-6.4 m with a dark paved shoulder beyond it (coarse edge on the shoulder's
  rim, -8.5 m), then a side-road mouth ~1265-1300. Traced guide.
* D, 1550-1588 R (mouth): coarse edge straight across: no action.
* E, NGK 3764-3797: the coarse L edge ~1 m out on the kerb, within the fine window: no action (check on the final).
* F, GP-NS link 4018-4040 and 4094-4102 R: mouths where the GP turns away / a small road joins; the coarse edge sagged
  to -6.8 m. Guide from read offsets + two `hold` zones.
* G, NS-GP link 24761-24867 R: the coarse edge follows a white line along a light gore island; a second, thin line
  starts inside the asphalt at ~24761 (-2.1 m) and diverges slowly (a lane divider of a branch towards the T13 paddock
  or a pit-entry lane: NOT decided from the imagery). Kept the outer line (continuous asphalt, a painted edge); if the
  divider is the race edge, the link narrows by up to ~4 m there. OPEN QUESTION for the owner.
* Structures over the GP part seen in the DOP/LiDAR (phase 2): start-light gantry ~24h 20; lattice gantries ~737 (the
  "RAVENOL" one), ~1848, ~2518; footbridge/structure ~4078 (GP-NS link); T13 gantry ~24757 and the L 93 bridge
  24725-24757 (no LiDAR ground); overhead cables ~3355-3435 and ~25025-25050; BMW bridge ~25160; LiDAR without ground
  over 2527-2580 (cause not identified) and from ~4175 on (the NS 0-60 gap). Transverse painted lines at ~309, ~3570,
  ~3980, ~25105 (OSM "Start-Ziel" node) and the ORIGIN line.

Registration (lidaronly -> `register_<layout>.npz`):
* NS: 2579 stale centre stations excluded; pairs L 4590 R 5143; shift |p50| 0.066 p95 0.137 max 0.511 m; residual of
  single stations about the field |p50| 0.029 p95 0.102 (97.8 % within 0.2 m); raw unregistered |p50| 0.070 p95 0.180.
* 24h (own GP part; the shared part has no pairs because it is held): pairs L 3054 R 3025; shift |p50| 0.106 p95 0.136;
  residual |p50| 0.024 p95 0.078 (99.1 %). Its spline field is meaningless across the 13 km held gap (down to -4.4 m in
  the middle) but `dop_shift` drops every 24h station within 3 m of a NS station (24h 4117-24776 here), so only the GP
  part's values are used (-0.11..+0.12 m at its ends).
* GP pit-exit stale zone: NONE found. Per 50 m the DOP-LiDAR line residual medians are <= 0.04 m on both edges of the
  whole GP part, the blend line included. The asphalt is darker (newer) at 24h 700-850 (after the B 258 bridge,
  -10 dB vs -8.5) but its lines were not moved. `STALE` keeps the four NS zones only.

Length investigation (lidaronly centrelines, DGM1 2025 along the surface; script idea in the scratchpad `lensplit.py`):
* NS plan 20786.6, surface 20836.3 m (official 20832: +4.3 m, 0.02 %).
* 24h plan 25358.5, surface 25419.6 m (official 25378: +41.6 m). Split at the shared-section nodes: shared part 24h
  20691.0 / NS 20693.1; NS T13 piece not used by the 24h 143.2; 24h GP part 4728.6. Official 25378 - 20832 = 4546 =
  GP part - 143 -> official GP part ~4689 m: the excess (~38 m) is entirely in the GP part. OSM's own 24h lap is
  25356.9 m plan (independent geometry, same length). GP part by piece (surface): S/F-Variante 415, Variante 145, to
  the Sprint junction 249, Müllenbach loop 1645, to NGK 1306, NGK 124, to the link 150, link to T13 101 | link back
  140, straight to S/F 453. No route alternative known here removes ~38 m (NGK alternative is +12; the Sprint short-cut
  removes >1 km). Conclusion: not a measuring error; the official 25.378 km rests on a route definition / measuring line
  for the GP part that differs by ~38 m from the OSM route (which junction paths, or an older Variante/link). UNEXPLAINED.

First NS final (guides incl. the four above) and why it was re-done:
* `planform_nordschleife.npz` v1: 0 backward steps, width 7.09-12.37 m, but the independent checks were WORSE than the
  lidaronly run's: DOP vs fit without DOP L 95.1 / R 92.4 % within 0.25 m, LiDAR vs fit without LiDAR 90.5 / 89.5 %
  (stale stations excluded: 95.8 / 93.7 and 93.7 / 91.5 %). `nurburgring_check.py` now also prints every independent
  check with the stale zones excluded ("[no stale]").
* Cause (diagnosed at NS R 2950-3010, 19550-19610 and the Fuchsröhre gap R 4716-4783 with scratch `why.py` / `k2.py`):
  the gradient CLIMB of the lighter-strip fix (kind 2) took the bright rim of the verge (a broad hump: rise over
  ~0.6 m, falls back only ~15-20 %) for paint, 0.6-0.9 m outside the real edge. As "lines" these suppressed the correct
  LiDAR steps within 6 stations, so the LiDAR-only fit sat outward; where the registered DOP line pulled the final edge
  back onto the true edge (e.g. R 2980: LiDAR step -0.00, DOP line +0.02 about the final edge), the leave-one-out
  residual showed the conflict. In the Fuchsröhre the climb pushed the pass-1 edge ~0.8 m out, so pass 2 (+-0.6 m)
  rejected the real rise as "inside": a 67 m unmeasured gap in both runs.
* Fix: the climb now runs only in zone mode `climb` (the five lighter-strip spots it was made for: Kallenhard R
  6155-6215, L 13280-13350, 13710-13820, 15170-15235, 17430-17570; the two others have guides), and a climbed peak
  must stand out by the FULL dip (`CLIMB_NARROW = 1.0`, was 0.5). Kallenhard still measured (pass 2 line 83 %, -3.54 m
  vs OSM; DOP -3.58). Then lidaronly -> register -> final again for both layouts.

NS->GP link divider (24h ~24761-24867 R), check ordered by the orchestrator (10 min cap, view only):
* Evidence: Mapillary 674918767773657 (2023-06-24, 24h s~24739, looking SW under the T13 gantry; a cycling event, not
  race day): the right guardrail stands at the OUTER asphalt edge; the thin white divider is visible ahead inside the
  lane; nothing (cones, barrier, kerb) closes the strip beyond it. `anchors/nurburgring_raceday.json` (2024 24h Q2
  onboard, t~489-498 s, viewed in the earlier session) mentions red/white chicane kerbs and walls on this link but not a
  closed lane; the frames were not kept and no other race-day image of this spot is on disk (YouTube is off limits).
* Decision: KEEP the outer edge line as the race edge (default). UNCONFIRMED: if race-day footage shows the strip beyond
  the divider closed off, move the edge to the divider and make the strip run-off (surface paved, paint null), as the
  Le Mans shoulders.

### Phase 1 result (2026-12-10 ~01:00 UTC): final planforms

Runs (logs in ND): `lidaronly_ns2`, `lidaronly_24h3`, `register_ns2`, `register_24h3`, `final_ns2`, `final_24h4`.
Deliverables: `ND/planform_nordschleife.npz`, `ND/planform_24h.npz` (+ `planform_lidaronly_*`, `register_*`).
Bug fixed on the way: `nurburgring_fine.measure_all` padded a non-held run that wraps past the array end into an
empty index range (24h lidaronly crashed); the scratch `run.sh` now returns Python's exit code.

Guides / zones (`anchors/nurburgring_guides.json`, built by `nurburgring_guides_build.py`): 13 guides (NS/both:
Karussell, Wehrseifen, Breidscheid, Hohenrain, Mini-Karussell, Döttinger Höhe mouth + lay-by, lighter strips 13530 and
14390; 24h only: T1 pit-exit blend line, Müllenbach R line, Müllenbach L kerb inner edge (added after the 24h final v1
showed the L edge ~2 m out on the green paint at 24h 1145-1205, `review/strip_gpL1150.png`), GP-NS link mouths) and
13 zones (2 kline, 5 climb, 2 line, 4 hold).

Independent checks (`nurburgring_check.py`, leave-one-source-out, where the other source has a line within +-5 m;
"[no stale]" = without the four resurfaced zones, where the 2023 DOP shows the old lines and the fit without LiDAR is
an interpolation over up to 1.15 km):

| layout / edge | check | n | median | p95 | within 0.20 | within 0.25 |
|---|---|---|---|---|---|---|
| NS L | DOP vs fit without DOP, no stale | 6959 | 0.032 | 0.119 | 97.6 % | 98.2 % |
| NS R | DOP vs fit without DOP, no stale | 7062 | 0.029 | 0.113 | 97.5 % | 97.9 % |
| NS L | LiDAR vs fit without LiDAR, no stale | 7719 | 0.024 | 0.102 | 97.3 % | 97.8 % |
| NS R | LiDAR vs fit without LiDAR, no stale | 7545 | 0.023 | 0.128 | 96.2 % | 96.9 % |
| NS L / R | DOP, all stations | 7524 / 7506 | 0.034 / 0.030 | 0.191 / 0.171 | 95.3 / 95.4 % | 96.5 / 95.8 % |
| NS L / R | LiDAR, all stations | 8479 / 8118 | 0.027 / 0.025 | 0.341 / 0.282 | 91.8 / 93.8 % | 92.9 / 94.6 % |
| 24h own L | DOP / LiDAR | 3444 / 3712 | 0.024 / 0.020 | 0.085 / 0.082 | 98.3 / 96.8 % | 98.5 / 96.9 % |
| 24h own R | DOP / LiDAR | 3480 / 3567 | 0.023 / 0.020 | 0.081 / 0.083 | 98.8 / 97.4 % | 99.1 / 97.7 % |

(24h "own" = the GP part and links the 24h run measures; no stale zone there.) The NS lidaronly run (the
registration input) gave DOP vs LiDAR-only fit L 96.9 % / R 96.6 % within 0.25 m (no stale 97.2 / 96.8 %), p95 0.21 /
0.20 m. Coverage NS final: LiDAR any 97.8 / 98.3 %, DOP any 73.8 / 73.6 %; unmeasured runs >= 15 m: L 3 (2456-2474,
6347-6364, 18350-18419), R none.

Registration: NS shift |p50| 0.067 m p95 0.138 max 0.483, residual about the field |p50| 0.028 p95 0.098 (97.7 % within
0.2 m); 24h GP part |p50| 0.105 p95 0.138 max 0.163, residual |p50| 0.024 p95 0.078 (99.2 %).

Smoothness (Spa metric: per-side width minus its 30 m-smoothed copy): NS p50 15 mm p95 113 mm p99 222 mm, max 488 mm at
centre 8116 (Ex-Mühle: both edge lines bow out together, real); 24h own p95 145 mm, max 748 / 763 mm at the Variante
merge (460) and the pit-exit taper (310), both real junction geometry.

Folds: 0 backward steps and 0 jumps > 3 m on all four edges; `nurburgring_rays.py` finds no folds on either lap; rays
views `review/rays_{t1_24h,dunlop_24h,ngk_24h,sabine,aremberg,hatzenbach,adenauer,wehrseifen,karussell,minikar}.png`
(T1 viewed: clean fan round the apex). One hairpin fix at 24h T1 (lap stations 349-506, max ratio 0.92).

Lengths (DGM1 2025, sigma 3 m): NS plan 20786.8 m, along the surface 20836.4 m (official 20832: +4.4 m, 0.02 %);
24h plan 25359.5 m, surface 25420.6 m (official 25378: +42.6 m, in the GP part, see above: UNEXPLAINED). Widths: NS
median 7.87 m (6.45-12.37), 24h 7.98 m (6.46-20.63).

Shared-section identity (`nurburgring_check.py planform_24h.npz planform_nordschleife.npz --shared`): 24h edges vs NS
edges over the held part (L 20579 / R 20553 stations): median 0.0 mm, p95 0.3 / 0.1 mm, max 17 / 34 mm (the splice
junctions); centre >= 100 m inside: median 1.9 mm, p95 22.8 mm, max 71.5 mm (centres are recomputed per layout).

Review status (honest): compact contact sheets written for the whole NS final (`review/planform_nordschleife_c/`, 14
sheets, 150 m strips, DOP registered over LiDAR) and the 24h GP part (`review/planform_24h_gp/`, 4 sheets). Viewed in
this session: NS sheet 0-1500, GP sheet 0-1500 (found and fixed the Müllenbach L kerb), all targeted spots listed above
(guides, lighter strips, Fuchsröhre, T1). NOT yet viewed: NS sheets 1500-20787 and GP sheets 1500-4200 / 24700-end:
the next step before phase 2.

Open points: (1) the NS->GP link divider (kept outer line, unconfirmed); (2) the +42.6 m 24h length; (3) T1 pit-exit
decision (blend line as edge, documented); (4) remaining sheets to view; (5) phase 2 not started.

## Progress (cloud worker, phase 2 steps 1-3: lap, surface, strips)

Both layouts are built in `SURVEY_DATA/nordschleife/` and `SURVEY_DATA/nurburgring24h/` (the brief's names). Environment on this
machine: `export SURVEY_DATA=/home/user/survey-data SURVEY_ARCHIVE=/home/user/survey-archive` (the DOP and DGM1 come from the
archive; without SURVEY_ARCHIVE the DOP reads as empty).

Run (one command per layout, about 12 min NS, 15 min 24h; then the shared check):
`python nurburgring_phase2.py nordschleife` / `python nurburgring_phase2.py nurburgring24h` / `python nurburgring_shared.py`.
New files: `nurburgring_ground.py` (LiDAR ground and reflectance over corridor + ring blocks, DGM1, layout names),
`nurburgring_lap.py`, `nurburgring_surface.py`, `nurburgring_strips.py` (also `--render <flight> s0 s1`),
`nurburgring_shared.py`, `nurburgring_phase2.py`. The generic `lap.py` and `surface.py` are used unchanged.

### Step 1: `lap.npz` and the control lines
The line is re-measured at every run (half-maximum mid-line of the painted line across the track, LiDAR 2025 reflectance and
registered DOP averaged) and the lap is rebuilt from it, so a revised planform needs no edits. Both laps are in the one local
frame (origin = the GP start line), so the layout offsets for the game are `C0_24h - C0_NS`.
* **24h: the thin transverse line at the front of the grid on the GP pit straight** (the frame ORIGIN, OSM
  raceway=start-finish). 0.35 m wide, square to the track, the grid-slot marks behind it. Planform index 0 is 0.3 m from it
  (LiDAR -0.35 m, DOP -0.25 m). `s0_index` 25359.7027, C0 (-0.038, -0.036) m, 0.05 m from the origin. Re-measured on the
  finished lap: LiDAR -0.05 m, DOP +0.05 m from station 0. The old layout's station 0 lands at lap station 1.0 and the
  pole bar (-10.3) at 25350.5, i.e. the game module was built on this line.
  * Alternative, NOT used: a chequered band 0.82-0.93 m wide, full width, crosses the straight 238.2 m earlier (planform
    index 25121.46, the OSM "Start-Ziel" node; grid-slot marks lie on both sides, so it is inside the grid area). If the
    24h is to be timed on the chequered line, `python nurburgring_lap.py 24h --line=chequered` writes `lap_chequered.npz`
    (C0 (+166.885, +169.948)); it is a pure re-numbering by 238.2 m. Not decided from imagery; the brief names the GP S/F
    control line and the game's grid is on the thin line.
* **Nordschleife: the thin transverse line on the T13 straight in front of the Tribuene T13 grandstand.** Same kind of line
  (0.31-0.37 m wide, full width, square), seen in LiDAR and DOP (`review/zone_nsl1.png`). `s0_index` 20735.0515 (51.95 m
  before the planform's index 0, 41 m after the T13 gantry / L 93 bridge), C0 (+385.246, +423.773) m. Re-measured on the lap:
  LiDAR +0.05, DOP -0.05 m. Evidence it is the NS timing line: the previous game layout's station 0 (rigid fit, `old_fit`)
  lands 3.2 m before it (lap 20783.8), and the 2025 Porsche onboard timing line was read at planform ~20746 +-30 (HANDOFF
  street-level section). The game's grid (old 152.3, gantry 156 = lap 149 / 153) has no painted line of its own (checked
  both sources, `review/zone_nsl2.png`): it only shifts by 3.2 m with the renumbering.
* Layout offset for the game: C0_24h - C0_NS = (-385.284, -423.809) m. NS station 0 is NOT on the 24h lap (it lies in the 143 m
  T13 piece the 24h does not drive; 29.6 m from the 24h link at 24h station 24791.8).
* L: NS 20786.81 m, n 20787, ds 0.999991 (official 20832: the along-surface length is 20836.4, phase 1). 24h 25359.45 m, n
  25360, ds 0.999978 (official 25378; surface 25420.6; the +42.6 m GP-part excess of phase 1 stays unexplained). No NaN,
  steps 0.999-1.000 m, widths min 3.23 m per side. Width at station 0: NS 5.13 + 5.13 (the road is 10.3 m wide at the line),
  24h 7.83 + 7.83.

### Step 2: `surface.npz` (key `F`, 17 lanes; LiDAR 2025 ground class 2)
* Ground raster: 0.5 m cells, Gaussian sigma 0.35 m, from the corridor blocks AND the ring blocks (the strips reach 80 m).
* Fit residual (kept obs): NS RMS 6 mm, p95 13 mm, p99.9 24 mm, max 84 mm; 24h RMS 6 mm, p95 12 mm, max 91 mm. Tukey rejects
  6 samples per lap (0.002 %). Wavelength shortened on 80 % (NS) / 71 % (24h) of stations (min 11.1 m): the profile is steep
  and curved everywhere; the fit stays smooth (second difference of the centre lane max 5.5 mm per m^2). No stretch where the
  10 m mean residual exceeds 3 cm.
* DGM1 2025 (the provider's grid of the same points) fitted the same way: median 0.000, p95 6 mm (all lanes), centre lane RMS
  18-20 mm only from the bridge gaps; gradient RMS 0.11 %, cross slope RMS 0.2-0.6 %.
* **Gaps (no ground return): all are bridges.** NS 7 runs (4-35 m): s 160-191, 1899-1933, 4050-4053, 8003-8034, 17873-17905,
  19802-19806, 20716-20745; 24h 11 runs: 221-255, 678-728 (over the B 258), 2529-2581 (53 m, the "LiDAR without ground" of
  phase 1: it is a bridge deck), 4183-4214, 5922-5956, 8073-8076, 12026-12057, 21895-21927, 23824-23828, 24738-24767, 25170-25171.
  Checked against the DOM1 2025 first-return surface (median over the lanes): the track is ON a deck (DOM1 0-11 cm above the
  fit: cars, rails) at NS 160, 1899, 8003, 17873, 20716 and 24h 221, 678, 2529, 4183, 5922, 12026, 21895, 24738, so the smooth
  interpolation across them is right to about that; a bridge is OVER the track (DOM1 6-10 m above the fit) at NS 4050, 19802 and
  24h 8073, 23824, 25170 (4 m gaps; the footbridges/road bridges of the structures list). The DGM1 itself follows the valley
  under the decks (raw 6 m low), so the DGM1 fit is not a check there (0.4-0.8 m off); ours is the deck. NaN share of lane
  samples: NS 0.83 %, 24h 1.24 %.
* Elevation 334.8-627.6 m, gradient -14.4 / +15.8 % (NS), -14.4 / +15.6 % (24h). Cross slope p5/p95 about -8.4/+8.4 %;
  in corners (R < 150 m) the inside edge is below the centre at 99 % (NS) / 96 % (24h).
* Centre wiggle vs a 30 m smooth is RMS 5 cm: that is the real vertical curvature of the Nordschleife, not noise (Sarthe's
  0.03 m figure is a flat circuit).

### Step 3: `strips_lap.npz`
Rows every 0.5 m (NS 41574, 24h 50720), 297 columns e = -4 .. 70 step 0.25 beyond each white-line centre, along the lap
normals; L is the left of travel (mirror it for display; `nurburgring_strips.py <layout> --render <flight> s0 s1` does).
* `flights = ['2023', '2025lidar']`. `2023`: the DOP20 2023 RGB (0.20 m, leaf-on) with the registration shift field
  (`nurburgring_register.dop_shift`): the only 20 cm flight in the archive (RLP's older flights are 40 cm), so the DOP is the
  only orthophoto; it carries colour (kerb schemes) and a white edge line has FWHM 0.45-0.47 m on straights (limited by the 0.25 m
  sampling; the transverse stop line reads 0.35 m). `2025lidar`: the 2025 LiDAR ground reflectance (March 2025, leaf-off;
  dB -16..0 -> grey, black = no ground return or below -16 dB, ~10 %: roofs, trees, bridge shadows) is the independent check
  with the current state of the paint; its edge rise is about as sharp (10-90 % over ~0.4 m) but it is grey and ~0.28 m point
  spacing. So `2023` first, `2025lidar` second, as the kerb tools read them. The DOP is out of date on the four resurfaced zones
  (`nurburgring_register.STALE`: Fuchsroehre, Adenauer Forst, Kesselchen, Pflanzgarten): use the lidar flight there.
* `tL / tR`: LiDAR ground, holes filled from the DGM1 (fill share not counted; NaN left 0.003-0.005 %).
* Not written (not in the brief): top surface (sL/sR) and any colour-infrared tiles (none exist for the DOP).
* Review: `review/strip_2023_0.png` and `strip_2025lidar_0.png` (NS and 24h `SURVEY_DATA/<name>/review/`) viewed: NS 0-150 (grandstand
  side right, Mercedes-Arena kerbs left), 24h 0-120 (pit lane, control tower and grandstand roof, white lines, grid marks), NS
  4200-4330 (forest, dashed line): orientation, widths and flight registration look right in both flights.

### Shared section (`nurburgring_shared.py`, 24h vs NS over the shared run, 100 m inside each end: 24h stations 4226-24659,
20434 stations)
* White lines 24h to NS: median 0.1 mm, p95 1.4 mm, max 10.8 mm (L) / 8.7 mm (R). Centrelines: median 1.9 mm, p95 24 mm, max 70 mm
  (centres are recomputed per layout).
* Surface F (17 lanes), 24h minus NS at the same world station: median 0.1 mm, p95 1.4 mm, p99.9 34 mm, max 75 mm (24h s
  12036, inside the bridge gap 12026-12057, where the spline interpolates); centre lane max 74 mm, same place.
* Strips (24h row against the NS rows interpolated at the same world position; the row phases differ by up to 0.5 m): 2023 mean
  |diff| 1.9/255, p95 6.8, pixels differing by more than 32/255: 0.04-0.05 %; 2025lidar 4.5-5.1/255, 2.4-2.5 % (the 0.1 m
  reflectance speckle against the row interpolation); terrain: median 1 mm, p95 1.0-1.3 cm, p99.9 9-11 cm (edges at bridges and
  walls; max 4.6 m at one bridge-edge pixel). So the shared part is the same data to interpolation error; the files are not
  byte-identical, because the stations and row phases differ.

### Open
* 24h timing line: thin start line used (above); chequered alternative 238.2 m before it, one command away.
* The NS control line rests on the old layout (3.2 m) and the Porsche onboard reading (+-30 m); no painted-line ambiguity found there.
* The 2025lidar flight's 10 % black includes unmapped values below -16 dB; if a kerb read needs it, tune DB_LO in nurburgring_strips.py.

## Edge smoothness pass (2026-12-10, one pass)

Trigger: the owner saw invented edge wobbles (e.g. NS 1848-1892 under a bridge). Rule: edge on the painted edge line
(white-line centre; at a kerb the white line at its inner side) or the asphalt edge where unpainted, within 0.25 m, and
visibly smooth. Phase-1 finals kept as `ND/planform_<layout>_phase1.npz` (the frozen input of the fixes).

Triage: `edge_check.py` candidates (width bulge vs 81 m median > 0.15 m, short kinks) of both finals, the 24h only on its
own part (the shared part is the NS edges): NS 172 candidates (115 sites) + 5 sheet spots, 24h 55 (18 sites) + 2 spots. All
viewed on stacked close-ups (DOP 2023 registered + LiDAR 2025 reflectance, 8 px/m, +-40 m, edges drawn, plus a 10x plot of
each edge with every LiDAR-line / DOP-line / LiDAR-step measurement; scratch renderer `edge/render.py`, zooms 10-14 px/m
where needed). REAL (the line / asphalt itself bends or widens, carried by measurements of both sources, or decided
junction geometry): NS 123, 24h 42. ARTEFACT: NS 49 candidates -> 31 spans (29 sites), 24h 13 -> 7 spans. Causes: LiDAR
no-ground gaps / bridges (NS 88-150, 1832-1898 = the owner example, 20662-20712; 24h 2568-2624), canopy with steps only
(NS 3913-3977 ... 14670-14734, 12 spans), side-road mouths (NS 11536-11587, 15266-15314), guide junctions (Karussell
entry/bowl/exit 11841-12127, lighter-strip 14446-14490, Hohenrain 20386-20434), the climb zone in the resurfaced
Pflanzgarten (NS 15173-15257: the DOP shows the OLD kerb dashes there; the LiDAR 2025 edge is straight), kerb starts
(24h 2020-2067, 24893-24932). Full list with sizes: `nurburgring_smooth_build.py` SPANS.

Sheet spots: NS R 12540-12560 ARTEFACT (plunge under trees, fixed). NS L 15160-15290 ARTEFACT (climb wobble + spike into
the access mouth; stale DOP, judged on the LiDAR; fixed). NS R 15300-15450 REAL (R on the kerb's inner side; the L bow at
15380-15400 is in the LiDAR line too). NS R 13880-13940 REAL (on the white line in both sources, not on grass). 24h R
2700-2850 REAL (white line / kerb inner side; the lay-by band beyond is excluded). 24h R 24860-25140 REAL (white line at
the inner side of the pit-wall kerb band, both sources).

Fix (existing mechanisms only): `nurburgring_smooth_build.py` -> `anchors/nurburgring_smooth.json`, merged into
`anchors/nurburgring_guides.json` by `nurburgring_guides_build.py` (`--merge-only` re-merges without re-tracing). Per span a
non-fixed 'snap' guide = the phase-1 edge with the span replaced by a cubic Hermite (one edge invented: the road WIDTH,
matched in value and slope over 15 m outside each end and laid off from the measured other edge; both edges invented /
junction side: the edge in plan), 15 m of measured edge kept at each end, plus a 'hold' zone over the span (not measured,
fine correction interpolated). Name prefix "Smooth"; evidence + note per entry. NS spans are NS-only guides; the 24h
inherits them through the held shared part. Reviews: scratch `edge/fix_*.png` (old edge vs guide).

Re-run (logs `final_ns3`, `final_24h5`): 0 backward steps / jumps; NS width 7.06-12.39 (median 7.87), 24h 6.67-20.62.
edge_check: NS width-dev p95 0.327 -> 0.271 m, candidates 172 -> 145; 24h p95 0.402 -> 0.323, own-part candidates 55 -> 53.
Shared identity held: L/R median 0.0 mm, p95 0.3 / 0.1 mm, max 16.7 / 45.9 mm (splice junctions).

Independent checks, within 0.25 m (phase 1 -> now), whole lap: NS L DOP 96.5 -> 96.7, no stale 98.2 -> 97.9; LiDAR 92.9 ->
96.0, no stale 97.8 -> 97.7. NS R DOP 95.8 -> 96.6, no stale 97.9 -> 98.5; LiDAR 94.6 -> 95.2, no stale 96.9 -> 97.5.
24h own L DOP 98.5 -> 98.5, LiDAR 96.9 -> 97.4; R DOP 99.1 -> 99.0, LiDAR 97.7 -> 98.0. OUTSIDE the fixed spans (+-30 m):
NS L DOP no stale 98.3 -> 97.9, LiDAR no stale 97.8 -> 97.6 (slightly worse), R 98.7 -> 98.7 / 98.0 -> 98.3; 24h own
unchanged or better (L 98.3 / 96.7 -> 98.3 / 97.2; R 99.5 / 98.5 -> 99.4 / 98.7).

NOT unchanged outside the spans: a re-run of the fine stage is not bit-stable. Each splice resamples the whole edge, so
every station is re-measured at a shifted phase: NS edge difference outside the spans median 33 / 37 mm, zero-mean
(p5/p95 -6/+5 cm), max 0.87 m (L at NS 195, 45 m past span 88-150) / 0.51 m (R 8948); 24h own part median 24 / 30 mm,
max 1.23 m (L NGK 24h ~3866: the old outward bulge on the kerb is now ~0.6 m flatter) and 0.88 m (R 24h ~2745: a NEW
short kink where the edge steps onto the kerb's inner side). edge_check shows 14 new small NS sites (0.15-0.34 m, e.g.
3125, 5967, 9864, 12235, 15058) and one 24h (2915). Not iterated (owner: one pass).

Phase 2 re-run (`python nurburgring_phase2.py nordschleife`, `python nurburgring_phase2.py nurburgring24h --line=chequered`,
`python nurburgring_shared.py`; logs `SURVEY_DATA/<name>/phase2_edge.log`). DECISION (orchestrator): the 24h station 0 is
the CHEQUERED control/finish band (238.2 m before the thin grid line), as at Spa / Le Mans; `nurburgring_phase2.py`
passes `--line=chequered` to `nurburgring_lap.run(..., alt=True, fn='lap.npz')`. NS station 0 stays the thin T13 line.
* 24h: band at planform 25119.466 (LiDAR -2.57, DOP -2.50 m from the guess; FWHM 0.83 / 0.93), re-measured on the lap
  -0.03 / +0.03 m; `s0_index` 25119.4663, C0 (+166.885, +169.948) m; L 25358.20 m, n 25358; width at 0: 7.50 + 7.49 m.
* NS: `s0_index` 20734.0554, C0 (+385.257, +423.795) m (was +385.246, +423.773); re-measured +0.05 / -0.05 m; L 20785.39 m
  (was 20786.81: the wobbles removed); width at 0: 5.11 + 5.11. Layout offset C0_24h - C0_NS = (-218.372, -253.846) m.
* Lengths (DGM1): NS plan 20785.4, surface 20835.0 m (official 20832); 24h plan 25358.2, surface 25419.3 m.
* Surface: NS fit residual RMS 6 mm, p95 13 mm, max 77 mm. Strips NS 41572 rows, 24h 50716 rows.
* Shared (24h 4466-24886): white lines median 0.1 mm, p95 1.2 / 1.3 mm, max 6.9 / 11.3 mm; surface F median 0.1 mm, max
  21 mm; strips 2023 mean |diff| 2.4-2.5/255 (0.04-0.07 % > 32), 2025lidar 6.3-7.1/255 (4.0-4.4 % > 32).

Open after this pass: (1) the re-run noise outside the spans (above): to make edges outside fixed spans bit-identical,
splice would have to keep the original station phase (or the fixes would be applied as a post-step on the phase-1 edges);
(2) the new 24h R kink at ~2745 and the 14 new small NS sites need a look; (3) earlier open points (NS->GP link divider,
+42.6 m 24h length) unchanged.

## Run-off (phase 2 step 5, cloud worker, 2026-12-10, one pass)

Files: `anchors/nordschleife_runoff_inventory.json` (119 zones: L 54, R 65), `anchors/nurburgring24h_runoff_inventory.json`
(212 zones: L 96, R 116). Tools: `nurburgring_runoff_seed.py` (cache incl. DOM1 object height, `view` sheets, `draft`
classifier, `build`), `nurburgring_runoff_hand.py` (NS overrides, raceday), `nurburgring_runoff_24h.py` (shared-part
mapping + GP table). Run from `tools/survey` with `SURVEY_DATA`, `SURVEY_ARCHIVE` and `RUNOFF_CACHE` (a scratch dir):
`python nurburgring_runoff_seed.py cache <layout>` (once, ~30 s, ~1.5 GB of .npy), `draft <layout> [e1=60 for the 24h]`,
`build nordschleife`, then `build nurburgring24h` (the 24h reads the NS inventory). `build` runs the inventory check with
n from lap.npz; `python runoff_inventory.py check <name>` itself needs `src/assets/<name>_sections.bin`, which exists only
after the export (step 9).
* Sources: DOP 2023 colour, 2025 LiDAR ground reflectance (asphalt 85-130, old pale aprons 150-180, grass/gravel/paint
  195-220; threshold 178), DOM1 2025 minus ground = object height (barrier = first object > 0.3 m; useless under canopy,
  where it reads the trees). In the four STALE zones the LiDAR decides. Raceday Q1 used at 6 NS places (Kallenhard R,
  Wehrseifen R, Breidscheid R apron, Karussell L gutter, Mini-Karussell L, Antoniusbuche lay-by R); raceday stations
  are OSM: NS lap = OSM + ~48 m.
* Method: classifier draft (categories smoothed over 30 m, zones >= 25 m, paved strips counted from 1.3 m), then every
  km of both sides read on 1 km sheets (`SURVEY_DATA/<layout>/review/runoff/rv_*.png`: DOP | LiDAR | height | bands) and
  per-row letter dumps; corrections in the hand tables. Every zone's `checked` names its sheet and sources; draft-derived
  widths say so. Last band is always 'wall'.
* NS: grass verge to the barrier on 89.5 % (L) / 92.7 % (R) of the lap; paved strips/aprons, junction mouths and lay-bys 3.5 km of side
  in total; gravel only at L 3648-3678, Aremberg L 3876-3984 (pale stone), Adenauer Forst L 5295-5341. No painted run-off.
* 24h: shared part 24h 4363.6-25009.9 = NS 102-20751 (centrelines within 1 m), NS zones copied, stations mapped by
  projection on the 24h centreline. GP part (24h 0-4363.6 and 25009.9-25358, 4.7 km) read by hand: pale gravel traps
  (L 640-735 T1, L 1315-1510, 1895-2170, 2290-2415, 2515-2610, 3090-3275, 3545-3790; R 1165-1520, 1895-2045, 2320-2530,
  3995-4165; links L 25060-25230), large asphalt run-offs (R 2870-3045, Arena tarmac R 610-760, NGK L 3990-4090), bridge
  decks paved, pit wall R 25160-300 ~0.5-1 m from the line. Paint: only the teal strip outside T1 (L 640-735, DOP
  124/174/168, coded 'green').
* Open: (1) the GP gravel/asphalt extents are classifier runs smoothed and clipped, read at sheet resolution (not
  metre-exact); (2) 'green' for the T1 teal strip (could be 'lightBlue'); (3) Adenauer Forst L 5200-5295 is beige in
  the 2023 DOP (works?) but grass-bright in the LiDAR: kept grass; (4) Breidscheid R 7975-8003 apron kept paved from
  street-level evidence although only 7984-8000 reads asphalt in the LiDAR; (5) sub-metre paved edge strips (< 1.3 m)
  are left out (grass from the line); (6) barrier cross-check against `anchors/<layout>_barriers.json` not done: the
  files did not exist at the end of this pass. Against DOM1 objects: inner bands pass the first object by > 1 m at
  8 NS and 79 24h sample stations (2 m spacing; lay-by R 19455-19465 by 2.2 m, GP posts/fences at R 314-322, R 1131,
  L 2622, L 723-729).

## Kerbs (phase 2 step 4, cloud worker, 2026-12-10, one pass)

Files: `anchors/nordschleife_kerbs_inventory.json` -> `kerb_build.py nordschleife` -> `anchors/nordschleife_kerbs.json`;
`anchors/nurburgring24h_kerbs_inventory.json` -> `kerb_build.py nurburgring24h` -> `anchors/nurburgring24h_kerbs.json`.
Builders: `nurburgring_kerbs_work/make_inv_ns.py`, `make_inv_24h.py` (run from tools/survey, NS first); viewers used for
the reading: `nurburgring_kerbs_work/kerb_overview.py` (4 px/m sheets, both sides, brightness-equalised for tree shadow)
and `kerb_tiles.py` (12 px/m tiles of kerb ends, `--egrid` for widths).
* **Counts.** Nordschleife 92 (45 L, 47 R; 5188 m L, 4359 m R). 24h 114 (55 L, 59 R): the 92 NS kerbs carried over
  IDENTICAL (shape, width, bodies copied; every vertex moved by geometry: NS white-line point -> nearest point on the 24h
  white line of the same side, max distance 0.18 m, `mapped_from`), plus 22 measured on the 24h strips (GP part 19, the
  GP-link left kerb that the NS "T13 straight left" continues, the last 22 m of "Hohenrain 4 left" where the 24h L line
  leaves the NS one by up to 0.7 m, 2 on the S/F approach). kerb_build OK, no overlaps (circuit_export.kerbs_on_lap),
  all inner >= 0.08 (on the line edge), widths 0.55-1.35 m (median 0.86).
* **Reading.** By eye, whole lap both sides, on the 2023 DOP strips; ends on 12 px/m tiles (+-0.5..1 m; +-2..5 m where
  the notes say so: shadow, faded paint). The 2025 LiDAR reflectance does NOT show red/white kerbs (both colours read as
  bright as the grass in the NIR), so it is not a kerb source; the second source and the 2025 state is the onboard
  catalogue `anchors/nurburgring_kerb_evidence.json` (each kerb: `evidence` indices, `checked`), and wherever photo and
  catalogue disagree the 2025 Porsche frames (dm:x9q6aew contact sheets) were viewed again. Checked against onboards:
  NS 92/92; the 22 24h-only kerbs: 19 onboard, Michael-Schumacher-S 1 R against Mapillary 2023 only (#122, low), 2
  DOP-only (S/F approach right 1 and 2, 25140-25237 / 25260-25311: red/white along the pit-entry side, in no onboard of
  the catalogue).
* **Scheme** redWhite everywhere. The DOP red is muted (~165,140,130) and most NS kerbs lie in tree shadow, so
  `kerbs.colour_masks` finds nothing: `kerb_build.py` got a redWhite branch (`redwhite_signal`: paint brighter than the
  asphalt beside the line, alternation from luminance steps; when energy and colour disagree the smaller outer edge),
  and an optional per-kerb `eye` band (by-eye [inner, outer]) used for a body whose measure fails or is > 0.25 m off it
  (10 kerbs: deep shadow, ribbed/paved aprons beyond the kerb). Spa and Le Mans output is unchanged by these edits.
  NOTE: part of these kerb_build.py edits was swept into commit 817f60d (run-off) by another session while in progress.
* **Profiles**: none set (default). The catalogue cannot resolve heights; the GP kerbs read "thick/raised-looking"
  (Goodyear-Kehre R, Sprintstrecke 11 R) and Aremberg R "rounded/raised" (one 2023 close-up). No sausage kerbs or high
  chicane kerbs seen on the race edge (the NGK left part is a painted green/white island, not logged).
* **Changes vs the catalogue.** Not logged (2025 state): Fuchsroehre 2 L 4236-4272, Fuchsroehre 6 R 4562-4630, Eiskurve 2 R
  14777-14866, Pflanzgarten 7 R 15385-15474 (2023 photo only; gone in the resurfacing, 2025 frames show none), Hatzenbach 1
  L 807-858, Fuchsroehre 9 L 4965-4994, Ex-Muehle 3 L 8200-8275, Senkenlinks 11 L 9902-9955, Stefan-Bellof-S L
  16018-16099 (2023 photo, no 2025 onboard shows them); painted walls Hatzenbach 3 L 1020-1100 and Hatzenbach 7 R 1356-1409;
  bridge-deck stripes 17862-17921 both sides (24h-2024 and Mapillary 2023 show none). Merged: many catalogue pairs are
  one continuous kerb in the photo (e.g. Flugplatz 15-Schwedenkreuz 4 L, Dreifach-Rechts 2-3 R, Breidscheid L incl.
  the bridge, Sprunghuegel L 372 m, Steilstrecke 5-9 L). Resolved: Breidscheid kerb is LEFT; Hohe Acht 5 R exists in 2023
  too; Hatzenbogen 2 is R in 2023. Not found within 3 m of the line: catalogue #1 (T13 R approach), #113 (Variante
  diagonal element), #117 (Muellenbach link R), #126 (Sprintstrecke 10 L: only a green-painted shape).
* **Open.** Pflanzgarten 6 R end (cut at 15385 +-10 m from the 2025 frames); the not-logged 2023-only kerbs above if a
  2025 view says otherwise; widths in deep shadow (by-eye bands); heights/profiles; the S/F approach right kerbs (DOP
  only); kerb ends at the 24h GP-link joint (link kerb measured 0.86 m wide, the NS T13 part 0.57 m: a step at 24h 4369).

## Barriers (cloud worker, phase 2 steps 6-7, one pass)

Files: `anchors/nordschleife_barriers.json`, `anchors/nurburgring24h_barriers.json` (PLANFORM stations, Spa/Le Mans
format), generated by `nurburgring_barriers_work/build.py <layout>` from `runs/<layout>_<side>1.py`, which
`draft.py <layout> <side>` writes from the hand-edited `spec_<layout>_<side>.py` (do not edit the JSON or the runs).
* **Data.** The phase-1/2 LiDAR cut kept only ground points, so the raw 2025 LAZ tiles (the 32 of `ND/lidar_tiles.txt`)
  were fetched again through netgate and cut by `cut_objects.py` into `ND/objects/<E>_<N>.npz` (59 MB; LAZ deleted):
  a 0.25 m cell-max raster of the non-ground returns 0.1-3.5 m above the DGM1 within 82 m of either centreline, and the
  raw returns 2.5-25 m up within 14 m (structures). The RLP classification puts all of them in class 20, so classes
  cannot separate trees. `sample_top.py <layout>` puts it on the strip grid: `SURVEY_DATA/<layout>/top_lap.npz`
  (sL/sR = tL/tR + object height); `strip_grid.py` now reads it when strips_lap.npz has no sL/sR.
* **What the LiDAR sees.** Unlike the IGN flight at Le Mans, the double-rail armco shows as a one-cell (0.25 m) ridge,
  h 1.0-1.15 m, detected on 95-100 % of rows; catch fences read 2-3.5 m just behind. Positions: first cell >= 0.4 m
  (rows +-0.5 m), 0.2 m crossing + RIDGE_BIAS 0.10 m, robust Whittaker fit (draft.py), median 94 % of rows within
  0.25 m of the fit per segment (`draft_*.log` numbers: NS L 69 segments, R 59).
* **Method and what is read by hand.** `seed.py` groups the first-ridge rows into stretches as a STARTING POINT;
  the segment list was then checked on contact sheets (`sheet.py`, `review/bar/sheet_*_j.png`, all of both laps) and
  edited (spec files, `spec_edit.bridge/retype`): track-over-road decks bridged straight (parapet line: NS 160-191,
  1899-1933, 8003-8034, 17873-17905, 20716-20745; 24h 463-490, 919-963, 2770-2816 and the L 93 link deck), spikes onto
  posts/gates/fences behind removed (NS L 5248, L 5801, R 5328; 24h R 3824), seam handling at T13.
* **Gaps** are NOT the seed's detection holes (checked at h 0.2: L 2920-2950, 5580-5630, 10510-10555, 17590-17670 are
  a continuous rail with sparse returns); they are `openings.py` output on the built line (no return >= 0.2 m within
  +-1 m over >= 5 m), less decks and the two over-track bridges. Not each confirmed on the DOP (e.g. NS R 14370-14385,
  an access path, shows as a 5 m swing-out of the line instead of a listed gap).
* **Types.** Nordschleife: armco everywhere except the T13 straight right side (NS R 0-138 and 20656-20786: low wall with
  debris fence at the edge, `wall`, read loosely). GP part (24h own runs, 24h lap 24979-25358 and 0-4370): pit wall
  R 25290-323 (`pitwall`), wall + fence R 25118-25290, pit-exit lane outer wall R 323-364, grandstand-side wall + fence L
  0-458 and 25237-25358; `tires` = first object >= 1.5 m deep with h < 1.6 m (a heuristic, 24h L 2.0 km / R 1.2 km);
  run-off holes >= 20 m with no return out to e 70 (R 1063-1102, 1345-1417, 1871-1928, 1976-2036, ...) are `none`.
  24h shared part = the NS runs mapped by geometry (NS lap 108-20720 -> 24h 4369.5-24979.2), identical by construction.
  No race-week temporary barriers were found in the evidence file; types were not checked on race onboards (no
  onboard viewed in this pass).
* **Fences** (LiDAR: return > 1.8 m within 2 m behind the face on >= 80 % of rows over >= 30 m): NS L 6.26 km, R 5.87 km;
  24h L 7.43 km, R 6.28 km. Trees right behind the rail can pass that test: not checked stretch by stretch.
* **Numbers** (build.py): NS L armco 20.78 km, 16 gaps; R armco 20.51 + wall 0.27 km, 15 gaps. 24h L armco 22.45, tires
  2.00, wall 0.61, none 0.27 km, 37 gaps; R armco 22.83, tires 1.18, pitwall 0.37, wall 0.33, none 0.64 km, 29 gaps.
  barriers_from_json: both layouts return arrays (pre-fill coverage 99.93-99.97 % per side; median e NS 3.38 / 3.23,
  24h 3.57 / 3.39 m).
* **Read loosely / open:** the GP part generally (sheets at 2 px/m only): L 690-860 (Variante/T1 merge, the line hugs
  e 0-5 where the sheet suggests a tyre wall at 10-18), L 2380-2430 (line zig-zags between two lines), the `tires`
  rule, the 24h link sides 24979-25120; on the NS, segments with a deep first object (L 8361-10095 d 1.0, L 15346-15488
  d 1.75, R 5400-6109 d 3.0) are kept as armco (hedge/bank behind assumed); the T13 wall type.
* Review pages: `strip_grid.py` 500 m windows, both sides, both laps (`SURVEY_DATA/<layout>/review/grid_*.png`, 188
  pages) generated; viewed in this pass: NS L 1880-2060, R 0-140, R 14000-14500 (line on the rail ridge) plus all
  contact sheets.

## Structures

`anchors/nordschleife_structures.json`, `anchors/nurburgring24h_structures.json` (LAP stations; heights above the
surface.npz centre lane; clear = p5 of the returns over the carriageway, h = p95), from `nurburgring_barriers_work/structures.py`.
* NS: 4051.2 road (Aremberg forestry bridge, clear 5.9), 18073.7 gantry (Döttinger Höhe start, 5.1, LiDAR only),
  19803.5 road (Antoniusbuche "Bilstein" bridge, 7.2), 20745.9 T13 truss gantry `start: true` (5.3; 40.9 m before NS 0).
* 24h: 50.6 BMW-Brücke footbridge (modern, clear 7.6 = p2), 260.2 GP start-light gantry `start: true` (5.5,
  cantilever, 22 m after the thin start line), 978.3 RAVENOL lattice gantry (5.8), 2088.6 gantry (4.9, LiDAR only),
  2757.2 gantry (5.7, LiDAR only; kind not confirmed), 8312.2 / 22333.0 / 24062.7 = the NS 4051 / 18074 / 19804
  structures. The T13 gantry is not over the 24h lap (it stands past the NS->GP link split).
* Track-over-road decks are not structures over the track (not listed).

## Pit lane (24h)

`anchors/nurburgring24h_pitlane.json` (R outer edge, planform stations): lane from the pit-entry split at lap 25232 to the
pit-exit opening at 341; garage line e 18.2-20.0 from lap 25345 through 0 to 290 (the 2025 ground returns stop under the
roof edge), pit-wall face e 0.8-1.5. `circuit_export.pit_lane` on it: 466 stations, outer 26.3 m from the centre at
lap 0, median lane width 18.4 m (min 2.0 m at the entry taper, where the barrier file's line is far out). Read loosely:
the entry 25232-25345 (paved area, no clear outer edge) and the exit taper 290-341. `pending/nurburgring.js` 24h
branch: `front: 26.3` and lane `marks` (e 4.0, 7.5, 9.1/10.1, 17.0 from the right white line) added next to the remapped
pits; a0/a1/lane should become -13 / 295 / [-126, 341] (chequered-band lap) when the remap is re-run.
