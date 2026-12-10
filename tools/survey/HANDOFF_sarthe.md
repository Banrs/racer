# Circuit de la Sarthe (Le Mans 24h, 13.626 km): survey handoff

Status on 2026-12-09: phase 1 (planform) is nearly finished. Phase 2 has not started.

## 1. Goal and the user's requirements

The goal is the real planform of the 24h circuit for the Alpenglow WebGPU racing game. The planform is both track edges plus a centreline with separate left and right widths per metre. The same pipeline as Spa is used (`spa_planform.py` with the shared modules `planform.py`, `fine.py`, `fitspline.py`, `common.py` and the others).

The user's requirements:
- Each edge within 1 orthophoto pixel (0.25 m) of the real paint.
- Edges visibly smooth: long curves, with a shorter fit wavelength only where the data prove a real bend.
- The centreline is the smooth medial line of the measured edges, with per-side widths. One-sided width changes must not make it jog.
- Never trust one orthophoto or one point cloud alone. Verify against other flights and sensors.
- OSM is only a search guide.

Constraints:
- Do not edit the shared modules or any `spa_*` file. Spa's results must stay byte-identical.
- Sarthe code goes in `sarthe_*.py`.
- No commits. No edits under `src/`.
- Use LF line endings.
- Use at most 4 threads (`OMP/OPENBLAS/MKL_NUM_THREADS=4`). Run long jobs in the background.

## 2. Data

`SDATA = D:/Coding/ClaudeCode/game2-survey-v3/sarthe` is defined as `common.DATA / 'sarthe'`. All outputs live there; review images are in `SDATA/review`.

| Source | Path | Notes |
|---|---|---|
| BD ORTHO 2025 (9 Jul 2025 flight) | `D:/Coding/ClaudeCode/game2-archive-survey-2026/research_data/sarthe/ortho/` | 0.20 m, EPSG:2154, 500 m tiles of 2500 px PNG |
| BD ORTHO 2022 | `SDATA/ortho2022/` (67 tiles) | Fetched from IGN WMS-R (`sarthe_sources.WMS_LAYERS`), throttled to 1.2 s, with a json sidecar per tile |
| BD ORTHO 2019 | `SDATA/ortho2019/` (67 tiles) | Same as 2022 |
| LiDAR HD COPC (Jan 2024), 28 files | `.../research_data/sarthe/lidar/` | Class-2 intensity raster built by `sarthe_lidar.py` into `SDATA/lidar_int/` (0.1 m, 8-bit I/4) |
| MNT | `.../research_data/sarthe/mnt/` | Not used yet (phase 2) |
| OSM | `.../research_data/osm/sarthe.json` | Relation 2126739. Members are in reverse travel order; `osm_lap_raw` chains and orients them |
| Research notes | `.../research_notes/tracks/sarthe.md`, `sarthe_data.md` | Road works 2021–2025 |
| Route in the game | `src/world/circuits/sarthe_layout.js`, `sarthe.js` | Read only |

The frame is a local transverse Mercator projection on ETRS89 (`sarthe_sources.frame()`):
- `lat0/lon0 = 47.94987446, 0.20753731`. This is the chequered finish line by race control, at L93 491585.75 / 6764739.33.
- Station 0 of the centreline is the point nearest the origin.
- Stations increase in the race direction. Left (L) is `+` along the left normal.

## 3. Method (phase 1)

`sarthe_planform.py`, built on the Spa method:

1. **Coarse** (`python sarthe_planform.py coarse` writes `SDATA/planform_coarse.npz`).
   - Edge evidence (`centreline.edge_evidence`) is taken across the OSM lap in 2025 plus 0.8 × 2022.
   - A Viterbi per side, then a robust spline.
   - The reference is re-centred, but tied to within 4 m of OSM.
   - About 6 min. It does not need to be re-run.
2. **Guides** (`anchors/sarthe_guides.json`). These are the spots where the coarse edge sat on the wrong feature. They are spliced in by `planform.finish`.
3. **Fine** (`python sarthe_planform.py fine` writes `SDATA/planform.npz`, about 6–8 min).
   - `planform.fine_edge` is monkeypatched with `make_fine_edge`, so the shared module is not edited.
   - Each edge is measured along its normals in the three co-registered flights, using `fine.measure`: a line centre, else the half-max step.
   - Two passes, with a ±1.2 m then ±0.6 m window.
   - Robust multi-flight Whittaker fit with a per-station wavelength:
     - circuit: 40 m, shortened down to 6 m;
     - public-road sections (`road` items): 120 m, down to 30 m. The starting edge's offsets are also pre-smoothed (σ 6 m), and road sections use lines only (no asphalt steps).
   - Bridges (`bridges`) carry no measurement. With `"fill": true`, the starting edge's offset is also Hermite-interpolated across the bridge, so a junction mouth cannot leave a bulge.
   - `changes` drop one flight over a range where the paint differs.
   - A leave-one-flight-out fit per flight gives the independent check (`indep_<flight><L|R>`).
   - The 2019 steps are not used: they read 0.18–0.22 m inside on both edges.
4. **Centre** is computed by `planform.centre_from_edges` (medial line, 30 m smoothing, hairpin fix) inside `planform.finish`.

**Co-registration** (`sarthe_register.py`):
- The BD ORTHO editions differ locally by up to 0.3 m. This is a shift, not repainting.
- A smooth 2D shift field per flight (250 m wavelength, robust) is solved from the line residuals of both edges, with the mean of the flights kept as the frame. It is stored in `SDATA/register.npz`.
- `shifted_sampler(fr, flight)` is used by the fine stage and all review tools.
- The current field was estimated from run 1. It has not been re-estimated since, because the edges changed (see next steps).

**Public-road edge rule.** On the D338, D140 and D139 the race edge is the outer painted rive lines (often dashed) bounding the carriageway, about 8.2–9.3 m apart.
- Older, lighter paved shoulders outside these lines count as run-off.
- Evidence: the 2025 resurfacing (34,800 m² over 3,975 m, about 8.75 m wide); the darker new asphalt ends at the lines; the FIA rule that white lines are the track limits.
- **Open question #1:** use the full paved width (about 16 m on the D338) instead.

## 4. Results

The verified numbers are from run 2: `SDATA/planform_run2.npz` (frozen copy) and `fine_run2.log`. Run 2 had guides A–D, road mode and co-registration.

| | L | R |
|---|---|---|
| Independent line checks, all flights (within 0.25 m) | 97.5 % (p50 0.038, p95 0.169) | 98.0 % (p50 0.035, p95 0.129) |
| 2025 | 97.6 % (median 0.036, p95 0.151) | 96.7 % (0.033 / 0.142) |
| 2022 | 98.0 % (0.033 / 0.155) | 99.2 % (0.032 / 0.103) |
| 2019 | 96.8 % (0.049 / 0.205) | 98.1 % (0.044 / 0.148) |
| Steps 2025 / 2022 (only used where no line) | 85 % / 89 % | 86 % / 84 % |
| Roughness p95 (|z − 2 m-smoothed z|, z = offset from a 20 m-FWHM-smoothed copy) | road 2.3 mm, circuit 18.8 mm | road 1.6 mm, circuit 19.0 mm |

- Spa scores 8.6 / 10.3 mm on the same roughness metric (all stations), for comparison.
- Folds: 0 backward steps and 0 jumps on both edges (`sarthe_rays.py --all`).
- `sarthe_rays.py` views were checked at Mulsanne, Arnage, Indianapolis, Dunlop, Ford 1 and Ford 2: no folds.
- Centreline 13,625 m, against the official 13,626 m. Width median 9.02 m, range 4.61–16.17 m.
- Run 1 (no registration, no guides) scored 94.4 % / 95.7 % within 1 px.

**LiDAR check** (`sarthe_lidcheck.py planform_run2.npz`, intensity ridges within ±0.6 m of the edge):
- Lines are found at only 34–37 % of stations, because the LiDAR is blurred and has only about 13 pts/m² in places.
- Median offset: L +0.07, R +0.01.
- After removing the median, 80 % (L) and 86 % (R) of stations are within 0.25 m.
- The 500 m bin medians vary by ±0.3 m: −0.16 at 1–2 km and +0.3 at 10.5–11 km on L; −0.27 at 8 km on R.
- This is consistent with LiDAR HD's 0.5 m absolute specification. It verifies shape coarsely only, not to 1 px.

**Run 3** (`fine_run3.log`, now `SDATA/planform.npz`) finished during the handoff. Its summary numbers are below; it has not been reviewed visually. It adds:
- the junction-mouth bridges with fill;
- the Mulsanne-exit guide;
- flight exclusions (`changes`);
- the taper fixed-mask workaround.

Run 3 summary:
- R line checks: 98.2 % within 1 px (p50 0.035, p95 0.125).
- 0 backward steps and 0 jumps on both edges.
- Centreline 13,624 m. Width median 8.99 m, minimum 7.18 m (the 4.6 m pinch at the Mulsanne exit is gone), maximum 16.16 m.
- L line checks: 98.5 % within 1 px (p50 0.036, p95 0.135).

Still to do on run 3: `sarthe_stats.py --bins` and the strip review. `planform_run2.npz` is the previous result.

## 5. Guided and uncertain spots

Station numbers are centre stations of run 2. All of these are in `anchors/sarthe_guides.json`, which is regenerated by `sarthe_guides_build.py`. Each guide was read on 3–5 cm co-registered crops and snapped with `sarthe_snap.py`; 2025, 2022 and 2019 agree within about 0.1 m.

- **A, L, 2110–2425: Tertre Rouge exit onto the D338.**
  - The coarse edge was on the D338's continuous centre line, about 4.2 m inside.
  - The guide runs along the circuit's left line, then a 110 m Hermite curve across the mouth of the public road from Le Mans (a bridge), onto the NE dashed rive line from s 2235.
  - The NE rive line is under tree shadow in 2022, so it is single-flight (2025).
  - The race-configuration barrier line across the mouth is not visible in any flight. **Open question.**
  - The diagonal white/black object at 2090–2130 is a footbridge, not an island.
  - Images: `review/gA2_2025_02100.png`, `gA_2022_02100.png`, `rA3_2025_02100.png`, `zone_trj_2025.png`, `zone_tr_merge_2025.png`.
- **A-R, R, 2190–2320.**
  - The circuit exit's continuous SW edge line converges onto the D338's dashed SW rive line by s 2295. The fine run had jumped 1 m onto the dashed line at 2225.
  - Snap run, then a taper from s 2262 to 2300, where the two lines are less than 1 m apart, then snap.
  - Profiles confirm the line in both 2025 and 2022.
- **B, R, 12380–12670: Corvette to Maison Blanche.**
  - The coarse edge was on the far side of the asphalt run-off, about 8.5 m out.
  - The guide is the white line (EL minus 9.2 m snapped; constant width), the dashed line at 12550–12610, then the inner of two lines (line A) into the kerb's inner edge.
  - Images: `gB_2025_12360.png`, `gB_2022_12360.png`.
- **C, L, 12790–13235: Maison Blanche to Ford.**
  - The coarse edge was on the outer line of a light run-off strip, about 6.2 m out.
  - The guide is the white line, then straight across the mouth of the loop road at N 6764337–6764368 (a bridge; the kerb there curves away left).
  - Images: `gCD_2025_12770.png`, `zone_gD1_2025.png`, `zone_gD1_2022.png`, `zone_gD2_2025.png`.
- **D, R, 13050–13260: pit entry.**
  - The coarse edge followed the pit-entry lane's outer edge.
  - The guide is the white edge line, the dashed separation line (no steps used), the solid line, the yellow wedge and the blue/white kerb's inner edge to its end at N 6764404, then the Ford chicane's right line.
  - Images: `zone_pe1/2/3_2025.png`, `pe*_2022`, `gCD_*`.
- **Mulsanne exit, L, 7735–7815 (run 3).**
  - Run 2 followed a lane line of the junction, 1.5–3 m inside.
  - The guide runs along the outer corner line, then a curve over the tip of the kerbed island, onto the D140's south rive line at s 7800 (a bridge).
  - Images: `zone_mu_s_2025.png`, `zone_mu_w_2022.png`, `mu_2025_07700.png`, `rays_mulsanne.png`.
- **Junction-mouth bridges with fill (run 3).** These are the mouths where run 2 bulged 0.3–1.5 m into a side road:
  - 3835–3892 (both sides);
  - L 4026–4070;
  - L 4216–4270 (a trailer is parked on the edge in 2025);
  - 4333–4418 (both sides);
  - 4746–4818 (both sides);
  - L 6438–6512;
  - 9968–10020 (both sides).
  - Images: `fine2_2025_*.png`, `w47*.png`, `p2_*_09900.png`.
- **`changes`** (run 3):
  - 2019 L 2045–2140: the line is 0.3–0.4 m out.
  - 2019 LR 7100–7600: 0.5 m off, resurfaced since.
  - 2019 LR 7830–9600: the D140, 2023 works.
  - 2022 L 11515–11720: 2022 reads a 0.5 m light-blue band as a line and takes its centre; the edge is the band's inner edge.
- **Real widenings, kept as measured** (both flights agree):
  - D338 3530–3690: the rive lines move out 1.2 m per side, a 4-lane section (`w35*.png`);
  - D140 7940–8090, after Mulsanne, a 4-lane section.
- **Not re-examined after the fixes:**
  - Ford chicane L after guide C ends (13230–13300);
  - Arnage outer mouth 10140–10185, currently a smooth arc;
  - 2685–2720 L;
  - Daytona and Michelin chicanes in close-up;
  - Dunlop chicane in close-up.
  - Ford 2 R at 13445–13455 has a sharp kerb-end corner, which looks real (`rays_ford2.png`).

## 6. Not done

- Verify run 3:
  - `sarthe_stats.py --bins`;
  - `sarthe_rays.py --all`;
  - full-lap sheets `sarthe_review.py planform.npz <flight> 0 13625 --len 200 --per 7 --pxm 8 --dspx 4 --D 12 --tag fine3 --shift` for 2025 **and** 2022, inspected sheet by sheet;
  - close-ups of every guide and bridge (`--guides`).
- Re-estimate the registration on run 3 (`python -c "import sarthe_register as r; r.estimate('planform.npz')"`; check that `register.npz` is rewritten), compare with `register_run1.npz`, and re-run fine if the fields change by more than about 0.03 m.
- Wide painted bands (light-blue strips, possibly some kerb blocks) can be read as a "line" by `fine.measure`, at the band's centre. Only 11515–11720 is handled. Check other bands and kerbs on 2.5 cm crops (`sarthe_cmp.py <s> 6 0.025`).
- Re-run `sarthe_lidcheck.py` on the final file.
- Make a final copy of the npz, plus the report numbers.

## 7. Files and formats

`SDATA/planform.npz` is written by `planform.finish` plus `run_fine`. Its keys:
- `centre` (N×2 local m, 1 m stations);
- `wl`, `wr` (widths along the centre normals);
- `EL`, `ER` (closed 1 m polylines);
- `ref`, `osm`;
- per side `<T>` in L/R: `z<T>`, `wave<T>`, `fixed<T>`, `Ein<T>`, `o<T>`, `<fl>_line<T>`, `<fl>_step<T>`, `<fl>_clipped<T>`, `indep_<fl><T>`, `indepstep_<fl><T>`, `drop_<fl><T>`, `skip<T>`, `nostep<T>`, `road<T>`, `wk<T>`.

**Edge vertex indices are NOT centre stations.** Each guide splice restarts an edge's index. Map them with `cKDTree(centre).query(E)`; `sarthe_stats.py` does this.

`anchors/sarthe_guides.json` (ASCII, `"crs": "EPSG:2154"`) has these keys:
- `guides`: `runs` of `snap` with `pts`, or `taper` with `from`/`to`, in the `planform.load_guides` format;
- `bridges`: `side`, `from`, `to`, optional `fill`;
- `road`, `nostep`: `side`, `from`, `to`;
- `changes`: `flight`, `side`, `from`, `to`;
- `anchors`: unused.

`from`/`to` are L93 points; the mask is the stations of each edge nearest to them, taken in travel order. Edit `sarthe_guides_build.py` and re-run it, rather than editing the JSON by hand. The builder reads edge points from `planform_run2.npz`.

## 8. Scripts, in order (from `tools/survey/`)

1. `python sarthe_sources.py fetch 2022|2019` fetches the WMS-R tiles. Already done.
2. `python sarthe_lidar.py` builds the intensity raster. Already done.
3. `python sarthe_planform.py coarse`. Already done.
4. `python sarthe_guides_build.py` writes the guides JSON.
5. `python sarthe_planform.py fine > SDATA/fine_runN.log`, in the background.
6. `python sarthe_register.py`, or `estimate()`, then repeat step 5.
7. Checks:
   - `sarthe_stats.py [npz] --bins`
   - `sarthe_rays.py --all | <name> <s> [half] [mpp]`
   - `sarthe_lidcheck.py`
   - `sarthe_review.py ... --shift [--guides]`
   - `sarthe_cmp.py <s> [half] [mpp] [npz] [--lidar]`
   - `sarthe_zoneview.py <name> E0 N0 E1 N1 [mpp] [flight] [npz|-] [osm] [guides] [shift]`
   - `sarthe_lines.py` / `sarthe_xlines.py`: line finders
   - `sarthe_snap.py <R> line|step|kerb E,N ...`: snaps guide drafts
   - `sarthe_st.py npz s...`: L93 coordinates of stations

## 9. Pitfalls

- **`planform.finish` keeps only the last guide's `fixed` mask per side.** `sarthe_planform.taper_mask` recomputes the tapers; this is a workaround, and the shared module is unchanged.
- `planform.load_guides` opens the JSON with the platform encoding. Keep it ASCII.
- Python on Windows writes CRLF in text mode. Use `newline='\n'`.
- `sarthe_review.py` runs in parallel need distinct `--tag`/flight values; the temp file is per tag and flight.
- `sarthe_zoneview` without `shift` shows the raw, unregistered flights.
- The harness blocks `sleep`. Use background runs and wait for the completion notice.
- 2019 is hazy and dark; its steps are biased.
- The NE side of the D338 at 2190–2380 and much of the D140's left side are under tree shadow in 2022/2019.
- The 2026 paint after the Jul 2025 works (Daytona to Mulsanne) is in no flight.

## 10. Phase 2: next steps (in the Spa order)

1. `lap.py`: lap and stationing.
2. `surface.py` with a `sarthe_surface.py` variant: elevation and camber from the LiDAR ground and the MNT.
3. Strips (`sarthe_strips.py`, after `spa_strips.py`).
4. **Kerbs: logged by hand** on close-up ortho strips (`kerb_sheet.py` / `kerb_measure.py` style) and checked against real onboard footage. Do not build automated kerb detection; the user rejected it.
5. `runoff.py`: run-off, including the public-road shoulders outside the rive lines.
6. Barriers (after `spa_barriers.json`).
7. `export_survey.py` with a `sarthe_export.py` variant, writing `src/assets/sarthe_*.bin`. This is the only phase that edits `src/`.
8. Heightfield.

Resolve open question #1 (rive lines against the full paved width) with the user before exporting.

## Race-day evidence (cloud session)

Added on 2026-12-09 by a cloud session that had no orthophotos or LiDAR. All findings, with lat/lon, OSM lap station (`s_osm`, from the control line) and source URLs, are in `anchors/sarthe_raceday.json`. Copyrighted images were only viewed; none are in the repo.

Sources used:
- Panoramax street imagery:
  - 2025-03-26 four-camera survey (forward, left, right, rear) of the D338 and D140;
  - 2026-04-06 360° panoramas of the D338, taken after the July 2025 resurfacing.
- Mapillary: 2016-01 (D139) and 2017-07-13 (D338).
- Two race onboards (Dailymotion, 480p):
  - 2026 Toyota #7 fastest lap (`xafj4ji`);
  - 2025 Ferrari #51 last lap (`x9letie`).
- OSM API reads around Tertre Rouge, the D338 chicanes, Mulsanne, Maison Blanche and the pit straight.
- ACO and FIA web pages.

### Q1: public-road race edge (rive lines or full paved width)

**Answer: keep the painted rive lines as the race edge.** The full paved width lies inside the barriers, so model the strip outside the lines as paved run-off, not as track. Confidence: medium-high for the geometry, medium for the rule.

- **Cross-section.** Every sampled station has the same layout, in 2–3 epochs:
  - D338 at s 2500, 3300, 5200, 6800 and 7100; D140 at s 9300; D139 at s 10900;
  - dashed rive lines;
  - a paved shoulder outside each, about 1–3.5 m by eye, often red/brown surfaced;
  - a 0.5–1.5 m grass verge;
  - then **permanent** 2–3-rail armco, which is there all year.
- **The barriers bound the full paved width, not the paint.** OSM independently maps barrier lines about ±7.5–10 m from the centreline on the D338 from s 3823 to 5320.
- **Resurfacing.** The 2026 panoramas show the July 2025 overlay covering only the carriageway around the lines, with the shoulders left as old asphalt. This matches the ~8.75 m resurfacing.
- **Rule.** The FIA race director's stated principle is that cars stay "between the two white lines". No document gives a different limit for the public roads.
- **Race use.** In the 2025 end-of-race formation, a car ran with its wheels outside the left rive line up to about 1 m from the armco on the D338, so the shoulders are drivable. How often cars use them in actual racing is **unknown**: the 2026 onboard is blinded by glare on the straights, and the 2025 one switches to the driver camera there.

### Q2: junction mouths in race configuration

- **D338 side roads.** At the left mouth at s ~6470 (bridge L 6438–6512), an orange **removable armco section** stands in the gap of the permanent armco, in line with it. It is there even in March. So the closure is **set back** from the rive line by the shoulder plus verge (about 3–4 m), not flush with the paint. The ACO says the in-road plates for the race barriers were renewed at a roundabout on this stretch in 2025. Confidence: medium for this mouth; assumed but unverified for the other mouths, including the D92 crossroads at s ~4530–4590.
- **Tertre Rouge (left, s ~2100–2235).**
  - Out of season, the D338 from Le Mans runs 21–26 m left of the circuit exit. It is separated from the circuit by hoardings, with plastic water barriers at the merge (s ~2130).
  - In race week (2025 onboard), a continuous screen-covered barrier runs along the circuit's left edge to about s 2200 and ends at a red/white element. This is consistent with guide A, i.e. flush with the race edge. The barrier type is not resolvable at 480p.
  - Public traffic is stopped at the Tertre Rouge roundabout. Confidence: low.
- **Mulsanne.**
  - The public closure is at the Mulsanne roundabout, so the straight-on D338 stub is an escape road inside the closed area.
  - The onboards show wide sand/gravel run-off and armco outside the corner.
  - Where the barrier line across the stub stands, and its type: **unknown**.
- **Arnage.** No side road opens onto the track. Since 2016 the D140/D139 crossroads is a roundabout set off the track (ACO aerial photo). The outside of the corner is sand run-off, then armco with chevrons. The smooth arc at 10140–10185 is right. Confidence: medium.
- **Ford loop-road mouth (left, s ~13177–13210).** The 2026 onboard shows the left wall with advertising panels running continuously past the mouth. The offset from the white line is not resolvable. Single source; confidence: low.

### Q3: structures over the track

- **Both game footbridges are real.** OSM has renamed both:
  - w256129642 is now "Passerelle Goodyear" (`old_name` "Passerelle Dunlop"): the tyre arch at s 1041–1044. It reads DUNLOP in the 2025 onboard and GOODYEAR in 2026.
  - w1163314207 is now "Passerelle Porsche" (game: "Passerelle des Courbes"): a long covered span with a wooden deck and steps at both ends, crossing at s 12997–13009 from −28.8 to +25.9 m.
- **Not in OSM:**
  - **A permanent banner gantry over the D338 at s ~7190–7270**, before Mulsanne. It is a truss portal from armco to armco. It is seen in March 2025, April 2026 and both race onboards. Confidence: medium.
  - **A green ROLEX gantry over the pit straight at s ~150–300**, probably the start-light gantry near the 2018 start line. Confidence: low.
  - **Race-week sponsor portals** at the same places in 2025 and 2026 (positions ±100 m, from onboard timing; confidence: low):
    - s ~1850–1950, before Tertre Rouge;
    - D140 at s ~8700–8900 and s ~9200–9400;
    - s ~9950–10050, between Indianapolis and Arnage;
    - s ~10300–10400, after Arnage;
    - s ~12800–12950, before the Passerelle Porsche.

    The March 2025 views of the D140 show none over s ~9000–9700.
- **Correction to section 5, guide A.** The "diagonal white/black object at 2090–2130" is most likely **not a footbridge**. OSM has the track (and the D338 branch and a cycleway) **on a bridge** over the diagonal Chemin aux Bœufs underpass (w93952030, maxheight 3.9 m), from −18 m at s 2085 to +32 m at s 2102. The March 2025 street views there show nothing overhead. Check it on the ortho; it is probably the deck joints or parapets.

### Consequences for phase 2

- **Planform and guides:** no change. The rive-line edges, the `road` items and the junction-mouth Hermite bridges stay. On the public roads the race edge is continuous across mouths.
- **`runoff.py`:** add the paved shoulders between the rive line and the armco as asphalt run-off on the D338, D140 and D139, then a grass verge.
  - Measure each shoulder's outer edge and the armco line on the ortho/LiDAR. The armco is visible.
  - OSM's `barrier=wall` ways on the D338 are only a search guide.
- **Barriers:** treat the public-road barriers as permanent armco at the outer edge of the verge. Across D338/D140 side-road mouths, continue the armco line straight across (removable sections), set back from the race edge. At Tertre Rouge the race-week barrier follows the circuit's left edge to about s 2200.
- **Structures** (`sarthe_structures.js`, export phase): consider the following, in this order of confidence:
  1. Rename the two footbridges.
  2. Add the permanent D338 gantry (s ~7230).
  3. Possibly add the start gantry.
  4. The race-week portals are optional.

### Still unknown

- How often cars use the shoulders in racing.
- The exact barrier line and type at the Tertre Rouge mouth, the Mulsanne straight-on stub, the D92 crossroads and the Ford loop-road mouth.
- Whether the race-week portals are permanent, and their exact stations.
- Indianapolis and the Mulsanne exit / D140 junction (handoff L 7735–7815) were not examined.

### Sources that failed or were unusable

- **Mapillary:** no imagery after 2017-07 near the circuit.
- **Panoramax:** no June imagery at the junctions, and no D139 coverage.
- **Onboards:** the 2026 onboard is glare-blinded on the straights. The 2025 GT3 interior-camera onboard (`x9l9q90`) shows too little road.
- **Web pages:**
  - The WEC briefing-note PDFs on alkamelsystems are a JavaScript page, so they could not be read.
  - The dailysportscar article returned 403.
  - The Motul article had moved and no longer has the text.
  - The 2017 Sarthe works-plan PDF has only labels: FIA fences at the Auberge du Tertre Rouge (36 m), the Restaurant des Hunaudières (192 m) and the Hôtel Arbor (36 m).

## Progress (cloud worker, phase 1)

Started 2026-12-09 in a Linux cloud session (4 CPUs, 15 GB RAM shared with the Nürburgring worker). The original
archive on D: was not available, so the data were restored first. Owner decision (2026-12-09): on the D338, D140 and
D139 the race edge is the painted rive lines; the paved shoulders outside them are paved run-off. Open question #1
is closed.

### Environment and data restore

```
export SURVEY_DATA=/home/user/survey-data          # SDATA = /home/user/survey-data/sarthe
export SURVEY_ARCHIVE=/home/user/survey-archive    # archive root; raw downloads in $SURVEY_ARCHIVE/research_data
export SURVEY_NETGATE=<path>/netgate.py            # optional: every download goes through the shared network gate
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
```

- `sarthe_sources.py`: `ARCHIVE = $SURVEY_ARCHIVE/research_data` (default root unchanged, the D: archive).
  `download()` goes through the gate when `SURVEY_NETGATE` is set and raises `GateStop` on a refusal (rate limited,
  breaker tripped, refused host); otherwise urllib as before. `fetch_tile` writes atomically and records the fetch
  time in the sidecar. `lap_tile_keys(buffer)` picks the 500 m tiles that meet a disc buffer around the OSM lap.
  `LRUTileMosaic`: the shared `TileMosaic` keeps every decoded tile (75 MB each), about 11 GB for three flights; this
  subclass keeps `SARTHE_TILE_CACHE` tiles per mosaic (default 10). Samples are identical. `sarthe_lidar.mosaic` uses it too.
- `sarthe_guides_build.py`: writes `anchors/sarthe_guides.json` next to itself (no D: paths). The run-2 edge points it
  read from `planform_run2.npz` (which no longer exists) for the junction-mouth bridges and the flight exclusions are
  frozen as literals; `ept()`/`cpt()` now read the current `planform.npz` for new items. Re-running it reproduces
  the committed JSON byte for byte.
- **OSM** (`research_data/osm/sarthe.json`): OSM API 0.6 `relation/2126739/full.json` (relation version 32,
  2026-08-12; 44 lap ways, 6 pit-lane ways). Overpass-style `elements`. The lap chains and closes: 13,623.7 m.
- **2025 ortho** (`research_data/sarthe/ortho`): WMS-R `HR.ORTHOIMAGERY.ORTHOPHOTOS`. Its capabilities title says
  "BD ORTHO IRC 20 cm", but the tiles are natural colour (checked). The WFS mosaic graph
  `ORTHOIMAGERY.ORTHOPHOTOS.GRAPHE-MOSAIQUAGE:graphe_bdortho` over the circuit has one source, dep 72, PVA 2025,
  20 cm, `date_vol` 2025-07-09 (saved in `research_data/sarthe/meta/graphe_bdortho_circuit.json`). So the HR layer is
  the 9 July 2025 flight. GetFeatureInfo on the WMS layer returns HTTP 400.
- **Tile set**: a 150 m disc buffer around the OSM lap gives 50 tiles, not the 67 of the original cache; the
  original set must have had a wider margin. Every stage uses far less than 150 m (coarse evidence 17 m, review
  strips about 12 m, LiDAR raster corridor 30 m). More tiles: `sarthe_sources.fetch_ortho(flight, keys)`.
- **2022, 2019**: same 50 tiles from `ORTHOIMAGERY.ORTHOPHOTOS2022` / `2019`.
- **LiDAR HD**: tile index from the WFS layer `IGNF_LIDAR-HD_METADONNEE:metadata` (the `IGNF_NUAGES-DE-POINTS-LIDAR-HD:dalle`
  layer is not in the capabilities and returns 400). Over the circuit's bounding box it lists exactly 28 tiles
  (mission 23LHD2HG, flown 19–28 Jan 2024, edition 2024-12-20), which is where the original 28 came from. 19 of
  them are within 150 m of the lap (17 are crossed by it); only those were downloaded. The index with URLs, point
  counts and distances to the lap is `research_data/sarthe/meta/lidar_index.json`.
- **2025 IRC** (`research_data/sarthe/ortho_irc`, flight key `2025ir`): WMS-R `ORTHOIMAGERY.ORTHOPHOTOS.IRC`,
  the same 50 tiles, for NDVI in the phase-2 run-off work (false colour: R = NIR, G = red, B = green). It is the
  same 9 July 2025 flight as the RGB: the same car at the same spot on the D338 at s ~2335, and the same tree
  shadows (`review/irccheck_pair.png`).
- **Terrain, heightfield and forest mask**: done by a separate terrain agent (downloads under
  `research_data/sarthe/terrain/`, output `SURVEY_DATA/sarthe/terrain.npz`); not fetched here. MNT: not fetched.
- Per-corner kerb evidence (onboards, race-day photos) is being collected by another agent into
  `anchors/sarthe_kerb_evidence.json`: the checklist for logging kerbs by hand in phase 2.
- **Phase-2 notes from the orchestrator (2026-12-09):**
  - `anchors/sarthe_kerb_evidence.json` is committed: 48 entries (39 kerbs, plus 19 no-kerb entries).
  - Every Le Mans kerb is yellow/blue, so `sarthe_kerbs_inventory.json` uses scheme `'yellowBlue'` (the game supports it).
  - The light-blue painted run-off has its own paint code, `'lightBlue'` in `runoff_inventory.py`. Spa's darker
    `'blue'` stays as it is.
  - The terrain is done: `SURVEY_DATA/sarthe/terrain.npz`, with its assets parked in
    `SURVEY_DATA/sarthe/assets_pending/` (the orchestrator wires them in).
- Downloads ran as one background job through the gate (a 30-minute background limit killed the first job; all
  steps skip what exists, LiDAR streams resume). Expect occasional 120 s WMS timeouts; `fetch_tile` retries.

### Phase 1 runs

| Run | Log | Notes |
|---|---|---|
| coarse | `SDATA/coarse_cw.log` | 100 s, peak 3.2 GB. Pass 2: mid p95 0.14 m, width median 8.46 m, confident L 0.74 R 0.76 |
| cw1 | `fine_cw1.log`, `planform_cw1.npz` | no registration. Line checks L 97.2 % R 97.5 % within 1 px (p50 0.064); 100 s, peak 2.5 GB |
| cw2 | `fine_cw2.log`, `planform_cw2.npz` | `register_cw1.npz`. L 98.5 % (p50 0.035, p95 0.133), R 98.2 % (0.034 / 0.119). Width min 6.64 m (pinch at 6222-6231) |
| cw3 | `fine_cw3.log`, `planform_cw3.npz` | `register_cw2.npz`. L 98.5 % (0.034 / 0.131), R 98.2 % (0.033 / 0.116). 0 folds, 13,624 m, width 6.73-16.18 m |
| cw4 | `fine_cw4.log`, `planform_cw4.npz` | + Michelin-exit R bridge, Indianapolis L guide. L 98.3 % (0.035 / 0.139), R 98.2 % (0.033 / 0.115). 0 folds, 13,624 m, width 7.27-16.19 m |
| **cw5 (final)** | `fine_cw5.log`, `planform_cw5.npz` = `planform.npz` | + Indianapolis repaint `changes`. **L 98.5 % (0.034 / 0.134), R 98.3 % (0.033 / 0.114)**. 0 folds, 13,624 m, width 7.27-16.19 m (median 8.85). 109 s, peak 2.5 GB |

**Registration** (`sarthe_register.py`):
- `estimate()` now also leaves out each flight's `changes` stations (`drop_<fl><T>`): repainted lines are not an
  image shift, and through the mean-of-flights frame they also moved the other flights. Before this, 2019's field
  reached 0.53 m on the D140 (its repainted section); after it, max 0.22 m.
- Converged in the direction that matters: the across-track increment was p95 0.014-0.021 m (max 0.038) from cw1 to
  cw2 and p95 0.012-0.022 m (max 0.046) from cw2 to cw3. The along-track component on long straights is unobservable
  from edge lines (see the module docstring) and random-walks from one estimate to the next (2025 at s 4800: +0.07,
  +0.14, +0.26 m). It does not move a straight edge, so **judge convergence by the across-track increment and do not
  iterate further**. The operative field is `register.npz` = `register_cw2.npz` (copies `register_cw1..3.npz`).
- Final fields: 2025 p50 0.08, p95 0.32, max 0.39 m (largest at s 2000-3000 after Tertre Rouge, both edges);
  2022 max 0.25 m; 2019 max 0.22 m.

### Review findings and fixes (cw3 → cw5)

Fixes (all in `sarthe_guides_build.py` → `anchors/sarthe_guides.json`):
- **Michelin chicane exit R, s 6200-6250**: a 6.6 m pinch. The circuit's continuous right line ends at s ~6205 and
  the D338's dashed west rive line starts at s ~6245. Between them, the public road's lane line into the closed
  bypass crossed the edge and the fit followed it 1.2 m into the track. Fix: a `fill` bridge (junction mouth, like the
  Daytona exit merge). Minimum width 6.73 → 7.27 m.
- **Indianapolis approach L, s 9670-9846**: the fit had taken the inner edge of the blue run-off paint, about 1.5 m
  outside the D140's dashed left rive line. Under the owner's rule the race edge is the rive line. Fix: a guide on
  the rive line (points snapped in 2025/2022/2019 with `sarthe_snap.py`), then a drawn taper over the grey asphalt
  from its last dash (s ~9816) onto the inner edge of the apex kerb (s ~9822), plus `nostep` for the dashed stretch.
  - **Judgment call for the owner:** the grey shoulder and the blue paint outside the line become run-off.
- **Indianapolis approach, repainted rive lines (L 9685-9775, R 9615-9695)**: 2025 reads the lines 0.15-0.34 m
  further out than 2022 and 2019. The LiDAR HD intensity (Jan 2024, an independent sensor) reads +0.09..+0.31 m in the
  same direction, while the centre line, the opposite edge and the LiDAR away from these stretches all agree within
  0.05 m. So the lines were repainted outward between the 2022 flight and January 2024. Fix: `changes` items drop
  2022 and 2019 there, so the edge follows the current paint.
- `sarthe_register.estimate()` leaves out `changes` stations (above).

Checked and kept (sheets `cw3_<flight>_*.png`, close-ups `cu_*`, `cmp_*`, `mich_*`, `indy_*`):
- **Tertre Rouge exit**: guide A follows the circuit's left line at +5.2 m. The diagonal object across the mouth is
  the out-of-season closure fence and gate on the track surface. It is not a footbridge and not the underpass deck.
- D92 crossroads (continuous at ±4.08 m). Daytona entry and exit. Michelin entry. Slip-road merge at 3060 (the rive
  dashes there sit at −3.85 m). End of the widening at 3660-3700 (a taper).
- R 6455. Mulsanne exit dip L 7725-7735 (0.25 m, along the paint). Michelin exit L kerb nose 6215-6245.
- Ford 2 L notch at 13405 and Ford 2 R kerb corner at 13442.
- Pit exit R 558-568: the edge moves 2 m over 10 m. This is real: the separation line ends there (both flights).
- Wide-band flags (`sarthe_bands.py`; thresholds set from this imagery, where the edge lines read FWHM 0.46 m):
  - R 7556-7717 and L 12398-12454, R 13203-13236, L 13241-13272: the edge is on the inner edge of a kerb or of the
    inner of two lines, as intended.

Sensitivity found (not a defect of cw5, but watch it after any re-run):
- **Ford 2 L apex, s 13398-13428.** Between cw3 and cw4 the edge moved 0.44 m outward, although nothing near it
  changed.
  - Cause: `adaptive_fit` decides globally whether to iterate (`miss.any()`), so a change elsewhere on the side
    changes how far the wavelength is shortened at a corner where only low-weight steps (no line) exist, and the
    robust fit rejects steps beyond about 0.28 m.
  - cw4/cw5 are within 0.1 m of the kerb half-max at the apex (cw3 was 0.35-0.5 m out on the kerb), and on the white-line centre on the flanks.
  - If a later run moves it again, pin it with a `kerb`-snapped guide.

Uncertainties (single source, left on the 2022/2019 majority by the cross-check rule):
- R 9820-9880 and L 2680-2700: 2025 reads the line 0.2-0.34 m out; the LiDAR has no reading there.

- L 2025 at 300-1100 and 2300-2399: bin medians +0.17..+0.20 m against the leave-2025-out fit, but only 0-15 %
  (2300-2399: 39 %) beyond 1 px; the same in cw3 and in run 3. Within tolerance; not a repaint (2022 agrees with
  the fit and the scan below finds no 2025/2022 split there).

### Final verification (cw5 = `SDATA/planform.npz`)

Independent line checks per flight (leave-one-flight-out; `sarthe_stats.py --bins`, `SDATA/stats_cw5.log`):

| Flight | L within 0.25 m / median / p95 | R within 0.25 m / median / p95 |
|---|---|---|
| 2025 | 97.5 % / 0.034 / 0.156 | 96.9 % / 0.032 / 0.130 |
| 2022 | 99.4 % / 0.031 / 0.108 | 99.2 % / 0.030 / 0.094 |
| 2019 | 98.6 % / 0.044 / 0.151 | 99.1 % / 0.040 / 0.124 |
| all (fine log) | **98.5 %** / 0.034 / 0.134 | **98.3 %** / 0.033 / 0.114 |

- Steps (used only where no line): 2025 91.1 % (L) and 84.7 % (R) within 1 px; 2022 90.8 % and 84.4 %.
- The L 2025 bin 9700-9799 (+0.17 m) is an artefact of the check: 2025 is now the only flight used there, so its
  leave-one-out fit has no data and falls back on the starting edge. Against the cw5 fit the 2025 lines read
  +0.00..+0.03 m there.
- Folds: 0 on both edges (`sarthe_rays.py --all`). Reconstructed edges: 0 backward steps, 0 jumps > 3 m.
- Centreline 13,624 m (official 13,626 m). Width median 8.85 m, range 7.27-16.19 m.
- Roughness p95: road 1.8 / 1.6 mm, circuit 14.3 / 16.5 mm (L / R). The worst stations are the real kerb corners at Ford 2 (L 13408-13414, R 13442-13446), pit exit R 559, and the Indianapolis taper L 9815-9833.
- **LiDAR check** (`sarthe_lidcheck.py planform_cw5.npz`): lines are found at 33.6 % (L) and 36.5 % (R) of stations.
  - Median offset L +0.062, R +0.014 m.
  - Median removed: 79.8 % / 87.1 % within 0.25 m (p95 0.38 / 0.33 m). The same as run 2.
  - The 500 m bins vary by ±0.33 m, within LiDAR HD's 0.5 m absolute spec.
- **Repaint scan** (scratch: 20 m bins of line offset in 2025, 2022, 2019 and the LiDAR):
  - Only Indianapolis shows a 2025/2022 split that the LiDAR confirms. It is fixed above.
  - R 9820-9880 and L 2680 are 2025-only, so they are listed as uncertainties.
- **Registration after cw5**: a trial `estimate()` on cw5 changes the fields across-track by p95 0.010-0.016 m
  (max 0.033 m; ≤ 0.017 m near Indianapolis), at the re-run threshold. `register.npz` stays `register_cw2.npz`.
- Close-ups of every guide and bridge on cw5 (`review/g5a|g5b|g5c_2025.png`, `review/g5chg_2022.png`): smooth, on
  the intended lines, continuous across the junction mouths.
  - R 9812-9830 widens 0.5 m: the R line bends out where transverse white stubs mark a transition. It is the same in all
    flights and the LiDAR (`cmp_9822.png`).

### Structures seen on the orthos (for phase 2's structures list)

- Passerelle Goodyear (tyre arch) at s ~1040, and the Passerelle Porsche at s ~13000. The latter is in the 2025 flight only, which fits a recent build.
- The D338 gantry at s ~7262-7275, in 2022 and 2025. This matches the "permanent banner gantry" above.
- Lattice portals over the track at s ~8525, ~9090, ~9965, ~10380, ~11845, and an object at ~12770, in both July flights.
  - These match the race-week sponsor portals above.
  - The March 2025 street views show nothing over the D140 at 9000-9700, so the portal at ~9090 at least is seasonal. The July flights (2025: 9 July, about three weeks after the race) caught them still standing.
- Tertre Rouge exit (2090-2130): the out-of-season closure fence and gate on the track surface. It is not a footbridge, and not the underpass deck.

### Status

Phase 1 is done; waiting for the orchestrator's go for phase 2.

Files changed in phase 1:
- `sarthe_sources.py`, `sarthe_guides_build.py`, `anchors/sarthe_guides.json`;
- `sarthe_register.py` (drops `changes` stations);
- `sarthe_lidar.py` (LRU mosaic);
- new `sarthe_mouths.py` and `sarthe_bands.py`;
- this file.

Disk, about 5.9 GB:
- archive: LiDAR 3.2 GB, ortho 0.6 GB, IRC 0.7 GB;
- `SDATA`: 2022 and 2019 tiles 1.2 GB, LiDAR raster 68 MB, npz and review images about 0.1 GB.

## Progress (cloud worker, phase 2)

Phase 1 was accepted and committed (c889cbc); GO for phase 2 steps 1-3 on 2026-12-09. Orchestrator notes:
- The Indianapolis decision stands. In the inventory the shoulder is `'paved'` and the blue paint is `'lightBlue'`.
- The race-week lattice portals are decided with the structures.

### Step 1: `SDATA/lap.npz` (`sarthe_lap.py`)

- **Control line:** station 0 is the chequered finish line beside race control. This is `sarthe_sources.ORIGIN`, the local frame's origin: the half-max mid-line of the ~1 m band, mid-track, read on the 2025 ortho. It is the 24 Hours' timing line; the 2018 start line is 143 m further on.
- `s0_index` = 13623.9026 (planform station).
- The planform centreline passes 2.3 cm from the origin. Lap station 0 (C0) is (+0.023, −0.001) m from it: **0.0 cm along the track, 2.3 cm across**. So `lap.build`'s control line lands on the finish line.
- Length 13,624.4 m (official 13,626 m, −1.6 m), n 13,624, ds 1.000026 m.
- Width 7.30 + 7.30 m at station 0; median 8.85 m, range 7.27-16.19 m.

### LiDAR ground and top-surface tiles (`sarthe_ground.py build` → `SDATA/lidar_ground/<x0>_<y0>.npz`)

- The source is the 19 LiDAR HD COPC tiles (Jan 2024), points within 95 m of the planform centre. The 50 ortho-grid tiles of 500 m are stored as 0.5 m float32 grids.
- **`z` (ground):** class 2 points, bilinear splat normalised by a Gaussian (σ 0.35 m), NaN where no point lies within about 1 m.
  - **Class 17 (bridge deck) replaces the ground where it exists.** On the Tertre Rouge deck over the Chemin aux Bœufs underpass (lap s ~2085-2102), the track points are class 17 (9,500 points in a 12 m box against 650 class 2). Class 66 (virtual points) there is the underpass road, 5 m below.
  - IGN's MNT and RGE ALTI show the underpass at those stations, not the deck.
  - Classes 65 (artefacts) and 66 are ignored.
- **`top`:** the per-cell maximum of every real return (classes 1-6, 17, 64, 67). `top − z` is the object height: barriers, walls, fences, trees, buildings, gantries, footbridges (the Passerelle Porsche is class 6).
- `GroundMosaic(fr, key, fill)` samples the tiles in the local frame. `mnt_1m(fr)` and `rgealti_5m(fr)` read the terrain agent's downloads (read only).
- Off the deck, a spot check against the IGN 1 m MNT agreed to 2-4 cm.

### Step 2: `SDATA/surface.npz` (`sarthe_surface.py`; key `F`, 17 lanes)

LiDAR HD ground/deck (`GroundMosaic 'z'`) is sampled on the 17 lanes (`surface.sample_lanes`) and fitted with `surface.fit_surface`.
- Only 0.06 % of the lane samples have no data.
- Fit residual: RMS 0.007 m, p95 0.013 m. No observations rejected.
- The wavelength is shortened on 17.9 % of stations (min 12.1 m), all at corners.
- Centre wiggle against a 30 m smooth: p95 0.027 m.
- Elevation 44.9–82.5 m. Gradient −6.5 % (s 1252) to +6.6 % (s 882). Review sheet: `review/surface_lap.png`.

**Cross-check 1: IGN LiDAR HD MNT 1 m** (IGN's own ground model of the same survey; the Tertre Rouge deck, lap s 2075-2115, is left out):
- Heights: a constant offset of −0.040 m (fit lower), RMS 0.041 m, p95 0.060 m. So about 1 cm of scatter about the offset.
  - The offset is the same on every lane and along the whole lap.
  - RGE ALTI also sits 3.5 cm above the points (below), so it is the gridded products against the point heights, not shape. It does not matter in the game (datum 40).
- Cross slope: L RMS 0.22 %, R RMS 0.23 %. Gradient: RMS 0.04 %.

**Cross-check 2: RGE ALTI 5 m, laser part** (an earlier, independent airborne survey; lap s 0-5470 and 8908-13623, 10,146 stations):
- Centre height: median −0.035 m, |median| 0.039 m, p95 0.125 m. RMS 0.205 m overall, 0.063 m without 32 stations at two
  underpasses (s 2541-2556 and 11899-11914): there RGE ALTI, a terrain model, has the ground 3.4 m below the road.
  The LiDAR and the MNT agree with each other at both (1-3 cm).
- After removing a 200 m smooth offset: |median| 0.020 m, p95 0.108 m.
- RGE ALTI's other parts on the Hunaudières/Mulsanne side (image correlation −0.13 m, BD ALTI +1.08 m) are not usable checks.

**Camber sanity** (cross slope per side, + = edge above centre; median / p5 / p95):
- Public roads: L −1.6 / −2.5 / +4.7 %, R −1.9 / −5.5 / +1.3 %. Straights (R > 1 km) are crowned at 80 % of stations.
- Circuit: L +2.0 %, R −2.5 % (median). That is one cross fall to the right.
- In circuit corners (R < 150 m) the inside edge is lower at 86 % of stations.
- Over 8 % only on real banking. All of it is confirmed by the MNT to within 0.3 %:
  - the Esses, 1460-1760 (±9-10 %, the whole road tilted);
  - the D140 kink at 8492-8537 (+6.8 / −8.4 %);
  - the Indianapolis approach, 9626-9662;
  - Indianapolis, 9790-9891 (−10.6 / +9.4 %).

**Over the road** (LiDAR top surface more than 3 m above the fit across the lanes; **January 2024, out of season**):
- s 187-189 (6.7 m): the start gantry on the pit straight.
- s 1040-1047 (12.3 m): Passerelle Goodyear.
- s 1782-1784 (6.4 m).
- s 7268-7271 (8.6 m): the D338 gantry.
- **s 8526, 9090-9093, 9969, 10381-10383, 11848-11850, 12767-12769 (6.3-7.3 m)**.
- s 12999-13004 (8.0 m): Passerelle Porsche. It is absent from the July 2022 ortho, so it was built between then and January 2024.

The lattice portals that both July orthos show at 8525, 9090, 9965, 10380, 11845 and 12770 were also standing in January 2024. So they are probably permanent, not race-week-only. This conflicts with the March 2025 street views (nothing over 9000-9700). It is evidence for step 7.

### Step 3: `SDATA/strips_lap.npz` (`sarthe_strips.py`)

- Rows every 0.5 m of lap station (27,248). Columns `e = arange(-4, 70.25, 0.25)` (297), along the lap normals, as in `spa_strips.py`.
- `flights = ['2025', '2022', '2019']`: `<flight>L/R` uint8 RGB from the co-registered flights (`shifted_sampler`).
  - 2025 is the current state and also the sharpest (edge-line FWHM 0.46 m against 0.48-0.49 m in 2022).
  - 2022 is the independent check.
- `2025irL/R`: the colour-infrared tiles with 2025's shift field (the same flight). Not in `flights`.
- `tL/tR` (cfg `terrain_key = 't'`): LiDAR ground/deck, holes filled from the IGN MNT 1 m. NaN 0.001-0.002 %.
- `sL/sR`: LiDAR top surface (NaN 0.3-0.4 %). `sL − tL` is the object height, for barriers and structures.
- 165 s, peak 4.0 GB. For a re-run on a busier machine, lower `CHUNK`.
- Review images: `review/strip_2025_00..27.png` and `strip_2022_*.png` (500 m each, R mirrored, travel up, as `spa_strips --render`).
  - `review/strip_obj_00..27.png` shows 2025 beside the object height (0-2 m grey, over 2 m red).
  - The start gantry's shadow (2025) and its LiDAR return line up at s ~188.

Disk added in phase 2: `lidar_ground` 68 MB, `strips_lap.npz` 223 MB, `surface.npz` 11 MB, review images about 100 MB.

New files: `sarthe_lap.py`, `sarthe_ground.py`, `sarthe_surface.py`, `sarthe_strips.py`. Also edited: `sarthe_bands.py` (thresholds, phase 1) and this file.

Next (orchestrator's split): kerbs, the run-off inventory, then barriers + structures (steps 4-7).

## Progress (cloud worker, phase 2: barriers, structures)

Work in progress. Folder `sarthe_barriers_work/` (mirrors `spa_barriers_work/`). Run with `SURVEY_DATA` set, from `tools/survey`. All stations here are LAP stations unless marked planform (planform = (lap + s0_index) mod n, s0_index 13623.9026).

Tools:
- `view.py <L|R> s0 s1 [--e0 --e1 --px --json --tag]`: 2025 | 2022 | LiDAR object height (`s - t`, 0-1.5 m grey, over 1.5 m red), travel up, grid e 1 m / s 10 m; `--json` overlays `anchors/sarthe_barriers.json`. Output `review/bar/v_*.png`.
- `trace.py`: guided line tracer (dark/bright/edge in 2025 and 2022, or LiDAR height crossing).
- `ridge.py` -> `review/bar/ridge.npz`: the first LiDAR ridge (object over 0.4 m, at least 1 m deep) per 0.5 m row and side. `ridges_txt.py` prints its continuous stretches.
- `armco.py`: the armco line from the photos (darkest line in a window, 2025 and 2022, robust smooth fit through both).

Findings so far:
- The LiDAR HD (January 2024, near-nadir) has essentially no returns from the W-beam armco along the public roads (raw points checked at L/R 3300 and 5200: no bump at rail height, only the roadside ditch at e ~7). So armco on the D338/D140/D139 comes from the photos. Walls, tyre walls, Tecpro and fences do show as ridges (h 0.7-1.3 m; fences over 1.5 m).
- The 2025 and 2022 armco lines differ by about 0.3 m median (relief displacement and shadow side). I use both flights and report the spread.

Method (the Spa one): `spec_L.py` / `spec_R.py` hold the hand-set segments (LAP stations: limits, type, source, search window); `draft.py <side>` traces each segment and writes `runs/<side>1.py`; `build.py` checks (types, monotonic s, vertex spacing <= 25 m, -1 <= e <= 70, coverage 0..n) and writes `anchors/sarthe_barriers.json` in PLANFORM stations (s_plan = (s_lap + s0_index) mod n). Sources:
- `ridge`: LiDAR object face (s - t reaches 0.4 m, 0.2 m crossing) + `RIDGE_BIAS` 0.40 m. The bias comes from the 0.5 m cell-max top grid sampled bilinearly. Calibrated on the raw COPC points at five walls: +0.34..+0.59, median 0.40. Walls, tyre walls, the pit wall, and armco where the LiDAR sees it (h 0.7-0.85).
- `photo` (armco): the narrow dark rail line in 2025 (median-filter detector), robust smooth fit (wavelength 80 m). Checks per stretch:
  - LiDAR rail returns (0.45-1.1 m high, +-0.75 m): agree within +-0.2 m (D338 L +0.04/-0.18/-0.17, R +0.14/+0.20/+0.18, D140 +0.29/-0.20, D139 +0.20/-0.40).
  - 2022 and 2019: 0.3-0.8 m off, in opposite directions on L and R (shadow side and lean), so they are not used for position.
- `pts`: hand points (closures, swing-outs, the diagonal crossings of the run-offs).
- `none`: e = 70, no barrier within the strip.
- Joins: segments are fitted independently. Where one barrier continues into the next, a step at the boundary is ramped over 1.5 x the step (5-25 m). Exceptions: `none` ends and the pit exit (`step`) keep their step.

Result (lap stations):
- L: 20 runs: armco 8960 m, wall 2296 m, tyres 2169 m, none 199 m. Fence 0-195, 1566-1782, 13550-n.
- R: 21 runs: armco 9179 m, wall 2428 m, tyres 1120 m, pit wall 506 m, none 391 m. Fence 0-393, 13511-n (pit wall).
- Read through `circuit_export.barriers_from_json`: no NaN; median e 5.0 m on both sides. The only steps over 2 m are intended (`none` ends, pit exit 392, the swing-outs at R 836-856 and L 1550-1566).

By region (L / R):
- Pit straight:
  - L: wall + fence (e ~3.8).
  - R: pit wall + fence (e 1.0-1.5) from the pit entry (13511, coming in from e 9) to the pit exit at 393, then a step to the outer wall of the pit-exit lane (e 12-17, h 1.2). No barrier between the track and the pit-exit lane (LiDAR < 0.25 m).
- Dunlop curve and chicane:
  - L: yellow/blue tyre wall (evidence `passerelle_curve1`) from 195, out to e 70 at 769; none 769-905; tyre wall with yellow/black chevrons 905-1240.
  - R: wall swinging out at 836-856; none 905-1004.
- Esses, La Chapelle, Tertre Rouge:
  - Tyre walls round the sand traps.
  - L: wall (h 1.2, fence) 1566-1782, armco 1782-1925, none over the blue/yellow paint 1925-1988.
  - R: armco e ~5 1650-1850 (photo: 2025, 2022 and 2019 agree within 0.03 m here), then along the service-road curve.
  - L 2060-2200: race-week screened barrier flush with the circuit edge (e 0.6, typed `wall`, evidence `sarthe_raceday.json`).
- D338 / D140 / D139: permanent armco both sides, e 3-6.
  - Junction mouths closed in line with the armco (the rail line is interpolated straight across): D92 crossroads 3835-3892, 4026-4070, 4216-4270, merges 4333-4418, 4746-4818, 6438-6512, the Michelin bypass 6200-6250, D140 9968-10020, lay-by entrances L 3540-3700, Tertre Rouge mouth R 2125-2200.
  - Daytona chicane: concrete walls on the approach (L 3876-4045, R 3856-4072, h 1.2), tyre walls round the sand traps.
  - Michelin chicane: tyre walls round the sand traps.
- Mulsanne:
  - L (outside): armco beyond the sand run-off, ramped out across the straight-on stub at 7690.
  - R (inside): tyre stacks behind the kerb.
- Indianapolis, Arnage: the first barrier beyond the sand traps (armco).
- Porsche curves to the Ford chicane:
  - Walls (h 1.1-1.5) close to the track.
  - L 12830-13230: the MMA advertising wall, continuous past the loop-road mouth.
  - Tyre walls at the end of the run-offs (L 11600-11860, Ford chicane L 13230-13550, R 13340-13395).

Review: `strip_grid.py sarthe <L|R> s0 s1 --json anchors/sarthe_barriers.json` for the whole lap in 500 m pieces (`review/grid_*`). I read the lap with `view.py --json` in 1000 m pairs (R | L, 2025 + LiDAR, 2 m/px along). The magenta line sits on the LiDAR ridges and the 2025 rail line everywhere I checked. Fixes made in review: the L lay-by at 3540-3700 (the 2025 line had followed the lay-by kerb at e ~2), and the R swing-out at 836-856 (hand points).

Type check against race-week evidence (follow-up). Each run in the JSON now has a `note` saying what its type was checked against; the notes come from `NOTES` in the specs. Sources:
- the ACO 2025 corner photos (aco:60679, `review/kerb_evidence/31a`, `31b`);
- the onboard sheets in `review/kerb_evidence/`: K25 dm:x9letie, T26 dm:xafj4ji, N23 dm:x8lqncl, F24 dm:x90fnhk.

Changed:
- L 1988-2060 Tertre Rouge outside: wall -> armco. ACO photo: double-rail armco beyond the blue/yellow paint.
- Daytona chicane run-offs L 4045-4240 and R 4072-4240: tires -> armco. ACO photo: armco with catch fence; F24 35.5-38.5 s: low barrier with BOSCH boards.
- Michelin chicane run-offs L and R 5965-6280: tires -> armco. ACO photo: armco with Michelin boards; F24 60-66 s and N23 136-143 s: grey rails.
- L 11860-12450 Porsche curves: wall -> armco + catch fence. K25 181-186 s and N23 238-240 s: grey double-rail armco with fence posts on the left. A FENCE range is recorded, but the export applies fences to walls only.
- R 13000-13255: fence added (K25 201-202 s: concrete wall with catch fence before the Ford chicane).

Confirmed:
- Tyre walls: the Dunlop curve (ACO photo), the Dunlop chicane and Esses gravel (yellow/blue tyre walls, K25/T26 14-19.5 s, N23 52-61.5 s), the Ford chicane (N23 258-260 s, K25 202-203 s).
- Walls: the Daytona approach (BOSCH-board walls, N23 104-108 s, F24 33.5-37.5 s); R Porsche curves (blue-painted wall with Michelin boards, K25 181-183 s, T26 177-179 s, F24 152-154 s); MMA wall; Motul-board walls on the pit straight.
- Indianapolis: a low barrier carrying Goodyear boards (the rail is hidden), kept armco.

Mulsanne escape road: N23 160-164 s, F24 86-90 s and K25 114-118 s show sand run-off straight ahead and on the left, with armco across its far side and a spectator bank. No open escape road is visible, and the D338 left armco ends at a red/white element at the turn-in. So the run-off barrier at e 45-55 (LiDAR) is the race-week first barrier; the 7690-7715 ramp stands for the armco end turning away.

Doubts:
- Not resolvable on the onboards, so they keep their LiDAR-based types: L 1410-1566 and 1782-1925 armco, L 1566-1782 wall, L 4240-4300 and R 4240-4300 walls, L 11600-11860 tires, R 393-856 wall, R 11420-11700 armco.
- Mulsanne L 7690-7715: the onboards settle that the race-week first barrier is the armco across the far side of the sand (see above). The exact plan shape where the D338 armco ends is a ramp, not surveyed.
- R 9700 (Indianapolis entry): the photo armco hands over to the first ridge at e ~18 via a 21 m ramp.
- R 11420-11700: a faint, low line (h ~0.75) curving through the grass with the PORSCHE lettering, typed armco.
- Joins between independently fitted segments are ramps, not surveyed shapes.
- `anchors/sarthe_pitlane.json`: done, see "Pit lane" below.

Structures: `anchors/sarthe_structures.json`, made with `structures.py` (raw COPC points over the carriageway; clear = p5, h = p95 above the road surface; checked on 2022/2025):
- 187.8: start/finish gantry (start: true), clear 5.1, h 6.7, span 20.
- 1043.5: Passerelle Dunlop (tyre). The deck top 5.5-6.0 is seen beside the tyre; clear 5.0 is estimated.
- 1783.1: Esses lattice gantry. The photos show a lattice girder across the track in both flights; clear 4.4-5.0, h 6.8.
- 7269.6: D338 banner box gantry. Top 8.6; underside not seen, so no clear is given. The race-day evidence calls it a truss gantry carrying a banner, permanent.
- Lattice/panel portals: 8527.0 (clear 5.3), 9091.8 (5.1), 9969.8 (5.0), 10382.1 (5.1), 11849.2 (4.6), 12767.9 (5.7, panel with lamps, oblique).
- 13001.9: Passerelle Porsche (modern). Roof 8.1; floor 4.5-5.0 is seen through the glazing; clear 4.4 is estimated. It is absent in 2022.

New files: `sarthe_barriers_work/` (`view.py`, `trace.py`, `ridge.py`, `ridges_txt.py`, `armco.py`, `linescan.py`, `draft.py`, `build.py`, `structures.py`, `spec_L.py`, `spec_R.py`, `runs/L1.py`, `runs/R1.py`), `anchors/sarthe_barriers.json`, `anchors/sarthe_structures.json`.

### Run-off follow-up: D140 left shoulder and the Mulsanne stub

- **D140 L 8218-9600 (paved shoulder width):** the Jan 2024 LiDAR ground intensity (asphalt ~85, shoulder 170-240 like the right shoulder, sandy verge 300-650, flat ground) shows an asphalt-like shoulder at least 2.0 m wide everywhere, so raceday Q1's 0.5-1 m is not supported. Open and light-canopy stretches (8218-8880, 9040-9170, 9350-9440, 9560-9600) keep the photo value (2.75-3.1 m, LiDAR within 0.1-0.5 m). In dense canopy the 2025 NDVI step overshoots onto a pale sand strip, and the LiDAR step plus 2022 canopy gaps (9265-9305) put the edge at 2.4-2.6 (8900-9020) and 2.1-2.4 (9185-9340); those two ranges are hand-fixed zones in `sarthe_runoff_hand.py` (L 8880-9040, 9170-9350). 9440-9560 stays unresolved (weak intensity step, photo value kept).
- **Mulsanne stub L 7590-7722:** the barrier line is now the armco along the stub's outer road edge (e 5 at 7590, 25 at 7650, 36.5 at 7687, 44 at 7701, ~51 at 7706, then the existing far-side line), not e=5 through the asphalt. Confirmed 7590-7664 (ortho rail line plus LiDAR rail returns h 0.4-1.1 under the pines); 7664-7706 has no LiDAR rail on the open verge and is kept as a race-week barrier on the road edge (unconfirmed: temporary barriers would be missing from January LiDAR). The run-off bands run 'wall' to it. This supersedes the "e=5 to 7690" and "7690-7715 ramp" lines above.

## Pit lane

Files: `anchors/sarthe_pitlane.json` (right side only, planform stations), `venue.pits` in `pending/sarthe.js` (a0/a1/lane changed, `front` and `marks` added).

- Pit side is the right. Lane (pit-wall start to end): lap 13511 -> 0 -> 392 (pit wall 13511-393). Entry: the road leaves the track at about 13476 (after Ford 2) and joins the lane at 13511; the barrier file has no wall before 13511 ('none' at e 70), so the anchor starts there. Exit: the lane leaves at about 363 (OSM) and the exit road runs inside the barrier (e 3-14, 393-835, the wall at e 12-18 is its outer edge) to the Dunlop merge at about 835. That exit road is ordinary run-off to the exporter, so the pit-lane strip ends at 392.
- Outer edge (e beyond the right white line): 27 -> 14 over the entry island (13511-13542); 15.5-15.7 (kerb/fence, 13549-13576); 14.5 (13590-13612); 15.0 over the garage block to 284; 19-20.7 over the lower sawtooth building 290-355; 12.1-12.5 from 364 to the exit wall at 393.
- Evidence: LiDAR object height (facade a sheer edge at e 15.0, roof rim 15.5, h 21 m, lap 45-285; sawtooth front h 2.6-3.7; pit wall already in the barrier file). Flights: the 2025 and 2019 roof rims sit at +4.2 and -3.2 m from the LiDAR rim by parallax, so the facade base is 15.0; the 2025 and 2022/2019 photos agree on the lane lines (5.4 pit-wall side, 8.9 + 10.0 pair, 13.9 outer; 2022 and 2019 show the pair at 8.75/9.75 at 13590-13620). Race-week check: the OSM pit-lane centreline (relation 2026-08-12) runs at e 7.0-7.7 from the join at 13511 to the split at 363, between those lines.
- Read loosely: the entry (13511-13542) and the forecourt at 13590-13618 and 0-40 (parked cars, buildings at e 17-21 beyond the 14.5-15 line; +-1 m), the sawtooth front 290-355 (+-0.7 m), the taper 357-364. Other parts about +-0.3 m.
- Check: `circuit_export.pit_lane` called directly (sarthe barriers, strips, datum 40): 505 stations on 13511-13623 and 0-392, contiguous, outer 11-13 m beyond the wall everywhere, height smooth (max step 0.03 m per m). Not run through the full export.
- At integration: `venue.pits` was a0 -110, a1 170, lane [-150, 236]; now a0 -9 (garages start at 13615, none before), a1 285 (the block's end; the facade at 15.0 only from lap 45, the first 45 m carry lower roofs at 18-21), lane [-113, 393], front 22.3 (7.3 + 15.0), marks from the OSM-checked lines. The `paddock` site in the terrain list (a0 -150, a1 236) was left as is; revisit it with the new garage range. The pit complex's bays are laid out by pitStand(); 39 bays at 7.5 m.


## Edge smoothness pass (2026-12-10)

Owner rule: edges on the painted edge line (asphalt edge where unpainted), within 0.25 m, visibly smooth. `edge_check.py sarthe`
gave 60 candidates (39 width bulges > 0.15 m, 21 kinks), merged to 31 windows. Each was read on straightened 2025 + 2022
orthophoto + LiDAR-intensity strips (8 px/m, +-40 m, edges drawn), 11 unclear ones again at 12 px/m.

- REAL (29 windows): chicanes and corner widenings, kerb starts and ends, junction mouths where the edge follows the paint
  (Dunlop approach, Mulsanne 7565-7625 and 7720-7782, Indianapolis 9815-9853, Arnage 10150-10188, Porsche 11462-11539, Ford
  chicanes 13395-13505), D338 junction lane splits (2689-2714, 3050-3079), the repainted D140 rive line that bows 0.4 m
  (9642-9674, both flights). Nothing was changed there.
- ARTEFACT (2, fixed, both are edge bows invented where the paint is missing):
  - R 5996-6022 (Michelin chicane exit mouth): the dashed rive line ends at ~5995, the kerb's inner line starts at ~6022;
    in between the fit sagged 0.6-0.9 m outward onto diverging lane lines. Cause: no measurement, spline free.
  - L 12290-12334 (Karting): between the end of the blue strip and the resumed white line (no paint) the fit bowed 0.4 m
    onto a faint diagonal lane line merging from the left.
  - Fix: two `bridges` with `fill` in `sarthe_guides_build.py` (-> `anchors/sarthe_guides.json`, with notes). Then
    `python sarthe_planform.py fine` (baseline run first: deterministic, reproduces the old file to 0.0 m), then lap, surface,
    strips.
- Lap rebuild: `sarthe_lap.py` re-samples the whole centreline at equal arc length, and the fix shortens the centre by 0.285 m
  (13624.359 -> 13624.074 m), which would have moved every later station by up to 0.28 m. New `sarthe_lap_keep.py <old lap.npz>`
  keeps every old lap point that is still on the new centreline (< 1 cm) and re-samples only the two changed stretches
  (stations 5990-6025 and 12286-12338, same number of stations: spacing 0.994 m and 0.998 m there). L and ds are kept from the
  old file (13624.359 / 1.000026), so station <-> metre is as the anchors were built. The closed polyline is 0.285 m shorter
  than L; that is not corrected.
- Result: station 0 and n = 13624 unchanged; centre outside the two stretches identical (0.0 mm); edges identical outside
  5970-6050 and 12250-12350 (< 1 mm, rays against re-sampled edge polylines). `edge_check`: 39 -> 38 width bulges, 21 -> 18
  kinks; 6005-6023 1.15 -> 0.24 m (the rest is the real kerb-start jog on L), 12303-12331 0.93 -> 0.17 m.
- `kerb_build.py sarthe`: ran, all anchors fit; `anchors/sarthe_kerbs.json` was rewritten (Michelin chicane first left,
  s 5996-6052: width 0.97 -> 0.95, outer 2.174 -> 2.154: the L edge moved a few cm). Run-off check: `inventory ok: 200 zones`.
  `surface.npz` and `strips_lap.npz` rebuilt the same way as phase 2 (fit residual RMS 0.007 m as before).
- Not changed, open (one pass only): R 6440-6500 under trees (no line measured, wiggle <= 0.3 m, below threshold);
  L 7725-7770 at the Mulsanne island (+-0.4 m, paint-based, guide A of the Mulsanne exit); the remaining 0.2-0.25 m width
  deviations are kerb starts/ends. `src/` is not re-exported; the orchestrator must re-run `sarthe_export.py`.
- Backups of the old files: scratchpad `bak/` (not in the repo).
