# Sign-off summary: real-circuit rebuild (2026-12-10)

All four real layouts now run on surveyed geometry in the game. `node tools/build.mjs` builds (Alpenglow.html, 126
modules, 21.2 MB) and `npm test` passes 129/129. In-game frames come from CI (`ci.yml`, dispatch with
browser = screens: headless Chromium, software WebGPU); no local GPU check. The validation session is summarised
at the end. The scope per layout: shape, width, run-off, kerbs and decals, camber, barriers, pit lane, real
bridges. Detail per circuit: `HANDOFF.md` (Spa), `tools/survey/HANDOFF_sarthe.md`, `tools/survey/HANDOFF_nurburgring.md`.

Edge smoothness (`python tools/survey/edge_check.py <layout>`: road-width deviation from an 81 m running median, and
short per-edge kinks; candidates include real widenings, each judged on close-ups):

| Layout | Width dev. p95 | Width bulges > 0.15 m | Kinks > 0.08 m | Smoothness pass |
|---|---|---|---|---|
| Spa | 0.23 m | 40 | 12 | 17 windows ≥ 0.25 m, all real; unchanged |
| Le Mans | 0.16 m | 38 | 18 | 31 windows, 2 artefacts fixed |
| Nordschleife | 0.27 m | 136 | 10 | 49 artefacts fixed (31 spans) |
| Nürburgring 24h | 0.32 m | 153 | 39 | GP part: 13 artefacts fixed (7 spans) |

## Spa-Francorchamps: complete (accepted earlier)
- Road accepted by the owner; kerbs, hand run-off inventory, barriers (both sides reviewed, Tecpro fixes), pit lane,
  footbridges.
- R lap 2560-2610 (the kerb drifts about 1 m outward while the edge stays on the asphalt boundary) and R 5300-5327
  (an edge in a structure's shadow) were looked at again in the validation session: no change (see the end). Re-running
  `kerb_build.py spa` today moves the committed kerbs by ~2 cm (older inputs); the committed file was kept.

## Le Mans (Circuit de la Sarthe): complete
- Kerbs: 41 by hand (yellow/blue), profiles at the Indianapolis and Mulsanne apexes.
- Run-off: 200 zones read by eye; 2022 vs 2025 band edges within 0.25 m on 62 %, 0.5 m on 83 % of rows (misses =
  site changes). Public roads: race edge = painted rive line, paved shoulder = run-off.
- Barriers and types checked on race-week evidence; Mulsanne stub barrier on the stub's road edge.
- Pit lane: garage facade e 15.0 m (LiDAR), lane lines at 5.4 / 8.9 / 10.0 / 13.9 m on three flights.
- Structures: 2 footbridges, 8 portals, start gantry. Terrain and forest from the survey.
- Open: grid slots use the default spacing (grid paint not surveyed); grass vs gravel not separable by LiDAR; paved
  run-off markings (hatching, chevrons) not modelled; Mulsanne stub barrier 7664-7706 from race-week onboards only;
  D140 L shoulder ±0.3 m under canopy (9440-9560 photo value); R 6440-6500 under trees (≤ 0.3 m wiggle, unmeasured);
  pit entry and forecourt read ±1 m.

## Nordschleife: complete (first integration)
- Edges: DOP within 0.25 m on 97.9 / 98.5 % (L / R) and LiDAR on 97.7 / 97.5 % of stations, each against the fit
  made without it (the four resurfaced zones excluded). Length 20836 m along the surface (official 20832).
- Kerbs: 92 by hand, red/white, every one checked against 2025 onboard frames; 9 kerbs of the 2023 photo left out
  (resurfaced or not seen in 2025). Default kerb profile (heights not visible in the footage).
- Run-off: 119 zones read by eye (grass to the armco on ~90 % of the lap; gravel at Aremberg and Adenauer Forst).
- Barriers: armco ~20.5-20.8 km per side, traced on the LiDAR face (median 94 % of rows within 0.25 m); catch fences
  by rule; T13 straight wall.
- Structures: Aremberg and Antoniusbuche road bridges, a gantry at the start of Döttinger Höhe, the T13 start gantry.

## Nürburgring 24h: complete (first integration)
- Shared Nordschleife part identical to the Nordschleife layout (edges, kerbs, run-off, barriers).
- GP part: edges DOP 98.5 / 99.0 %, LiDAR 97.4 / 98.0 % within 0.25 m; 22 own kerbs (19 checked on onboards);
  run-off with the GP gravel traps and asphalt run-offs; tyre walls by rule; pit wall; GP pit lane (garage line
  18-20 m beyond the white line, entry split to exit opening).
- Station 0 = the chequered control line; the thin grid line 238.2 m on is the start line.
- Structures: BMW bridge, the start-light gantry, lattice gantries, plus the shared-part bridges.
- Open: length +42.6 m over the official 25378 m, all in the GP part, unexplained (OSM gives the same); NS→GP link
  divider kept at the outer edge (unconfirmed); the T1 pit-exit blend line is a decision, not proven.

## Validation session (2026-12-10)
Fixed:
- Rendering: run-off textures over the 8192-row texture limit made Le Mans and both Nürburgring layouts render black
  on every GPU (found through the CI frames). They are now paged (`roadmesh.js` runoffPages).
- Barriers: 'none' stretches and gaps are no longer drawn as armco; there is no diagonal connector across a step
  between runs; and there are end caps (`trackside.js` barrierLinks, `BARRIER.NONE`).
- Collision follows what is drawn (`vehicle.js` collideWalls): cars pass through openings, with no invisible wall at
  the run width. A car beyond a barrier meets its back face; a barrier's start is a face along the track. Where the
  run-off mesh ends against higher terrain, the bank stops the car (before, the ground switched to the raw terrain
  and launched it). Off the asphalt, the ground is the drawn one: road and run-off mesh, else terrain
  (`test/openings.test.mjs`).
- Run-off and paint edges, all layouts: wobble removed (`runoff_smooth.py`: the straightest line within 0.245 m of the
  read edge; real bends, steps and strip ends kept). Band ends are drawn at their exact position (fractions of a cell
  in sections.bin), so the worst drawn-edge error on a drifting straight edge went from 0.12 m to 0.016 m.
- Le Mans barriers, moved onto the LiDAR face and checked on both flights (2025, 2022):
  - Tertre Rouge L 1873-1924, L 5998-6038, L 6199-6257, Arnage exit L 10168-10214, R 4080-4113.
  - Dunlop L 262-378 and L 604-678; Esses L 1396-1564 (was 5-9 m inside, on bare ground); Mulsanne L 7732-7772 and
    R 7822-7910; R 11824-11942; Ford L 13436-13468.
  - Run-off edges left on the old barrier lines were corrected.
  - Ford loop crossing R 13247-13339 (owner: follow the permanent tyre wall): on the curved tyre wall's face, with
    the loop-road mouth closed along the track edge (1.65 m, clear of the kerb) between the wall ends that touch the
    track.
- Nürburgring barriers:
  - The track-over-road deck parapets: NS R 20709-20752, L/R 1886-1939; 24h R 24966-25001.
  - The 24h T1 gates (they close across the 24h route): open run-off to 744.
  - The 24h link tyre wall L 25056-25092 (up to 8.5 m); the rail step at 24h L 2376; the armco end at L 4331-4348.
  - The suspected +0.5 m easting shift (cut_objects key encoding) does not reach the anchors: a regression on the
    E-normal gives a slope of -0.01, against -0.47 for a real shift.
- NS start: the grid sits behind the T13 gantry (lap -39.5 m), pole at -52.8, the tail in the chicane. All 20 slots
  are on the asphalt; the pole slot has 2.1 m of clearance to the wall.
- Tools:
  - `runoff_patch.py` re-exports barrier and run-off changes from the shipped assets, byte-identical on unchanged
    anchors.
  - `shipped_lap.py` rebuilds lap.npz from the shipped files.
  - The anchors JSON uses a compact layout (132k lines down to 35k).
  - `test/barrierinvariants.test.mjs`: no barrier inside the white line, no kerb past a barrier.

Checked, no change:
- Spa R 2540-2630 (the barrier sits on the tyre blocks to ~0.3 m in the 2026 photo) and R 5280-5340 (no barrier
  visible): can't tell beyond that. The accepted road was left as it is.
- Spa run-off, 20 random unchecked zones (seed 20261210, one per 350 m): 0 clear errors over 0.25 m in both
  flights. 4 low-confidence flags (L1473, a possible paved strip to 3.5 m; L5795, the flights disagree; R6920,
  pit-entry asphalt), about 9 that can't be judged at 0.25 m/px. Images: SURVEY_DATA/spa/review/zone_*.png.
- Le Mans full-lap barrier scan against the raw LiDAR:
  - On the circuit, 61-68 % of stations are within 0.25 m. Every flagged run was reviewed; the wrong ones are fixed
    above.
  - The public-road stretches (about 9.5 km per side) can't be checked: the January 2024 LiDAR shows bare ground at
    the shipped line (race-week temporary barriers), and both July flights show a line there on only about 36 %.
    The shipped lines were kept.
- Nürburgring barrier windows (NS R 0-139, Karussell, 24h R 4368-4400, 24h L 745-860), and run-off bands past the
  barrier: all fine or in listed gaps.

Open:
- Road edges more than 0.25 m off the paint (they need the full Nürburgring pipeline, whose intermediates are not
  restored):
  - NS L 192-225, 0.3-0.6 m inside.
  - NS L 5965, a 0.5 m step.
  - NS R 15064-15088, up to 0.4 m.
  - 24h L 2715-2736, 0.35-0.9 m outside.
  - Le Mans R 6440-6500, a 0.64 m bulge.
- Kerbs:
  - Four set-back kerbs were aligned to the white line and flagged `"verified": false` in the kerb anchors: Spa Eau
    Rouge left, Malmedy apex 2533-2585, Bus Stop exit; Le Mans Esses right exit. The photos show no asphalt between
    them and the line. Re-exported into the shipped profiles (runoff_patch.py kerb step: only those kerb rows change).
  - Ten real set-backs are kept, each with a `setback` note: Le Mans Daytona x3, Michelin x3, Arnage exit, Mulsanne
    exit (asphalt between line and blocks in 2022; aligned, then put back); Spa Malmedy 2595-2625; and, low
    confidence, Spa Raidillon left and Paul Frere.
  - Kerb SHAPES (ends, widths, tapers) are not all correct: they were read at 0.25 m/px and only partly checked.
    Two faults recur. (a) Ends are cut square where the real kerb tapers in or out. (b) Edges are stored as offsets
    from the white line, so they inherit its smoothing wobble (about 0.1-0.2 m) where the painted kerb is straight;
    or a body change is put where the photo shows none. Known wrong, flagged `shape_ok: false` with a
    `shape_note` in the anchors:
    - Spa Eau Rouge left: in 2024 the kerb runs on past 1080 to about 1090 and widens to about 3 m; the anchors
      stop at 1080 at 1.93 m.
    - Spa Malmedy apex (R 2533-2635): the step out at 2585-2595 and the square end at 2635 do not match 2025p,
      where the kerb is straight and tapers out.
    - Le Mans Esses right exit (L 1652-1703): square end at 1703; the kerb tapers.
    - Le Mans Daytona chicane first right, left, last right and Michelin first left: the edges wobble with the
      white line where the kerb is straight.
    Other kerbs were not checked for these faults. They need a re-read at full resolution, measuring edges
    in fixed coordinates rather than from the line.
- Terrain heights at moved barriers are re-read from the shipped cross-section, not the survey (up to 0.54 m at
  Tertre Rouge).
- Le Mans:
  - L run 14 is typed armco but is a tyre wall.
  - R 7822-7910 type is uncertain (probably Mulsanne tyre stacks).
  - Overruns R 2152 / R 2888 (0.8-1.4 m) not reviewed.
  - Kerb anchors drift up to 4 cm on a rebuild.
- Spa: orthophotos and LiDAR were restored only in the validation windows. Spa's run-off sample is by eye (about
  0.2-0.3 m precision).

Data: the survey data exists only in a session's container. This session restored a partial copy: Spa register,
lap and windowed LiDAR; Le Mans and Nürburgring LiDAR tiles. A new session has the repository only;
`tools/survey/shipped_lap.py` rebuilds each lap from the shipped files, and `runoff_patch.py` re-exports barrier and
run-off edits without the rest.
