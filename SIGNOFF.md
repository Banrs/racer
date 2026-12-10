# Sign-off summary: real-circuit rebuild (2026-12-10)

All four real layouts now run on surveyed geometry in the game. `node tools/build.mjs` builds (Alpenglow.html, 126
modules, 21.1 MB) and `npm test` passes 111/111. No in-game (GPU) check was made (owner: "code and skip
verification"). The scope per layout: shape, width, run-off, kerbs and decals, camber, barriers, pit lane, real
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
- Open: R lap 2560-2610 (the kerb drifts ~1 m outward while the edge stays on the asphalt boundary) and R 5300-5327
  (edge under a structure's shadow) are worth a full-resolution look. Re-running `kerb_build.py spa` today moves the
  committed kerbs by ~2 cm (older inputs); the committed file was kept.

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

## First checks for the validation session
1. Leftovers of the Nürburgring smoothness pass (the splice re-measured every station): NS ~195 moved up to 0.87 m;
   24h NGK L ~3866 up to 1.2 m flatter; 24h R ~2745 a new short kink onto the kerb's inner side; small new
   edge_check sites NS 3125, 5967, 9864, 12235, 15058 and 24h 2915.
2. Nürburgring run-off vs barrier cross-check (the barrier files came after the run-off): bands running past the
   barrier, e.g. the Antoniusbuche lay-by R 19455-19465 and GP posts/fences.
3. 24h GP barriers at full resolution (reviewed at 2 px/m only): T1/Variante merge L 690-860, L 2380-2430 zig-zag, the
   link sides 24979-25120; tyre-wall types; LiDAR-only gaps and fences.
4. The NS start: T13 start gantry 41 m before station 0, grid slots kept at the old game's (invented) place ~149.
5. In-game look by the owner (no GPU checks were made).

Data: the survey data (SURVEY_DATA ~5 GB, archive ~7 GB) exists only in the container of the session that built
it. A new session has the repository only; re-surveying needs the data restored first (per-circuit handoffs).
