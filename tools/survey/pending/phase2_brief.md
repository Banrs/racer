PHASE 2 CONTRACT (heads-up: finish and report phase 1 first, then wait for my go before starting phase 2)

Shared tools are now on the branch (pull nothing; they are in the working tree, committed by me):
- circuit_export.py: the generic export (spa_export.py is now just Spa's config). Your driver <c>_export.py builds a cfg
  and calls circuit_export.export(cfg). Read its docstring for the input contract.
- circuit_export.segs_from_old(lapd, DATA/'oldlayouts'/'<game id>.json'): pass it as cfg['corners'] (lambda lapd: ...).
  It maps EVERY segment of the current game layout (straights and corners) onto your lap by a rigid fit, so the
  circuit modules' [segment id, offset, 'start'|'end'] references keep working. Dumps already made:
  /home/user/survey-data/oldlayouts/{sarthe,nordschleife,nurburgring24h}.json (tools/survey/old_layout.mjs).
  It prints the fit residual: report it.
- heightfield.py: write(name, CONST, H, x0, y0, spacing, forest, encoding) -> src/assets/<name>_heights.bin,
  <name>_forest.bin, src/world/circuits/<name>_terrain.js. Grid row 0 = south; x0/y0 in the lap's map frame (local
  frame minus lap.npz C0). Use encoding 'uint16' (z_step 0.02).
- runoff_inventory.py and the kerb tools (kerb_sheet.py, kerb_measure.py, kerb_build.py) take a circuit; the kerb
  tools read the flights from strips_lap.npz['flights'] (sharpest first, independent check second).

Per circuit, in SURVEY_DATA/<name>/ (names: sarthe; nordschleife and nurburgring24h):
1. lap.npz: keys centre (n,2 local frame, station 0 on the timing/control line, ds = L/n ~ 1 m), wl, wr (white-line
   centre offsets), C0 (control-line point, local frame), s0_index (planform index of lap station 0), L, ds.
   lap.build(P, s0_index) does this from your planform. Say which painted line you used for station 0 and why.
2. surface.npz: F (n, 17) road heights on lanes `off` (surface.py: sample_lanes, fit_surface; robust, LiDAR ground).
   cfg surface_key='F'.
3. strips_lap.npz: s (rows every 0.5 m), e = arange(-4, 70.25, 0.25) (m beyond each white-line centre), per flight
   <flight>L / <flight>R uint8 RGB (L mirrored like spa_strips.py), flights = array of flight names sharpest first,
   terrain tL / tR float32 (ground heights on the same grid). cfg terrain_key='t'.
4. Kerbs BY HAND (owner rule; no automated detection): kerb_sheet.py <name> s0 s1 -> read each kerb's ends, tapers
   and full-width bodies by eye -> anchors/<name>_kerbs_inventory.json -> kerb_build.py <name> -> anchors/<name>_kerbs.json.
   Scheme (redWhite/redYellow) from the photos; cross-check every kerb against onboard frames (Dailymotion etc. via
   the gate) where you can, and record which were checked.
5. Run-off: anchors/<name>_runoff_inventory.json tiling the whole lap on both sides (runoff_inventory.py format;
   check with `python runoff_inventory.py check <name>`). You may seed it from a classifier calibrated on your own
   imagery (pass cfg classifier=<callable>, export once, `runoff_inventory.py seed LR <name>`), but every zone must
   then be read by eye and its `checked` set to what it was checked against. Le Mans (owner decision): on the D338,
   D140, D139 public roads the race edge is the painted rive line; the paved shoulder outside it is paved run-off
   (surface 'paved', paint null), then whatever lies beyond.
6. Barriers: anchors/<name>_barriers.json in PLANFORM stations, same format as anchors/spa_barriers.json
   ({L: [{type, pts: [[s, e], ...]}], R: [...], gaps, fence: {L: [[s0, s1]], R: [...]}}); types armco | wall |
   tires (Tecpro and tyre walls) | pitwall | none; read by hand on ortho+LiDAR views, kinds checked against race-day
   photos. Use the race-day closures (temporary barriers at junctions on the public roads) where the evidence shows them.
7. Structures: anchors/<name>_structures.json {bridges: [{s (lap station), kind: 'footbridge'|'gantry'|'road',
   evidence}], ...} only for real ones (Le Mans: the gantry at about lap s 7190-7270 and the real footbridges;
   Nürburgring: s3998 and 19752, the T13 gantry, the BMW bridge). I wire them into the game.
8. Heightfield: from the LiDAR ground model (Le Mans: LiDAR HD ground class or the IGN MNT; Nürburgring: DGM1 2025),
   5 m nodes, covering the loop + at least 600 m (match the circuit module's env.terrain nearSize), forest mask from
   canopy height (DSM - DTM > 3 m, smoothed). Nürburgring: ONE heightfield 'eifel' in the nordschleife map frame; I set
   each layout's offset (= its C0 - nordschleife C0), so report both C0s.
9. <name>_export.py: cfg = dict(name, const ('SARTHE_SURVEY' / 'NORDSCHLEIFE' / 'N24'), layout_js '<name>_survey.js',
   datum (Sarthe 40, Nürburgring 280: the circuit modules' values), band_step 0.25, surface_key 'F', terrain_key 't',
   classifier False (or your callable while seeding), corners=lambda lapd: CE.segs_from_old(...), header=[credits]).
   It writes src/assets/<name>_{centerline,profile,sections}.bin and src/world/circuits/<name>_survey.js.

Rules: do not edit any other file under src/ (I edit sarthe.js / nurburgring.js and the engine). Do not commit or
push. Disk: keep raw downloads lean (delete raw tiles after cutting). All network through the gate. Report at the end:
files written, lap length vs official, control line, fit residual, kerb count and how checked, inventory zones,
barrier runs, structures, open doubts.
