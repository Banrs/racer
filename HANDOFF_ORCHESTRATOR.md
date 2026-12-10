# Orchestrator handoff: Le Mans and Nürburgring survey → game (written 2026-12-09, 23:30 UTC)

**STATUS 2026-12-10 ~03:00: all four layouts integrated (Nürburgring 4f10395), 111/111. Read `SIGNOFF.md` first: per-layout numbers, open items and the first checks for the validation session.**

Read this first in a fresh context. It is the orchestrator's state; the per-circuit detail lives in
`HANDOFF.md` (Spa, owner rules, survey method), `tools/survey/HANDOFF_sarthe.md` and `tools/survey/HANDOFF_nurburgring.md`.

Branch `claude/map-geometry-accuracy-b2c573` (remote Banrs/racer). Push: `git push -q origin claude/map-geometry-accuracy-b2c573`
(retry up to 4 times with backoff). Work from `tools/survey/` with `export SURVEY_DATA=/home/user/survey-data`.

## Start here (fresh context, first actions)

1. `cd /home/user/racer && git status --short && git log --oneline -5`. If `/home/user/survey-data` is missing you
   are in a new container: see section 0 before anything else.
2. Agents still running at handoff (2026-12-10): `a6df7af532a664da4` (Le Mans run-off inventory) and
   `a23c5dc3d7266c12a` (Nürburgring phase 1). Their completion notices may arrive on their own. If not, ask each
   with SendMessage (`to` = the id) for a status report; a send to a stopped agent resumes it. NEVER read their
   `.output` transcript files (huge JSONL; it floods the context). Do not start duplicates.
3. Dirty tree = agent work in progress: secret-scan + syntax-check, then checkpoint-commit and push (section 1).
4. When the run-off agent reports: review, commit, then do the Le Mans integration (section 2 recipe). Everything
   else for it (kerbs, barriers, types, structures, terrain, the switched module draft) is done and committed.
5. When the Nürburgring worker reports phase 1: review against HANDOFF_nurburgring.md, accept, send the phase-2 go.
6. Keep this file's state current as things finish (it is the only memory across contexts).

The user reloads this conversation slowly: keep replies short, batch tool calls, avoid extra turns.

## 0. Where to resume: same container or new

The survey data (`/home/user/survey-data`, about 4.7 GB: sarthe 1.9 GB, nurburgring 1.9 GB, spa 0.9 GB, plus the raw
archive in `/home/user/survey-archive/research_data`) exists ONLY in this session's container. It was rebuilt from
downloads (hours of gated fetching; see `HANDOFF_sarthe.md` "Environment and data restore" and the Nürburgring
handoff). It is not in git.

- **Best:** keep this cloud session and clear its context (`/clear`), then say "read HANDOFF_ORCHESTRATOR.md and
  continue". The container, the data and the background agents below stay.
- **New session (new container):** everything committed is there, but the survey data is not. Restore it first
  (per-circuit handoffs), then continue. Agents running in the old session cannot be reached from a new container
  (only what they wrote AND the orchestrator committed survives).

## 1. Owner directives (in force)

- (2026-12-10, latest) "Only do 1 proper validation loop. Don't waste my usage. Don't try more. I will start a fable
  session after this anyways." This session: finish the running smoothness passes (one pass each), re-export Le Mans
  if it changed, build + test, update the handoffs, commit, push, STOP. Do not start Nürburgring steps 4-7 or its
  integration here; the next (Fable) session picks them up from this file.
  SUPERSEDED the same day: "I thought you did Nurburgring. I was just wanting a fresh validation and polish session.
  So do that here." → finish the Nürburgring in THIS session (steps 4-7 + integration, one pass each, lean models);
  the owner's next session is validation and polish only.
- (2026-12-10, latest on models) "Use all opus: sonnet med to opus med and opus med to the high effort." → agents run
  on opus only: what was sonnet/medium is now opus/medium, what was opus/medium is now opus/high. Plan for the
  Nürburgring steps 4-7: kerbs opus/high; run-off opus/medium; barriers + structures + GP pit lane opus/medium.

- **GOAL (2026-12-10): "finish rebuild of all tracks to a sign off able quality."** Sign-off for each layout means
  everything in the scope (shape, width, run-off, kerbs and decals, camber, barriers, pit lane, real bridges) is
  surveyed, cross-checked and integrated; `node tools/build.mjs` and `npm test` pass; the per-circuit handoff
  lists the accuracy numbers and every item read loosely or left unconfirmed. Last step: one short sign-off summary
  per layout for the owner (numbers, evidence, open items).

- "See through to completion. Use best judgement and work autonomously. Use this as the orchestrator. Struggles can
  go to a fable (model `fable`) high-effort subagent ONLY WHERE NECESSARY."
- Parallelise: start independent work at once; never wait on unrelated phases. It is NOT an ultracode workflow:
  use Agent subagents (background) and inline work, not the Workflow tool.
- (2026-12-10) "Limit usage waste and churn. If it's not necessary to increase effort, default to opus high/med or
  even sonnet med or haiku." So: new agents get an explicit `model`/`effort`: haiku or sonnet medium for mechanical
  runs (exports, checks, scripted passes); sonnet medium or opus medium for by-eye review (kerbs, run-off,
  barriers); opus high only for real judgement calls; fable never unless the owner asks. Prefer inline work for
  short script runs. No status pings to agents (their completion notices arrive on their own), no idle turns.
- "Stop trying to do GPU work. Code and skip verification": no in-game/GPU checks; verify with
  `node tools/build.mjs` and `npm test` only.
- Confirm drafts with research on onboards / race-day images (viewing copyrighted photos/video is fine; nothing
  from them goes in the repo).
- Plan before executing, so as not to trip rate limits. Four Opus agents at once exhausted the 5-hour usage limit
  once (they stop with a 429; resume each with SendMessage after the reset; their work is saved).
- Le Mans (owner decision): on the public roads (D338, D140, D139) the race edge is the painted rive line; the
  paved shoulder beyond is run-off (surface 'paved', paint null), then whatever lies beyond.
- Owner rules (HANDOFF.md): cross-check every measurement, never one source alone; edges within 0.25 m and smooth;
  kerbs logged BY HAND, never by automated segmentation; footbridges only where real ones exist; don't change
  the accepted Spa centreline/edges/surface without cause.
- Commits end with:
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` and
  `Claude-Session: https://claude.ai/code/session_013CxR9pAoY3bQzDE78Dk5Uu`.
  No bare `git stash`. LF endings (Python writes with newline='' / write_bytes).
- Security: never send the user's name/email/project/repo to outside services; never paste secrets. Mapillary
  token is injected by the proxy for graph.mapillary.com (no auth headers; don't ask for the credential again).
  Don't evade rate limits. No Wikimedia/Commons, no YouTube. All network through the gate
  `/tmp/claude-0/s/729227327730/scratchpad/gate/netgate.py` (get/json/stream/ytdlp/status). Downloads go in
  their own directory and are read with `python3 -I`.
- Background agents never commit or push; the orchestrator commits. Before each checkpoint commit of agent WIP:
  grep the diff for token|secret|api key|password|bearer|email and check the Python parses. The Stop hook wants
  everything committed and pushed at the end of every turn (checkpoint agent WIP then).

## 2. State

### Spa: DONE
Barriers reviewed on both sides (4 Tecpro fixes on R), Kemmel L armco confirmed, scratch tidied. Nothing open.

### Le Mans (circuit name `sarthe`): INTEGRATED (887577c), sign-off notes pending
- The game runs on the survey: sarthe_export.py → src/assets/sarthe_{centerline,profile,sections}.bin, sarthe_survey.js;
  sarthe_overhead.js (2 footbridges, 8 portals, start gantry 187.8); terrain/forest; stands remapped; sarthe_layout.js
  removed; tools/survey/pending/sarthe* removed. `node tools/build.mjs` + `npm test` 111/111.
- Accepted inputs: kerbs (6b0906a, 41), barriers + structures (c9f28bd + types), run-off (196→200 zones; doubts settled
  in 68473e2: D140 L shoulder from LiDAR under canopy ±0.3 m, Mulsanne stub barrier on the stub's road edge), pit lane
  (5699c3e).
- Fixes made at integration: circuit_export keeps the NEARER barrier where two runs share a station; trackside fold
  detection tests ±0.3 m along the track and the clip stops 0.5 m short of the fold edge; no barrier post at a run end
  where the barrier steps out; Tribune 23 follows its mapped footprint (s [-296,-222], within the remap's ~2 m).
- Open items for the sign-off summary: startGrid uses the default spacing behind the finish line (grid paint not
  surveyed); grass vs gravel not separable by LiDAR; paved run-off markings (hatching, chevrons) not modelled;
  Mulsanne stub barrier 7664-7706 from race-week onboards (not in Jan 2024 LiDAR); D140 L 9440-9560 photo value.
- HANDOFF_sarthe.md still to get its "phase 2 results / integration" section (do it with the final write-up).

### Nürburgring (layouts `nordschleife`, `nurburgring24h`)
- Phase 1 DONE, accepted (887577c): planform_nordschleife.npz / planform_24h.npz; DOP and LiDAR each within 0.25 m of
  the fit without them on 96.9-99.1 % of stations (stale zones excluded); no folds; shared part 24h = NS (p95 < 0.3 mm);
  NS 20836.4 m (+4.4 vs official), 24h 25420.6 m (+42.6, all in the GP part, unexplained; OSM agrees). NS→GP link
  divider: outer edge kept (no closure seen on a 2023 street image; unconfirmed). T1 pit-exit blend line = edge (decision).
- Running (sonnet, medium):
  | Agent id | Task |
  |---|---|
  | `a820f1074e96cfd9a` | DONE: sheet review, no gross errors (sheets too coarse for 0.25 m); 5 spots for close-up |
  | `a1d305d03f1800459` | STOPPED (blocked on a permission prompt); its 5 spots moved into the smoothness pass |
  | `aa245da057ef561ee` | DONE (one pass): NS 49 artefacts / 31 fix spans, 24h own part 13 / 7 (bridges, canopy, side-road mouths, guide junctions incl. the owner's 1832-1898); fixes = smooth-cubic guides + hold zones (`nurburgring_smooth_build.py` → anchors/nurburgring_smooth.json, merged by nurburgring_guides_build.py); accuracy table unchanged within ±0.6 pt; NS width-dev p95 0.327→0.271, 24h 0.402→0.323; phase 2 re-run: 24h station 0 = chequered (s0_index 25119.4663, C0 (+166.885,+169.948), L 25358.20), NS s0_index 20734.0554, C0 (+385.257,+423.795), L 20785.39 |

  **For the validation session (NOT looped here, owner: one pass):** the splice re-measures every station, so edges
  outside the fixed spans moved (median 33-37 mm, no bias) with outliers: NS ~195 up to 0.87 m (45 m past span
  88-150), 24h NGK L ~3866 up to 1.2 m flatter, 24h R ~2745 a new short kink onto the kerb's inner side, and 14 new
  small edge_check sites on NS (0.15-0.34 m: e.g. 3125, 5967, 9864, 12235, 15058) + 24h 2915. Check these first
  (review images: /tmp/claude-0/s/547409318362/scratchpad/edge/ in this container only).
  | `a88c461ca411fbc1d` (opus, high) | KERBS by hand: anchors/{nordschleife,nurburgring24h}_kerbs_inventory.json → kerb_build; NS first, 24h shared part mapped by geometry + GP part after the 24h rebuild |
  | `ab7ab294b08e6cf65` (opus, medium) | RUN-OFF: anchors/{nordschleife,nurburgring24h}_runoff_inventory.json, every zone read by eye, cross-check vs barriers at the end |
  | `abea26a9386b540c3` (opus, medium) | BARRIERS (planform stations) + STRUCTURES (both layouts; NS start gantry = real T13) + GP PIT LANE (anchors/nurburgring24h_pitlane.json, front/marks in pending/nurburgring.js) |
  | `a984a443eff84d7b4` | DONE (37cea3a, cfc9dd0): pending/nurburgring.js (both layouts, redWhite kerbs), `nurburgring_module_remap.py` (all lap positions; 24h start computed from the thin grid line), SURVEY_ANCHORS env for dry runs; dry run 111/111; src/ restored. Integration recipe in the Nürburgring section |

  **Orchestrator decision (NS start gantry):** use the REAL T13 gantry (~41 m before the NS station 0) as the start
  gantry (structures `start: true`); the NS grid stays invented (no grid paint on the Nordschleife) behind the line.
  | `a48ddd01b411edc2a` | DONE: Le Mans 31 windows, 2 artefacts fixed (R 5996-6022 Michelin exit mouth, L 12290-12334 Karting; bridges+fill), lap kept station-for-station (sarthe_lap_keep.py, 0.0 mm shift elsewhere), re-exported + 111/111; Spa 17 windows all real, no change. Open: Le Mans R 6440-6500 under trees (≤0.3 m wiggle, unmeasured) |

  **Owner feedback (2026-12-10):** "Be aware some of these hallucinated wobbles that should be straight" (screenshot:
  NS planform 1848-1892 under a bridge, both edges bow out ~0.5 m over ~8 m). New check `tools/survey/edge_check.py`
  (width bulges vs 81 m median + per-edge kinks); run it on every layout before sign-off and report its numbers.
  | `a036a4e3283b7f04a` | DONE: steps 1-3 for both layouts in SURVEY_DATA/{nordschleife,nurburgring24h}/; re-run: `SURVEY_ARCHIVE=/home/user/survey-archive python nurburgring_phase2.py <layout>` (~15 min each), `nurburgring_shared.py`; surface RMS 6 mm; flights ['2023','2025lidar']; shared part equal to interpolation error |

  **Orchestrator decision (24h station 0):** the CHEQUERED control/finish band (238.2 m before the thin grid line), as
  at Spa (control stripe = station 0, start line at startGrid.start 122.15) and Le Mans (finish line = 0). The thin
  line at the front of the GP grid becomes startGrid.start ≈ +238.2 at integration. NOT yet applied: the built 24h
  lap uses the thin line. Apply at the next 24h re-run (give nurburgring_phase2.py a --line=chequered pass-through to
  `nurburgring_lap.py 24h --line=chequered`, which writes lap_chequered.npz today). NS station 0 = thin line on the
  T13 straight (old game station 0 within 3.2 m) is fine.
- Next: fix any sheet findings (re-run planform + steps 1-3); then steps 4-7 as parallel cheap agents (kerbs BY HAND,
  run-off, barriers + structures + the GP pit lane `anchors/nurburgring_pitlane.json`); structures: NS s 3998 and
  19752 bridges, T13 gantry, BMW bridge.
- Done earlier: OSM, ORIGIN, terrain (`tools/survey/pending/assets/nurburgring_{heights,forest}.bin`,
  `nurburgring_terrain.js`; re-run `nurburgring_terrain.py local` once the surveyed centrelines exist), kerb evidence
  `anchors/nurburgring_kerb_evidence.json` (136 kerbs; 24h station ≈ NS + 4016). Prepared: `nurburgring_export.py`.
- Integration: rewrite `src/world/circuits/nurburgring.js` for both layouts like Le Mans (survey geometry, profile,
  sections, zones, kerbSchemes; heightfield NURBURGRING_HEIGHTS with per-layout offset = C0; remap numeric stations
  with `remap_circuit.py stations <layout> <layout> ...` and `xy` for terrain centres; bridges/gantries via
  overhead_export.py). Remove eifel_heights.bin / nurburgring_layout.js when unused. Expect the same trackside test
  classes as Le Mans (folds at tight corners, steps, stands near barriers).
  **Draft ready** (tools/survey/pending/nurburgring.js + nurburgring_remap.js; dry run with stand-in anchors
  (constant e 5 m barriers, grass to the wall, no kerbs, 3 stand-in structures; `SURVEY_ANCHORS=<dir>` makes
  circuit_export / runoff_inventory / overhead_export read anchors from another folder, default off): build OK,
  `npm test` 111/111 (trackside passed with the stand-ins; expect Le Mans-like failures with the real barriers).
  Every lap position comes from `nurburgring_module_remap.py` (writes NORDSCHLEIFE_REMAP / N24_REMAP: C0 offset,
  sectors, straightModeZones, startGrid, forest, stands, marshal, paddock masts, pits, paddock site, terrain centre;
  prints the equivalent remap_circuit.py commands). 24h startGrid.start = the frame origin (thin grid line)
  projected on the lap; poleBar/gantry keep the old offsets behind it; startGrid.gantry = <layout>_OVERHEAD.start
  if a structures entry has start: true. Kerb scheme redWhite (evidence: 135/136 red/white, Karussell none).
  Dropped from the old module: layout.gravel, widths, the hand zones (Flugplatz/Aremberg, GP asphalt/pitwall),
  segment layout fields (startHeadingDeg, closeWith, exactHeading), EIFEL_HEIGHTS.
  Integration recipe (after the 24h chequered lap.npz, both final planforms and all anchors land):
  1. `cd tools/survey && export SURVEY_DATA=/home/user/survey-data SURVEY_ARCHIVE=/home/user/survey-archive`
  2. `python nurburgring_export.py` (both layouts → src/assets/<layout>_{centerline,profile,sections}.bin,
     src/world/circuits/<layout>_survey.js); `python overhead_export.py nordschleife NORDSCHLEIFE` and
     `python overhead_export.py nurburgring24h N24` (structures anchors needed for BOTH, even if empty: {bridges: []}).
  3. Terrain: `python nurburgring_terrain.py local`, then `git mv` pending/assets/nurburgring_{heights,forest}.bin →
     src/assets/ and pending/assets/nurburgring_terrain.js → src/world/circuits/.
  4. `python nurburgring_module_remap.py ../../src/world/circuits/nurburgring_remap.js`; check 24h startGrid.start
     ≈ +238.2 against nurburgring_lap.py's reading of the thin line, NS offset/C0 vs lap.npz.
  5. `git mv tools/survey/pending/nurburgring.js src/world/circuits/nurburgring.js` (replaces it);
     `git rm src/world/circuits/nurburgring_layout.js src/assets/eifel_heights.bin tools/survey/pending/nurburgring_remap.js`.
  6. `node tools/build.mjs && npm test`; fix trackside folds/steps/stands as at Le Mans (clip, stand s-ranges).
  Open: NS start gantry (the real T13 gantry is ~41 m BEFORE the line; marking it start: true puts the game's
  start gantry there while the NS grid stays the old invented one at ~149, no painted grid line; else the game
  keeps its gantry at 153); 24h pits = old a0/a1/lane remapped (no front/marks; refine from
  anchors/nurburgring_pitlane.json like Le Mans); sectors / straightModeZones / stands / forest are the old game
  choices moved, not surveyed; terrain centre (old, moved) vs the new heightfield's extent unchecked.

## 3. Tools (tools/survey/)

- `circuit_export.py`: generic export (`export(cfg)`; docstring = input contract). `segs_from_old(lapd, path)` maps
  every old segment id onto the lap (rigid ICP fit); `old_fit`. Old layout dumps: SURVEY_DATA/oldlayouts/*.json
  (`node tools/survey/old_layout.mjs <id> <out.json>`).
- `remap_circuit.py stations|xy|structures`: old game stations / points / structures modules → surveyed lap.
- `heightfield.py`: write/pack heightfield assets (row 0 south; uint16 z_step 0.02).
- `overhead_export.py <name> <CONST>`: structures anchors → `<name>_overhead.js`.
- `strip_grid.py <circuit> <L|R> s0 s1 [--json barriers.json]`: photo + LiDAR object height with e/s grid (lap
  stations for non-Spa circuits).
- Kerbs: `kerb_sheet.py`, `kerb_measure.py`, `kerb_build.py <circuit>` (flights from strips_lap.npz['flights']).
- `runoff_inventory.py`: format, `seed`, `check` (pass n explicitly before a <circuit>_sections.bin exists).
- Engine: KERB_SCHEME {redWhite 0, redYellow 1, yellowBlue 2}; run-off paint codes 0 none, 1 white, 2 red,
  3 yellow, 4 green, 5 blue, 6 lightBlue. Positions: [segment id, offset, 'start'|'end'] or numeric stations;
  straightModeZones numeric only. venue.bridges [position, sign, kind]; venue.gantries [position, clear].
- test/packing.test.mjs: every file in src/assets must be referenced by a module, so park unreferenced assets
  outside src/assets (tools/survey/pending/assets/).

## 4. Task list

- [x] Spa (all), Le Mans phase 1, Le Mans phase 2 steps 1-3, Le Mans terrain, Nürburgring OSM/origin/terrain.
- [x] Le Mans integration (887577c).
- [x] Nürburgring: phase 1, smoothness pass, steps 1-7, integration (4f10395).
- [x] Sign-off summary (SIGNOFF.md). Next: the owner's validation and polish session (SIGNOFF.md "First checks").
