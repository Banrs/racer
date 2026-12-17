# Handoff: open fixes (2026-12-11)

A defect hunt on 46034f5 (the head of the issues 18 to 21 fix) reproduced about 30 defects with Node scripts. This
change fixes the ones below. The session ended early, so the rest is listed here with what is known. Nothing in this
change was seen on screen: the DOM and CSS edits are unrun, and the opt-in `screens` job in CI is the way to get frames.

## Fixed in this change

Game layer and menus:
- A race started from a standing start no longer freezes behind the results screen (`game.js _startHeld`).
- A driver who does not finish reads "Not classified" with the laps completed instead of a projected race time, rows
  still running are marked provisional, and the results page follows the classification until it is final
  (`game.js results`, `settings.js resultsView`, `ui.js updateResults`).
- Hotlap: a slower lap no longer replaces the stored best lap (`game.js _keptLap`).
- The Grid menu's Start row edits the setting the race uses (`game.js startSetting`).
- The results menu ignores the keys held from the drive for a second (`menu.js navGuard`).
- A tab shown again during a circuit switch leaves the audio paused.

Race control (`race.js`, `vehicle.js`):
- A jump start costs 5 s plus the head start. Results order rows by time including penalty, finished or not. The
  session stays open for the larger of 120 s and 1.6 times the winner's best lap.
- A car whose state is not a number never touches another car, `Car.reset` leaves every field finite, a tumbling
  car stays finite, and a car that went bad is put back where it was.

Online (`server/`, `src/net/`, `online.js`, `race.js`), detail in `docs/MULTIPLAYER.md`:
- Lobby settings no longer echo without end on a server with no host player.
- A car whose driver is silent for 2 s goes back to the room's AI (a tab hidden before the race was built).
- Only the formation lap can be skipped.
- Incoming car records are range-checked, and an exception in a room's tick ends that race instead of the server.
- The host puts back a remote car left outside the circuit, and refuses states with impossible time or distance.
- WebSocket messages are capped at 64 frames. The reason a race was stopped stays readable. A mistyped address gets
  a message. Names keep their combining marks.

## Fixed since, on main (2026-12-17)

Rivals and a car at rest (`ai.js`, `race.js`), checked by `test/stopped.test.mjs`. This is the rivals work that was
saved on a branch; it was finished and landed on main in "Rivals get past a car at rest: off the road, on the
racing line and on the grid".
- A car at rest off the road is driven past at speed: its predicted place is no longer pulled onto the road edge,
  and one well clear of the white line is given only the room the road gives.
- A car at rest on the road is gone round. The pull-out starts at a distance that grows with speed and holds until
  the car is past, on the side with room all along the car, and a rival that had to stop behind it can steer out
  from a standstill. At a road blocked from side to side a rival waits 6 s, then is put back on the road and
  drives through as a ghost.
- At a standing start, a car still on its slot 0.8 s after the green no longer holds up its lane: the cars behind
  leave the launch and go round it. A car that is put back stays a ghost until it is clear of the other cars.

## Unfinished work, saved on a branch (not reviewed, not tested as a whole)

- `claude/racer-open-fixes-wip-track`: bridge decks, run-off steps, barrier contact. Edits in `surveyedroad.js`,
  `track.js`, `trackside.js`, `vehicle.js` and `race.js`.

Treat it as notes toward a fix, not as a fix.

## Still open, reproduced on 46034f5

Rivals and a car at rest, found on 2026-12-17 and left (headless sweeps of a car left on and off the road on
Arvenne, Spa, Sarthe and the Nordschleife; each was as bad or worse before the fix above):
- Spa, La Source exit (334 to 414 m): a car at rest there can still be touched. Rivals cut that apex 1.5 to 2.5 m
  inside their path and run wide at the exit.
- A car at rest just off the road at a fast corner exit slows rivals to 0.5 to 0.8 of their speed with it absent
  (Spa 2488 m, 3376 m; Arvenne 341 m, 4671 m). They run up to 2 m wide of their line there.
- On a road under about 5.5 m (Nordschleife 329 m), a rival that the pack keeps behind a car at rest until it is
  nearly stopped can end up too close to steer round it, and waits for the 6 s put-back.
- The formation pedal law still creeps on 0.28 throttle when told to stand. A standing start no longer reaches
  it; the wait for a Le Mans start slot was not checked.

Circuit geometry and contact (stations in metres):
- Trenches inside the barriers where the track crosses over a road. Nordschleife L153-190 / R158-198, 1894-1941,
  7997-8037, 17867-17911, 20712-20748. Nürburgring 24h: the same sites plus 4261 m, and 458-500, 915-962,
  2770-2815, L3388-3394 / 3431-3436. `surveyedroad.js:259-260` takes run-off heights that are the ground under the
  deck, so the surface drops 4 to 8 m just past the white line with the barrier at the bottom. The parapets moved to
  the deck earlier still leave a slot 0.2 to 1.05 m wide.
- Start lanes (`race.js:61`, GRID_LAT 2.9) run along those edges: a 24h standing start with 20 F1 cars has 7
  respawns in 31 s.
- Cliffs across the run-off where the barrier offset jumps (`surveyedroad.js:259-272`): 24h L518, L542, R616,
  L3394, L3431, R4027, R25119; Spa L6833; Sarthe L1924.
- `vehicle.js:1054`: the position push in `collideWalls` launches a car wedged between a bank face and a barrier.
- `vehicle.js:1021`: a drawn barrier is only hit at the car corner's own station. The 24h left tyre wall of 665-685
  can be driven through at 730-745, and 16 more stretches on Sarthe and the 24h layout.
- `race.js:76, 1111`: a car 1 to 3 m behind a wall is not counted as out (24h R25120-25240).
- Ground faces of 0.1 to 0.3 m are not banks; a car crossing one at speed flies 0.5 to 1.4 m.
- Not root-caused: 24h 656-659, rivals roll at 18 m/s; Nordschleife 17029-17046, rivals clip the right barrier.

Smaller:
- A hotlap's results total includes the run-up.
- `tools/bots.mjs laggy()` reorders messages under jitter. A peer that drops TCP without a close frame stays in the
  lobby until the next failed write.

## The owner's list of 2026-12-11 for the surveyed circuits: not started

- Kerbs do not match the real ones in height, width or shape. Some real kerbs rise smoothly from road height, and
  the run-off should carry on from the top of the kerb without a step down.
- Track width is wrong in places: the outline steps sideways like a staircase on straights of constant width or
  taper.
- Wavy barriers, the join between the surveyed corridor and the generated terrain outside it, colour, grandstands,
  pits.

The owner's condition: only with a sound method, one that does not lean on a Python fit alone, and without
re-downloading the roughly 60 GB of survey data. No method was chosen. What the repository shows today: every kerb
uses `finish_survey.DEFAULT_KERB`; kerb edges are stored as offsets from the white line and inherit its smoothing;
`SIGNOFF.md` lists the kerbs and road edges known wrong.

## Not done

- The deflation pass over the changes since d385e4f.
- The WGSL edit of the issue 20 fix (kerb paint read in `roadmesh.js`) is still not compiled anywhere.
