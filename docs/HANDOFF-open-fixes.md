# Handoff: open fixes (2026-12-11)

> A dated note, kept for its evidence. Some functions and numbers in it have changed since: [ARCHITECTURE.md](ARCHITECTURE.md) and the code are current.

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

Run-off beside a deck and where the barrier offset jumps (`surveyedroad.js` holdDecks, unsmearJumps), checked by
`test/circuitgeometry.test.mjs` and `test/openings.test.mjs`. This is the run-off part of the work saved on
`claude/racer-open-fixes-wip-track`, brought onto main by hand in "Level run-off beside overpasses and across
barrier jumps".
- Beside a deck the run-off carries on level from the kerb's foot to the barrier, the deck's parapet, instead of
  falling to the road below. Deepest drop below the white line's height inside the barrier, all ten Nordschleife
  and sixteen Nürburgring 24h deck sides: 5.8 to 8.4 m before (24h R6156-6203: 1.5 m), 0.18 m or less now. The
  slot at the parapet went with it, and so did the launches of a car with a wheel off the deck's edge (5.8 to
  10 m/s upward and 1.8 to 6.7 m in the air before). The start lanes no longer run along a trench: the 24h deck at
  480-491 m is 6.6 to 6.8 m wide, and a car on a 2.9 m lane (formation lap, rolling start) or just after the
  launch had its outer wheels in it.
- Where the barrier offset jumps, the stations within 8 of the jump are rebuilt from their run's own station 8 away
  (or from the neighbouring runs), and the narrower side comes over to the wider station's line by the jump. The
  largest step between stations inside the nearer barrier, within 4 of the jump: 24h L518 0.94 -> 0.02 m, L542
  1.08 -> 0.03, L3394 5.04 -> 0.03, L3431 2.86 -> 0.02, R4027 4.27 -> 0.07, R25119 0.19 -> 0.01; Spa L6833 1.06 ->
  0.02; Sarthe L1924 0.94 -> 0.05. Stations with a step of more than 0.25 m anywhere inside the nearer barrier: Spa
  L 47 -> 5, R 65 -> 58; Sarthe L 45 -> 46, R 47 -> 30; Nordschleife L 107 -> 0, R 117 -> 0 (all at the decks);
  24h L 370 -> 61, R 465 -> 173.

Track limits behind a barrier (`race.js` _limits), checked by `test/circuitgeometry.test.mjs`. From the same branch,
in "Count a car running on behind a barrier as out of the circuit".
- Where a barrier stands at the car's station the line is the barrier itself: the car is out once its centre is
  0.5 m beyond it and back once 0.5 m inside it. A car that went out through the 24h opening at R25052-25118 and ran
  on 1 to 2 m behind the barrier that starts at 25119 was never counted out (the open-ground rule is 2 m).

The rest of that branch was not brought over; what it tried is under "Still open": holding the start lanes
on the asphalt, the eased push out of a barrier, and drawing and meeting barriers of other parts of the lap.

## Still open

Rivals and a car at rest, found on 2026-12-17 and left (headless sweeps of a car left on and off the road on
Arvenne, Spa, Sarthe and the Nordschleife; each was as bad or worse before the rivals fix above):
- Spa, La Source exit (334 to 414 m): a car at rest there can still be touched. Rivals cut that apex 1.5 to 2.5 m
  inside their path and run wide at the exit.
- A car at rest just off the road at a fast corner exit slows rivals to 0.5 to 0.8 of their speed with it absent
  (Spa 2488 m, 3376 m; Arvenne 341 m, 4671 m). They run up to 2 m wide of their line there.
- On a road under about 5.5 m (Nordschleife 329 m), a rival that the pack keeps behind a car at rest until it is
  nearly stopped can end up too close to steer round it, and waits for the 6 s put-back.
- The formation pedal law still creeps on 0.28 throttle when told to stand. A standing start no longer reaches
  it; the wait for a Le Mans start slot was not checked.

Circuit geometry and contact (stations in metres), measured on main after the run-off fix:
- Two barrier jumps on the inside of the 24h first hairpin keep their cliff: R616 (0.74 m at 612, 14.8 m out) and
  R659 (1.18 m at 659, 14.3 m). Within 8 stations of each the bend's radius comes down to less than twice the
  nearer barrier's offset (27 m against 15.2 m, 19 m against 17.1 m), so the cross-sections fan out or cross over,
  and `surveyedroad.js:158` (`bent`) leaves such a jump as surveyed, as it does 24h L690, R1345, R1928, R1976, R4052
  and Spa L6794-6795. Rebuilding those needs a model of
  the run-off on the inside of a hairpin, not one cross-section per station.
- The rebuild left the far run-off of a few openings rougher, 57 to 75 m out where the terrain under it is rough
  (largest step between stations, before -> after): Spa R6670-6672 1.33 -> 2.78 m at 73 m, R6796-6797 0.33 -> 1.64
  m at 59 m; Sarthe L1925-1926 0.23 -> 0.87 m at 58 m, R1426 0.26 -> 0.57 m at 75 m; 24h L627-630 0.21 -> 1.05 m at
  63 m, R4269-4271 0.27 -> 1.13 m at 75 m. Rebuilding only the columns inside the nearer barrier's shelf was tried:
  it removed some of these and made more elsewhere.
- Start lanes (`race.js:72`, GRID_LAT 2.9) put the body over the white line where the road is narrower than about
  7.8 m (stretches of the Nordschleife and the 24h layout). With the trench gone that costs a wheel on the kerb or
  the grass. Holding the lanes on the asphalt (the branch's `Race._lane`, body 0.3 m inside the line) brings two
  cars side by side to touching on a 6.6 m road; whether the field closes up there or runs in file is a choice.
- `vehicle.js:1078`: `collideWalls` still moves the car out of the deepest face at full depth. The launches it
  caused that were reproduced were all at the deck slots, which are gone. The branch's eased push (WALL_EASE) was
  not brought over: nothing is left to check it against, and it did not stop the launches seen on the 3 m shelf
  where a barrier ends against a bank, which came from a start with a wheel inside the bank and are not a valid
  reproduction.
- `vehicle.js:1045`: a barrier collides only from its own stations. Every barrier that is drawn lies beyond the
  barrier line of any other part of the lap it is near (`trackside.js:68` leaves out the ones that do not), so none
  can be driven through from there. The reverse is open: a barrier left out of the picture still stops a car at its
  own stations. The 24h left tyre wall at 665-685 is one: it stands 12 to 22 m left of 726-744, where the left is
  an opening, so a car there drives through where it stands, and a car at 665-685 meets it unseen. Settling it
  changes the picture: draw it and meet it from everywhere (the branch's looser fold draws 665-675 of it, Sarthe
  R861-882 and 24h R1283-1295), or keep it hidden and let a car through at its own stations.
- Ground faces of 0.1 to 0.3 m are not banks (`vehicle.js:27`, BANK_STEP 0.4); a car crossing one at speed flies 0.5
  to 1.4 m. Not reproduced again; the steps of more than 0.25 m counted above are what is left of such faces inside
  the barriers.
- A sliver of another part of the lap's run-off lies over the road: 24h 800 (0.08 to 0.13 m, from the shelf at 651),
  Spa 6749 (0.05 m). Found while measuring, not changed.
- Not root-caused: 24h 656-659, rivals roll at 17 to 18 m/s on the inside of the first hairpin: a car cuts the apex 9
  to 10.7 m right of the centreline where the bend's radius is 11 m, its wheels go light, it lands, bottoms and
  rolls. Every respawn in the first 31 s of a 24h standing start with 20 F1 cars is one of these: 38 over seeds 1 to
  10 before the run-off fix, 55 after. The ground at the hairpin is unchanged (within 0.01 m); the front cars now
  reach it without losing time to the deck trench at 458-500. Nordschleife 17029-17046, rivals clip the right
  barrier.

Smaller (reproduced on 46034f5):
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
