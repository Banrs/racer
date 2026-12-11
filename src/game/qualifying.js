// Qualifying: one flying lap alone sets the grid. The player's lap is driven; the rivals' are worked out. Each rival
// has a pace on the day (a season's order of them, quickest first: game/season.js), which gives the lap they would
// turn alone at the field's difficulty in the same car (game/trial.js soloLap: the pace the time trial's medals are
// set by), then what a single lap alone is worth to them (their style: game/rivals.js quali) and the form of the
// session (drawn from its seed, so a lap run again meets the same times). The grid is the laps, quickest first; a
// driver with no lap starts last.
import { mulberry32 } from '../core/math.js';
import { soloLap } from './trial.js';
import { rivalOf } from './rivals.js';
import { DRIVERS } from './teams.js';

const ONE_LAP = 0.003;       // a driver's one-lap bias (-1..1), as a share of the lap
const FORM = 0.0012;         // the session's form: about this share of the lap either way

// The rivals' laps. car: the sim Car the lap is driven in (the player's: its racing line and parameters), rivals:
// driver ids, the quickest on the day first. Returns [{ id, time (s) }], pole first.
function rivalLaps(car, rivals, difficulty, seed = 0) {
  const n = rivals.length, hi = soloLap(car, 1, difficulty), lo = soloLap(car, 0, difficulty), rnd = mulberry32((seed ^ 0x51a7c0de) >>> 0);
  return rivals.map((id, k) => {
    const skill = n > 1 ? 1 - k / (n - 1) : 1, form = (rnd() + rnd() + rnd() - 1.5) * 2 * FORM;
    return { id, time: (lo + (hi - lo) * skill) * (1 - ONE_LAP * (rivalOf(id)?.quali ?? 0)) * (1 + form) };
  }).sort((a, b) => a.time - b.time);
}

// The session's result: the rivals' laps with the player's (driver 0; no lap: 0, and last). Returns { place (the
// player's), rows [{ id, place, time (0: none), gap (s to pole) }] pole first, grid (driver ids, pole first) }.
function classify(laps, lap) {
  const rows = laps.map((r) => ({ id: r.id, place: 0, time: r.time, gap: 0 }));
  rows.push({ id: 0, place: 0, time: lap > 0 ? lap : 0, gap: 0 });
  rows.sort((a, b) => (a.time || Infinity) - (b.time || Infinity));
  const pole = rows[0].time;
  rows.forEach((r, i) => { r.place = i + 1; r.gap = r.time ? r.time - pole : 0; });
  return { place: rows.findIndex((r) => r.id === 0) + 1, rows, grid: rows.map((r) => r.id) };
}

// What a lap is up against, for the session's intro: pole, then the laps that open the top five, the top ten and
// the last row (laps: the rivals', pole first). Returns [{ label, time, code (pole's driver) }].
function lapTargets(laps) {
  const n = laps.length, out = [{ label: 'Pole', time: laps[0].time, code: DRIVERS[laps[0].id][0].slice(0, 3) }];
  if (n >= 6) out.push({ label: 'Top five', time: laps[4].time, code: '' });
  if (n >= 12) out.push({ label: 'Top ten', time: laps[9].time, code: '' });
  out.push({ label: 'Last', time: laps[n - 1].time, code: '' });
  return out;
}

export { rivalLaps, classify, lapTargets };
