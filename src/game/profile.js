// The driver's card: what one player has done across every session, kept in localStorage. Each finished race or
// time trial is summed up as a report (places gained, a clean drive, how even the laps were, the experience it
// earned) and folded into the card: starts, wins, distance, the best lap per circuit and car, and a licence that
// climbs the mountain the game is named for, from the valley floor to the alpenglow on its summit.
//
// Everything here is plain data and pure functions, so the rules can be tested without a browser; only loadProfile /
// saveProfile touch storage.
import { clamp } from '../core/math.js';
import { loadJSON, saveJSON } from '../core/store.js';

const PROFILE_KEY = 'alpenglow.profile.v1';
// the licence: [name, experience it starts at]
const GRADES = [['Valley', 0], ['Treeline', 400], ['Ridge', 1200], ['Summit', 2800], ['Alpenglow', 6000]];
// a time trial's medals, slowest first (trial.js sets their times): the experience each is worth, once per circuit and car
const MEDALS = [['Bronze', 20], ['Silver', 40], ['Gold', 80], ['Alpenglow', 150]];
const XP = { place: 100, perKm: 2, clean: 25, fastest: 15, pole: 20 };
const DIFFICULTY = [0.45, 0.92];           // the AI difficulty setting's range (Rookie .. Legend)

const num = (v, d = 0) => (typeof v === 'number' && isFinite(v) && v >= 0 ? v : d);
const newProfile = () => ({ v: 1, xp: 0, starts: 0, wins: 0, podiums: 0, poles: 0, clean: 0, laps: 0, distance: 0, time: 0, trials: 0, bests: {}, seasons: [] });

// Whatever storage held, as a whole card: a missing or damaged field is its default, anything unknown is dropped.
function sanitizeProfile(raw) {
  const p = newProfile();
  if (!raw || typeof raw !== 'object') return p;
  for (const k of ['xp', 'starts', 'wins', 'podiums', 'poles', 'clean', 'laps', 'distance', 'time', 'trials']) p[k] = num(raw[k]);
  if (raw.bests && typeof raw.bests === 'object') {
    for (const [key, b] of Object.entries(raw.bests)) {
      if (!b || typeof b !== 'object') continue;
      const o = {};
      if (num(b.race) > 0) o.race = b.race;
      if (num(b.trial) > 0) o.trial = b.trial;
      if (Number.isInteger(b.medal) && b.medal >= 0 && b.medal < MEDALS.length) o.medal = b.medal;
      if (Array.isArray(b.medals) && b.medals.length === MEDALS.length && b.medals.every((t) => num(t) > 0)) o.medals = b.medals.slice();
      if (o.race || o.trial) p.bests[key] = o;
    }
  }
  if (Array.isArray(raw.seasons)) {
    p.seasons = raw.seasons.filter((s) => s && typeof s === 'object' && num(s.place) >= 1)
      .map((s) => ({ place: s.place, points: num(s.points), wins: num(s.wins), car: String(s.car || ''), difficulty: num(s.difficulty, 0.62) })).slice(-20);
  }
  return p;
}
const loadProfile = () => sanitizeProfile(loadJSON(PROFILE_KEY));
const saveProfile = (p) => saveJSON(PROFILE_KEY, p);

const bestKey = (circuit, car) => circuit + '|' + car;
const bestOf = (p, circuit, car) => p.bests[bestKey(circuit, car)] || null;

// The licence a card's experience has reached: { index, name, next (the grade above, or null), progress 0..1 toward it }.
function gradeOf(xp) {
  let i = 0;
  while (i + 1 < GRADES.length && xp >= GRADES[i + 1][1]) i++;
  const next = GRADES[i + 1] || null;
  return { index: i, name: GRADES[i][0], next: next ? next[0] : null, toNext: next ? next[1] - xp : 0,
    progress: next ? clamp((xp - GRADES[i][1]) / (next[1] - GRADES[i][1]), 0, 1) : 1 };
}

// How even a driver's laps were: the standard deviation (s) of the flying laps (the first, from the start, is left
// out). null with fewer than two of them.
function consistency(lapTimes) {
  const laps = (lapTimes || []).slice(1).filter((t) => t > 0);
  if (laps.length < 2) return null;
  const mean = laps.reduce((a, b) => a + b, 0) / laps.length;
  return Math.sqrt(laps.reduce((a, t) => a + (t - mean) * (t - mean), 0) / laps.length);
}

// One finished session, summed up. r: { mode ('race' | 'season' | 'trial'), circuit, car, place, cars, grid (the
// place started from), laps (completed), lapTimes, bestLap, fastest (the race's fastest lap was this driver's),
// putBacks (resets to the track, the track limits' included), penalty (s), dsq, contacts, overtakes, distance (m),
// time (s), difficulty 0..1, medal (a time trial's: index into MEDALS, or -1), medals (its medal times), pole (the
// race was started from a pole the driver qualified for) }.
// A race pays for the place (more against a full grid and a harder field), the distance, a clean drive (no put-back,
// no penalty), the fastest lap and a pole qualified for; a time trial pays for its distance (its medals are paid in
// applyReport, once each).
function raceReport(r) {
  const trial = r.mode === 'trial', cars = Math.max(1, r.cars | 0), place = clamp(r.place | 0, 1, cars);
  const clean = !r.dsq && !(r.putBacks > 0) && !(r.penalty > 0) && r.laps > 0;
  const xp = { place: 0, distance: Math.round(num(r.distance) / 1000 * XP.perKm), clean: 0, fastest: 0, pole: 0, medal: 0, total: 0 };
  if (!trial && !r.dsq && cars > 1) {
    const hard = 0.5 + 1.5 * clamp((num(r.difficulty, 0.62) - DIFFICULTY[0]) / (DIFFICULTY[1] - DIFFICULTY[0]), 0, 1);
    xp.place = Math.round(XP.place * (cars - place) / (cars - 1) * hard * Math.min(1, (cars - 1) / 11));
    if (r.fastest) xp.fastest = XP.fastest;
    if (clean) xp.clean = XP.clean;
    if (r.pole) xp.pole = XP.pole;
  }
  if (r.dsq) xp.distance = 0;
  xp.total = xp.place + xp.distance + xp.clean + xp.fastest + xp.pole;
  return { mode: r.mode || 'race', circuit: r.circuit, car: r.car, place, cars, grid: r.grid || place, gained: trial ? 0 : (r.grid || place) - place,
    laps: r.laps | 0, bestLap: num(r.bestLap), fastest: !!r.fastest && !trial, clean, dsq: !!r.dsq, contacts: r.contacts | 0, overtakes: r.overtakes | 0,
    putBacks: r.putBacks | 0, consistency: consistency(r.lapTimes), distance: num(r.distance), time: num(r.time), medal: trial ? r.medal ?? -1 : -1,
    medals: trial && r.medals ? r.medals : null, counted: r.counted !== false, pole: xp.pole > 0, xp };
}

// Folds a report into the card (in place). Returns what changed: { xp (earned, a new medal's included), grade
// (after), promoted (a licence grade gained), newBest (the best lap for this circuit and car fell), newMedal }.
function applyReport(p, rep) {
  const before = gradeOf(p.xp), trial = rep.mode === 'trial';
  if (trial) p.trials++; else { p.starts++; if (!rep.dsq) { if (rep.place === 1 && rep.cars > 1) p.wins++; if (rep.place <= 3 && rep.cars > 3) p.podiums++; } if (rep.clean) p.clean++; if (rep.pole) p.poles++; }
  p.laps += rep.laps; p.distance += rep.distance; p.time += rep.time;
  let newBest = false, newMedal = false;
  // (a time trial lap that was rewound is not on record: its report comes with no medal and counted is false)
  if (rep.bestLap > 0 && !rep.dsq && rep.circuit && rep.car && rep.counted !== false) {
    const key = bestKey(rep.circuit, rep.car), b = p.bests[key] || (p.bests[key] = {}), k = trial ? 'trial' : 'race';
    if (!b[k] || rep.bestLap < b[k]) { b[k] = rep.bestLap; newBest = true; }
    if (rep.medals) b.medals = rep.medals.slice();
    if (trial && rep.medal > (b.medal ?? -1)) {
      for (let m = (b.medal ?? -1) + 1; m <= rep.medal; m++) rep.xp.medal += MEDALS[m][1];
      b.medal = rep.medal; newMedal = true;
    }
  }
  rep.xp.total = rep.xp.place + rep.xp.distance + rep.xp.clean + rep.xp.fastest + rep.xp.pole + rep.xp.medal;
  p.xp += rep.xp.total;
  const grade = gradeOf(p.xp);
  return { xp: rep.xp.total, grade, promoted: grade.index > before.index, newBest, newMedal };
}

export { GRADES, MEDALS, newProfile, sanitizeProfile, loadProfile, saveProfile, bestOf, gradeOf, consistency, raceReport, applyReport };
