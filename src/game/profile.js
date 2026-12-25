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

const newProfile = () => ({ v: 1, xp: 0, starts: 0, wins: 0, podiums: 0, poles: 0, clean: 0, laps: 0, distance: 0, time: 0, trials: 0, bests: {}, seasons: [] });

// (a card saved before a field was kept starts it at its default)
const loadProfile = () => ({ ...newProfile(), ...loadJSON(PROFILE_KEY) });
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
  const laps = lapTimes.slice(1).filter((t) => t > 0);
  if (laps.length < 2) return null;
  const mean = laps.reduce((a, b) => a + b, 0) / laps.length;
  return Math.sqrt(laps.reduce((a, t) => a + (t - mean) * (t - mean), 0) / laps.length);
}

// One finished session, summed up. r: { mode ('race' | 'season' | 'trial'), circuit, car, place, cars, grid (the
// place started from), laps (completed), lapTimes, bestLap, fastest (the race's fastest lap was this driver's),
// putBacks (resets to the track, the track limits' included), penalty (s), dsq, distance (m),
// time (s), difficulty 0..1, medal (a time trial's: index into MEDALS, or -1), medals (its medal times), pole (the
// race was started from a pole the driver qualified for) }.
// A race pays for the place (more against a full grid and a harder field), the distance, a clean drive (no put-back,
// no penalty), the fastest lap and a pole qualified for; a time trial pays for its distance (its medals are paid in
// applyReport, once each).
function raceReport(r) {
  const { mode, circuit, car, place, cars, grid, laps, bestLap, dsq, distance, time, counted } = r, trial = mode === 'trial', race = !trial && !dsq && cars > 1;
  const clean = !dsq && !r.putBacks && !r.penalty && laps > 0, pole = race && !!r.pole;
  const hard = 0.5 + 1.5 * clamp((r.difficulty - DIFFICULTY[0]) / (DIFFICULTY[1] - DIFFICULTY[0]), 0, 1);
  const xp = {
    place: race ? Math.round(XP.place * (cars - place) / (cars - 1) * hard * Math.min(1, (cars - 1) / 11)) : 0,
    distance: dsq ? 0 : Math.round(distance / 1000 * XP.perKm), clean: race && clean ? XP.clean : 0, fastest: race && r.fastest ? XP.fastest : 0, pole: pole ? XP.pole : 0,
  };
  return { mode, circuit, car, place, cars, grid, gained: grid - place, laps, bestLap, clean, dsq, consistency: consistency(r.lapTimes), distance, time,
    medal: r.medal, medals: r.medals, counted, pole, xp };
}

// Folds a report into the card (in place). Returns what changed: { xp (earned, a new medal's included), grade
// (after), promoted (a licence grade gained), newBest (the best lap for this circuit and car fell), newMedal }.
function applyReport(p, rep) {
  const before = gradeOf(p.xp), trial = rep.mode === 'trial', key = bestKey(rep.circuit, rep.car), xp = { ...rep.xp, medal: 0 };
  if (trial) p.trials++;
  else {
    p.starts++; p.clean += rep.clean; p.poles += rep.pole;
    p.wins += !rep.dsq && rep.place === 1 && rep.cars > 1; p.podiums += !rep.dsq && rep.place <= 3 && rep.cars > 3;
  }
  p.laps += rep.laps; p.distance += rep.distance; p.time += rep.time;
  let newBest = false, newMedal = false;
  // (a time trial lap that was rewound is not on record)
  if (rep.bestLap > 0 && !rep.dsq && rep.counted !== false) {
    const b = p.bests[key] ??= {}, k = trial ? 'trial' : 'race', had = b.medal ?? -1;
    if (!b[k] || rep.bestLap < b[k]) { b[k] = rep.bestLap; newBest = true; }
    if (trial) b.medals = rep.medals;
    if (trial && rep.medal > had) {
      for (let m = had + 1; m <= rep.medal; m++) xp.medal += MEDALS[m][1];
      b.medal = rep.medal; newMedal = true;
    }
  }
  const earned = Object.values(xp).reduce((a, x) => a + x, 0);
  p.xp += earned;
  const grade = gradeOf(p.xp);
  return { xp: earned, grade, promoted: grade.index > before.index, newBest, newMedal };
}

export { GRADES, MEDALS, newProfile, loadProfile, saveProfile, bestOf, gradeOf, consistency, raceReport, applyReport };
