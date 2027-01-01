// The Long Day runs six rounds in time order. One seed fixes driver pace
// across rounds. Daily form and qualifying set the grid. A missing player
// lap starts last. Only classified finishers score, with a fastest-lap point
// for a top-ten finisher. Store results and the next grid, derive both
// standings tables from results. Last Light ends on the leader's final lap.
import { clamp, mulberry32 } from '../core/math.js';
import { loadJSON, saveJSON } from '../core/store.js';
import { TEAMS, DRIVERS } from './teams.js';

const SEASON_KEY = 'alpenglow.season.v1';
const POINTS = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1];
const FASTEST_LAP_POINT = 1;
const LAST_LIGHT = 600;          // s: a Last Light race's length, as long as its dusk lasts
const MIN_CARS = 8;
// (duration: a timed race, s; otherwise the circuit's own number of laps)
const CALENDAR = [
  { name: 'First Light', circuit: 'arvenne', timeOfDay: 'morning', weather: 'clear' },
  { name: 'High Sun', circuit: 'spa', timeOfDay: 'noon', weather: 'changeable' },
  { name: 'Long Shadows', circuit: 'nordschleife', timeOfDay: 'afternoon', weather: 'drying' },
  { name: 'Golden Hour', circuit: 'sarthe', timeOfDay: 'golden', weather: 'clear' },
  { name: 'Last Light', circuit: 'arvenne', timeOfDay: 'dusk', weather: 'clear', duration: LAST_LIGHT },
  { name: 'Full Moon', circuit: 'nurburgring24h', timeOfDay: 'night', weather: 'clear' },
];

const newSeason = ({ car, difficulty = 0.62, cars = 20, seed = (Math.random() * 0x7fffffff) | 0 }) =>
  ({ v: 1, seed: seed >>> 0, car, difficulty, cars: clamp(Math.round(cars), MIN_CARS, DRIVERS.length), rounds: [] });

// The saved season, or null. (A round saved before cars could go unclassified has no nc.)
function loadSeason() {
  const s = loadJSON(SEASON_KEY);
  s?.rounds.forEach((r) => { r.nc ??= []; });
  return s;
}
const saveSeason = (s) => saveJSON(SEASON_KEY, s);
const clearSeason = () => saveJSON(SEASON_KEY, null);

const seasonOver = (s) => s.rounds.length >= CALENDAR.length;
// a driver who scores nothing in a round: disqualified, or not classified (nc)
const scoreless = (round, id) => round.dsq.includes(id) || round.nc.includes(id);

// The next round to race: its place in the calendar, the race's seed, the rivals in the order of their pace on the
// day (driver ids, quickest first: what qualifying works their laps out from) and the grid (driver ids, pole first)
// with the player (id 0) in their slot: the grid they qualified for (qualified: true), or the rivals' order with the
// player last. null once the season is over.
function nextRound(s) {
  const index = s.rounds.length;
  if (index >= CALENDAR.length) return null;
  const n = s.cars, pace = mulberry32(s.seed), form = mulberry32((s.seed ^ Math.imul(index + 1, 0x9e3779b1)) >>> 0);
  const score = Array.from({ length: n }, () => pace() + 0.3 * (form() - 0.5));
  const rivals = score.map((_, id) => id).slice(1).sort((a, b) => score[b] - score[a]);
  const qualified = s.grid?.index === index;
  const order = qualified ? s.grid.order.slice() : [...rivals, 0];
  return { index, ...CALENDAR[index], seed: (s.seed + Math.imul(index + 1, 7919)) >>> 0, rivals, order, playerSlot: order.indexOf(0), qualified };
}
// Enters a qualifying session's grid (driver ids, pole first) for the round to come (in place).
function setGrid(s, order) { s.grid = { index: s.rounds.length, order: order.slice() }; }

// The points a round paid: Map of driver id to points.
function roundPoints(round) {
  const pts = new Map();
  let k = 0;
  for (const id of round.order) {
    if (scoreless(round, id)) { pts.set(id, 0); continue; }
    pts.set(id, (POINTS[k] || 0) + (id === round.fl && k < POINTS.length ? FASTEST_LAP_POINT : 0));
    k++;
  }
  return pts;
}

// Enters a finished race as the season's next round (in place). classification: the race's (game.results()), each
// row { id (driver), place, dsq, nc (not classified), bestLap }. Returns the round's summary for the player: { index,
// name, place, points, fastest, over }.
function recordRound(s, classification) {
  const index = s.rounds.length;
  const rows = classification.slice().sort((a, b) => a.place - b.place);
  const dsq = rows.filter((r) => r.dsq).map((r) => r.id), nc = rows.filter((r) => r.nc && !r.dsq).map((r) => r.id);
  // (the fastest lap's point goes to a classified top-ten finisher only)
  let fl = -1, best = Infinity, k = 0;
  for (const r of rows) {
    if (r.dsq || r.nc) continue;
    if (k++ < POINTS.length && r.bestLap > 0 && r.bestLap < best) { best = r.bestLap; fl = r.id; }
  }
  const round = { order: rows.map((r) => r.id), dsq, nc, fl };
  s.rounds.push(round);
  delete s.grid;
  return { index, name: CALENDAR[index].name, place: round.order.indexOf(0) + 1, points: roundPoints(round).get(0), fastest: fl === 0, over: seasonOver(s) };
}

// The tables after the rounds raced so far: drivers [{ id, name, team (index), points, wins, results (places,
// one per round; 0: disqualified or not classified), place }] and teams [{ team, name, points, place }], leaders
// first. Ties go to the driver with more wins, then more seconds, and so on down the places (countback).
function standings(s) {
  const n = s.cars, drivers = [];
  for (let id = 0; id < n; id++) drivers.push({ id, name: DRIVERS[id][1], team: id >> 1, points: 0, wins: 0, results: [], isPlayer: id === 0 });
  for (const round of s.rounds) {
    const pts = roundPoints(round);
    let place = 0;
    for (const id of round.order) {
      const d = drivers[id], out = scoreless(round, id);
      if (!out) place++;
      d.points += pts.get(id); d.results.push(out ? 0 : place);
      if (!out && place === 1) d.wins++;
    }
  }
  const count = (d, place) => d.results.reduce((a, r) => a + (r === place ? 1 : 0), 0);
  drivers.sort((a, b) => {
    if (a.points !== b.points) return b.points - a.points;
    for (let place = 1; place <= n; place++) { const c = count(b, place) - count(a, place); if (c) return c; }
    return a.id - b.id;
  });
  drivers.forEach((d, i) => { d.place = i + 1; });
  const teams = TEAMS.slice(0, (n + 1) >> 1).map((t, team) => ({ team, name: t.name, points: 0 }));
  for (const d of drivers) teams[d.team].points += d.points;
  teams.sort((a, b) => b.points - a.points || a.team - b.team);
  teams.forEach((t, i) => { t.place = i + 1; });
  return { drivers, teams };
}

// A finished season for the driver's card: { place, points, wins, car, difficulty }.
function seasonSummary(s) {
  const me = standings(s).drivers.find((d) => d.isPlayer);
  return { place: me.place, points: me.points, wins: me.wins, car: s.car, difficulty: s.difficulty };
}

export { POINTS, LAST_LIGHT, CALENDAR, newSeason, loadSeason, saveSeason, clearSeason, seasonOver, nextRound, setGrid, roundPoints, recordRound, standings, seasonSummary };
