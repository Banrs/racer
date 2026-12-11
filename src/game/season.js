// The Long Day: a season raced through one day's light. Six rounds over the five circuits, each later in the day
// than the last: the morning sun over the home valley, midday showers at Spa, the Nordschleife in the afternoon, golden
// hour on the Sarthe, a timed race into the dusk back at home (Last Light: when the time is up, the leader's lap is
// the last) and the 24-hour circuit under the moon.
//
// The same twenty drivers race every round. Each has a pace for the season (drawn from its seed); a round's order
// of the rivals is that pace with a little of the day's form mixed in, quickest first. Qualifying turns it into the
// grid: one flying lap each, the player's driven and the rivals' worked out from that order (game/qualifying.js),
// and the grid is the laps, quickest first. A race ranks its rivals by the grid (the nearer the front, the quicker
// the driver: sim/race.js). A player who sets no lap starts last. Points go to the first ten, and one more to
// whoever of them set the fastest lap; a driver disqualified, or not classified (still running when the session
// closed), scores nothing. Drivers' and teams' tables are worked out from the rounds' finishing orders: a saved season
// holds those, and the grid qualified for the round to come.
//
// Plain data and pure functions; only loadSeason / saveSeason / clearSeason touch storage.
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

// A whole field in some order: every driver id of n cars, once.
const wholeField = (order, n) => Array.isArray(order) && order.length === n && new Set(order).size === n && order.every((id) => Number.isInteger(id) && id >= 0 && id < n);

// A saved season as far as it can be trusted: null unless every round is a whole finishing order of its field. A
// qualified grid is kept only if it is a whole field and for the round to come.
function sanitizeSeason(s) {
  if (!s || typeof s !== 'object' || s.v !== 1 || typeof s.car !== 'string' || !Array.isArray(s.rounds) || s.rounds.length > CALENDAR.length) return null;
  const n = Math.round(s.cars);
  if (!(n >= MIN_CARS && n <= DRIVERS.length) || !(s.seed >= 0) || !(s.difficulty > 0 && s.difficulty <= 1)) return null;
  const whole = (r) => r && wholeField(r.order, n)
    && Array.isArray(r.dsq) && r.dsq.every((id) => r.order.includes(id)) && (r.fl === -1 || r.order.includes(r.fl))
    && (r.nc === undefined || (Array.isArray(r.nc) && r.nc.every((id) => r.order.includes(id))));
  if (!s.rounds.every(whole)) return null;
  const out = { v: 1, seed: s.seed >>> 0, car: s.car, difficulty: s.difficulty, cars: n, rounds: s.rounds.map((r) => ({ order: r.order.slice(), dsq: r.dsq.slice(), nc: (r.nc || []).slice(), fl: r.fl })) };
  if (s.grid && s.grid.index === out.rounds.length && wholeField(s.grid.order, n)) out.grid = { index: s.grid.index, order: s.grid.order.slice() };
  return out;
}
const loadSeason = () => sanitizeSeason(loadJSON(SEASON_KEY));
const saveSeason = (s) => saveJSON(SEASON_KEY, s);
const clearSeason = () => saveJSON(SEASON_KEY, null);

const seasonOver = (s) => s.rounds.length >= CALENDAR.length;
// a driver who scores nothing in a round: disqualified, or not classified (nc; a round saved before it has none)
const scoreless = (round, id) => round.dsq.includes(id) || !!round.nc?.includes(id);
const playerPlace = (round) => round.order.indexOf(0) + 1;

// The next round to race: its place in the calendar, the race's seed, the rivals in the order of their pace on the
// day (driver ids, quickest first: what qualifying works their laps out from) and the grid (driver ids, pole first)
// with the player (id 0) in their slot: the grid they qualified for (qualified: true), or the rivals' order with the
// player last. null once the season is over.
function nextRound(s) {
  const index = s.rounds.length;
  if (index >= CALENDAR.length) return null;
  const n = s.cars, pace = mulberry32(s.seed), form = mulberry32((s.seed ^ Math.imul(index + 1, 0x9e3779b1)) >>> 0);
  const score = [];
  for (let id = 0; id < n; id++) { const p = pace(); score[id] = p + 0.3 * (form() - 0.5); }
  const rivals = [];
  for (let id = 1; id < n; id++) rivals.push(id);
  rivals.sort((a, b) => score[b] - score[a]);
  const qualified = s.grid?.index === index && wholeField(s.grid.order, n);
  const order = qualified ? s.grid.order.slice() : [...rivals, 0];
  return { index, ...CALENDAR[index], seed: (s.seed + Math.imul(index + 1, 7919)) >>> 0, rivals, order, playerSlot: order.indexOf(0), qualified };
}
// Enters a qualifying session's grid (driver ids, pole first) for the round to come (in place). False, and nothing
// changes, unless it is a whole field and the season has a round left.
function setGrid(s, order) {
  if (seasonOver(s) || !wholeField(order, s.cars)) return false;
  s.grid = { index: s.rounds.length, order: order.slice() };
  return true;
}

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
  if (index >= CALENDAR.length) return null;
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
  return { index, name: CALENDAR[index].name, place: playerPlace(round), points: roundPoints(round).get(0) || 0, fastest: fl === 0, over: seasonOver(s) };
}

// The tables after the rounds raced so far: drivers [{ id, code, name, team (index), points, wins, results (places,
// one per round; 0: disqualified or not classified), place }] and teams [{ team, name, color, points, place }], leaders first. Ties go
// to the driver with more wins, then more seconds, and so on down the places (countback).
function standings(s) {
  const n = s.cars, drivers = [];
  for (let id = 0; id < n; id++) drivers.push({ id, code: DRIVERS[id][0], name: DRIVERS[id][1], team: id >> 1, points: 0, wins: 0, results: [], isPlayer: id === 0 });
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
  const teams = TEAMS.slice(0, (n + 1) >> 1).map((t, team) => ({ team, name: t.name, color: t.primary, points: 0 }));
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

export { POINTS, LAST_LIGHT, CALENDAR, newSeason, sanitizeSeason, loadSeason, saveSeason, clearSeason, seasonOver, nextRound, setGrid, roundPoints, recordRound, standings, seasonSummary };
