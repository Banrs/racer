// The career side of the menus: the season (The Long Day: game/season.js) with its qualifying (game/qualifying.js) and
// its rivals (game/rivals.js), the time trial with its medals (game/trial.js) and the driver's card
// (game/profile.js), and what a finished session adds to the results screen.
// The rules live in those modules; this file only reads them and draws. A page's rows come first and its card or
// table after them, so the page opens on its top and the rest scrolls (ui/menu.js move).
import { TIME_OF_DAY } from '../core/sun.js';
import { CALENDAR, loadSeason, saveSeason, clearSeason, newSeason, seasonOver, nextRound, standings, roundPoints } from '../game/season.js';
import { GRADES, MEDALS, loadProfile, bestOf, gradeOf } from '../game/profile.js';
import { TEAMS, DRIVERS } from '../game/teams.js';
import { rivalOf } from '../game/rivals.js';
import { assistsOf, circuitOf, conditionsText, lapsText, minutesText, MENU_CARS, el, addStat, fmtLap, fmtClock, ordinal } from './settings.js';

const roundLength = (r) => (r.duration ? minutesText(r.duration) : lapsText(circuitOf(r.circuit).laps));
const roundLine = (r) => circuitOf(r.circuit).name + ' · ' + roundLength(r) + ' · ' + conditionsText(r.timeOfDay, r.weather);
const carName = (id) => MENU_CARS.find((c) => c.id === id)?.name || 'Your car';
const km = (m) => (m >= 100000 ? Math.round(m / 1000) : (m / 1000).toFixed(1)) + ' km';
const card = (...kids) => { const n = el('div', 'ag-card'); n.append(...kids); return n; };
// one table row: a place or mark, a name, a figure
const line = (a, b, c, cls) => { const n = el('div', 'tb' + (cls ? ' ' + cls : '')); n.append(el('span', '', a), el('span', '', b), el('span', '', c)); return n; };

// ctx: { settings, setSetting, call, menu (the title menu), back (its Back row) }
function createCareer({ settings, setSetting, call, menu, back }) {
  const me = (s) => standings(s).drivers.find((d) => d.isPlayer);
  const launch = (o) => call('onStart', Object.assign({ assists: assistsOf(settings), settings: Object.assign({}, settings) }, o));

  // ---- the season
  function raceRound() {
    const s = loadSeason(), r = s && nextRound(s);
    if (!r) return;
    if (r.circuit !== settings.circuit) setSetting('circuit', r.circuit);       // (its world loads; the race starts when it is up)
    launch({ season: { index: r.index, name: r.name, rounds: CALENDAR.length, qualified: r.qualified }, car: s.car, difficulty: s.difficulty, cars: s.cars, playerSlot: r.playerSlot, grid: r.playerSlot + 1,
      order: r.order, seed: r.seed, weather: r.weather, timeOfDay: r.timeOfDay, duration: r.duration, field: 'same' });
  }
  // the round's qualifying: one flying lap alone, in the dry, in the round's light
  function qualify() {
    const s = loadSeason(), r = s && nextRound(s);
    if (!r) return;
    if (r.circuit !== settings.circuit) setSetting('circuit', r.circuit);
    launch({ season: { index: r.index, name: r.name, rounds: CALENDAR.length }, hotlap: true, qualify: { rivals: r.rivals }, car: s.car, difficulty: s.difficulty, seed: r.seed, weather: 'clear', timeOfDay: r.timeOfDay });
  }
  function begin() {
    saveSeason(newSeason({ car: settings.car, difficulty: settings.difficulty, cars: settings.gridSize }));
    qualify();
  }
  // the field's drivers and how each of them races
  function rivals(n) {
    const c = card(el('p', '', 'Every rival has a way of racing that stays theirs all season. Your engineer has a word about each when they are near.'));
    for (let id = 1; id < n; id++) {
      const r = rivalOf(id);
      c.append(line(String(TEAMS[id >> 1].numbers[id & 1]), DRIVERS[id][1] + ' · ' + TEAMS[id >> 1].name, r.style), el('p', '', r.about));
    }
    return c;
  }
  function calendar(s) {
    const n = card(), done = s ? s.rounds.length : 0;
    CALENDAR.forEach((r, i) => {
      const raced = s && s.rounds[i], place = raced ? raced.order.indexOf(0) + 1 : 0;
      const result = raced ? (raced.dsq.includes(0) ? 'DSQ' : raced.nc.includes(0) ? 'NC' : 'P' + place + ' · ' + roundPoints(raced).get(0) + ' pts') : i === done && s ? 'Next' : TIME_OF_DAY[r.timeOfDay].label;
      n.append(line(String(i + 1), r.name + ' · ' + circuitOf(r.circuit).shortName, result, i === done && s ? 'me' : raced ? '' : 'dim'));
    });
    return n;
  }
  function table(s) {
    const st = standings(s), n = card(el('h3', '', 'Drivers'));
    for (const d of st.drivers) n.append(line(String(d.place), d.name + (d.isPlayer ? '' : ' · ' + st.teams.find((t) => t.team === d.team).name), d.points + ' pts', d.isPlayer ? 'me' : ''));
    n.append(el('h3', '', 'Teams'));
    for (const t of st.teams) n.append(line(String(t.place), t.name, t.points + ' pts', t.team === 0 ? 'me' : ''));
    return n;
  }
  const seasonPage = { title: 'The Long Day', get items() {
    const s = loadSeason();
    if (!s) {
      return [
        { node: () => card(el('p', '', 'A season raced through one day’s light: six rounds on five circuits, from the morning sun over Val d’Arvenne to the 24-hour circuit under a full moon. One flying lap before each round sets your place on the grid. Points for the first ten, one more for the fastest lap.')) },
        { label: 'Start season', primary: true, run: begin, hint: 'Round 1 opens with qualifying: ' + roundLine(CALENDAR[0]) + '. Your car and the rivals’ pace are set for the whole season.' },
        { key: 'car' }, { key: 'difficulty' }, { key: 'gridSize', hint: 'How many cars race the season (at least 8).' },
        { label: 'Rivals', page: 'rivals', hint: 'The drivers you race, and how each of them drives.' },
        back, { node: () => calendar(null) },
      ];
    }
    const d = me(s), stand = () => 'P' + d.place + ' · ' + d.points + ' pts';
    if (seasonOver(s)) {
      return [
        { node: () => card(el('p', '', (d.place === 1 ? 'Champion of the Long Day' : 'The Long Day is run: ' + ordinal(d.place) + ' in the championship') + ', ' + d.points + ' points, ' + d.wins + (d.wins === 1 ? ' win' : ' wins') + ' in the ' + carName(s.car) + '.')) },
        { label: 'Standings', page: 'standings', detail: stand, hint: 'The final drivers’ and teams’ tables.' },
        { label: 'New season', run: () => { clearSeason(); menu.show(menu.page, 0); }, hint: 'Put this season away and set up the next.' },
        back, { node: () => calendar(s) },
      ];
    }
    const r = nextRound(s), n = r.index + 1;
    const quali = { label: r.qualified ? 'Qualify again' : 'Qualify for round ' + n, primary: !r.qualified, run: qualify,
      hint: (r.qualified ? 'Run the lap again: the new one replaces the lap you have, quicker or not.' : 'One flying lap alone at ' + circuitOf(r.circuit).name + ', in the dry, against the rivals’ laps. It sets your place on the grid.') + ' No rewinds.' };
    const race = { label: 'Race round ' + n, primary: r.qualified, run: raceRound,
      hint: r.name + ': ' + roundLine(r) + '. ' + (r.qualified ? 'You qualified P' + (r.playerSlot + 1) + ' of ' + s.cars : 'With no lap set you start last, P' + s.cars + ' of ' + s.cars) + ' in the ' + carName(s.car) + '.' };
    return [
      ...(r.qualified ? [race, quali] : [quali, race]),
      { label: 'Rivals', page: 'rivals', hint: 'The drivers you race, and how each of them drives.' },
      { label: 'Standings', page: 'standings', detail: stand, hint: 'The drivers’ and teams’ tables after ' + lapsText(s.rounds.length).replace('lap', 'round') + '.' },
      { label: 'Abandon season', page: 'seasonEnd', hint: 'Give this season up to start another.' },
      back, { node: () => calendar(s) },
    ];
  } };
  const rivalsPage = { title: 'Rivals', get items() { const s = loadSeason(); return [back, { node: () => rivals(s ? s.cars : Math.max(8, settings.gridSize)) }]; } };
  const standingsPage = { title: 'Standings', get items() { const s = loadSeason(); return [back, ...(s ? [{ node: () => table(s) }] : [])]; } };
  const seasonEndPage = { title: 'Abandon season', items: [
    { node: () => card(el('p', '', 'The season’s results are lost. Your driver’s card keeps what you earned.')) },
    { label: 'Abandon season', run: () => { clearSeason(); menu.back(); }, hint: 'This cannot be undone.' }, back,
  ] };

  // ---- the time trial
  const trialRecord = () => {
    const b = bestOf(loadProfile(), settings.circuit, settings.car), n = card();
    if (!b?.trial) n.append(el('p', '', 'No lap on record here in this car. The medal times show once you have set one.'));
    else {
      n.append(el('p', '', 'Your best: '), el('h3', '', 'Medals'));
      n.firstChild.append(el('b', '', fmtLap(b.trial)), b.medal >= 0 ? ' · ' + MEDALS[b.medal][0] + ' medal' : '');
      if (b.medals) for (let m = MEDALS.length - 1; m >= 0; m--) n.append(line(b.medal >= m ? '✓' : '', MEDALS[m][0], fmtLap(b.medals[m]), b.medal >= m ? 'me' : ''));
    }
    return n;
  };
  const trialPage = { title: 'Time trial', get items() { return [
    { label: 'Start time trial', primary: true, run: () => launch({ hotlap: true, car: settings.car, weather: 'clear', timeOfDay: settings.timeOfDay }),
      hint: 'A flying lap alone on ' + circuitOf(settings.circuit).name + ', in the dry. The medals are the rivals’ own pace, Rookie to Legend. Hold F to rewind a mistake: a rewound lap does not go on record.' },
    { key: 'car' },
    { label: 'Circuit', page: 'circuits', detail: () => circuitOf(settings.circuit).shortName, hint: 'Choose the circuit.' },
    { key: 'timeOfDay' },
    back, { node: trialRecord },
  ]; } };

  // ---- the driver's card
  const driverCard = () => {
    const p = loadProfile(), g = gradeOf(p.xp), n = card();
    const bar = el('div', 'bar'), fill = el('i'); fill.style.width = Math.round(g.progress * 100) + '%'; bar.append(fill);
    n.append(el('p', '', 'Licence: '), bar);
    n.firstChild.append(el('b', '', g.name), ' · ' + Math.round(p.xp) + ' XP' + (g.next ? ' · ' + Math.round(g.toNext) + ' to ' + g.next : ''));
    const grid = el('div', 'gr');
    for (const [k, v] of [['Starts', p.starts], ['Wins', p.wins], ['Podiums', p.podiums], ['Poles', p.poles], ['Clean races', p.clean], ['Laps', p.laps], ['Distance', km(p.distance)], ['On track', fmtClock(p.time)]]) addStat(grid, k, String(v));
    n.append(grid);
    if (p.seasons.length) {
      n.append(el('h3', '', 'Seasons'));
      for (const s of p.seasons.slice(-5).reverse()) n.append(line('P' + s.place, carName(s.car), s.points + ' pts · ' + s.wins + (s.wins === 1 ? ' win' : ' wins'), s.place === 1 ? 'me' : ''));
    }
    const bests = Object.entries(p.bests).map(([key, b]) => [key.split('|'), b]).filter(([[c]]) => circuitOf(c).id === c);
    if (bests.length) {
      n.append(el('h3', '', 'Best laps'));
      for (const [[c, car], b] of bests.slice(-8)) n.append(line(b.medal >= 0 ? MEDALS[b.medal][0][0] : '', circuitOf(c).shortName + ' · ' + carName(car), fmtLap(Math.min(b.trial || Infinity, b.race || Infinity))));
    }
    n.append(el('h3', '', 'The licence'), el('p', '', GRADES.map((x) => x[0]).join(' → ') + '. Earned by racing: more for a place gained against a full, hard field, a clean race, the fastest lap, a medal.'));
    return n;
  };
  const driverPage = { title: 'Driver', get items() { return [back, { node: driverCard }]; } };

  // the rows the title menu's first page gains
  const mainRows = [
    { label: 'Season', page: 'season', detail: () => { const s = loadSeason(); return !s ? 'The Long Day' : seasonOver(s) ? 'Complete · P' + me(s).place : 'Round ' + (s.rounds.length + 1) + ' of ' + CALENDAR.length; }, hint: 'The Long Day: six rounds from the morning sun to a full moon, for the drivers’ and teams’ titles.' },
    { label: 'Time trial', page: 'trial', hint: 'A flying lap alone against the medal times and your own best.' },
    { label: 'Driver', page: 'driver', detail: () => gradeOf(loadProfile().xp).name + ' licence', hint: 'Your licence, statistics and best laps.' },
  ];

  // What a finished session adds to the results screen. r: game.results() with what main.js entered it as
  // (game/record.js): season (the round's summary and the player's championship place: standing), report and card
  // (game/profile.js), or pending while the classification is not final and nothing is entered yet. Returns its
  // figures for the stats ([label, value, class, unit]), the note under them and the heading to show in place of the
  // place's own ('' for none), for settings.js resultsView.
  function results(r) {
    const stats = [], lines = [], rep = r.report, c = r.card, t = r.trial, s = r.season, q = r.qualifying;
    if (q) {
      // qualifying: the lap, pole (or, from pole, the margin over second) and the place on the grid
      const second = r.classification?.[1];
      stats.push(['Lap', q.lap > 0 ? fmtLap(q.lap) : 'No time', q.place === 1 && q.lap > 0 ? 'best' : '']);
      if (q.place === 1 && second?.time > 0) stats.push(['Margin', (second.time - q.lap).toFixed(3), '', second.code]);
      else if (q.pole > 0) stats.push(['Pole', fmtLap(q.pole), '', q.poleCode]);
      stats.push(['Grid', 'P' + q.place, 'me']);
      lines.push(q.lap > 0 ? 'You start P' + q.place + ' of ' + q.cars : 'No lap set: you start last');
      if (t && t.newBest) lines.push('New best lap');
      if (t && t.medal >= 0 && c?.newMedal) lines.push(MEDALS[t.medal][0] + ' medal');
    } else if (t) {
      const next = t.medals[t.medal + 1];
      stats.push(['Lap', fmtLap(r.bestLap), t.newBest ? 'best' : '']);
      stats.push(['Your best', fmtLap(t.best)]);
      stats.push([next ? MEDALS[t.medal + 1][0] : 'Medal', next ? fmtLap(next) : MEDALS[t.medal][0]]);
      lines.push(t.flashbacks ? 'Rewound lap: not on record' : t.newBest ? 'New best lap' : 'Your best stands');
    }
    if (s) {
      stats.push(['Points', '+' + s.points]);
      stats.push(['Championship', 'P' + s.standing, s.standing === 1 ? 'me' : '']);
      lines.push('Round ' + (s.index + 1) + ' of ' + CALENDAR.length + ', ' + s.name + (s.over ? (s.standing === 1 ? ': champion of the Long Day' : ': the season is run') : ''));
    }
    if (rep && c) {
      if (!t && rep.cars > 1 && !rep.dsq) lines.push(rep.gained > 0 ? 'Up ' + rep.gained + (rep.gained === 1 ? ' place' : ' places') + ' from P' + rep.grid : rep.gained < 0 ? 'Started P' + rep.grid : 'Held P' + rep.grid);
      if (rep.pole) lines.push('From pole');
      if (rep.clean && !t) lines.push('Clean race');
      if (rep.consistency != null) lines.push('Laps within ' + rep.consistency.toFixed(2) + ' s');
      if (c.newBest && !t) lines.push('Best race lap here in this car');
      lines.push('+' + c.xp + ' XP' + (c.promoted ? ': ' + c.grade.name + ' licence' : ''));
    }
    // (cars still coming home: what the session earns is entered once the classification is final)
    if (r.pending) lines.push(r.round ? 'Points and standings when every car is home' : 'Your driver’s card is updated when every car is home');
    const head = q ? (!(q.lap > 0) ? 'No time set' : q.place === 1 ? 'Pole position' : q.place === 2 ? 'Front row' : ordinal(q.place) + ' on the grid')
      : !t ? '' : t.medal >= 0 ? MEDALS[t.medal][0] + ' medal' : 'Time trial';
    return { stats, note: lines.join(' · '), head };
  }

  return { pages: { season: seasonPage, rivals: rivalsPage, standings: standingsPage, seasonEnd: seasonEndPage, trial: trialPage, driver: driverPage }, mainRows, results, raceRound };
}

export { createCareer };
