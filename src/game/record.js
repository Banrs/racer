// A finished session on record: a season's round into the season's tables, the drive onto the driver's card, a time
// trial's new best lap into storage with its trace (main.js, from the results screen).
//
// The results come up while the rest of the field is still coming home, and follow the classification until it is
// final (game.js results). A session is entered once: when its classification is final, or when the driver leaves
// the results before that. The session then ends where it stands, each car still running classified where its
// projected finish puts it (sim/race.js getClassification). Until it is entered the results say so (pending).
import { loadProfile, saveProfile, raceReport, applyReport } from './profile.js';
import { loadSeason, saveSeason, recordRound, setGrid, standings, seasonSummary } from './season.js';
import { saveTrace } from './trial.js';

// Enters a session and adds what it earned to its results (r: game.results()): r.season (the round's summary and the
// player's championship place: standing), r.report and r.card (profile.js); a qualifying session's grid goes to the
// round it is for. A network race is not entered.
// ctx: { game, opts (the race as main.js startRace took it), circuit (its id), car, difficulty }
function enterSession(r, ctx) {
  const o = ctx.opts, g = ctx.game;
  if (o.net) return r;
  const profile = loadProfile(), season = o.season && loadSeason(), waiting = season && season.rounds.length === o.season.index;
  // (qualifying: the grid the lap earned is the round's; a lap run again replaces it)
  if (waiting && r.qualifying) { if (setGrid(season, r.qualifying.grid)) saveSeason(season); }
  // (the round is entered once: the season must still be waiting for it)
  else if (waiting) {
    // (a car still running when the session closed after the flag did not finish: not classified, so no points; a
    // session over before anyone took the flag, a Le Mans start's disqualification, leaves the field where it stands)
    const closed = !!r.final && r.classification.some((e) => e.finished);
    const round = recordRound(season, r.classification.map((e) => ({ ...e, nc: closed && !!e.provisional && !e.dsq })));
    saveSeason(season);
    r.season = { ...round, standing: standings(season).drivers.find((d) => d.isPlayer).place };
    if (round.over) profile.seasons.push(seasonSummary(season));
  }
  r.report = raceReport({ mode: r.trial ? 'trial' : o.season ? 'season' : 'race', circuit: ctx.circuit, car: ctx.car, place: r.place, cars: r.cars, bestLap: r.bestLap,
    fastest: r.bestLapIsFastest, dsq: r.dsq, difficulty: ctx.difficulty, medal: r.trial?.medal, medals: r.trial?.medals, counted: !(r.trial?.flashbacks > 0), ...r.drive,
    pole: !!o.season?.qualified && r.drive.grid === 1 });
  r.card = applyReport(profile, r.report);
  saveProfile(profile);
  if (r.trial?.newBest) saveTrace(ctx.circuit, ctx.car, g.bestLap, g.bestTrace);
  return r;
}

// The session just run, for its results screen. results() gives game.results(), entered (enterSession) the first time
// they are final, or with settle (the driver leaves them before that) as they stand; after that, those same results.
// Every one carries round: the season's round this is (opts.season), known before it is entered.
class SessionRecord {
  constructor(ctx) { this.ctx = ctx; this.entered = null; }

  results(settle = false) {
    if (this.entered) return this.entered;
    const r = this.ctx.game.results(), o = this.ctx.opts;
    r.round = o.season || null;
    if (o.net) return r;
    if (!r.final && !settle) { r.pending = true; return r; }
    this.entered = enterSession(r, this.ctx);
    return this.entered;
  }

  // Puts the results up; then, called every frame, brings the page up to date twice a second until they are final.
  show(ui) { this._page(ui.showResults); }
  update(dt, ui) { if (!this.final && (this.clock += dt) >= 0.5) this._page(ui.updateResults); }
  _page(draw) { const r = this.results(); draw(r); this.final = r.final; this.clock = 0; }
}

export { SessionRecord };
