// The race session (src/game/game.js) without a renderer: field building and the HUD's delta to the best lap. And
// the online flow's end of a race (src/game/online.js).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { readFileSync } from 'node:fs';
import { encodeJSON } from '../src/net/protocol.js';

globalThis.window ??= { innerHeight: 900 };          // (snapshot() reads the window's height)
const { Game, raceSeed } = await import('../src/game/game.js');
const { createOnline } = await import('../src/game/online.js');

await prepareCircuit(circuitById('arvenne'));
const track = getTrack('arvenne');
const model = (id, cls) => ({ id, class: cls, anchors: {}, dims: { wheelbase: 3.4, height: 1.05, width: 1.9, length: 5.2 }, body: null });
const models = [model('ferrari_499p', 'lmh'), model('rb17', 'f1')];
// the renderer's objects: every call does nothing
const noop = () => {};
const cars = new Proxy({}, { get: (t, k) => (k in t ? t[k] : noop), set: (t, k, v) => { t[k] = v; return true; } });
const game = () => new Game({ track, cars, models, sampler: { height: () => 0 }, input: null, setEvening: null });

test('mixed fields of small grids start, the player within their own class', () => {
  const g = game();
  // (each start plans a racing line per class, about a second: the cases that went wrong)
  for (const [car, n, slot] of [['ferrari_499p', 4, 3], ['ferrari_499p', 8, 0], ['rb17', 16, 15], ['rb17', 4, 3]]) {
    g.start({ car, cars: n, playerSlot: slot, field: 'mixed', laps: 1 });
    const pl = g.race.player, grid = g.carModels.map((m) => m.class[0]).join('');
    assert.ok(pl, `${car} ${n} cars, slot ${slot}: a player`);
    assert.match(grid, /^f+l+$/, `${car} ${n} cars: F1 cars first, then Le Mans cars`);
    assert.equal(grid[pl.index], car === 'rb17' ? 'f' : 'l', `${car} ${n} cars, slot ${slot}: the player's class (${grid}, at ${pl.index})`);
  }
});

test('a race started from the menu draws its own seed, so no two share a weather timeline', () => {
  const seeds = new Set();
  for (let i = 0; i < 50; i++) { const s = raceSeed(); assert.ok(Number.isInteger(s) && s > 0 && s <= 0x7fffffff); seeds.add(s); }
  assert.ok(seeds.size > 45, 'a new seed each time');
  // the seed reaches the race's weather: two seeds, two timelines; the same seed, the same one
  const g = game(), timeline = (seed) => { g.start({ car: 'rb17', cars: 2, playerSlot: 1, laps: 1, weather: 'changeable', seed }); return [...g.race.weather.rate]; };
  const [a, b] = [...seeds];
  assert.notDeepEqual(timeline(a), timeline(b));
  assert.deepEqual(timeline(a), timeline(a));
  // main.js needs a browser, so read it: startRace passes a new seed, and an online race's (o.net) replaces it
  const main = readFileSync(new URL('../src/main.js', import.meta.url), 'utf8');
  assert.match(main, /g\.start\(\{[^}]*seed: o\.seed \?\? raceSeed\(\), \.\.\.o\.net \}\)/);
});

test('a race whose weather moves plans its rivals\' wet pace over the first frames, held until it has', () => {
  const g = game();
  g.start({ car: 'ferrari_499p', cars: 6, playerSlot: 5, laps: 1, weather: 'changeable', seed: 3 });
  const race = g.race;
  assert.ok(race.liveGrip && race.planning, 'made without the wet plans');
  let frames = 0;
  while (race.planning) {
    g.update(1 / 60, null);
    if (race.planning) assert.equal(race.tick, 0, 'nothing moves while plans are left to build');
    assert.ok(++frames < 200);
  }
  assert.ok(frames > 1, `over several frames (${frames})`);
  assert.ok(race.cars.every((c) => c.ai.planLo && c.ai.plan));
  g.update(1 / 60, null);
  assert.ok(race.tick > 0, 'then the race runs');
});

test('after a standing start the delta to the best lap stays continuous through lap 2', () => {
  const g = game();
  g.start({ car: 'rb17', cars: 2, playerSlot: 1, start: 'standing', laps: 3 });
  const race = g.race, pl = race.player;
  let prev = null, worst = 0, jump = 0, seen = 0;
  for (let i = 0; i < 20 * 400 && pl.lapsDone < 2; i++) {
    pl.aiActive = true;                               // (the AI drives the player's car)
    g.update(1 / 20, null);
    const d = pl.lapsDone === 1 ? g.snapshot().delta : null;
    if (d == null) { prev = null; continue; }
    seen++;
    worst = Math.max(worst, Math.abs(d));
    if (prev != null) jump = Math.max(jump, Math.abs(d - prev));
    prev = d;
  }
  assert.equal(pl.lapsDone, 2, 'two laps done');
  assert.ok(seen > 500, 'a delta through lap 2');
  assert.ok(jump < 1, `no jump in the delta (largest step ${jump.toFixed(2)} s)`);
  assert.ok(worst < 15, `the delta stays near the lap's pace (worst ${worst.toFixed(2)} s)`);
});

// A connected client with a fake socket; msg() feeds it a server message.
function connect(screen = 'title') {
  const sockets = [], views = [];
  const prev = { location: globalThis.location, WebSocket: globalThis.WebSocket };
  globalThis.location = { protocol: 'http:', host: '127.0.0.1:8642' };
  globalThis.WebSocket = class { constructor() { this.readyState = 1; sockets.push(this); } send() {} close() { this.readyState = 3; } };
  const calls = { toTitle: 0, startRace: 0 };
  const ui = { screen, settings: { car: 'ferrari_499p' }, showLobby: (v) => views.push(v), setSetting: noop, message: noop };
  const fake = { race: { cars: [] }, raceOptions: {}, afterStep: null };
  let build = Promise.resolve();
  const online = createOnline({ ui, game: () => fake, switchCircuit: () => build, startRace: () => { calls.startRace++; }, toTitle: () => { calls.toTitle++; } });
  online.connect('127.0.0.1:8642', 'Me');
  const ws = sockets[0], msg = (m) => ws.onmessage({ data: encodeJSON(m).buffer });
  msg({ type: 'welcome', id: 9 });
  const restore = () => { globalThis.location = prev.location; globalThis.WebSocket = prev.WebSocket; };
  return { ui, views, calls, msg, restore, online, slowBuild: () => { let go; build = new Promise((r) => { go = r; }); return () => go(); } };
}
const config = (humans) => ({ seed: 1, cars: 4, settings: { circuit: 'arvenne' }, humans });
const tick = () => new Promise((r) => setTimeout(r, 5));

test('online: the end of a race this client is not in leaves it where it is', async () => {
  const c = connect();
  try {
    c.msg({ type: 'race', config: config([{ id: 3, name: 'Other', car: 'ferrari_499p', slot: 0 }]) });
    await tick();
    c.ui.screen = 'hud';                                // (an offline race meanwhile)
    c.msg({ type: 'end' });
    assert.equal(c.calls.startRace, 0);
    assert.equal(c.calls.toTitle, 0);
  } finally { c.restore(); }
});

test('online: the end of a race takes its driver back to the lobby, not from the results', async () => {
  for (const [screen, back] of [['hud', 1], ['results', 0]]) {
    const c = connect();
    try {
      c.msg({ type: 'race', config: config([{ id: 9, name: 'Me', car: 'ferrari_499p', slot: 0 }]) });
      await tick();
      assert.equal(c.calls.startRace, 1);
      c.ui.screen = screen;
      c.msg({ type: 'end' });
      assert.equal(c.calls.toTitle, back, `on ${screen}`);
    } finally { c.restore(); }
  }
});

test('online: an end while the circuit builds clears the status and starts nothing', async () => {
  const c = connect();
  try {
    const built = c.slowBuild();
    c.msg({ type: 'race', config: config([{ id: 9, name: 'Me', car: 'ferrari_499p', slot: 0 }]) });
    await tick();
    assert.equal(c.views.at(-1).status, 'Building the circuit…');
    c.msg({ type: 'end' });
    built();
    await tick();
    assert.equal(c.calls.startRace, 0);
    assert.equal(c.calls.toTitle, 0);
    assert.equal(c.views.at(-1).status, '');
  } finally { c.restore(); }
});
