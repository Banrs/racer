#!/usr/bin/env node
// Runs a race with no browser, straight from src/: a timing/repeatability check or AI lap-time bench.
//
//   node tools/headless.mjs [circuit] [--seconds 60] [--hz 60] [--cars 20] [--class f1|lmh]
//   node tools/headless.mjs --lap [circuit ...] [--class f1|lmh|gt3|both] [--car id] [--laps 2] [--flying 400] [--difficulty 1]
//
// Prints one JSON line in race mode (build/sim times, real-time factor, pose hash), or per-class AI lap times
// in --lap mode (replacing tools/ailap.mjs).
import { createHash } from 'node:crypto';
import { pathToFileURL } from 'node:url';
import { circuitById, DEFAULT_CIRCUIT } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { Race } from '../src/sim/race.js';

function parse(argv) {
  const o = { circuits: [], seconds: 60, hz: 60, cars: 20, cls: null, lap: false, laps: 2, flying: 400, difficulty: 1 };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => { if (i + 1 >= argv.length) throw new Error(`missing value for ${a}`); return argv[++i]; };
    if (a === '--seconds') o.seconds = +next();
    else if (a === '--hz') o.hz = +next();
    else if (a === '--cars') o.cars = +next();
    else if (a === '--class') o.cls = next();
    else if (a === '--car') o.car = next();
    else if (a === '--laps') o.laps = +next();
    else if (a === '--flying') o.flying = +next();
    else if (a === '--difficulty') o.difficulty = +next();
    else if (a === '--lap') o.lap = true;
    else if (!a.startsWith('--')) o.circuits.push(a);
    else throw new Error('unknown option ' + a);
  }
  return o;
}

export function poseHash(race) {
  const h = createHash('sha256');
  for (const c of race.cars) h.update(new Float64Array([...c.pos, ...c.quat, ...c.vel]));
  return h.digest('hex').slice(0, 16);
}

async function runLap(o) {
  const circuits = o.circuits.length ? o.circuits : ['arvenne', 'spa'];
  const clsArg = o.cls || 'both';
  const model = o.car && (await import('../src/world/carassets.js')).CAR_CATALOG.find((c) => c.id === o.car);
  if (o.car && !model) throw new Error('no such car: ' + o.car);
  const classes = model ? [model.class] : clsArg === 'both' ? ['lmh', 'f1'] : [clsArg];
  for (const id of circuits) {
    await prepareCircuit(circuitById(id));
    const track = getTrack(id);
    for (const cls of classes) {
      // One race lap more than timed: the car never reaches the flag (and its cooldown) inside the timed laps.
      const race = new Race({ track, carCount: 1, playerSlot: -1, difficulty: o.difficulty, laps: o.laps + 1, models: [model ?? { class: cls }], flyingStart: { distance: o.flying } });
      const car = race.cars[0];
      for (let i = 0; i < o.hz * 600 * o.laps && car.lapTimes.length < o.laps; i++) { race.step(1 / o.hz, null); race.clearEvents(); }
      console.log(id.padEnd(10), cls.padEnd(4), car.lapTimes.map((t) => t.toFixed(3)).join('  '));
    }
  }
}

async function main() {
  const o = parse(process.argv.slice(2));
  if (o.lap) { await runLap(o); return; }
  const circuit = o.circuits[0] || DEFAULT_CIRCUIT;
  const cls = o.cls || 'f1';
  const ms = (t0) => Math.round(performance.now() - t0);
  let t0 = performance.now();
  await prepareCircuit(circuitById(circuit));
  const track = getTrack(circuit);
  const trackMs = ms(t0);
  t0 = performance.now();
  // The human car (slot 0) holds full throttle on the grid and gets no input after the green, so the hash covers the
  // human input path as well as the AI field.
  const race = new Race({ track, carCount: o.cars, playerSlot: 0, models: Array(o.cars).fill({ class: cls }) });
  const raceMs = ms(t0);
  const launch = { steer: 0, throttle: 1, brake: 0, handbrake: 0, boost: false };
  t0 = performance.now();
  for (let f = 0, n = Math.round(o.seconds * o.hz); f < n; f++) {
    race.step(1 / o.hz, race.phase === 'racing' ? null : launch);
    race.clearEvents();
  }
  const simMs = ms(t0);
  console.log(JSON.stringify({
    circuit, cars: o.cars, class: cls, seconds: o.seconds, phase: race.phase,
    trackMs, raceMs, simMs, realtime: +(o.seconds * 1000 / simMs).toFixed(1), hash: poseHash(race),
  }));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await main();
