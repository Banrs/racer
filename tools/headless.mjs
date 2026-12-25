#!/usr/bin/env node
// Runs a race with no browser, straight from src/: a timing and repeatability check, or the rivals' lap times.
//
//   node tools/headless.mjs [circuit] [--seconds 60] [--hz 60] [--cars 20] [--class f1|lmh|gt3]
//   node tools/headless.mjs --lap [circuit ...] [--class f1|lmh|gt3] [--car id] [--laps 2] [--flying 400] [--difficulty 1]
//
// Prints one JSON line (build and simulation times, real-time factor, a hash of every car's pose), or with --lap the laps of one
// rival alone, per circuit and class.
import { createHash } from 'node:crypto';
import { parseArgs } from 'node:util';
import { circuitById, DEFAULT_CIRCUIT } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { CAR_CATALOG } from '../src/world/carassets.js';
import { Race } from '../src/sim/race.js';

const text = (value) => ({ type: 'string', default: value });
const { positionals: circuits, values: opt } = parseArgs({ allowPositionals: true, options: {
  seconds: text('60'), hz: text('60'), cars: text('20'), class: { type: 'string' }, car: { type: 'string' },
  lap: { type: 'boolean' }, laps: text('2'), flying: text('400'), difficulty: text('1'),
} });
const hz = +opt.hz;
const trackOf = async (id) => { await prepareCircuit(circuitById(id)); return getTrack(id); };

async function laps() {
  const car = opt.car && CAR_CATALOG.find((c) => c.id === opt.car);
  if (opt.car && !car) throw new Error('no such car: ' + opt.car);
  const models = car ? [car] : (opt.class ? [opt.class] : ['f1', 'lmh', 'gt3']).map((c) => ({ class: c }));
  for (const id of circuits.length ? circuits : ['arvenne', 'spa']) {
    const track = await trackOf(id);
    for (const model of models) {
      // One race lap more than timed: the car never reaches the flag (and its cooldown) inside the timed laps.
      const race = new Race({ track, carCount: 1, playerSlot: -1, difficulty: +opt.difficulty, laps: +opt.laps + 1, models: [model], flyingStart: { distance: +opt.flying } });
      const rival = race.cars[0];
      for (let i = 0; i < hz * 600 * opt.laps && rival.lapTimes.length < opt.laps; i++) { race.step(1 / hz, null); race.clearEvents(); }
      console.log(id.padEnd(10), model.class.padEnd(4), rival.lapTimes.map((t) => t.toFixed(3)).join('  '));
    }
  }
}

async function field() {
  const circuit = circuits[0] || DEFAULT_CIRCUIT, cars = +opt.cars, seconds = +opt.seconds, cls = opt.class || 'f1';
  let t0 = performance.now();
  const took = () => { const t = performance.now(), ms = Math.round(t - t0); t0 = t; return ms; };
  const track = await trackOf(circuit), trackMs = took();
  // The human car (slot 0) holds full throttle on the grid and gets no input after the green, so the hash covers the
  // human input path as well as the AI field.
  const race = new Race({ track, carCount: cars, playerSlot: 0, models: Array(cars).fill({ class: cls }) }), raceMs = took();
  const launch = { steer: 0, throttle: 1, brake: 0, handbrake: 0, boost: false };
  for (let f = 0; f < Math.round(seconds * hz); f++) { race.step(1 / hz, race.phase === 'racing' ? null : launch); race.clearEvents(); }
  const simMs = took(), poses = createHash('sha256');
  for (const c of race.cars) poses.update(new Float64Array([...c.pos, ...c.quat, ...c.vel]));
  console.log(JSON.stringify({
    circuit, cars, class: cls, seconds, phase: race.phase, trackMs, raceMs, simMs, realtime: +(seconds * 1000 / simMs).toFixed(1), hash: poses.digest('hex').slice(0, 16),
  }));
}

await (opt.lap ? laps() : field());
