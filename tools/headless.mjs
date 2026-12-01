#!/usr/bin/env node
// Runs a race with no browser, straight from src/: a timing and repeatability check for the simulation.
//
//   node tools/headless.mjs [circuit] [--seconds 60] [--hz 60] [--cars 20] [--class f1|lmh]
//
// Prints one JSON line: build and simulation times, the real-time factor, and a hash of every car's pose. Runs with
// the same options in the same JS engine give the same hash, so it is also a quick check that a change to the race or
// vehicle code left the solo game's behaviour untouched.
import { createHash } from 'node:crypto';
import { pathToFileURL } from 'node:url';
import { circuitById, DEFAULT_CIRCUIT } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { Race } from '../src/sim/race.js';

function parse(argv) {
  const o = { circuit: DEFAULT_CIRCUIT, seconds: 60, hz: 60, cars: 20, cls: 'f1' };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--seconds') o.seconds = +argv[++i];
    else if (a === '--hz') o.hz = +argv[++i];
    else if (a === '--cars') o.cars = +argv[++i];
    else if (a === '--class') o.cls = argv[++i];
    else if (!a.startsWith('--')) o.circuit = a;
    else throw new Error('unknown option ' + a);
  }
  return o;
}

export function poseHash(race) {
  const h = createHash('sha256');
  for (const c of race.cars) h.update(new Float64Array([...c.pos, ...c.quat, ...c.vel]));
  return h.digest('hex').slice(0, 16);
}

async function main() {
  const o = parse(process.argv.slice(2));
  const ms = (t0) => Math.round(performance.now() - t0);
  let t0 = performance.now();
  await prepareCircuit(circuitById(o.circuit));
  const track = getTrack(o.circuit);
  const trackMs = ms(t0);
  t0 = performance.now();
  // The human car (slot 0) holds full throttle on the grid and gets no input after the green, so the hash covers the
  // human input path as well as the AI field.
  const race = new Race({ track, carCount: o.cars, playerSlot: 0, start: o.cls === 'f1' ? 'standing' : 'rolling', models: Array(o.cars).fill({ class: o.cls }) });
  const raceMs = ms(t0);
  const launch = { steer: 0, throttle: 1, brake: 0, handbrake: 0, boost: false };
  t0 = performance.now();
  for (let f = 0, n = Math.round(o.seconds * o.hz); f < n; f++) {
    race.step(1 / o.hz, race.phase === 'racing' ? null : launch);
    race.clearEvents();
  }
  const simMs = ms(t0);
  console.log(JSON.stringify({
    circuit: o.circuit, cars: o.cars, class: o.cls, seconds: o.seconds, phase: race.phase,
    trackMs, raceMs, simMs, realtime: +(o.seconds * 1000 / simMs).toFixed(1), hash: poseHash(race),
  }));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await main();
