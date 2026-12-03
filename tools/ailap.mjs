#!/usr/bin/env node
// AI lap times per class: one car alone, best AI difficulty, flying start, two laps (the second is timed).
//   node tools/ailap.mjs [circuit ...] [--class f1|lmh|both]
// A quick check that a change to the shared driving aids (the AI drives with abs 2 / tc 2 / sc 1) left its pace alone.
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { Race } from '../src/sim/race.js';

const args = process.argv.slice(2);
const ci = args.indexOf('--class'), clsArg = ci >= 0 ? args.splice(ci, 2)[1] : 'both';
const circuits = args.length ? args : ['arvenne', 'spa'];
const classes = clsArg === 'both' ? ['lmh', 'f1'] : [clsArg];
for (const id of circuits) {
  await prepareCircuit(circuitById(id));
  const track = getTrack(id);
  for (const cls of classes) {
    const race = new Race({ track, carCount: 1, playerSlot: -1, difficulty: 1, laps: 3, models: [{ class: cls }], flyingStart: { distance: 400 } });
    const car = race.cars[0];
    for (let i = 0; i < 60 * 600 && car.lapTimes.length < 2; i++) { race.step(1 / 60, null); race.clearEvents(); }
    console.log(id.padEnd(10), cls.padEnd(4), car.lapTimes.map((t) => t.toFixed(3)).join('  '));
  }
}
