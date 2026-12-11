import { test } from 'node:test';
import assert from 'node:assert/strict';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack, BARRIER } from '../src/world/track/track.js';
import { Race } from '../src/sim/race.js';

// Track limits (src/sim/race.js _limits): a car that drives out through an opening in the barriers is out of the
// circuit. Its race distance stops counting, it is put back where it left when it does not rejoin in time or
// rejoins at another part of the circuit, and the failsafe that catches a car fallen through the ground measures
// from the ground under the car, which out there can lie far below the road.
await prepareCircuit(circuitById('spa'));
const track = getTrack('spa'), n = track.n, DT = 1 / 60;
const LMH = { class: 'lmh' };
const IDLE = { throttle: 0, brake: 0, steer: 0 };

// The opening (over 40 m long) on the straightest stretch: side, sign of d there, its middle station, and the
// barrier line's distance from the centreline at it.
let side = 0, mid = -1, bend = Infinity;
for (const sd of [0, 1]) {
  const T = track.barType[sd];
  for (let i = 1; i < n - 1; i++) {
    if (T[i] !== BARRIER.NONE || T[i - 1] === BARRIER.NONE) continue;
    let j = i;
    while (T[(j + 1) % n] === BARRIER.NONE) j++;
    let k = 0;
    for (let m = i; m <= j; m++) k = Math.max(k, Math.abs(track.curv[m]));
    if (j - i > 40 && k < bend) { bend = k; side = sd; mid = (i + j) >> 1; }
    i = j;
  }
}
const sg = side === 0 ? 1 : -1, line = track.wall[side][mid], sMid = mid * track.ds;
const FAR = track.wrapS(sMid + 1500);          // another part of the circuit, 1.5 km further round

// A race under way, the player on the road just before the opening (so the timing has it there).
function solo() {
  const race = new Race({ track, carCount: 2, playerSlot: 0, models: [LMH, LMH] });
  race.skipFormation();
  assert.equal(race.phase, 'racing');
  race.player.reset(sMid - 40, 0, 30);
  run(race, 0.1);
  assert.ok(!race.player.outside);
  return race;
}
// Runs the race, collecting the player's respawn events.
function run(race, seconds, input = IDLE) {
  const put = [];
  for (let t = 0; t < seconds; t += DT) {
    race.step(DT, input);
    for (const e of race.events) if (e.type === 'respawn' && e.car === race.playerIndex) put.push(e);
    race.clearEvents();
  }
  return put;
}
const near = (s0, s1) => Math.abs(track.deltaS(s0, s1));

test('Spa has a long opening on a straight', () => {
  assert.ok(mid >= 0 && bend < 0.002, 'an opening to drive out through');
});

test('a car out through an opening is out of the circuit: warned, its distance held, then put back where it left', () => {
  const race = solo(), pl = race.player;
  pl.reset(sMid, sg * (line - 6), 20, sg * Math.PI / 2);          // on the run-off, heading out
  let put = run(race, 1);
  assert.equal(put.length, 0);
  assert.ok(pl.outside, 'out of the circuit');
  assert.ok(sg * pl.d > line + 5, `beyond the barrier line (${(sg * pl.d - line).toFixed(1)} m)`);
  assert.ok(pl.outLeft > 8 && pl.outLeft < 10, `seconds left to rejoin (${pl.outLeft.toFixed(1)})`);
  const held = pl.raceDist;
  put = run(race, 8);
  assert.equal(put.length, 0, 'not yet');
  assert.ok(pl.outside && pl.outLeft < 2);
  assert.equal(pl.raceDist, held, 'no distance counts out there');
  put = run(race, 2);
  assert.equal(put.length, 1, 'put back once');
  assert.ok(put[0].limits, 'by the track limits');
  assert.ok(!pl.outside && pl.outLeft === 0);
  assert.ok(near(sMid, pl.s) < 40 && Math.abs(pl.d) < line, `where it left (station ${(pl.s / track.ds).toFixed(0)}, d ${pl.d.toFixed(1)})`);
  assert.ok(Math.abs(pl.raceDist - held) < 40, `no distance gained (${(pl.raceDist - held).toFixed(1)} m)`);
});

test('rejoining near where it left is fair: the car carries on, with the distance it made', () => {
  const race = solo(), pl = race.player;
  pl.reset(sMid - 20, sg * (line + 4), 20);                       // beyond the line, running along the opening
  let put = run(race, 1);
  assert.ok(pl.outside);
  const held = pl.raceDist;
  pl.reset(pl.s + 15, sg * (line - 8), 20);                       // back in, 15 m further on
  put = put.concat(run(race, 0.5));
  assert.equal(put.length, 0, 'not put back');
  assert.ok(!pl.outside);
  const gain = pl.raceDist - held;
  assert.ok(gain > 15 && gain < 40, `the distance counts again (${gain.toFixed(1)} m)`);
});

test('cutting across country to another part of the circuit gains nothing', () => {
  const race = solo(), pl = race.player;
  pl.reset(sMid, sg * (line + 6), 20);
  run(race, 0.5);
  assert.ok(pl.outside);
  const held = pl.raceDist, laps = pl.crossings;
  pl.reset(FAR, 0, 40);                                           // onto the road 1.5 km further round
  const put = run(race, 0.5);
  assert.equal(put.length, 1);
  assert.ok(put[0].limits);
  assert.ok(near(sMid, pl.s) < 60, `back where it left, not 1.5 km on (station ${(pl.s / track.ds).toFixed(0)})`);
  assert.ok(Math.abs(pl.raceDist - held) < 60, `no distance gained (${(pl.raceDist - held).toFixed(1)} m)`);
  assert.equal(pl.crossings, laps);
});

test('a reset asked for out there returns the car to where it left, not to the nearest stretch of track', () => {
  const race = solo(), pl = race.player;
  pl.reset(sMid, sg * (line + 6), 20);
  run(race, 0.5);
  assert.ok(pl.outside);
  // out in the country beside the road 1.5 km further round
  const far = FAR / track.ds | 0, sd = 0;
  pl.reset(FAR, track.wall[sd][far] + 12, 5);
  run(race, 0.2);
  assert.ok(pl.outside && near(FAR, pl.s) < 60, 'still out, nearest the far stretch');
  assert.ok(race.respawnPlayer());
  assert.ok(near(sMid, pl.s) < 60, `back where it left (station ${(pl.s / track.ds).toFixed(0)})`);
  assert.ok(!pl.outside);
});

test('the failsafe measures from the ground under the car: a hillside below the road is not a fall', () => {
  // ground beyond this opening more than 7 m below the road at its station
  const o = {};
  let at = null;
  for (let e = 30; e <= 130 && !at; e += 10) {
    for (let i = mid - 15; i <= mid + 15 && !at; i += 5) {
      const x = track.px[i] + track.lx[i] * sg * (line + e), z = track.pz[i] + track.lz[i] * sg * (line + e);
      track.surface(x, z, i, o);
      if (track.py[o.i] - o.y > 7 && sg * o.d > line + 10) at = [i, line + e];
    }
  }
  assert.ok(at, 'low ground beyond the opening');
  const race = solo(), pl = race.player;
  pl.reset(at[0] * track.ds, sg * at[1], 0);
  const x = pl.pos[0], z = pl.pos[2];
  const put = run(race, 1, { throttle: 0, brake: 1, steer: 0 });
  assert.equal(put.length, 0, 'the car stays where it is');
  assert.ok(Math.hypot(pl.pos[0] - x, pl.pos[2] - z) < 5);
  assert.ok(pl.outside, 'out of the circuit, with the seconds running');
});

test('host: another machine\'s car out of the circuit holds its timing until that machine puts it back', () => {
  const race = new Race({ track, carCount: 3, models: [LMH, LMH, LMH], role: 'host', playerSlot: -1, humanSlots: [1] });
  race.skipFormation();
  const b = race.humans[0];
  assert.ok(b.remote && race.phase === 'racing');
  // its state as it arrives: d is sent clamped to +-32.767 m
  const write = (s, d, v) => { b.reset(s, d, v); b.d = Math.max(-32.767, Math.min(32.767, b.d)); race.remoteMoved(b, race.time); };
  const run = (seconds) => { for (let t = 0; t < seconds; t += DT) { race.step(DT, null); race.clearEvents(); } };
  write(sMid - 40, 0, 30);
  run(0.1);
  assert.ok(!b.outside);
  write(sMid, sg * (line + 20), 20);
  run(0.2);
  assert.ok(b.outside);
  const held = b.raceDist, at = [...b.pos];
  write(FAR, 0, 50);                                              // it turns up 1.5 km further round
  run(0.5);
  assert.ok(b.outside, 'still out: it gained what it did not drive');
  assert.equal(b.raceDist, held);
  assert.notDeepEqual([...b.pos], at, 'the host does not move it');
  write(sMid, 0, 15);                                             // its own machine puts it back
  run(0.2);
  assert.ok(!b.outside);
  assert.ok(Math.abs(b.raceDist - held) < 60, `no distance gained (${(b.raceDist - held).toFixed(1)} m)`);
});
