// Circuit geometry and contact on the surveyed circuits (docs/HANDOFF-open-fixes.md). The run-off beside a deck where
// the track crosses over a road (src/world/track/surveyedroad.js holdDecks), the run-off where the barrier offset
// jumps at the start or end of an opening (unsmearJumps and the offset-for-offset join of the two cross-sections),
// and the track limits behind a barrier (src/sim/race.js _limits).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { Race } from '../src/sim/race.js';

const tracks = {};
for (const id of ['nordschleife', 'nurburgring24h', 'spa', 'sarthe']) {
  await prepareCircuit(circuitById(id));
  tracks[id] = getTrack(id);
}
// The ground a car meets at station i, signed offset d from the centreline.
const ground = (t, i, d) => t.surveyedGround(t.px[i] + t.lx[i] * d, t.pz[i] + t.lz[i] * d, 0).y;

// The overpasses: [side (0 left, 1 right), first station, last station] of each deck's run-off.
const DECKS = {
  nordschleife: [[0, 153, 190], [1, 158, 198], [0, 1894, 1941], [1, 1894, 1941], [0, 7997, 8037], [1, 7997, 8037],
    [0, 17867, 17911], [1, 17867, 17911], [0, 20712, 20748], [1, 20712, 20748]],
  nurburgring24h: [[0, 458, 500], [1, 458, 500], [0, 915, 962], [1, 915, 962], [0, 2770, 2815], [1, 2770, 2815],
    [0, 4415, 4452], [1, 4420, 4459], [0, 6156, 6203], [1, 6156, 6203], [0, 12259, 12299], [1, 12259, 12299],
    [0, 22129, 22173], [1, 22129, 22173], [0, 24974, 25010], [1, 24974, 25010]],
};

for (const [id, decks] of Object.entries(DECKS)) {
  test(`${id}: the run-off beside a deck is level with it out to the barrier, not the road below`, () => {
    // (before: the ground fell 5 to 8 m just past the white line, the barrier at the bottom)
    const t = tracks[id], bad = [];
    for (const [side, a, b] of decks) {
      const sg = side ? -1 : 1;
      let deepest = 0, at = a;
      for (let i = a; i <= b; i++) {
        const edge = t.surveyRoad.edges[2 * i + side], line = ground(t, i, sg * edge);
        for (let e = edge; e <= t.wall[side][i] - 0.05; e += 0.1) {
          const drop = line - ground(t, i, sg * e);
          if (drop > deepest) { deepest = drop; at = i; }
        }
      }
      if (deepest > 0.3) bad.push(`${'LR'[side]}${a}-${b}: ${deepest.toFixed(2)} m below the line at ${at}`);
    }
    assert.deepEqual(bad, []);
  });
}

// Barrier offset jumps that left a cliff across the run-off: [side, station j] (the jump lies between j and j + 1).
const JUMPS = {
  nurburgring24h: [[0, 518], [0, 541], [0, 3394], [0, 3430], [1, 4027]],
  spa: [[0, 6832]],
  sarthe: [[0, 1924]],
};

for (const [id, jumps] of Object.entries(JUMPS)) {
  test(`${id}: no cliff across the run-off where the barrier offset jumps`, () => {
    // Within 4 stations of the jump, the ground inside the nearer of the two barriers changes from one station to the
    // next by no more than the road does, give or take 0.25 m. (Before: 0.9 to 5 m.)
    const t = tracks[id], n = t.n, bad = [];
    for (const [side, j] of jumps) {
      const W = t.wall[side], near = Math.min(W[j], W[(j + 1) % n]), sg = side ? -1 : 1;
      let worst = 0, at = '';
      for (let i = j - 4; i <= j + 4; i++) {
        const k = (i + 1) % n, rise = t.py[k] - t.py[i];
        const e0 = Math.max(t.surveyRoad.edges[2 * i + side], t.surveyRoad.edges[2 * k + side]) + 0.3;
        for (let e = e0; e <= near - 0.2; e += 0.1) {
          const step = Math.abs(ground(t, k, sg * e) - ground(t, i, sg * e) - rise);
          if (step > worst) { worst = step; at = `${i}-${k} at ${e.toFixed(1)} m`; }
        }
      }
      assert.ok(Math.abs(W[(j + 1) % n] - W[j]) > 5, `${'LR'[side]}${j} is a jump`);
      if (worst > 0.25) bad.push(`${'LR'[side]}${j}: a step of ${worst.toFixed(2)} m (${at})`);
    }
    assert.deepEqual(bad, []);
  });
}

// Through the 24h opening at R25052-25118 a car can run on behind the barrier that starts at 25119, 1 to 2 m beyond
// its line, where the open-ground rule (out at 2 m) never counted it out.
test('a car running on behind a barrier is out of the circuit; one scraping along its front is not', () => {
  const t = tracks.nurburgring24h, n = t.n, DT = 1 / 60, W = t.wall[1], st = 25150;
  assert.ok(W[25110] > 70 && W[25120] < 10 && t.barLink[1][st], 'an opening, then a barrier');
  const race = new Race({ track: t, carCount: 2, playerSlot: 0, models: [{ class: 'lmh' }, { class: 'lmh' }] });
  race.skipFormation();
  const pl = race.player;
  // runs 1 s along the barrier, the centre held `behind` beyond its line (negative: in front): out at the end, and
  // the range of the centre's distance beyond the line
  const run = (behind) => {
    pl.reset(st * t.ds, -(W[st] + behind), 15);
    let lo = Infinity, hi = -Infinity;
    for (let k = 0; k < 60; k++) {
      const want = -(W[Math.floor(pl.s / t.ds) % n] + behind);
      race.step(DT, { throttle: 0.3, brake: 0, steer: Math.max(-1, Math.min(1, 0.15 * (pl.d - want))) });
      race.clearEvents();
      const over = -pl.d - W[Math.floor(pl.s / t.ds) % n];
      lo = Math.min(lo, over); hi = Math.max(hi, over);
    }
    return { out: pl.outside, lo, hi };
  };
  const behind = run(1.2);
  assert.ok(behind.lo > 0.6 && behind.hi < 2, `behind the barrier, short of 2 m (${behind.lo.toFixed(2)} to ${behind.hi.toFixed(2)} m)`);
  assert.ok(behind.out, 'out of the circuit');
  const front = run(-1.2);
  assert.ok(front.hi < -0.5, `in front of the barrier (${front.hi.toFixed(2)} m)`);
  assert.ok(!front.out, 'still in the circuit');
});
