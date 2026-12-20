// Shipped driving meshes. Sample the full width of each bridge and
// drive behind a wall, including the real pit entry on the GP straight.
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

// Retain the original regression sites even where the rebuilt wall
// no longer steps. In addition exercise every actual change of barrier
// run over five metres, including the gates in the forest.
const SITES = {
  nurburgring24h: [[0,518],[0,541],[0,3394],[0,3430],[1,4027]],
  spa: [[0,6832]], sarthe: [[0,1924]], nordschleife: [],
};
for (const [id, sites] of Object.entries(SITES)) {
  test(id+' has no cliff across the runoff at a change of barrier run', () => {
    const t = tracks[id], n = t.n, jumps = [];
    for (const side of [0,1]) {
      const W = t.wall[side];
      for (let j=0; j<n; j++) {
        const k = (j+1)%n;
        if (t.barStep[side][k] && Math.abs(W[j]-W[k])>5) jumps.push([side,j]);
      }
    }
    assert.ok(jumps.length >= 3, 'actual steps in the loaded scene');
    let samples=0;
    for (const [side,j] of [...sites,...jumps]) {
      const W=t.wall[side], sg=side ? -1 : 1, near=Math.min(W[j],W[(j+1)%n]);
      for (let off=-4;off<=4;off++) {
        const i=(j+off+n)%n, k=(i+1)%n, rise=t.py[k]-t.py[i];
        const e0=Math.max(t.surveyRoad.edges[2*i+side],t.surveyRoad.edges[2*k+side])+.3;
        for (let e=e0;e<=Math.min(near,W[i],W[k])-.2;e+=.1) {
          // Two adjacent sampling planes can fan out across 70 m of
          // runoff. Compare the step per metre of actual surface there.
          const x=t.px[k]-t.px[i]+(t.lx[k]-t.lx[i])*sg*e;
          const z=t.pz[k]-t.pz[i]+(t.lz[k]-t.lz[i])*sg*e;
          const step=Math.abs(ground(t,k,sg*e)-ground(t,i,sg*e)-rise);
          assert.ok(step <= .25*Math.max(1,Math.hypot(x,z)), 'step '+step+' at '+i+', '+sg*e);
          samples++;
        }
      }
    }
    assert.ok(samples > 1000);
  });
}

// Compare a forest service gate with the opening beside post 207.
// Behind the latter is now an actual through lane.
test('a car running on behind a barrier is out of the circuit; one scraping along its front is not', () => {
  const t = tracks.nurburgring24h, n = t.n, DT = 1 / 60, W = t.wall[1], st = 6316;
  assert.ok(!t.barLink[1][6302] && t.barLink[1][st], 'an opening, then a barrier');
  assert.ok(W[25142] > 70 && W[25143] < 10 && t.barLink[1][25150], 'pit entrance');
  const race = new Race({ track: t, carCount: 2, playerSlot: 0, models: [{ class: 'lmh' }, { class: 'lmh' }] });
  race.skipFormation();
  const pl = race.player;
  // runs 1 s along the barrier, the centre held `behind` beyond its line (negative: in front): out at the end, and
  // the range of the centre's distance beyond the line
  const run = (behind, at = st) => {
    pl.reset(at * t.ds, -(W[at] + behind), 15);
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
  const pits = run(1.2,25150);
  assert.ok(pits.lo > .6 && pits.hi < 2 && !pits.out, 'behind the pit wall in the lane');
});
