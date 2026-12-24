import { test } from 'node:test';
import assert from 'node:assert/strict';
import { getTrack, SURF } from '../src/world/track/track.js';
import { buildTrackData } from '../src/world/track/roadmesh.js';
import { Race } from '../src/sim/race.js';
import { course } from './helpers.mjs';

const gates = {
  spa: [122.15, 2250.50, 5067.16],
  sarthe: [144.85, 1899.73, 7670.75],
  nordschleife: [0, 6793.8, 13994.6],
  nurburgring24h: [238.2, 8393.1, 16938.1],
};

function field(track, start, count, cls = 'lmh', options = {}) {
  return new Race({ track, start, playerSlot: -1, carCount: count, models: Array(count).fill({ class: cls }), laps: 1, ...options });
}

function advance(race, done, seconds) {
  for (let f = 0; f < seconds * 60 && !done(); f++) {
    race.step(1 / 60, null);
    for (const e of race.events) {
      if (['wallHit','wallScrape','respawn','out'].includes(e.type)) {
        assert.fail(`${e.type} at ${race.cars[e.car]?.s} m, car ${e.car}`);
      }
    }
    race.clearEvents();
  }
  assert.ok(done(), 'timed out in ' + race.phase);
}

for (const [id, [start, s1, s2]] of Object.entries(gates)) {
  const track = await course(id);

  test(id + ': signed turns, sectors and the rolling gate use the new stations', () => {
    assert.deepEqual(track.sectors, [s1, s2, track.length]);
    assert.ok(track.corners.length >= 15);
    const seen = new Set();
    for (const c of track.corners) {
      assert.ok(!seen.has(c.id) && c.s0 < c.apex && c.apex < c.s1, c.id);
      seen.add(c.id);
      assert.equal(Math.sign(track.curv[track.nearestIndex(c.apex)]), c.dir, c.id);
    }
    // T13: the rear rows must hold their lane through the narrow rail at
    // 20,740 m even though pole is already across the timing stripe.
    const crowded = id === 'nordschleife';
    const race = field(track, 'rolling', crowded ? 20 : 2);
    const countdown = race.timeToGreen;
    const pole = race.cars[0];
    assert.ok(Math.abs(pole.raceDist - start + race.formationDistance) < 0.1);
    advance(race, () => race.phase === 'racing', 45);
    assert.ok(pole.s >= start && pole.s < start + 0.9, 'green at ' + pole.s);
    assert.ok(Math.abs(countdown - race.tick * race.h) < 1.5);
    for (const c of race.cars) {
      assert.equal(c.lapsDone, 0);
      assert.equal(c.lap, c.raceDist >= 0 ? 1 : 0);
    }
    if (crowded) {
      advance(race, () => race.time > 7, 8);
      assert.ok(race.cars.every(c => c.raceDist > 12 && c.lap === 1 && !c._holdLane));
    }
    const hot = field(track, 'rolling', 1, 'lmh', { flyingStart: { distance: 120 } });
    assert.ok(Math.abs(hot.cars[0].raceDist + 120) < 0.1);
    assert.equal(hot.cars[0].lap, 0);
    advance(hot, () => hot.cars[0].lap === 1, 10);
    assert.ok(hot.cars[0].s < 2);
  });

  if (id === 'nordschleife') {
    test('T13: standing rows clear the rail and the echelon stays out of service openings', () => {
      const race = field(track, 'standing', 20, 'f1');
      advance(race, () => race.phase === 'racing' && race.cars[0].raceDist > 40, 16);
      const rear = race.cars.at(-1);
      assert.ok(rear.raceDist < -30 && rear._holdLane, 'last car still on the approach');
      advance(race, () => race.cars.every(c => c.raceDist > 20), 10);
      assert.ok(race.cars.every(c => !c._holdLane), 'lanes released after the narrow section');
      const classic = field(track, 'lemans', 20);
      for (const {s, d, yaw} of classic.grid) {
        const frame = track.frame(s), box = classic.cars[0].p.halfExtents;
        const reach = box[2] * Math.sin(yaw) + box[0] * Math.cos(yaw);
        assert.ok(d - reach >= frame.edgeShift - frame.hw, 'parked off the road at ' + s);
      }
    });
    for (const cls of ['lmh', 'f1']) {
      test('Nordschleife: ' + cls + ' Legend can complete a lap over the surveyed kerbs and crests', () => {
        const race = field(track, 'rolling', 1, cls, { difficulty: 0.92 });
        const car = race.cars[0];
        advance(race, () => car.finished, 430);
        assert.equal(car.lapsDone, 1);
        assert.ok(car.lastSectors.every(t => t > 0));
        assert.ok(Math.abs(car.lastSectors.reduce((a,b) => a+b, 0) - car.lastLap) < 1e-5);
      });
    }
  }
  if (id === 'nordschleife' || id === 'nurburgring24h') {
    test(id + ': both concrete banks coincide with the slopes at tyre contact', () => {
      const data = buildTrackData(track), n = track.n;
      const offset = id === 'nordschleife' ? 0 : 4261;
      for (const [s, width, bank] of [[12080, 2.94, 20], [16988, 3.44, 11]]) {
        const i = track.nearestIndex(offset + s), k = 4 * (3*n + i);
        const start = data[k+2], end = data[k+3];
        assert.ok(Math.abs(end - start - width) < 0.08);
        assert.ok(data[4 * (n+i) + 3] > 0);
        const frame = track.frame(i * track.ds);
        const d = frame.hw + frame.edgeShift - (start + end) / 2;
        const point = track.surface(frame.x + d * frame.lx, frame.z + d * frame.lz, i, {});
        assert.equal(point.type, SURF.ASPHALT);
        const angle = Math.atan2(point.nx * frame.lx + point.nz * frame.lz, point.ny) * 180 / Math.PI;
        assert.ok(Math.abs(angle - bank) < 1, s + ' m: ' + angle);
      }
      const last = track.nearestIndex(offset + 17028);
      assert.ok(data[4 * (n+last) + 3] > 0 && data[4 * (2*n+last) + 1] < 0, 'shorter outer row');
    });
  }
}

test('in a storm a Legend driver of either class keeps off the rails all the way round the Nordschleife', () => {
  const track = getTrack('nordschleife');
  for (const cls of ['lmh', 'f1']) {
    const race = field(track, 'rolling', 1, cls, { weather: 'storm', difficulty: 0.92, seed: 8, flyingStart: { distance: 400 } });
    const car = race.cars[0], hits = [];
    while (car.lapsDone < 1 && race.time < 700) {
      race.step(1 / 60, null);
      for (const e of race.events) if (e.type === 'wallHit' || e.type === 'respawn') hits.push(`${e.type} at ${car.s.toFixed(0)} m`);
      race.clearEvents();
    }
    assert.equal(car.lapsDone, 1, cls);
    assert.deepEqual(hits, [], cls);
  }
});
