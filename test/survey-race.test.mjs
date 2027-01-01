import { test } from 'node:test';
import assert from 'node:assert/strict';
import { getTrack, SURF } from '../src/world/track/track.js';
import { buildTrackData } from '../src/world/track/roadmesh.js';
import { CAR_CATALOG } from '../src/world/carassets.js';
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

// Follow the through lane with steering and pedals. No position, timing
// or suspension overrides after the initial placement.
function drive(track, name) {
  const routes = track.surveyRoad.routes;
  const { leg, tangent } = routes.get(name), n = leg.length / 5;
  const q = track.locate(leg[0], leg[1], -1, {}), f = track.frame(q.s);
  const race = new Race({ track, carCount: 1, playerSlot: 0, models: [{class: 'lmh'}], laps: 8,
    start: 'rolling', assists: {steerHelp: 0, sc: 1, abs: 2, tc: 2, autoGears: true} });
  race.skipFormation();
  const car = race.player;
  car.reset(q.s, q.d, 10, Math.atan2(tangent[0]*f.lx+tangent[1]*f.lz, tangent[0]*f.tx+tangent[1]*f.tz));
  car._sPrev = car.s;
  let changes = 0, s = car.s;
  const check = {};
  function through({leg: v, tangent: t}, start) {
    const end = v.length/5 - 1;
    let i = start;
    for (let tick = 0; tick < 12*end; tick++) {
      const x = car.pos[0], z = car.pos[2];
      const d2 = j => (x-v[5*j])**2 + (z-v[5*j+1])**2;
      while (i < end && d2(i+1) < d2(i)) i++;
      if (i >= end-1) return;
      const side = (x-v[5*i])*t[2*i+1] - (z-v[5*i+1])*t[2*i];
      if (Math.abs(side) > .55) assert.fail(name+' drifted at '+i+' by '+side);
      // Pure pursuit from the rear axle, target 11 m/s.
      const j = 5*Math.min(end,i+5);
      const dx = v[j]-x+car.fwd[0]*1.5, dz = v[j+1]-z+car.fwd[2]*1.5;
      const right = dx*car.right[0] + dz*car.right[2], error = 11-car.speed;
      const steer = Math.atan(2*right*car.p.wheelbase/(dx*dx+dz*dz))/car.p.steerLock;
      race.step(1/60, {steer, throttle: Math.max(0,.065+error*.28), brake: Math.max(0,-error*.14)});
      for (const e of race.events) {
        if (['wallHit','wallScrape','respawn'].includes(e.type)) assert.fail(e.type+' at '+i);
      }
      race.clearEvents();
      if (car.wrongWay || car.outside || car.airborne) assert.fail('unexpected flag at '+i);
      if (car.wheels.some(w => w.surface === 2 || w.surface === 3)) assert.fail('wheel off pavement at '+i);
      // Same world coordinates received by the host, starting without
      // any local hints. In particular, do not stay on La Source entry.
      if (tick%6 === 0) {
        track.vehiclePosition(car.pos[0],car.pos[2],-1,check);
        assert.ok(Math.abs(track.deltaS(check.s,car.s)) < .02, 'host projection at '+i);
      }
      const delta = track.deltaS(s,car.s);
      if (name === 'fromGP' && delta < -4000) changes++;
      else if (!(delta >= 0 && delta < .7)) assert.fail(name+' distance jump at '+i+' by '+delta);
      s = car.s;
    }
    assert.fail('failed to reach exit at '+i+' of '+end);
  }
  through(routes.get(name),0);
  if (name === 'fromGP') {
    // This route rejoins the long entrance. Continue across the stripe.
    const long = routes.get('fromNord'), v = long.leg;
    let a = 0, best = Infinity;
    for (let i=0; i<v.length/5; i++) {
      const d = Math.hypot(v[5*i]-leg[5*(n-1)], v[5*i+1]-leg[5*(n-1)+1]);
      if (d<best) { a=i; best=d; }
    }
    assert.ok(best<1 && a>0);
    through(long,a-1);
    assert.equal(changes,1);
  }
  assert.equal(car.lapsDone, name==='fromGP' || name==='endurance' ? 0 : 1);
}

const pits = { spa: ['grandPrix','endurance'], sarthe: ['ford'], nordschleife: ['t13'], nurburgring24h: ['fromGP','fromNord'] };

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
      advance(race, () => race.time > 8, 9);           // (the last of twenty 499Ps is over the line 7.2 s after the green)
      assert.ok(race.cars.every(c => c.raceDist > 12 && c.lap === 1 && c.ai.lane === Infinity));
    }
    const hot = field(track, 'rolling', 1, 'lmh', { flyingStart: { distance: 120 } });
    assert.ok(Math.abs(hot.cars[0].raceDist + 120) < 0.1);
    assert.equal(hot.cars[0].lap, 0);
    advance(hot, () => hot.cars[0].lap === 1, 10);
    assert.ok(hot.cars[0].s < 2);
  });

  for (const name of pits[id]) test(id+' drives the '+name+' pit route without contact or false lap credit', () => drive(track,name));

  if (id === 'nordschleife') {
    test('T13: standing rows clear the rail and the echelon stays out of service openings', () => {
      const race = field(track, 'standing', 20, 'f1');
      advance(race, () => race.phase === 'racing' && race.cars[0].raceDist > 40, 16);
      const rear = race.cars.at(-1);
      assert.ok(rear.raceDist < -30 && rear.ai.lane < Infinity, 'last car still on the approach');
      advance(race, () => race.cars.every(c => c.raceDist > 20), 10);
      assert.ok(race.cars.every(c => c.ai.lane === Infinity), 'lanes released after the narrow section');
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

test('the flying lap hands a loaded car to the driver with room to react', async () => {
  const model = CAR_CATALOG.find(m => m.id === 'ferrari_sf26');
  for (const id of ['arvenne', ...Object.keys(gates)]) {
    const track = await course(id), distance = track.def.flyingDistance;
    const race = field(track, 'rolling', 1, 'f1', { models: [model], hotlap: true, playerSlot: 0, flyingStart: { distance } });
    const c = race.player;
    assert.ok(c.aero.downforce > 0 && c.wheels.every(w => w.pComp === w.comp && w.load > 0));
    assert.ok(c.wheels.some(w => w.comp > 0.001));
    for (let i = 0; i < 90; i++) {
      race.step(1 / 60, { throttle: 1, steer: 0, brake: 0, keyboardSteer: true });
      const f = track.frame(c.s);
      assert.ok(Math.abs(c.d - f.edgeShift) < f.hw && c.offTrack < 2, id);
      if (i < 60) assert.ok(Math.abs(c.d - c.line.offsetAt(c.s)) < 1.2, id);
    }
  }
});

test('a flying start on the Karussell allows for the bank falling away', async () => {
  const track = await course('nurburgring24h'), distance = 9029.4;
  const race = field(track, 'rolling', 1, 'f1', { hotlap: true, difficulty: 1, seed: 11, flyingStart: { distance } });
  const c = race.cars[0];
  assert.ok(Math.abs(c.raceDist + distance) < 1e-4);
  assert.ok(Math.abs(c.angVel[1]) > 0.1 && Math.abs(c.steerAngle) > 0.01);
  const [l, r] = c.wheels;
  assert.ok(l.omega < r.omega && l.pSteer === l.steer);
  advance(race, () => {
    assert.ok(Math.abs(c.d - c.line.offsetAt(c.s)) < 2);
    return race.time >= 2.5;
  }, 3);
});

test('formation spacing and individual wheel travel through La Source', async () => {
  const track = await course('spa'), models = Array.from({ length: 20 }, (_, i) => CAR_CATALOG[i % CAR_CATALOG.length]);
  const race = field(track, 'formation', 20, 'f1', { models }), cars = race.cars;
  const grid = cars.map(c => c.pos.slice());
  let turn = false;
  advance(race, () => {
    const c = cars[0];
    for (let i = 1; i < cars.length; i++) {
      const a = cars[i - 1].pos, b = cars[i].pos;
      assert.ok(Math.hypot(a[0] - b[0], a[2] - b[2]) > 6);
    }
    if (Math.abs(c.angVel[1]) > 0.3) {
      turn = true;
      const [fl, fr, rl, rr] = c.wheels;
      // Positive yaw turns left. The right wheels roll farther and the
      // inside front wheel points more sharply into the bend.
      assert.ok((rr.omega - rl.omega) * c.angVel[1] > 0);
      assert.ok(fl.steer < fr.steer && fl.steer * c.angVel[1] < 0);
      assert.ok(Math.abs(rr.vl - rl.vl - c.p.trackR * c.angVelB[1]) < 1e-5);
      for (const w of c.wheels) assert.ok(Math.abs(w.cy - track.ground(w.cx, w.cz, c.trackHint, {}).y) < 0.025);
    }
    return c.raceDist > 620;
  }, 80);
  assert.ok(turn);
  race.skipFormation();
  assert.equal(race.phase, 'grid');
  for (const c of cars) assert.deepEqual(c.pos, grid[c.index]);
});

test('starting partway through a braking zone leaves time to build brake pressure', async () => {
  const track = await course('spa'), model = CAR_CATALOG.find(c => c.id === 'redbull_rb17');
  for (const [weather, distance] of [['clear', 339], ['rain', 4047]]) {
    const race = field(track, 'rolling', 1, 'track', { models: [model], seed: 11, hotlap: true, difficulty: 1,
      weather, flyingStart: { distance } });
    const c = race.cars[0];
    advance(race, () => {
      assert.ok(Math.abs(c.d - c.line.offsetAt(c.s)) < 2);
      assert.ok(Math.abs(Math.atan2(c.lateralSpeed, c.forwardSpeed)) < 0.16);
      return race.time >= 6;
    }, 7);
  }
});
