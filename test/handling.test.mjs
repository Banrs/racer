// How the cars push each other, the air and their tyres: contacts, side force, the aids' grip estimate, determinism.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mulberry32 } from '../src/core/math.js';
import { Race } from '../src/sim/race.js';
import { Car } from '../src/sim/vehicle.js';
import { centre, boxContact, collideSegments, contactImpulse, rebound } from '../src/sim/contact.js';
import { COMPOUNDS, fitTyres } from '../src/sim/compound.js';
import { makeCarParams, classParams, G, SIM_HZ } from '../src/sim/params.js';
import { makeTire, tireForce, wetRoadGrip } from '../src/sim/tire.js';
import { REFERENCE_FILM } from '../src/world/track/drainage.js';
import { course } from './helpers.mjs';

const track = await course('arvenne');
const LMH = makeCarParams(classParams('lmh')), F1 = makeCarParams(classParams('f1'));

// A car as the contact sees it, on flat ground: CG at (x, z), nose along -z turned left by yaw.
const box = (p, x, z, yaw = 0, vx = 0, vz = 0, spin = 0) => ({
  p, index: 0, pos: [x, 0.4, z], fwd: [-Math.sin(yaw), 0, -Math.cos(yaw)], vel: [vx, 0, vz], angVel: [0, spin, 0],
  _yawImpulse(w) { this.angVel[1] += w; },
});
function collide(A, B) {
  const race = { events: [] };
  centre(race, A); centre(race, B); boxContact(race, A, B);
}
const energy = (c) => 0.5 * c.p.mass * (c.vel[0] ** 2 + c.vel[2] ** 2) + 0.5 * c.p.inertia[1] * c.angVel[1] ** 2;

test('a contact between two cars never adds energy and keeps their momentum', () => {
  const rnd = mulberry32(7), span = (a) => (rnd() * 2 - 1) * a;
  let hits = 0;
  for (let i = 0; i < 5000; i++) {
    const A = box(i & 1 ? LMH : F1, 0, 0, span(0.3), span(15), span(15), span(2));
    const B = box(i & 2 ? LMH : F1, span(2), span(5), span(i & 4 ? 3 : 0.1), span(15), span(15), span(2));
    const e0 = energy(A) + energy(B), va = A.vel[0], vaz = A.vel[2];
    const mom = (k) => A.p.mass * A.vel[k] + B.p.mass * B.vel[k], mx = mom(0), mz = mom(2);
    collide(A, B);
    if (A.vel[0] === va && A.vel[2] === vaz) continue;
    hits++;
    const e1 = energy(A) + energy(B);
    assert.ok(e1 <= e0 * (1 + 1e-9), `contact ${i}: ${e0.toFixed(1)} J before, ${e1.toFixed(1)} J after`);
    assert.ok(Math.abs(mom(0) - mx) < 1e-6 && Math.abs(mom(2) - mz) < 1e-6, `contact ${i}: momentum`);
  }
  assert.ok(hits > 500, `${hits} contacts`);
});

test('friction at an offset patch preserves the rebound speed without supplying energy', () => {
  const random = mulberry32(16);
  for (let i = 0; i < 12000; i++) {
    const soft = i % 3 === 2, mu = [0.3, 0.32, 0.55][i % 3];
    const vn = 0.001 + random() ** 3 * 90, vt = i % 5 ? (2 * random() - 1) * 80 : 0;
    let kn = 0, kt = 0, cross = 0;
    for (const p of i % 3 ? [LMH] : [LMH, F1]) {
      const a = random() * 2 * Math.PI, r = random() * p.reach, rx = r * Math.sin(a), rz = r * Math.cos(a);
      kn += 1 / p.mass + rx * rx / p.inertia[1];
      kt += 1 / p.mass + rz * rz / p.inertia[1];
      cross += rx * rz / p.inertia[1];
    }
    const { jn, jt } = contactImpulse(vn, vt, kn, kt, cross, mu, soft);
    const normal = vn - kn * jn - cross * jt, slip = vt - cross * jn - kt * jt;
    assert.ok(jn >= 0 && Math.abs(jt) <= mu * jn + 1e-8);
    assert.ok(Math.abs(normal + vn * rebound(vn) * (soft ? 0.3 : 1)) < 1e-9);
    assert.ok(jn * (vn + normal) + jt * (vt + slip) >= -1e-8);
    if (Math.abs(cross) < mu * kt) assert.ok(vt * slip >= -1e-9, 'sticking friction holds after slip stops');
  }
});

test('rounded corners just miss or touch at oblique angles in either car order', () => {
  const r = 0.2, [hx,,hz] = LMH.halfExtents, x = hx - r, z = hz - r;
  // From the core of the rear right corner to the opposing front left.
  const n = Math.SQRT1_2;
  for (const yaw of [-0.56, -0.38, 0, 0.18, 0.4, 0.57]) for (const gap of [0.01, -0.01]) {
    const c = Math.cos(yaw), s = Math.sin(yaw);
    const bx = x + x*c + z*s + n*(2*r + gap), bz = z + z*c - x*s + n*(2*r + gap);
    const a = box(LMH, 0, LMH.cgLocal[2]), b = box(LMH, bx + s*LMH.cgLocal[2], bz + c*LMH.cgLocal[2], yaw);
    centre({}, a); centre({}, b);
    assert.equal(boxContact({}, a, b, true), gap < 0);
    assert.equal(boxContact({}, b, a, true), gap < 0);
    collide(a, b);
    const push = -Math.max(0, -gap) * 0.85 * 0.5 * n;
    assert.ok(Math.abs(a.bcx - push) < 1e-10 && Math.abs(a.bcz - push) < 1e-10);
  }
});

test('exposed rail ends meet the rounded corner at the actual end of the rail', () => {
  const [hx,,hz] = LMH.halfExtents, r = 0.2, a = box(LMH, 0, LMH.cgLocal[2]);
  for (const gap of [0.01, -0.01]) {
    const d = (r + gap) * Math.SQRT1_2, x = hx - r + d, z = hz - r + d;
    const rail = { x, z, dx: 3, dz: 0, inv: 1/3, head: true, tail: true };
    let hits = 0;
    collideSegments(a, [rail], (rx, rz, px, pz, nx, nz, pen) => {
      assert.ok(Math.hypot(px - x, pz - z, nx + Math.SQRT1_2, nz + Math.SQRT1_2, pen + gap) < 1e-10);
      hits++;
    });
    assert.equal(hits, gap < 0 ? 1 : 0);
  }
});

test('a tap off the centre turns the struck car the right way', () => {
  for (const p of [LMH, F1]) {
    const [hx, , hz] = p.halfExtents, side = 2 * hx - 0.05, along = 2 * hz - 2, behind = 2 * hz - 0.05;
    // (positive yaw rate: the nose goes left)
    const yaw = (x, z, vx, vz) => { const B = box(p, 0, 0); collide(box(p, x, z, 0, vx, vz), B); return B.angVel[1]; };
    assert.ok(yaw(side, along, -3, 0) < -0.1, 'pushed left at the rear: the nose goes right');
    assert.ok(yaw(side, -along, -3, 0) > 0.1, 'pushed left at the front: the nose goes left');
    assert.ok(yaw(-side, along, 3, 0) > 0.1, 'pushed right at the rear: the nose goes left');
    assert.ok(yaw(1, behind, 0, -3) > 0, 'hit from behind on the right: the nose goes left');
    assert.ok(yaw(-1, behind, 0, -3) < 0, 'hit from behind on the left: the nose goes right');
    assert.ok(Math.abs(yaw(0, behind, 0, -3)) < 1e-9, 'hit square from behind: straight on');
  }
});

// The air's sideways push (m/s^2, + right) on a car flying well clear of the ground at speed v, slipping right by beta:
// what is left of its acceleration along its own right axis without gravity's share.
function sidePush(cls, v, beta) {
  const car = new Car(track, makeCarParams(classParams(cls)), 0, []);
  car.reset(600, 0, v);
  car.pos[1] += 50;
  for (let k = 0; k < 3; k++) car.vel[k] = v * (Math.cos(beta) * car.fwd[k] + Math.sin(beta) * car.right[k]);
  car.updateBasis();
  const r = [...car.right];
  car.step(1 / SIM_HZ);
  return car.accel[0] * r[0] + (car.accel[1] + G) * r[1] + car.accel[2] * r[2];
}

test('the air pushes a slipping car back in proportion to its sideslip angle, and not at all at zero', () => {
  const deg = Math.PI / 180;
  for (const cls of ['lmh', 'f1', 'gt3']) {
    assert.ok(Math.abs(sidePush(cls, 80, 0)) < 1e-3, `${cls}: none at zero`);
    const [a, b, c] = [1, 2, 4].map((d) => sidePush(cls, 80, d * deg));
    assert.ok(a < 0 && b < a && c < b, `${cls}: against the slip and growing (${a}, ${b}, ${c})`);
    assert.ok(Math.abs(b / a - 2) < 0.02 && Math.abs(c / b - 2) < 0.02, `${cls}: twice the angle, twice the force`);
    assert.ok(Math.abs(sidePush(cls, 80, -2 * deg) + b) < 1e-3, `${cls}: the same to either side`);
  }
});

// One step of a car flying level at 80 m/s in air this dirty: its downforce (N) and the body's pitching moment (N m).
function inAir(cls, dirty) {
  const car = new Car(track, makeCarParams(classParams(cls)), 0, []);
  car.reset(600, 0, 80);
  car.pos[1] += 50; car.dirtyAir = dirty;
  car.updateBasis();
  car.step(1 / SIM_HZ);
  return { p: car.p, down: car.aero.downforce, pitch: car.angVelB[0] * car.p.inertia[0] * SIM_HZ };
}

test('dirty air takes downforce, and at least as large a share of the front\'s as of the rear\'s', () => {
  for (const cls of ['lmh', 'f1', 'gt3']) {
    const clean = inAir(cls, 0), dirty = inAir(cls, 0.3), p = clean.p;
    const lost = clean.down - dirty.down;
    assert.ok(lost > 0, `${cls}: less downforce`);
    // moment = rear * b - front * a, and nothing else changed: the front axle's part of the loss
    const front = (p.b * lost - (clean.pitch - dirty.pitch)) / (p.a + p.b) / lost;
    assert.ok(front > p.aero.balance - 0.01, `${cls}: ${front.toFixed(3)} of the loss is the front's`);
  }
});

test('the aids\' estimate of the lateral grip follows the fitted set', () => {
  const est = (id) => {
    const car = new Car(track, makeCarParams(classParams('f1')), 0, []);
    const bare = car._latGrip(60);
    fitTyres(car, id, { stdSeconds: 1200, raceSeconds: 1200, length: 5000, lapSeconds: 90 });
    const g = car._latGrip(60);
    assert.ok(Math.abs(g / bare - car.tyres.k) < 1e-9, `${id}: the estimate scales with the set's grip`);
    car.tyres.k *= 0.8;
    assert.ok(Math.abs(car._latGrip(60) / g - 0.8) < 1e-9, `${id}: a worn set lowers it`);
    return g;
  };
  assert.ok(est('hard') < est('soft'));
});

test('a tyre holds most at its peak slip, and less past it the faster it slides', () => {
  for (const p of [LMH, F1]) {
    const T = makeTire(p.tire), grip = (kappa, v) => Math.abs(tireForce(T, -kappa, 0, 3000, 1, 1, v * kappa, 3000, {}).fx) / (3000 * T.muLongRatio);
    assert.ok(Math.abs(grip(T.kPeak, 60) - 1) < 1e-6);
    assert.ok(grip(1.5 * T.kPeak, 60) > 0.95, 'little is lost just past the peak');
    assert.ok(grip(1, 60) > 0.65 && grip(1, 60) < 0.75, `locked at 216 km/h: ${grip(1, 60).toFixed(2)}`);
    assert.ok(grip(1, 60) < grip(1, 20) && grip(1, 20) < grip(1, 2));
  }
});

test('without ABS a GT3 car on full brakes locks its front wheels, not its rear', () => {
  const car = new Car(track, makeCarParams(classParams('gt3')), 0, []);
  car.assists = { abs: 0, tc: 0, sc: 0, steerHelp: 0, autoGears: true, autoBoost: true };
  car.reset(0, 0, 240 / 3.6);
  car.input.brake = 1;
  let front = 0, rear = 0;
  for (let i = 0; i < SIM_HZ; i++) {
    car.step(1 / SIM_HZ);
    front = Math.max(front, -Math.min(car.wheels[0].kappa, car.wheels[1].kappa)); rear = Math.max(rear, -Math.min(car.wheels[2].kappa, car.wheels[3].kappa));
  }
  assert.ok(front > 0.5 && rear < 0.2, `the most slip in front ${front.toFixed(2)}, behind ${rear.toFixed(2)}`);
});

test('standing water floats a slick first, then an Inter, then a Wet, and a worn one sooner', () => {
  const grip = (id, v, wear = 0) => { const set = { compound: COMPOUNDS[id], wear: [wear] }; return wetRoadGrip(0.95, 0.95, set, 0, 0, v) / wetRoadGrip(0.95, 0.95, set, 0, 0, 0); };
  assert.ok(grip('soft', 50) < 0.95 && grip('inter', 50) === 1 && grip('wet', 62) === 1);
  assert.ok(grip('soft', 80) < grip('inter', 80) && grip('inter', 80) < grip('wet', 80) && grip('wet', 80) < 1);
  assert.ok(grip('wet', 70, 0.8) < grip('wet', 70));
});

test('film shifts the onset of lift, preserving the tune at reference depth and both limits', () => {
  for (const id of ['soft', 'inter', 'wet']) {
    const compound = COMPOUNDS[id], set = { compound, wear: [0] };
    const grip = (v, film) => wetRoadGrip(1, 1, set, 0, 0, v, film);
    const onset = 30 + 70 * compound.squirm;
    for (const film of [1e-5, 0.5 * REFERENCE_FILM, 2 * REFERENCE_FILM, 0.005]) {
      assert.equal(grip(0.9 * onset, film), grip(0));
      assert.ok(Math.abs(grip(1.1 * onset + 40, film) - grip(130)) < 1e-12);
    }
    const v = onset + 10;
    assert.equal(grip(v), grip(v, REFERENCE_FILM));
    assert.ok(grip(v, 1e-4) > grip(v) && grip(v) > grip(v, 0.002));
  }
});

test('the same contact and the same race give the same numbers', () => {
  const hit = () => { const A = box(LMH, 0.8, 4.6, 0.1, 1, -9, 0.2), B = box(F1, 0, 0, -0.05, 0, -4); collide(A, B); return [A, B].flatMap((c) => [...c.pos, ...c.vel, ...c.angVel]); };
  assert.deepEqual(hit(), hit());
  const run = () => {
    const race = new Race({ track, carCount: 4, playerSlot: -1, laps: 9, models: Array(4).fill({ class: 'lmh' }), flyingStart: { distance: 400 } });
    for (let i = 0; i < 300; i++) { race.step(1 / 60, null); race.clearEvents(); }
    return race.cars.flatMap((c) => [...c.pos, ...c.vel, ...c.quat, ...c.angVelB, c.raceDist]);
  };
  assert.deepEqual(run(), run());
});
