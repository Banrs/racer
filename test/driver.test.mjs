// The driver: the stored body (MakeHuman CC0), the figure built from it, per-driver profiles, and the 73-joint rig and its solve.
import test from 'node:test';
import assert from 'node:assert/strict';
import { PZONE } from '../src/world/people/assets.js';
import { buildFigure } from '../src/world/people/figure.js';
import { FLEX_AT, HELMET_SLOT } from '../src/world/people/skeleton.js';
import { DRIVER_COUNT, PROFILES, driverProfile } from '../src/world/people/profiles.js';
import { BONE_COUNT, BONE, DriverRig, makeDriverPose } from '../src/world/people/rig.js';
import { solveTwoBoneIK, steerWheelInfo } from '../src/world/people/rigmath.js';
import { People } from '../src/render/people.js';
import { distantFigure } from '../tools/bake/driver.mjs';
import { readDriverBody } from '../tools/bake/driverbody.mjs';
import { CAR_FERRARI_499P } from '../src/world/cars/ferrari_499p.js';
import { CAR_FERRARI_SF26 } from '../src/world/cars/ferrari_sf26.js';
import { CAR_CATALOG, decodeCarGeometry } from '../src/world/carassets.js';
import { SightLines } from '../src/world/trackside/sightlines.js';
import { CarCamera, DriverHead } from '../src/game/camera.js';
import { Race } from '../src/sim/race.js';
import { circuitById, DEFAULT_CIRCUIT } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { course, posedVertex } from './helpers.mjs';

const body = readDriverBody(), figure = buildFigure(body);
const soles = Array.from(figure.zones.keys()).filter((i) => figure.zones[i] === PZONE.SOLE);
const rig = new DriverRig(body);

function skinPoint(pose, p, joints, weights) {
  const M = pose.bones;
  let x = 0, y = 0, z = 0;
  for (let k = 0; k < 4; k++) {
    const w = weights[k] / 255;
    if (w <= 0) continue;
    const o = joints[k] * 12;
    x += w * (M[o] * p[0] + M[o + 1] * p[1] + M[o + 2] * p[2] + M[o + 3]);
    y += w * (M[o + 4] * p[0] + M[o + 5] * p[1] + M[o + 6] * p[2] + M[o + 7]);
    z += w * (M[o + 8] * p[0] + M[o + 9] * p[1] + M[o + 10] * p[2] + M[o + 11]);
  }
  return [x, y, z];
}

const minSoleY = (pose, build = 0) => Math.min(...soles.map((i) => posedVertex(figure, pose, i, build)[1]));

test('the stored body decodes with 73 joints, whole skin weights, a build morph and two draped shapes of the overall', () => {
  assert.equal(body.bones.length, BONE_COUNT);
  const nv = body.zones.length;
  for (const k of ['positions', 'normals', 'buildDelta']) assert.equal(body[k].length, nv * 3);
  let maxDelta = 0;
  for (let i = 0; i < nv; i++) {
    const sum = body.weights[i * 4] + body.weights[i * 4 + 1] + body.weights[i * 4 + 2] + body.weights[i * 4 + 3];
    assert.equal(sum, 255, `vertex ${i} skin weights must sum to 255`);
    for (let k = 0; k < 4; k++) assert.ok(body.joints[i * 4 + k] < BONE_COUNT);
    assert.ok(body.zones[i] <= PZONE.TRIM);
    maxDelta = Math.max(maxDelta, Math.hypot(body.buildDelta[i * 3], body.buildDelta[i * 3 + 1], body.buildDelta[i * 3 + 2]));
  }
  assert.ok(maxDelta > 0.005 && maxDelta < 0.05, `realistic build morph range (${maxDelta.toFixed(4)} m)`);
  const { cloth } = body;
  assert.ok(cloth.count > 20000 && cloth.fine.length === cloth.corners.length * 4);
  for (const shape of [cloth.standing, cloth.seated]) {
    assert.equal(shape.length, cloth.count * 3);
    assert.ok(shape.every((v, q) => Math.abs(v - cloth.pattern[q]) < 0.25), 'the cloth hangs near its pattern');
  }
});

test('the figure is one sound mesh, and each index list runs belts, what the driver sees of themself, then the rest', () => {
  const { count, near, far, zones } = figure;
  for (const k of ['positions', 'normals', 'seat', 'seatNormals', 'pattern', 'build', 'hollow', 'seatHollow']) assert.ok(figure[k].every(Number.isFinite), k);
  for (let i = 0; i < count; i++) {
    assert.equal(figure.weights.subarray(i * 4, i * 4 + 4).reduce((a, b) => a + b), 255);
    for (let k = 0; k < 4; k++) assert.ok(figure.joints[i * 4 + k] <= HELMET_SLOT);
  }
  // the vertex format's ranges (render/people.js)
  assert.ok(figure.seat.every((v) => Math.abs(v) < 0.25) && figure.build.every((v) => Math.abs(v) < 0.04) && figure.pattern.every((v) => Math.abs(v) < 4));
  const harness = new Set([PZONE.BELT, PZONE.LOCK, PZONE.METAL]), unseen = new Set([PZONE.SHELL, PZONE.VISOR, PZONE.CARBON, PZONE.PAD]);
  for (const list of [near, far]) {
    assert.ok(list.indices.length % 3 === 0 && list.belts > 0 && list.own > list.belts && list.indices.length > list.own);
    assert.ok(list.indices.every((i) => i < count));
    list.indices.forEach((v, q) => {
      if (q < list.belts) assert.ok(harness.has(zones[v]));
      else { assert.ok(zones[v] !== PZONE.BELT); if (q < list.own) assert.ok(!unseen.has(zones[v]), `the driver's own view shows zone ${zones[v]}`); }
    });
  }
  assert.ok(near.indices.length / 3 < 160000 && far.indices.length / 3 < 36000, 'triangle budgets');
});

test('the distant figure is a quarter of the far one, keeps its outline, and leaves no material out', () => {
  const { far, zones, positions } = figure, distant = distantFigure(figure);
  assert.ok(distant.indices.length % 3 === 0 && distant.indices.length / 3 < 9000, 'triangles ' + distant.indices.length / 3);
  assert.deepEqual(distant.indices.subarray(0, distant.belts), far.indices.subarray(0, far.belts));
  const used = new Set(far.indices), extent = (list) => [0, 1, 2].flatMap((k) => list.reduce(([lo, hi], v) => [Math.min(lo, positions[v * 3 + k]), Math.max(hi, positions[v * 3 + k])], [Infinity, -Infinity]));
  assert.ok(distant.indices.every((v) => used.has(v)), 'only vertices of the far one');
  assert.deepEqual([...new Set(Array.from(distant.indices, (v) => zones[v]))].sort(), [...new Set(Array.from(far.indices, (v) => zones[v]))].sort());
  const a = extent(far.indices), b = extent(distant.indices);
  a.forEach((v, k) => assert.ok(Math.abs(v - b[k]) < 0.015, 'outline ' + (v - b[k])));
});

test('the helmet has the size of a real one, and the belts lie on the chest standing or seated', () => {
  const lo = [9, 9, 9], hi = [-9, -9, -9];
  for (let i = 0; i < figure.count; i++) if (figure.zones[i] === PZONE.SHELL) for (let k = 0; k < 3; k++) { const v = figure.positions[i * 3 + k]; lo[k] = Math.min(lo[k], v); hi[k] = Math.max(hi[k], v); }
  const [w, h, l] = hi.map((v, k) => v - lo[k]);
  assert.ok(w > 0.23 && w < 0.28 && h > 0.22 && h < 0.29 && l > 0.28 && l < 0.37, `helmet ${[w, h, l].map((v) => v.toFixed(3))}`);
  // over the breast, front to back: the belt within a few mm of the cloth beneath it, and in front of it
  const { cloth } = body;
  for (const shape of [0, 1]) for (const x of [-0.064, 0.064]) {
    let belt = Infinity, suit = Infinity;
    for (let i = 0; i < figure.count; i++) {
      const p = [0, 1, 2].map((k) => figure.positions[i * 3 + k] + shape * figure.seat[i * 3 + k]);
      if (figure.zones[i] === PZONE.BELT && Math.abs(p[0] - 0.0019 - x) < 0.012 && Math.abs(p[1] - 1.29) < 0.012) belt = Math.min(belt, p[2]);
    }
    const P = shape ? cloth.seated : cloth.standing;
    for (let i = 0; i < cloth.count; i++) if (Math.abs(P[i * 3] - 0.0019 - x) < 0.012 && Math.abs(P[i * 3 + 1] - 1.29) < 0.012) suit = Math.min(suit, P[i * 3 + 2]);
    assert.ok(belt < suit + 0.002 && belt > suit - 0.026, `belt ${belt.toFixed(4)} over cloth ${suit.toFixed(4)}`);
  }
});

test('20 driver profiles span realistic WEC/F1 statures and builds deterministically', () => {
  assert.equal(PROFILES.length, DRIVER_COUNT);
  const heights = new Set();
  for (let i = 0; i < DRIVER_COUNT; i++) {
    const p = driverProfile(i);
    assert.ok(p.height >= 1.68 && p.height <= 1.86);
    assert.ok(p.build >= -0.9 && p.build <= 0.9);
    assert.ok(p.shoulderScale >= 0.94 && p.shoulderScale <= 1.07);
    heights.add(p.height.toFixed(4));
  }
  assert.ok(heights.size >= 18, 'drivers have distinct statures');
  assert.deepEqual(driverProfile(0), driverProfile(DRIVER_COUNT));
});

test('Analytic 2-bone IK preserves exact segment lengths and reaches target along pole plane', () => {
  const A = [0, 1.4, 0], T = [0.22, 1.05, -0.32], pole = [0.4, -0.5, 0.8];
  const L1 = 0.28, L2 = 0.27;
  const B = [0, 0, 0], C = [0, 0, 0];
  solveTwoBoneIK(B, C, A, T, L1, L2, pole);
  const dAB = Math.hypot(B[0] - A[0], B[1] - A[1], B[2] - A[2]);
  const dBC = Math.hypot(C[0] - B[0], C[1] - B[1], C[2] - B[2]);
  const dCT = Math.hypot(C[0] - T[0], C[1] - T[1], C[2] - T[2]);
  assert.ok(Math.abs(dAB - L1) < 1e-6, `upper bone length preserved (${dAB})`);
  assert.ok(Math.abs(dBC - L2) < 1e-6, `lower bone length preserved (${dBC})`);
  assert.ok(dCT < 1e-5, `end effector hits reachable target (${dCT})`);
});

test('Le Mans start choreography produces finite matrices and grounded soles across wait, run, enter, fire, away', async () => {
  const poses = Array.from({ length: 4 }, makeDriverPose);      // (each remembers where its driver's boots stand)
  let pose = poses[0];
  const check = (label, soles, build) => {
    assert.ok(pose.bones.every(Number.isFinite), `${label}: finite bone matrices`);
    assert.ok(pose.helmet.every(Number.isFinite), `${label}: finite helmet matrix`);
    if (!soles) return;
    const sy = minSoleY(pose, build);
    assert.ok(sy >= -0.006 && sy <= 0.2, `${label}: boot sole over the road, no higher than a stride (minY=${sy.toFixed(4)}m)`);
  };
  // On foot: the live runners of an AI-only Le Mans start, from the mark to the door (the ground at y = 0)
  await prepareCircuit(circuitById(DEFAULT_CIRCUIT));
  const race = new Race({ track: getTrack(DEFAULT_CIRCUIT), carCount: 4, playerSlot: -1, start: 'lemans', models: Array(4).fill(CAR_FERRARI_499P), seed: 7 });
  const model = await decodeCarGeometry(CAR_FERRARI_499P), dCar = { model, wheelSteer: 0, throttle: 0, brake: 0 };
  const seen = new Set(), joints = [];
  for (let f = 0; f < 13 * 30; f++) {
    race.step(1 / 30, { throttle: 0, brake: 0, steer: 0 });
    race.clearEvents();
    race.cars.forEach((c, i) => {
      const st = race.boardStage(c), pr = driverProfile(i);
      if (st.stage === 'fire' && f % 10 || st.stage === 'away') return;
      dCar.pos = [c.pos[0], 0, c.pos[2]]; dCar.quat = c.quat;
      pose = poses[i];
      rig.pose(pose, { profile: pr, mode: st.stage, t: st.t, time: f / 30, runner: c.runner, doorOpen: race.doorOpen(c), groundY: () => 0, car: dCar });
      seen.add(st.stage);
      if (st.stage === 'enter') {                   // from the stride the run ended in, no joint is anywhere faster than 9 m/s
        const now = rig._posePos.map((p) => [...p]);
        joints[i]?.forEach((q, b) => assert.ok(Math.hypot(...q.map((x, k) => x - now[b][k])) < 0.3, `car ${i} enter t=${st.t.toFixed(2)}: joint ${b} jumps`));
        joints[i] = now;
      }
      check(`car ${i} ${st.stage} t=${st.t.toFixed(2)}`, st.stage === 'wait' || st.stage === 'run', pr.build);
    });
  }
  assert.ok(seen.has('wait') && seen.has('run') && seen.has('enter'), `the start reaches the door (${[...seen]})`);
  // In the car: climbing in, pulling the door shut, driving away
  const pr = driverProfile(0);
  const car = { pos: [0.94, 0, 0.34], quat: [0, 0, 0, 1], model, wheelSteer: 0, throttle: 0, brake: 0 };
  for (const [mode, t] of [['enter', 0.2], ['enter', 0.5], ['enter', 0.85], ['fire', 0.3], ['fire', 0.9], ['away', 1]]) {
    rig.pose(pose, { profile: pr, mode, t, time: 1.5, doorOpen: mode === 'enter' ? 1 : 0.4, car });
    check(`${mode} t=${t}`, false);
  }
});

test('the gloved thumb enters the handle opening and fingers curl behind each rim in either direction', async () => {
  // Centres of the thumb openings in each model, in mm along the wheel's right, up and aft axes.
  // The RB17 has a moulded thumb pocket with a back wall.
  const slots = { ferrari_sf26: [94, 0, -10], ferrari_499p: [101, 31, 27], ferrari_296gt3: [113, 46, 5],
    redbull_rb17: [103, 38, 22], alpenglow_arete_gt3: [112, 20, 6] };
  const pads = Array.from({ length: BONE_COUNT }, () => []), pose = makeDriverPose();
  for (let i = 0; i < figure.count; i++) if (figure.zones[i] === PZONE.GLOVE) {
    let best = i * 4;
    for (let k = best + 1; k < i * 4 + 4; k++) if (figure.weights[k] > figure.weights[best]) best = k;
    pads[figure.joints[best]].push(i);
  }
  for (const meta of CAR_CATALOG) {
    const model = await decodeCarGeometry(meta), w = steerWheelInfo(model), [x, y, z] = slots[model.id];
    const car = { model, pos: [0, 0, 0], quat: [0, 0, 0, 1] };
    for (const profile of PROFILES) for (const a of [-1.54, 0, 1.54]) {
      car.wheelSteer = a / w.range[1];
      rig.pose(pose, { mode: 'drive', profile, car });
      const c = Math.cos(a), s = Math.sin(a);
      for (const side of ['L', 'R']) {
        const pad = (joint) => {
          const p = [0, 0, 0], vertices = pads[BONE[joint + '3' + side]];
          for (const i of vertices) {
            const v = posedVertex(figure, pose, i, profile.build);
            for (let k = 0; k < 3; k++) p[k] += v[k] / vertices.length;
          }
          return p.map((v, k) => 1000 * (v - w.pivot[k]));
        };
        const r = side === 'L' ? -x : x;
        const target = w.right.map((v, k) => v * (c * r + s * y) + w.up[k] * (c * y - s * r) - w.axis[k] * z);
        const msg = [model.id, profile.id, a, side].join(' ');
        assert.ok(Math.hypot(...pad('thumb').map((v, k) => v - target[k])) < 7, msg + ' thumb out of slot');
        for (const finger of ['index', 'middle', 'ring', 'pinky']) {
          const depth = pad(finger).reduce((d, v, k) => d - v * w.axis[k], 0);
          assert.ok(depth < 1000 * w.grip.z - 8, msg + ' ' + finger + ' in front of rim');
        }
      }
    }
  }
});

test('Seated driving locks both gloved palms onto rotating 499P and SF-26 steering wheel grips', async () => {
  const pose = makeDriverPose();
  const pr = driverProfile(0);
  for (const meta of [CAR_FERRARI_499P, CAR_FERRARI_SF26]) {
    const carModel = await decodeCarGeometry(meta);
    const wheel = steerWheelInfo(carModel);
    for (const ws of [-0.14, 0, 0.14]) {
      rig.pose(pose, {
        profile: pr, mode: 'drive', t: 1,
        car: { pos: [0, 0, 0], quat: [0, 0, 0, 1], model: carModel, wheelSteer: ws, throttle: 0.6, brake: 0 },
      });
      assert.ok(pose.bones.every(Number.isFinite));
      assert.ok(pose.helmet.every(Number.isFinite));
      // Posed palms lie on the outside of the grips: half a bar and the pressed leather beyond the middle of them, within 2 cm
      const grip = wheel.grip.r + wheel.grip.half[0] + 0.005;
      const pL = skinPoint(pose, body.anchors.palmL, [BONE.handL, 0, 0, 0], [255, 0, 0, 0]);
      const pR = skinPoint(pose, body.anchors.palmR, [BONE.handR, 0, 0, 0], [255, 0, 0, 0]);
      const dL = Math.hypot(pL[0] - wheel.pivot[0], pL[1] - wheel.pivot[1], pL[2] - wheel.pivot[2]);
      const dR = Math.hypot(pR[0] - wheel.pivot[0], pR[1] - wheel.pivot[1], pR[2] - wheel.pivot[2]);
      assert.ok(Math.abs(dL - grip) < 0.018, `${carModel.id} ws=${ws}: left palm locked on grip (${dL.toFixed(4)}m)`);
      assert.ok(Math.abs(dR - grip) < 0.018, `${carModel.id} ws=${ws}: right palm locked on grip (${dR.toFixed(4)}m)`);
      // Verify steering turn actually rotates left hand higher/lower than right hand cleanly
      if (Math.abs(ws) > 0.1) assert.ok(Math.abs(pL[1] - pR[1]) > 0.14, `${carModel.id} ws=${ws}: hands rotate with wheel`);
      if (meta === CAR_FERRARI_499P) {
        // Verify helmet crown clears the 499P roofline (~1.02 m) and the seated eye is the cockpit camera's
        assert.ok(pose.helmet[7] + 0.13 < 0.99, `499P helmet clears roofline (top=${(pose.helmet[7] + 0.13).toFixed(3)}m)`);
        assert.ok(Math.hypot(...carModel.anchors.driverEye.map((v, k) => pose.eye[k] - v)) < 0.015, 'the seated driver looks from where the cockpit camera is');
      }
    }
  }
});

test('Live WASD Le Mans start: jump-start triggers DSQ, sprint to door requires E interaction to open & enter', async () => {
  const track = await course(DEFAULT_CIRCUIT);
  const models = Array.from({ length: 4 }, () => CAR_FERRARI_499P);
  // 1. Pressing W before lights out -> Jump-Start DSQ, and DSQ car is ranked last (not P1)!
  const r1 = new Race({ track, carCount: 4, playerSlot: 0, start: 'lemans', models, seed: 42 });
  assert.equal(r1.phase, 'grid');
  r1.step(0.1, { throttle: 1, brake: 0, steer: 0 });
  assert.equal(r1.player.disqualified, true, 'pressing W on red lights triggers DSQ');
  assert.ok(r1.events.some((e) => e.type === 'jumpStart' && e.dsq === true), 'emits jumpStart DSQ event');
  for (let i = 0; i < 240; i++) { r1.step(0.05, { throttle: 0, brake: 0, steer: 0 }); r1.clearEvents(); }
  assert.equal(r1.player.place, 4, 'DSQ car is ranked last, never P1');
  assert.equal(r1.order.at(-1), r1.playerIndex, 'DSQ car is at the back of race.order');

  // 2. Wait for lights out -> hold W to sprint up to the closed door -> door stays shut until E (interact) is pressed!
  const r2 = new Race({ track, carCount: 4, playerSlot: 0, start: 'lemans', models, seed: 42 });
  let guard = 0;
  while (r2.phase === 'grid' && guard++ < 400) r2.step(0.05, { throttle: 0, brake: 0, steer: 0 });
  assert.equal(r2.phase, 'racing');
  assert.equal(r2.player.disqualified, false);
  assert.equal(r2.boardStage(r2.player).stage, 'wait', 'driver waits on circle until W is pressed');
  let sawRun = false, sawPrompt = false, sawEnter = false, sawFire = false, sawAway = false;
  for (let i = 0; i < 120; i++) {
    r2.step(0.05, { throttle: 1, brake: 0, steer: 0 });
    const st = r2.boardStage(r2.player).stage;
    if (st === 'run') sawRun = true;
    if (r2.events.some((e) => e.type === 'doorPrompt' && e.car === r2.playerIndex)) sawPrompt = true;
    r2.clearEvents();
    if (r2.player.runner.nearDoor) break;
  }
  assert.ok(sawRun && sawPrompt && r2.player.runner.nearDoor, 'sprinting reaches left door and emits doorPrompt');
  assert.equal(r2.doorOpen(r2.player), 0, 'door stays closed until player interacts with E');
  assert.equal(r2.boardStage(r2.player).stage, 'run', 'driver does not auto-enter before pressing E');

  // Press E (interact: true) on a fast frame (dt < 1/360 s = 0 fixed steps), then step without interact held -> still opens!
  r2.step(0.001, { throttle: 0, brake: 0, steer: 0, interact: true });
  r2.step(0.005, { throttle: 0, brake: 0, steer: 0, interact: false });
  for (let i = 0; i < 200; i++) {
    r2.step(0.05, { throttle: 1, brake: 0, steer: 0 });
    const st = r2.boardStage(r2.player).stage;
    if (st === 'enter') sawEnter = true;
    if (st === 'fire') sawFire = true;
    if (st === 'away') { sawAway = true; break; }
  }
  assert.ok(sawEnter && sawFire && sawAway, `E interaction opens door and completes boarding (enter=${sawEnter} fire=${sawFire} away=${sawAway})`);
  for (let i = 0; i < 30; i++) r2.step(0.05, { throttle: 1, brake: 0, steer: 0 });
  assert.ok(r2.player.speed > 4, `car launches after live Le Mans boarding (speed=${r2.player.speed.toFixed(2)} m/s)`);
});

test('helmet impulse scales with closing speed, saturates, then settles. Seat rotation contributes at the eyes', () => {
  const kick = (dv, yaw = 0, eye = [0, 0, -0.5]) => {
    const c = { model: { anchors: { driverEye: eye } }, p: { cgLocal: [0, 0, 0] },
      vel: [0, 0, 0], angVelB: [0, 0, 0], quat: [0, 0, 0, 1], speed: 20, steer: 0,
      right: [1, 0, 0], up: [0, 1, 0], fwd: [0, 0, -1] };
    const h = new DriverHead(c);
    c.vel[0] = dv; c.angVelB[1] = yaw;
    let peak = 0, frame = 0, last = 0;
    for (let i = 0; i < 500; ++i) {
      h.update(1 / 360, c);
      const roll = h.sample(1)[2] * 180 / Math.PI;
      if (Math.abs(roll) > Math.abs(peak)) { peak = roll; frame = i; }
      assert.ok(Math.abs(roll - last) < 0.3);
      last = roll;
    }
    assert.ok(Math.abs(last) < 0.001 && frame >= 34 && frame <= 38);
    return peak;
  };
  const small = kick(1);
  assert.ok(small > 0.2 && Math.abs(kick(8) - 8 * small) < 1e-9);
  assert.ok(Math.abs(kick(0, 2) + small) < 1e-9);
  assert.ok(kick(45) > 3.4 && kick(45) <= 3.5);
});

// a car at rest at the origin on level ground, as cameraSubject() tells of it
const standing = () => ({ pos: [0, 0, 0], quat: [0, 0, 0, 1], wheels: Array.from({ length: 4 }, () => ({ pos: [0, 0, 0] })), headPose: [0, 0, 0, 0], speed: 0, forwardSpeed: 0, yawRate: 0, slip: 0, vy: 0 });

test('the chase camera keeps the car in the middle of the picture and turns with it, without lagging in a corner', () => {
  const cam = new CarCamera(CAR_FERRARI_499P.anchors, CAR_FERRARI_499P.dims, 'lmh'), dt = 1 / 60, speed = 55; cam.mode = 0;
  let yaw = 0, x = 0, z = 0, v = speed;
  for (let i = 0; i < 600; i++) {
    const rate = i < 100 ? 0 : i < 350 ? 0.6 : -0.6; yaw += rate * dt; v += (i % 200 < 100 ? 8 : -8) * dt;
    x -= Math.sin(yaw) * v * dt; z -= Math.cos(yaw) * v * dt;
    cam.update(dt, { ...standing(), pos: [x, 0, z], quat: [0, Math.sin(yaw / 2), 0, Math.cos(yaw / 2)], speed: v, forwardSpeed: v, yawRate: rate });
    const dx = x - cam.eye[0], dz = z - cam.eye[2], off = (dx * cam.world[0] + dz * cam.world[2]) / Math.hypot(dx, dz);      // along the picture's right
    if (i > 5) assert.ok(Math.abs(off) < 1e-3, `frame ${i}: the car is ${(off * 57.3).toFixed(2)} degrees off the middle`);
    const behind = yaw - Math.atan2(cam.world[8], cam.world[10]);
    // (a moment's smoothing where the turn begins or changes sides, and nothing left of it in the corner itself)
    const settled = i > 140 && i < 350 || i > 390;
    assert.ok(Math.abs(behind) < (settled ? 0.002 : 0.04), `frame ${i}: the camera is ${(behind * 57.3).toFixed(2)} degrees behind the car`);
  }
});

test('the chase arm anticipates a fence end without losing its aim or clipping through', () => {
  const walls = new SightLines();
  walls.add({ x: 0, y: 0, z: -100 }, { x: 0, y: 0, z: 0 }, 4, 1.075);
  for (const hz of [30, 60, 120]) {
    const cams = [walls, null].map(sightLines => {
      const c = new CarCamera({ chase: [0,.9,6] }, { wheelbase: 3.25, length: 5 }, 'lmh');
      c.mode = 0; c.sightLines = sightLines;
      return c;
    });
    const [cam, reference] = cams;
    const car = { ...standing(), speed: 50, forwardSpeed: 50, vel: [0,0,-50],
      quat: [0, Math.sin(-.39), 0, Math.cos(-.39)] };
    const a = [], b = [];
    let pitch = null, peak = 0;
    for (let frame = 0; frame < hz*2; frame++) {
      car.pos = [3, .38, 31 - 50*frame/hz];
      for (const c of cams) c.update(1/hz, car);
      if (cam.eye[2] <= 0) assert.ok(cam.eye[0] > .4, 'camera stays on the track side');
      const theta = Math.asin(cam.world[9]);
      if (pitch !== null) peak = Math.max(peak, Math.abs(theta-pitch)*hz);
      pitch = theta;
      cam.project(3, 1.23, car.pos[2], a);
      reference.project(3, 1.23, car.pos[2], b);
      assert.ok(Math.abs(a[1]-b[1]) < 1e-5);
    }
    assert.ok(reference.eye[0] < 0 && peak > 0 && peak < 3.5, `peak pitch rate ${peak} at ${hz} Hz`);
    for (let i = 0; i < 2*hz; i++) {
      car.pos[0] += 10/hz;
      for (const c of cams) c.update(1/hz, car);
    }
    assert.ok(Math.abs(cam.eye[0]-reference.eye[0]) < 1e-3);
  }
});

test('the camera clears an intervening crest, damps the descent and reports each change of mount once', () => {
  const cam = new CarCamera(CAR_FERRARI_499P.anchors, CAR_FERRARI_499P.dims, 'lmh');
  const car = standing(), tick = () => cam.update(1 / 60, car);
  tick(); assert.ok(cam.cut);
  const level = cam.eye[1];
  cam.ground = (_, z) => z > 3.5 && z < 4.5 ? 2.1 : 0;
  tick();
  assert.equal(cam.cut, false);
  assert.ok(cam.eye[1] * 2/3 + 0.85/3 > 2.64);
  const high = cam.eye[1];
  cam.ground = () => 0;
  tick(); assert.ok(cam.eye[1] > level && cam.eye[1] < high);
  for (let i = 0; i < 100; i++) tick();
  assert.ok(Math.abs(cam.eye[1] - level) < 0.001);
  for (const mount of [1, 2, 4, 0]) {
    cam.mode = mount;
    tick(); assert.equal(cam.cut, true);
    tick(); assert.equal(cam.cut, false);
  }
  cam.lookBack = true; tick(); assert.equal(cam.cut, true);
});

test('CarCamera raises driving cockpit cam, reflects active rear-view, limits sprint to chase & eye cam, and hands over cleanly', () => {
  const cam = new CarCamera(CAR_FERRARI_499P.anchors, CAR_FERRARI_499P.dims, 'lmh');
  const car = standing();

  // Driving cockpit cam sits +8.5 cm above raw anchor for clear road visibility over the steering wheel
  assert.ok(cam.rig.cockpit[1] > CAR_FERRARI_499P.anchors.cockpit[1] + 0.08, `raised 499P cockpit cam (y=${cam.rig.cockpit[1].toFixed(3)})`);

  // Rear-view in CHASE mirrors IN FRONT of the car (-Z) rather than jumping to T-cam!
  cam.mode = 0; // chase
  cam.lookBack = true;
  cam.update(0.016, car);
  assert.ok(cam.eye[2] < -4.0, `chase rear-view sits ahead of car (z=${cam.eye[2].toFixed(2)})`);

  // Rear-view in NOSE sits at rear bumper (+Z)
  cam.mode = 2; // nose
  cam.update(0.016, car);
  assert.ok(cam.eye[2] > 1.8 && cam.eye[1] < 0.75, `nose rear-view sits low at rear bumper (y=${cam.eye[1].toFixed(2)}, z=${cam.eye[2].toFixed(2)})`);

  // During Le Mans sprint: ONLY Chase and Eye cam exist via toggleLeMansView()
  cam.lookBack = false;
  cam.mode = 4; // cockpit
  cam.lemansView = 'chase';
  cam.reset();
  const eyePos = [-8, 1.5, 0];
  car.lemans = { stage: 'run', t: 0.4, driverPos: [-8, 0, 0], eyePos, headFwd: [1, 0, 0], headUp: [0, 1, 0], markPos: [-10, 0, 0], dDoor: 5, yaw: -Math.PI / 2 };
  cam.update(0.016, car);
  assert.ok(Math.hypot(cam.eye[0] - eyePos[0], cam.eye[2] - eyePos[2]) > 1.5, 'sprint chase cam sits behind runner');

  assert.equal(cam.toggleLeMansView(), 'eye');
  cam.update(0.016, car);
  assert.ok(Math.hypot(cam.eye[0] - eyePos[0], cam.eye[2] - eyePos[2]) > 1.0, 'toggling to the eye cam glides across (no cut)');
  for (let i = 0; i < 30; i++) cam.update(0.016, car);
  assert.ok(Math.hypot(cam.eye[0] - eyePos[0], cam.eye[1] - eyePos[1], cam.eye[2] - eyePos[2]) < 0.02, 'sprint eye cam sits inside driver eye');
  assert.equal(cam.toggleLeMansView(), 'chase');
  for (let i = 0; i < 30; i++) cam.update(0.016, car);

  // Entering the cockpit while in Chase NEVER forces into Eye view — stays cleanly in Chase!
  const enterEye = [-0.5, 1.1, -0.1];
  car.lemans = { stage: 'enter', t: 0.6, driverPos: [-0.5, 0, -0.1], eyePos: enterEye, headFwd: [0, 0, -1], headUp: [0, 1, 0], markPos: [-10, 0, 0], dDoor: 0, yaw: 0 };
  for (let i = 0; i < 30; i++) cam.update(0.03, car);
  const dChaseEnter = Math.hypot(cam.eye[0] - enterEye[0], cam.eye[1] - enterEye[1], cam.eye[2] - enterEye[2]);
  assert.ok(dChaseEnter > 1.5, `enter stage in Chase stays in Chase, never forced into eye view (dist=${dChaseEnter.toFixed(2)}m)`);

  // Mouse pan rotates camera cleanly during Le Mans start, and NEVER pans normal driving cameras!
  const prevX = cam.eye[0];
  cam.pan(200, -40, 0.016, false);
  cam.update(0.016, car);
  assert.ok(Math.abs(cam.panYaw) > 0.3 && Math.abs(cam.eye[0] - prevX) > 0.05, 'mouse pan orbits Le Mans chase camera');

  car.lemans = null;
  cam.mode = 0; // driving chase
  cam.reset();
  cam.update(0.016, car);
  const drvX = cam.eye[0], drvZ = cam.eye[2];
  cam.pan(300, -60, 0.016, false);
  cam.update(0.016, car);
  assert.ok(Math.hypot(cam.eye[0] - drvX, cam.eye[2] - drvZ) < 1e-4, 'driving camera ignores mouse pan once driving starts');

  // The car sits at the origin unrotated, so its model frame is the world frame. The body box: |x| < 1.05, |z| < 2.6, y < 1.32.
  const inBox = (e) => Math.abs(e[0]) < 1.05 && Math.abs(e[2]) < 2.6 && e[1] < 1.32 && e[1] > -0.3;
  const seated = CAR_FERRARI_499P.anchors.driverEye;
  const board = (stage, t, over = {}) => ({ stage, t, driverPos: [seated[0], 0, seated[2]], eyePos: seated, headFwd: [0, 0, -1], headUp: [0, 1, 0], markPos: [-10, 0, 0], dDoor: 0, yaw: null, ...over });
  const doorAt = (t) => 1 - Math.min(1, Math.max(0, (t - 0.06) / 0.42)) ** 2 * (3 - 2 * Math.min(1, Math.max(0, (t - 0.06) / 0.42)));
  // drive a hand-over: the end of 'enter', then 'fire'; returns the eye path with the door's opening at each sample
  const handOver = () => {
    const path = [];
    for (let t = 0.5; t <= 1.0001; t += 0.01) { car.lemans = board('enter', Math.min(1, t)); cam.update(1 / 60, car); path.push({ e: [...cam.eye], door: 1 }); }
    for (let t = 0; t <= 1.0001; t += 0.01) { car.lemans = board('fire', Math.min(1, t)); cam.update(1 / 60, car); path.push({ e: [...cam.eye], door: doorAt(t), fov: cam.fovY }); }
    const end = { e: [...cam.eye], fov: cam.fovY, fwd: [-cam.world[8], -cam.world[9], -cam.world[10]] };
    car.lemans = null; cam.update(1 / 60, car);
    const jump = Math.hypot(cam.eye[0] - end.e[0], cam.eye[1] - end.e[1], cam.eye[2] - end.e[2]);
    const turn = Math.acos(Math.min(1, -cam.world[8] * end.fwd[0] - cam.world[9] * end.fwd[1] - cam.world[10] * end.fwd[2]));
    return { path, jump, turn, dFov: Math.abs(cam.fovY - end.fov) };
  };

  // Chase -> chase driving camera, from the far (right) side of the car: over the car, never through it, and the glide
  // ends on the driving camera's first frame
  cam.mode = 0; cam.lemansView = 'chase'; cam.reset();
  cam.panYaw = Math.PI;
  let ho = handOver();
  assert.equal(cam.view, 'chase');
  assert.ok(ho.path.every((p) => !inBox(p.e)), 'chase hand-over from the far side passes over the car, not through it');
  assert.ok(ho.jump < 0.02 && ho.turn < 0.01 && ho.dFov < 0.002, `chase hand-over ends on the driving camera (jump ${ho.jump.toFixed(3)} m, turn ${ho.turn.toFixed(4)} rad)`);

  // Chase -> cockpit: in at the open door, through the doorway while it is still well open, and stays in
  cam.mode = 4; cam.lemansView = 'chase'; cam.reset();
  ho = handOver();
  const firstIn = ho.path.findIndex((p) => inBox(p.e));
  assert.ok(firstIn > 0, 'chase to cockpit ends inside the cabin');
  assert.ok(ho.path.slice(firstIn).every((p) => inBox(p.e)), 'once through the doorway the camera stays in the cabin');
  assert.ok(ho.path[firstIn].door > 0.5, `enters through the doorway while the door is open (${ho.path[firstIn].door.toFixed(2)})`);
  assert.ok(ho.jump < 0.02 && ho.turn < 0.01 && ho.dFov < 0.002, `cockpit hand-over ends on the driving camera (jump ${ho.jump.toFixed(3)} m)`);

  // Eye -> the cockpit (never out to the chase), whatever the player's driving camera was; the head stays hidden throughout
  cam.mode = 0; cam.lemansView = 'eye'; cam.reset();
  car.lemans = board('enter', 0.9); cam.update(1 / 60, car);
  let minW = 1;
  ho = handOver();
  for (const p of ho.path) assert.ok(Math.hypot(p.e[0] - seated[0], p.e[1] - seated[1], p.e[2] - seated[2]) < 0.15, 'eye hand-over stays in the driver\'s head');
  assert.equal(cam.view, 'cockpit', 'Eye view hands over to the cockpit camera');
  assert.ok(ho.jump < 0.02 && ho.turn < 0.01, 'eye hand-over ends on the cockpit camera');
  assert.equal(cam.cut, false);
  cam.update(1 / 60, car);
  assert.equal(cam.cut, false, 'the completed glide keeps its history on the following frame');
  car.lemans = board('fire', 0.5); cam.update(1 / 60, car); minW = Math.min(minW, cam.lmEyeWeight);
  assert.ok(minW > 0.9, 'the head is hidden while the camera is in it');

  // Before the green: the whole circuit from high above, then down into the Le Mans view by 0.3 s before the lights
  cam.mode = 0; cam.lemansView = 'chase'; cam.reset();
  const map = { cx: 300, cy: 0, cz: -200, radius: 900 };
  const wait = (toGreen) => ({ stage: 'wait', t: 0, driverPos: [-8, 0, 0], eyePos: [-8, 1.56, 0], headFwd: [1, 0, 0], headUp: [0, 1, 0], markPos: [-8, 0, 0], dDoor: 8, yaw: -Math.PI / 2, toGreen, map });
  car.lemans = wait(7); cam.update(1 / 60, car);
  assert.ok(cam.eye[1] > 900 && cam.lmEyeWeight === 0, `overview from high above the circuit (y=${cam.eye[1].toFixed(0)} m)`);
  let prevY = cam.eye[1], prevStep = Infinity, smooth = true;
  for (let tg = 7; tg > 0.2; tg -= 1 / 60) {
    car.lemans = wait(tg); cam.update(1 / 60, car);
    const step = prevY - cam.eye[1];
    if (step < -1e-6 || (tg < 2 && step > prevStep + 1e-6)) smooth = false;      // descends, slowing near the driver
    prevY = cam.eye[1]; prevStep = step;
  }
  assert.ok(smooth, 'the descent only goes down, and slows as it reaches the driver');
  const atView = [...cam.eye];
  car.lemans = wait(0.25); cam.update(1 / 60, car);
  car.lemans = { ...wait(0), toGreen: null, stage: 'wait' }; cam.update(1 / 60, car);
  assert.ok(Math.hypot(cam.eye[0] - atView[0], cam.eye[1] - atView[1], cam.eye[2] - atView[2]) < 1e-3 && Math.abs(cam.fovY - 58 * Math.PI / 180) < 1e-6,
    'the overview has landed on the chase view before the green, and the lights going out change nothing');
  car.lemans = null;
});

test('a driver returning to view starts motion history at the visible pose', () => {
  const people = new People(figure, 1), pose = makeDriverPose();
  people.setPose(0, pose, true, false);
  people.dirty = false;
  people.setPose(0, null, false, false);
  assert.equal(people.dirty, false);
  pose.bones.fill(3);
  people.setPose(0, pose, true, false);
  assert.deepEqual(people.prevBones, people.curBones);
  assert.deepEqual(people.prevBones.subarray(0, FLEX_AT + 8), Float32Array.from(pose.bones.subarray(0, FLEX_AT + 8)));
  assert.deepEqual(people.prevBones.subarray(HELMET_SLOT * 12, FLEX_AT), Float32Array.from(pose.helmet));
  pose.bones.fill(5);
  people.setPose(0, pose, true, false);
  assert.equal(people.prevBones[0], 3);
  assert.equal(people.curBones[0], 5);
});

test('far from the map origin, skinning keeps the same finger and helmet offsets across a frame', () => {
  const people = new People(figure, 1), pose = makeDriverPose();
  for (const x of [5341, 5342]) {
    pose.root.set([x, 92, -3999]);
    for (let j = 3; j < FLEX_AT; j += 12) {
      pose.bones[j] = x + .000065;
      pose.bones[j + 4] = 92 - .021;
      pose.bones[j + 8] = -3999.00013;
    }
    pose.flex.fill(.5);
    people.setPose(0, pose, true, false);
  }
  const n = FLEX_AT + pose.flex.length;
  assert.equal(people.prevBones[n], 5341);
  assert.equal(people.curBones[n], 5342);
  assert.deepEqual(people.prevBones.subarray(0, n), people.curBones.subarray(0, n));
  for (let j = 3; j < FLEX_AT; j += 12) {
    assert.ok(Math.abs(people.curBones[j] - .000065) < 1e-9);
    assert.ok(Math.abs(people.curBones[j + 4] + .021) < 1e-9);
    assert.ok(Math.abs(people.curBones[j + 8] + .00013) < 1e-9);
  }
  assert.ok(people.curBones.subarray(FLEX_AT, n).every(v => v === .5));
});
