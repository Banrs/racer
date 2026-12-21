// The driver, the cockpit rig and the render upload must agree in model
// space. Sample the actual weighted skin and articulated controls.
import test from 'node:test';
import assert from 'node:assert/strict';
import { loadDriverBody, loadDriverHelmet, PZONE } from '../src/world/people/assets.js';
import { BONE, BONE_COUNT, DriverRig, makeDriverPose } from '../src/world/people/rig.js';
import { PROFILES } from '../src/world/people/profiles.js';
import { doorOpenAt, doorPoint, steerWheelInfo, strideLength } from '../src/world/people/rigmath.js';
import { cabinTravel, wheelOffset } from '../src/world/people/cabin.js';
import { PADDLE, RETURN } from '../src/world/people/rb17entry.js';
import { buildRB17Car } from '../src/world/cars/rb17.js';
import { cabinParts, packBelt } from '../src/render/cabinMotion.js';
import { Cars } from '../src/render/cars.js';
import { RoadControls } from '../src/game/roadControls.js';

const [body, helmet] = await Promise.all([loadDriverBody(), loadDriverHelmet()]);
const rig = new DriverRig(body), pose = makeDriverPose();
const model = buildRB17Car({ sections: ['greenhouse', 'cockpit'] });
const wheel = steerWheelInfo(model), { pedals, belt } = model.driverRig;
const car = { model, pos: [0, 0, 0], quat: [0, 0, 0, 1], wheelSteer: 0, throttle: 0, brake: 0 };

function sample(profile, mode, t, controls, runner) {
  rig.pose(pose, { mode, profile, t, time: t, doorOpen: doorOpenAt(mode, t), car: { ...car, ...controls }, runner });
}
function point(m, i, p) {
  return [0, 4, 8].map(k => {
    const j = 12 * i + k;
    return m[j] * p[0] + m[j + 1] * p[1] + m[j + 2] * p[2] + m[j + 3];
  });
}
const palm = side => point(pose.bones, BONE['hand' + side], body.anchors['palm' + side]);
const distance = (a, b) => Math.hypot(...a.map((v, i) => v - b[i]));
const soles = Array.from(body.zones.keys()).filter(i => body.zones[i] === PZONE.SOLE);
function skin(i, build) {
  const p = [0, 1, 2].map(k => body.positions[3 * i + k] + build * body.buildDelta[3 * i + k]);
  const out = [0, 0, 0];
  for (let j = 4 * i; j < 4 * i + 4 && body.weights[j]; j++) {
    const q = point(pose.bones, body.joints[j], p);
    for (let k = 0; k < 3; k++) out[k] += q[k] * body.weights[j] / 255;
  }
  return out;
}

test('RB17 drivers sit at the model eye and turning the head leaves the seat and grips fixed', () => {
  for (const profile of PROFILES) {
    sample(profile, 'drive', 1);
    assert.ok(distance(pose.eye, model.anchors.driverEye) < .002);
    const hips = point(pose.bones, BONE.hips, rig.restHead[BONE.hips]);
    assert.ok(distance(hips, [-.203, .339, -.241]) < .012);
    const before = pose.bones.slice(), view = pose.headFwd.slice();
    sample(profile, 'drive', 1, { headPose: [.32, -.05, .05] });
    assert.ok(distance(view, pose.headFwd) > .25);
    assert.deepEqual(pose.bones.slice(0, 12), before.slice(0, 12));
    const body = [BONE.upperArmL * 12, BONE_COUNT * 12];     // (the helmet's matrix, after the bones, turns with the head)
    assert.deepEqual(pose.bones.slice(...body), before.slice(...body));
  }
});

test('RB17 steering follows the tilted column through both locks and keeps a hand on the yoke during handovers', () => {
  for (const profile of PROFILES) {
    for (let i = -55; i <= 55; i++) {
      const steer = i / 100, angle = steer * wheel.angle1;
      sample(profile, 'drive', 1, { wheelSteer: steer });
      const lateral = [Math.cos(angle), wheel.axis[2] * Math.sin(angle), -wheel.axis[1] * Math.sin(angle)];
      const grips = [-.141, .141].map(r => wheel.pivot.map((x, k) => x + lateral[k] * r));
      const left = palm('L'), right = palm('R');
      assert.ok(distance(left, right) > .10, 'hands occupy different parts of the grip');
      const gaps = [left, right].flatMap(p => grips.map(g => distance(p, g)));
      // At handover both palms move along the length of the same grip.
      assert.ok(Math.min(...gaps) < .068, 'lost both grips at ' + steer);
      if (Math.abs(angle) < 1.11) assert.ok(Math.max(gaps[0], gaps[3]) < .037);
    }
  }
});

test('the tread under the ball of each boot follows its own pedal, with both heels planted', () => {
  for (const profile of PROFILES) {
    for (const [brake, throttle] of [[0, 0], [1, 0], [.35, .65], [0, 1]]) {
      sample(profile, 'drive', 1, { brake, throttle });
      const nearest = [Infinity, Infinity], floor = [Infinity, Infinity];
      for (const i of soles) {
        const k = Number(body.positions[3 * i] > 0);
        const [x, y, z] = skin(i, profile.build);
        floor[k] = Math.min(floor[k], y);
        // Undo the animated hinge and measure in the tread coordinates
        // from cockpit.js. The top rib is 37 x 5 mm, 11.2 mm proud.
        const [px, py, pz] = pedals[k].pivot;
        if (Math.abs(x - px) > .018) continue;
        const a = pedals[k].travel * (k ? throttle : brake), c = Math.cos(a), s = Math.sin(a);
        const h = py + (y - py) * c + (z - pz) * s - .345;
        const d = pz + (z - pz) * c - (y - py) * s + 1.145;
        if (Math.abs(.937 * h - .35 * d - .054) > .002) continue;
        nearest[k] = Math.min(nearest[k], .35 * h + .937 * d - .0112);
      }
      for (let k = 0; k < 2; k++) {
        assert.ok(Math.abs(nearest[k]) < .0015, 'boot ' + k + ' missed the tread by ' + nearest[k]);
        assert.ok(Math.abs(floor[k] - .251) < .002);
      }
    }
  }
});

test('boarding keeps the moving door and quick-release wheel in hand through the latch', () => {
  for (const profile of PROFILES) {
    for (const [stage, t, hold] of [['enter', .07, PADDLE], ['enter', .10, PADDLE], ['enter', .99, RETURN], ['fire', .13, RETURN]]) {
      sample(profile, stage, t);
      const target = doorPoint(wheel, hold, doorOpenAt(stage, t));
      assert.ok(distance(palm('L'), target) < .002, 'hand lost the door on ' + stage);
    }
    for (const [stage, t] of [['enter', .837], ['enter', .91], ['fire', .10], ['fire', .30], ['fire', .52]]) {
      sample(profile, stage, t);
      const offset = wheelOffset([], cabinTravel(stage, t));
      const grip = wheel.pivot.map((x, k) => x + offset[k] + (k === 0 ? .141 : 0));
      assert.ok(distance(palm('R'), grip) < .037);
    }
  }
  assert.equal(cabinTravel('run', .9), -1);
  assert.equal(cabinTravel('enter', 1), cabinTravel('fire', 0));
  assert.deepEqual(wheelOffset([], 0), [0, 0, 0, 0]);
  assert.equal(cabinTravel('fire', 1), cabinTravel('away', 1));
});

test('RB17 boarding clears the roof spine and remains continuous through both handoffs', () => {
  // Sample the inside edge of the fixed roof beside the open door.
  // A helmet clearing the outer surface can still catch this lip.
  const { positions, parts } = model.body;
  // The aperture narrows at both ends. Keep its section at each
  // longitudinal sample, since the rear corner is below the spine.
  const roof = Array.from({ length: 55 }, () => ({ edge: Infinity, low: Infinity }));
  for (let i = 0; i < parts.length; i++) {
    if (parts[i] || positions[3 * i + 1] < .9) continue;
    const [x, y, z] = positions.subarray(3 * i, 3 * i + 3);
    if (x < -.25 || x > .01 || z >= 0 || z <= -.55) continue;
    const row = roof[Math.floor(-z * 100)];
    row.edge = Math.min(row.edge, x);
    row.low = Math.min(row.low, y);
  }
  assert.ok(roof.filter(row => isFinite(row.edge)).length > 45);
  const points = [];
  for (let i = 0; i < helmet.positions.length; i += 3 * 73) {
    points.push(helmet.positions.subarray(i, i + 3));
  }
  for (const profile of PROFILES) {
    let last;
    for (const [stage, steps, maxMove, maxTurn] of [['enter', 240, .095, .30], ['fire', 90, .052, .235], ['away', 1, .00001, .00001]]) {
      for (let j = 0; j <= steps; j++) {
        const t = j / steps;
        sample(profile, stage, t);
        if (stage === 'enter' && t >= .77 && t < .86) {
          for (const p of points) {
            const [x, y, z] = point(pose.helmet, 0, p);
            const row = roof[Math.floor(-z * 100)];
            assert.ok(row && (x < row.edge - .01 || y < row.low - .01),
              'helmet at ' + [x, y, z] + ' near ' + JSON.stringify(row) + ' frame ' + j);
          }
        }
        if (last) {
          for (let i = 0; i < rig._posePos.length; i++) {
            // Frobenius distance between rotation matrices = sqrt(8) sin(turn / 2).
            const move = distance(rig._posePos[i], last.p[i]), turn = distance(rig._poseRot[i], last.r[i]);
            const msg = profile.id + ' ' + stage + ' frame ' + j + ' bone ' + i;
            assert.ok(move < (j ? maxMove : .00001), msg + ' translation ' + move);
            assert.ok(turn < (j ? Math.SQRT2 * 2 * Math.sin(maxTurn / 2) : .00001), msg + ' rotation ' + turn);
          }
        }
        last = { p: rig._posePos.map(v => v.slice()), r: rig._poseRot.map(v => v.slice()) };
      }
    }
  }
});

test('automatic boarding owns only the driver door, then gives it back without a queued opening', () => {
  const controls = new RoadControls(), rs = {};
  controls.handle({ door: true, passengerDoor: true }, 0);
  for (const [stage, t] of [['enter', .15], ['enter', .5], ['fire', .3], ['fire', 1]]) {
    rs.door = doorOpenAt(stage, t);
    controls.pose(rs, .4, 0, 1, true);
    assert.equal(rs.door, doorOpenAt(stage, t));
    assert.ok(rs.passengerDoor > 0);
    assert.notEqual(rs.wiper, 0);
  }
  controls.pose(rs, .1, 0, 0);
  assert.equal(rs.door, 0);
  controls.handle({ door: true }, 0);
  controls.pose(rs, .4, 0, 0);
  assert.ok(rs.door > 0);
});

test('cabin motion uses distinct render bindings and preserves the passenger hardware and source mesh', () => {
  const before = model.body.parts.slice();
  const tags = cabinParts(model.body, model.driverRig);
  assert.deepEqual(model.body.parts, before);
  const expected = new Set();
  for (const { first, count } of [...pedals, belt]) {
    const tag = tags[first];
    assert.ok(tag && !before.includes(tag));
    assert.ok(tags.subarray(first, first + count).every(v => v === tag));
    expected.add(tag);
  }
  assert.equal(expected.size, 3);
  assert.equal(tags.reduce((n, tag, i) => n + Number(tag !== before[i]), 0), belt.count + pedals[0].count + pedals[1].count);
  const buf = new ArrayBuffer(32 * (belt.first + belt.count));
  const f32 = new Float32Array(buf), i16 = new Int16Array(buf);
  packBelt({ f32, i16 }, belt);
  let payout = 0;
  for (let k = 0; k < belt.count; k++) {
    const i = belt.first + k;
    assert.equal(f32[i * 8 + 5], belt.motion[3 * k]);
    assert.equal(f32[i * 8 + 6], belt.motion[3 * k + 1]);
    assert.ok(Math.abs(i16[i * 16 + 9] * Math.PI / 32767 - belt.motion[k * 3 + 2]) < .00005);
    payout = Math.max(payout, Math.abs(f32[i * 8 + 6]));
  }
  assert.ok(payout > .15);

  const cars = new Cars(model, 1);
  cars.setCabin(0, 0, 0, -1);
  assert.deepEqual(cars.liveries.slice(20, 23), cars.liveries.slice(24, 27));
  cars.fresh[0] = 0;
  cars.setCabin(0, .5, .25, 1);
  assert.deepEqual([...cars.liveries.slice(24, 27)], [0, 0, -1]);
  cars.setCabin(0, .5, .25, 1);
  assert.deepEqual([...cars.liveries.slice(24, 27)], [.5, .25, 1]);
});


test('boots plant through a walk and sprint, and hanging wrists stay continuous', () => {
  const left = soles.filter(i => body.positions[3 * i] < 0 && i % 2 === 0);
  for (const speed of [.6, 3.7, 7]) {
    let last, lastRot, slip = 0, planted = 0;
    for (let j = 0; j <= 160; j++) {
      const phase = j / 160;
      sample(PROFILES[0], 'run', phase, {}, { x: 0, z: -phase * strideLength(speed), yaw: 0, phase, speed });
      const ps = left.map(i => skin(i, 0));
      let k = 0;
      for (let i = 1; i < ps.length; i++) if (ps[i][1] < ps[k][1]) k = i;
      assert.ok(ps[k][1] >= -.002);
      if (ps[k][1] <= .008) {
        planted++;
        // Compare the same vertex across frames as the contact rolls
        // along the sole. The lowest point can change at each sample.
        if (last && last[k][1] < .008) slip += Math.abs(ps[k][2] - last[k][2]);
      }
      const hand = rig._poseRot[BONE.handL];
      if (lastRot) assert.ok(distance(lastRot, hand) < .22);
      lastRot = hand.slice();
      last = ps;
    }
    assert.ok(planted >= (speed < 1 ? 80 : 35));
    assert.ok(slip < .032, 'planted foot moved ' + slip + ' m at ' + speed + ' m/s');
  }
});
