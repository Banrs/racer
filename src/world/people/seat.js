// At the wheel: the pelvis in the seat, the trunk leant back under the cockpit camera's eye, a boot on each pedal and both
// hands on the turning wheel. All in car model metres (right, up, aft).
import { DEG, clamp, lerp, smoothstep } from '../../core/math.js';
import { wheelOffset } from './cabin.js';
import { GRASP, mixGrasp } from './hands.js';
import { v3set, v3sub, m3vec, m3euler, m3fromAxisAngle, steerWheelInfo } from './rigmath.js';

// How a car seats its driver, in degrees: the pelvis leant back, the low and the high back rounding forward over it; the
// ankles from the pelvis (half their width, up, ahead) and the knees' spread; the elbows, [out, up, back] at rest, and the
// room for them to either side (m, their middle); the hands' height on the grips; how short the seat and belts press the trunk.
const SEAT = {
  lmp: { lean: 56, bend: [-14, -22], feet: [0.066, 0.05, -0.745], knee: 0, elbow: [0.42, -0.85, 0.30], room: 0.19 },
  f1: { lean: 61, bend: [-19, -24], feet: [0.058, 0.13, -0.72], knee: -0.02, elbow: [0.30, -0.90, 0.28], room: 0.19, hands: -0.025 },
  gt: { lean: 36, bend: [-14, -18], feet: [0.085, 0.02, -0.70], knee: 0.16, elbow: [0.42, -0.85, 0.30], room: 0.24 },
  rb17: { lean: 54, bend: [-30, -28], feet: null, knee: 0.55, elbow: [0.42, -0.85, 0.30], room: 0.19, hands: -0.012, press: 0.74 },
};
const seatOf = (model) => SEAT[model.driverRig ? 'rb17' : model.class === 'f1' ? 'f1' : model.class === 'gt3' ? 'gt' : 'lmp'];

// Hand over hand: past a third of a turn the hand that has gone under the wheel lets go and takes the other grip as it comes
// up on its side, and then the one over the top does the same. [lets go, has the other grip], degrees of lock.
const UNDER = [100, 154].map((d) => d * DEG), OVER = [156, 226].map((d) => d * DEG);

const V = Array.from({ length: 6 }, () => new Float64Array(3)), R = new Float64Array(9), shift = new Float64Array(4);
// The hand's goal on the wheel turned by `angle` (+ clockwise to the driver); `travel` < 0: the RB17's on its way to the column.
function steer(rig, G, i, wheel, S, angle, travel = 0) {
  const [radial, up, ahead, point, normal] = V, s = i ? 1 : -1, { pivot, axis, grip } = wheel, lock = Math.abs(angle), H = G.hand[i];
  const [from, to] = s * angle < 0 ? OVER : UNDER, moved = smoothstep(from, to, lock) + smoothstep(from + Math.PI, to + Math.PI, lock);
  const phase = moved % 1, off = Math.min(1, 6 * phase * (1 - phase)), at = angle - Math.sign(angle) * Math.PI * moved, rise = -s * at / DEG;
  m3fromAxisAngle(R, axis[0], axis[1], axis[2], at);
  for (let k = 0; k < 3; k++) ahead[k] = axis[k];
  m3vec(radial, R, v3set(radial, wheel.right[0] * s, wheel.right[1] * s, wheel.right[2] * s)); m3vec(up, R, wheel.up);
  // the hand rolls round the grip as it goes over the top or under, and as the wheel lies flat, to spare the wrist
  const carried = smoothstep(0.05, 0.5, -travel);
  const roll = (8 + 70 * carried + 0.10 * Math.max(0, rise) - 0.10 * Math.min(0, rise)) * DEG, c = Math.cos(roll), q = Math.sin(roll), [a, b] = grip.half, deep = Math.hypot(a * c, b * q) + 0.045 * off;
  // both on one grip for a moment, a hand's breadth apart
  const half = lock < 230 * DEG ? lock : lock - Math.PI, slide = lerp(S.hands ?? 0, -0.049, smoothstep(118 * DEG, 146 * DEG, half) * (1 - smoothstep(166 * DEG, 196 * DEG, half)));
  for (let k = 0; k < 3; k++) {
    normal[k] = -radial[k] * c + ahead[k] * q;
    point[k] = pivot[k] + radial[k] * grip.r + up[k] * slide - ahead[k] * grip.z - normal[k] * deep;
  }
  if (travel < 0) {
    wheelOffset(shift, travel); m3euler(R, shift[3], 0, 0);
    m3vec(point, R, v3sub(point, point, pivot)); m3vec(normal, R, normal); m3vec(up, R, up);
    for (let k = 0; k < 3; k++) point[k] += pivot[k] + shift[k];
  }
  rig.hold(G, i, point, normal, up, (20 - 0.25 * Math.max(0, rise - 30)) * DEG, 0.048 - b);
  const [out, high, back] = S.elbow, top = smoothstep(25, 150, rise), under = smoothstep(25, 120, -rise);
  v3set(H.elbow, s * (out + 0.35 * top - 0.25 * under), high + 0.30 * top + 0.3 * carried, back);
  mixGrasp(H.grasp, GRASP.rim, GRASP.open, off * 0.8);
  v3set(H.own, 1 - off, 0, S.room);
}

// Press through the ball of each boot, on the treads of the car's own pedals. The ribs are 11 mm above the inclined plate,
// the heels on the footrest. The sole keeps its distance along the normal of the turning tread: turned about the ankle
// alone it would lift the heel.
function pedal(G, i, load, ls, plate, [, Y, Z]) {
  const s = i ? 1 : -1, F = G.foot[i], angle = plate.travel * clamp(load || 0, 0, 1), rest = 69.5 * DEG, pitch = rest + angle, [px, py, pz] = plate.pivot;
  const high = (p) => Y + 0.252 + (0.080 * Math.cos(p) + 0.0735 * Math.sin(p)) * ls, z0 = Z - 1.0480 + (ls - 1) * 0.055, y = high(pitch);
  const c = Math.cos(angle), q = Math.sin(angle), reach = 0.35 * (high(rest) - py) + 0.937 * (z0 - pz);
  v3set(F.at, px + s * 0.020, y, pz + (reach - (0.35 * c - 0.937 * q) * (y - py)) / (0.35 * q + 0.937 * c));
  m3euler(F.turn, pitch, s * 0.06, 0);
}

// The seated goal: with the wheel at rest, or on its way (`travel`), for a driver still climbing in. Returns how short the
// seat presses the trunk.
function poseSeated(rig, G, profile, car, travel = 0) {
  const { model } = car, S = seatOf(model), rigged = model.driverRig, A = model.anchors, eye = A.seatEye ?? A.driverEye, [yaw = 0, pitch = 0, roll = 0] = car.headPose ?? [];
  // the eye level first, for the pelvis' place; then the head turns on the neck, and the belted body stays where it is
  rig.fit(profile, S.press); m3euler(G.hipsTurn, S.lean * DEG, 0, 0); v3set(G.bend, S.bend[0] * DEG, S.bend[1] * DEG, 0); G.bend[3] = 0; m3euler(G.head, 0, 0, 0);
  G.hips.fill(0); rig.lay(G); const e = rig.eye(V[0], G);
  v3sub(G.hips, eye, e);
  m3euler(G.head, pitch, yaw, roll);
  const load = [car.brake, car.throttle];
  for (const i of [0, 1]) {
    const s = i ? 1 : -1, F = G.foot[i];
    if (rigged) pedal(G, i, load[i], profile.legScale, rigged.pedals[i], rigged.station ?? [0, 0, 0]);
    else {
      const [half, up, ahead] = S.feet, p = clamp(load[i] || 0, 0, 1);
      v3set(F.at, G.hips[0] + s * half, G.hips[1] + up - p * 0.02, G.hips[2] + ahead * profile.legScale - p * 0.04); m3euler(F.turn, (67 - 16 * p) * DEG, -s * 4 * DEG, 0);
    }
    v3set(F.knee, s * S.knee, 1, -0.15); F.own.fill(0);
    steer(rig, G, i, steerWheelInfo(model), S, travel < 0 ? 0 : lerp(...steerWheelInfo(model).range, car.wheelSteer || 0), travel);
  }
  return S.press ?? 1;
}

export { poseSeated };
