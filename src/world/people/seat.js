// At the wheel: the pelvis in the seat, the trunk leant back under the cockpit camera's eye, a boot on each pedal and both
// hands on the turning wheel. All in car model metres (right, up, aft).
import { DEG, clamp, lerp, smoothstep } from '../../core/math.js';
import { wheelOffset } from './cabin.js';
import { GRASP, mixGrasp, WHEEL_HOLD } from './hands.js';
import { v3set, v3sub, m3vec, m3euler, m3fromAxisAngle, steerWheelInfo } from './rigmath.js';

// How a car seats its driver, in degrees: the pelvis leant back, the low and the high back rounding forward over it; the
// ankles from the pelvis (half their width, up, ahead) and the knees' spread; the elbows, [out, up, back] at rest, and the
// room for them to either side (m, their middle); hand height when inverted; how short the seat and belts press the trunk.
const SEAT = {
  lmp: { lean: 56, bend: [-14, -22], feet: [0.066, 0.05, -0.745], knee: 0, elbow: [0.42, -0.85, 0.30], room: 0.19, hands: -0.035 },
  f1: { lean: 61, bend: [-19, -24], feet: [0.058, 0.13, -0.72], knee: -0.02, elbow: [0.30, -0.90, 0.28], room: 0.19, hands: -0.025 },
  gt: { lean: 36, bend: [-14, -18], feet: [0.085, 0.02, -0.70], knee: 0.16, elbow: [0.42, -0.85, 0.30], room: 0.24 },
  rb17: { lean: 54, bend: [-30, -28], feet: null, knee: 0.55, elbow: [0.42, -0.85, 0.30], room: 0.19, hands: -0.012, press: 0.74 },
};
const seatOf = (model) => SEAT[model.driverRig ? 'rb17' : model.class === 'f1' ? 'f1' : model.class === 'gt3' ? 'gt' : 'lmp'];

const V = Array.from({ length: 4 }, () => new Float64Array(3)), R = new Float64Array(9), shift = new Float64Array(4);

// Clockwise to the driver. During a handover the lower hand goes first, followed by the upper hand.
// Negative travel carries the RB17 wheel from the passenger seat to the column.
function steer(rig, G, i, wheel, S, angle, travel, fit) {
  const [radial, up, point, normal] = V, s = i ? 1 : -1, { pivot, axis, grip } = wheel, H = G.hand[i];
  const over = s * angle < 0, lock = Math.abs(angle) / DEG, carried = smoothstep(0.05, 0.5, -travel);
  const release = fit ? Math.max(smoothstep(0.03, 0.30, -travel), over ? smoothstep(151, 191, lock) : smoothstep(89, 109, lock)) : 1;
  let at = angle, rise = -s * angle / DEG, off = 0, x, y, z, tilt, cr, sr, cf, sf, past = 0.028;
  if (!release) {
    // A closed grip stays rigid in the wheel frame, including both thumbs in their slots.
    ({ x, y, z, tilt, cr, sr, cf, sf } = fit);
    H.grasp.set(fit.digits);
  } else {
    const t = over ? smoothstep(156, 250, lock) : smoothstep(96, 158, lock);
    at -= Math.sign(angle) * Math.PI * t;
    rise = -s * at / DEG;
    off = 1 - (2 * t - 1) ** 10;
    const [a, b] = grip.half, roll = (8 + 70 * carried + 0.1 * Math.abs(rise)) * DEG;
    const c = Math.cos(roll), q = Math.sin(roll);
    const deep = Math.hypot(a * c, b * q) + 0.064 * off - 0.047 * (4 * t * (1 - t)) ** 2;
    // One hand holds the inverted rim as the other withdraws. Leave room for both palms.
    const together = smoothstep(118, 146, lock) * (1 - smoothstep(181, 209, lock));
    x = grip.r + c * deep;
    y = lerp(S.hands ?? 0, -0.070 + 0.022 * smoothstep(153, 166, lock), together);
    z = grip.z + 0.017 * off + q * deep;
    tilt = (20 - 0.25 * Math.max(0, rise - 30)) * DEG;
    past = 0.048 - b;
    cr = 1; sr = 0; cf = c; sf = q;
    mixGrasp(H.grasp, GRASP.rim, GRASP.open, off * 0.8);
    if (release < 1) {
      const rake = fit.rake * (1 - release), face = lerp(fit.roll, roll, release);
      cr = Math.cos(rake); sr = Math.sin(rake); cf = Math.cos(face); sf = Math.sin(face);
      x = lerp(fit.x, x, release); y = lerp(fit.y, y, release); z = lerp(fit.z, z, release);
      tilt = lerp(fit.tilt, tilt, release); past = lerp(0.028, past, release);
      mixGrasp(H.grasp, fit.digits, H.grasp, release);
      if (over) {
        // Extend the thumb out of the slot before sliding the palm past the spoke.
        const lift = 4 * release * (1 - release);
        y -= 0.7 * (fit.y + 0.052) * lift;
        H.grasp[0] -= 23 * lift; H.grasp[3] += 6 * lift;
      }
    }
  }
  m3fromAxisAngle(R, axis[0], axis[1], axis[2], at);
  m3vec(radial, R, wheel.right); m3vec(up, R, wheel.up);
  for (let k = 0; k < 3; k++) {
    const r = radial[k] * s;
    point[k] = pivot[k] + r * x + up[k] * y - axis[k] * z;
    normal[k] = axis[k] * sf - (r * cr + up[k] * sr) * cf;
    up[k] = up[k] * cr - r * sr;
  }
  if (travel < 0) {
    wheelOffset(shift, travel); m3euler(R, shift[3], 0, 0);
    m3vec(point, R, v3sub(point, point, pivot)); m3vec(normal, R, normal); m3vec(up, R, up);
    for (let k = 0; k < 3; k++) point[k] += pivot[k] + shift[k];
  }
  rig.hold(G, i, point, normal, up, tilt, past);
  const [out, high, back] = S.elbow, top = smoothstep(25, 150, rise), under = smoothstep(25, 120, -rise);
  v3set(H.elbow, s * (out + 0.35 * top - 0.25 * under), high + 0.30 * top + 0.3 * carried, back);
  v3set(H.own, 1 - 0.25 * off, 0.18 * off, S.room);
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
  // The neutral eye relative to the pelvis depends only on the fitted driver and seat.
  let fit = rig.eyes.get(profile);
  if (!fit || fit.seat !== S) {
    G.hips.fill(0); rig.lay(G);
    fit = { seat: S, eye: rig.eye(new Float64Array(3), G) };
    rig.eyes.set(profile, fit);
  }
  v3sub(G.hips, eye, fit.eye);
  m3euler(G.head, pitch, yaw, roll);
  const wheel = steerWheelInfo(model), hold = WHEEL_HOLD[model.id], angle = travel < 0 ? 0 : lerp(...wheel.range, car.wheelSteer || 0);
  for (const i of [0, 1]) {
    const s = i ? 1 : -1, F = G.foot[i], load = i ? car.throttle : car.brake;
    if (rigged) pedal(G, i, load, profile.legScale, rigged.pedals[i], rigged.station ?? [0, 0, 0]);
    else {
      const [half, up, ahead] = S.feet, p = clamp(load || 0, 0, 1);
      v3set(F.at, G.hips[0] + s * half, G.hips[1] + up - p * 0.02, G.hips[2] + ahead * profile.legScale - p * 0.04); m3euler(F.turn, (67 - 16 * p) * DEG, -s * 4 * DEG, 0);
    }
    v3set(F.knee, s * S.knee, 1, -0.15); F.own.fill(0);
    steer(rig, G, i, wheel, S, angle, travel, hold);
  }
  return S.press ?? 1;
}

export { poseSeated };
