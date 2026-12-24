// Fitting the driver to the existing two-seat tub. A car with the same seat elsewhere (the Arête) gives its driverRig a
// `station`, how far everything the driver touches stands from the RB17's.
// All points are in car
// model metres (right, up, aft), as are the door and column actuators.
import { DEG, clamp, lerp, smoothstep } from '../../core/math.js';
import { cabinTravel, wheelOffset } from './cabin.js';
import { RB17_ENTRY } from './rb17entry.js';
import { BONE } from './skeleton.js';
import { v3set, v3sub, v3norm, m3mul, m3mulT, m3euler, m3fromAxisAngle, m3vec, steerWheelInfo } from './rigmath.js';

const HOME = [0, 0, 0];

// Plant the pelvis in the middle of the cushion. The reclined rest offsets
// are not those of a figure standing in an A-pose. In particular the upper
// back rounds over the insert and the chin clears the chest. Retarget the
// lumbar chain *between* the seat and the helmet. Looking into a corner
// then rotates about the neck without dragging the hips, knees or hands.
function sit(rig, profile, car) {
  const { heightScale: hs, legScale: ls } = profile, width = hs * profile.shoulderScale;
  const p = rig._posePos, R = rig._poseRot, scale = rig._boneScale;
  const eye = car.model.anchors.driverEye, x = eye[0], [, Y, Z] = car.model.driverRig.station ?? HOME;
  const dz = 0.36 * (ls - 1), lift = 0.064 * (hs - 1);
  v3set(p[BONE.hips], x, Y + 0.339, Z - 0.241 + dz);
  v3set(p[BONE.spine], x, Y + 0.374, Z - 0.216 + dz * 0.6);
  v3set(p[BONE.chest], x, Y + 0.444, Z - 0.185 + dz * 0.3);
  v3set(p[BONE.upperChest], x, Y + 0.530 + lift, Z - 0.146);
  m3euler(R[BONE.hips], 35 * DEG, 0, 0);
  m3euler(R[BONE.spine], 22 * DEG, 0, 0);
  m3euler(R[BONE.chest], 15 * DEG, 0, 0);
  m3euler(R[BONE.upperChest], 8 * DEG, 0, 0);
  for (let i = BONE.hips; i <= BONE.upperChest; i++) scale[i] *= 0.90;
  v3set(p[BONE.clavicleL], x - 0.024, Y + 0.630 + lift, Z - 0.192);
  v3set(p[BONE.clavicleR], x + 0.024, Y + 0.630 + lift, Z - 0.192);
  v3set(p[BONE.upperArmL], x - 0.167 * width, Y + 0.593 + lift, Z - 0.178);
  v3set(p[BONE.upperArmR], x + 0.167 * width, Y + 0.593 + lift, Z - 0.178);
  m3euler(R[BONE.clavicleL], 9 * DEG, -7 * DEG, 4 * DEG);
  m3euler(R[BONE.clavicleR], 9 * DEG,  7 * DEG, -4 * DEG);
  scale[BONE.clavicleL] *= 0.90; scale[BONE.clavicleR] *= 0.90;

  const hp = car.headPose, yaw = hp?.[0] || 0, pitch = hp?.[1] || 0, roll = hp?.[2] || 0;
  const e = rig.eyeRelHead;
  v3set(p[BONE.head], x - hs * e[0], eye[1] + lift - hs * e[1], eye[2] - hs * e[2]);
  v3set(p[BONE.neck], x, Y + 0.680 + lift, Z - 0.146);
  m3euler(R[BONE.neck], -0.09 + 0.4 * pitch, 0.4 * yaw, 0.4 * roll);
  m3euler(R[BONE.head], pitch, yaw, roll);
}

// Press through the ball of each boot. The ribs are 11 mm above the
// inclined pedal plate, with the heels on the footrest at y = 0.251.
function pedal(rig, side, sign, load, ls, plate, [, Y, Z] = HOME) {
  const p = rig._posePos, hip = p[BONE.hips], thigh = BONE['thigh' + side], f = BONE['foot' + side];
  v3set(p[thigh], hip[0] + sign * 0.073, hip[1], hip[2]);
  const [target, pole] = rig._sV;
  const press = clamp(load || 0, 0, 1);
  const angle = plate.travel * press, pitch = 69.5 * DEG + angle;
  const y = Y + 0.252 + (0.080 * Math.cos(pitch) + 0.0735 * Math.sin(pitch)) * ls;
  const z0 = Z - 1.0480 + (ls - 1) * 0.055;
  const y0 = Y + 0.252 + (0.080 * Math.cos(69.5 * DEG) + 0.0735 * Math.sin(69.5 * DEG)) * ls;
  // Constrain the heel height and the sole's distance along the normal
  // of the rotating tread. Rotating the ankle alone lifts the heel.
  const c = Math.cos(angle), s = Math.sin(angle), [, py, pz] = plate.pivot;
  const reach = 0.35 * (y0 - py) + 0.937 * (z0 - pz);
  const z = pz + (reach - (0.35 * c - 0.937 * s) * (y - py)) / (0.35 * s + 0.937 * c);
  v3set(target, plate.pivot[0] + sign * 0.020, y, z);
  v3set(pole, sign * 0.13, 1, -0.10);
  const fit = seatedLeg(ls);
  rig._boneScale[thigh] = fit * 0.91;
  rig._boneScale[BONE['shin' + side]] = fit;
  rig._solveLimbIK(thigh, target, pole, fit);
  m3euler(rig._poseRot[f], pitch, sign * 0.06, 0);
  rig._placeToes(side, pitch);
}
// (the reclined thigh sinks into the cushion: a seated leg is a little shorter)
const seatedLeg = (ls) => 0.936 + (ls - 1) * 0.46;

// The elbow lies on the intersection of two spheres about the shoulder
// and wrist. Pick the downward point at a given lateral offset. Using a
// fixed pole lets the elbow cross the sill or dive between the thighs.
function elbowPole(out, shoulder, wrist, upper, lower, x) {
  const dx = wrist[0] - shoulder[0], dy = wrist[1] - shoulder[1], dz = wrist[2] - shoulder[2];
  const d = Math.hypot(dx, dy, dz) || 1, yz = Math.hypot(dy, dz) || 1;
  const along = (upper * upper - lower * lower + d * d) / (2 * d);
  const radius = Math.sqrt(Math.max(1e-6, upper * upper - along * along));
  const sin = clamp(((x - shoulder[0]) * d - along * dx) / (radius * yz), -0.965, 0.965);
  const cos = Math.sqrt(1 - sin * sin);
  return v3set(out, sin * yz / d, (cos * dz - sin * dx * dy / d) / yz, (-cos * dy - sin * dx * dz / d) / yz);
}

// Spread pronation along the forearm, around its own axis. The hand
// stays registered to the grip, without winding the wrist skin shut.
function twistCuff(rig, f, h, weight) {
  const p = rig._posePos, R = rig._poseRot;
  const axis = v3norm(rig._tmpV, v3sub(rig._tmpV, p[h], p[f]));
  const q = m3mulT(rig._tmpR, R[h], R[f]);
  const x = axis[0], y = axis[1], z = axis[2];
  const sin = x * (q[7] - q[5]) + y * (q[2] - q[6]) + z * (q[3] - q[1]);
  const v = m3vec(rig._tmpV2, q, axis);
  const cos = q[0] + q[4] + q[8] - x * v[0] - y * v[1] - z * v[2];
  m3fromAxisAngle(q, x, y, z, weight * 0.62 * Math.atan2(sin, cos));
  m3mul(R[f], q, R[f]);
}

// Hub-local coordinates on the sculpted grips in cars/rb17/controls.js.
// Keep the grip depth in the tilted column frame, including at full lock.
function steer(rig, wheel, angle, side, sign, hs, travel = 0) {
  const [local, radial, up, palm, normal, pole] = rig._sV;
  const A = wheel.axis, H = wheel.pivot, R = rig._wheelR;
  // Pass the yoke from the rising outside hand to the inside hand.
  // The hands take opposite ends of the same grip during the exchange.
  // Rack position also drives the return stroke, including in replays.
  const lock = Math.abs(angle), rising = sign * angle < 0;
  const start = (rising ? 130 : 64) * DEG, end = (rising ? 202 : 130) * DEG;
  const transfer = smoothstep(start, end, lock) + smoothstep(start + Math.PI, end + Math.PI, lock);
  const phase = transfer % 1, release = 4 * phase * (1 - phase);
  const index = angle - Math.sign(angle) * Math.PI * transfer;
  const pass = rising ? smoothstep(84 * DEG, 124 * DEG, lock) * (1 - smoothstep(130 * DEG, 158 * DEG, lock))
    : smoothstep(104 * DEG, 126 * DEG, lock) * (1 - smoothstep(135 * DEG, 166 * DEG, lock));
  m3fromAxisAngle(R, A[0], A[1], A[2], index);
  m3vec(radial, R, v3set(local, sign, 0, 0));
  m3vec(up, R, v3set(local, 0, -A[2], A[1]));
  // Roll the wrist about the centre of the handle as it rises or
  // drops. The forearm clears the rim and the thumb stays on the face.
  const rise = radial[1] / -A[2];
  const roll = 0.60 * rise * rise;
  const c = Math.cos(roll), s = Math.sin(roll);
  const radius = 0.141 + 0.012 * c - 0.027 * s + (rising ? 0.018 : 0.036) * release;
  const depth = 0.006 + 0.027 * c + 0.012 * s + 0.040 * release;
  const offset = -0.004 - 0.052 * pass;
  for (let k = 0; k < 3; k++) {
    palm[k] = H[k] + radial[k] * radius - A[k] * depth + up[k] * offset;
    normal[k] = -radial[k] * (c - 0.255 * s) + A[k] * (s + 0.255 * c);
  }
  const u = BONE['upperArm' + side], f = BONE['forearm' + side], h = BONE['hand' + side];
  if (travel < 0) {
    const shift = wheelOffset(rig._kp, travel);
    m3euler(R, shift[3], 0, 0);
    m3vec(palm, R, v3sub(palm, palm, H));
    m3vec(normal, R, normal); m3vec(up, R, up);
    for (let k = 0; k < 3; k++) palm[k] += H[k] + shift[k];
  }
  const wrist = rig._gripWrist(side, palm, normal, up, hs);
  const upper = rig.len[u] * hs, lower = rig.len[f] * hs;
  const ex = H[0] + sign * (0.177 - 0.038 * smoothstep(0, 1, rise));
  elbowPole(pole, rig._posePos[u], wrist, upper, lower, ex);
  if (travel < 0) {
    const sweep = smoothstep(-.99, -.41, travel);
    v3set(local, .74, lerp(.71, -.76, sweep), .04 + .29 * Math.sin(Math.PI * sweep));
    mix3(pole, local, smoothstep(-.41, -.05, travel));
  }
  rig._solveLimbIK(u, wrist, pole, hs);
  twistCuff(rig, f, h, smoothstep(-.40, -.04, travel));
}

function poseRB17Seated(rig, profile, car) {
  const { heightScale: hs, legScale: ls } = profile;
  rig._applyProfile(profile);
  sit(rig, profile, car);
  const { pedals: plates, station } = car.model.driverRig;
  pedal(rig, 'L', -1, car.brake, ls, plates[0], station);
  pedal(rig, 'R',  1, car.throttle, ls, plates[1], station);
  const w = steerWheelInfo(car.model);
  const angle = lerp(w.angle0, w.angle1, car.wheelSteer || 0);
  steer(rig, w, angle, 'L', -1, hs);
  steer(rig, w, angle, 'R',  1, hs);
}

function mix3(point, from, weight) {
  for (let k = 0; k < 3; k++) point[k] = lerp(from[k], point[k], weight);
  return point;
}


// Climbing in (board.js, rb17entry.js): seated with the boots at rest and the hands on the yoke, wherever it is on its way
// from the passenger seat to the column.
const RB17_BOARDING = {
  ...RB17_ENTRY,
  legs: seatedLeg,
  seat(rig, profile, car, stage, t) {
    const { heightScale: hs, legScale: ls } = profile, wheel = steerWheelInfo(car.model), travel = cabinTravel(stage, t);
    rig._applyProfile(profile);
    sit(rig, profile, car);
    pedal(rig, 'L', -1, 0, ls, car.model.driverRig.pedals[0]);
    pedal(rig, 'R',  1, 0, ls, car.model.driverRig.pedals[1]);
    steer(rig, wheel, 0, 'L', -1, hs, travel);
    steer(rig, wheel, 0, 'R',  1, hs, travel);
  },
  cuffs(rig, stage, t, left, right) {
    const on = smoothstep(-.40, -.04, cabinTravel(stage, t));
    if (left) twistCuff(rig, BONE.forearmL, BONE.handL, left * on);
    if (right) twistCuff(rig, BONE.forearmR, BONE.handR, right * on);
  },
};

export { poseRB17Seated, RB17_BOARDING };
