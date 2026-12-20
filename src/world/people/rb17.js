// Fitting the driver to the existing two-seat tub. All points are in car
// model metres (right, up, aft), as are the door and column actuators.
import { DEG, clamp, lerp, smoothstep } from '../../core/math.js';
import { cabinTravel, wheelOffset } from './cabin.js';
import { PADDLE, RETURN, torso, rightBoot, leftBoot, leftPalm, rightPalm, pull } from './rb17entry.js';
import { BONE } from './skeleton.js';
import { v3set, v3copy, m3copy, m3blend, sampleKeys, doorPoint, v3sub, v3norm, m3mul, m3mulT, m3euler, m3fromAxisAngle, m3vec, steerWheelInfo } from './rigmath.js';

// Plant the pelvis in the middle of the cushion. The reclined rest offsets
// are not those of a figure standing in an A-pose. In particular the upper
// back rounds over the insert and the chin clears the chest. Retarget the
// lumbar chain *between* the seat and the helmet. Looking into a corner
// then rotates about the neck without dragging the hips, knees or hands.
function sit(rig, profile, car, headYaw) {
  const hs = profile?.heightScale ?? 1, ls = profile?.legScale ?? hs;
  const width = hs * (profile?.shoulderScale ?? 1);
  const p = rig._posePos, R = rig._poseRot, scale = rig._boneScale;
  const eye = car.model.anchors.driverEye, x = eye[0];
  const dz = 0.36 * (ls - 1), lift = 0.064 * (hs - 1);
  v3set(p[BONE.hips], x, 0.339, -0.241 + dz);
  v3set(p[BONE.spine], x, 0.374, -0.216 + dz * 0.6);
  v3set(p[BONE.chest], x, 0.444, -0.185 + dz * 0.3);
  v3set(p[BONE.upperChest], x, 0.530 + lift, -0.146);
  m3euler(R[BONE.hips], 35 * DEG, 0, 0);
  m3euler(R[BONE.spine], 22 * DEG, 0, 0);
  m3euler(R[BONE.chest], 15 * DEG, 0, 0);
  m3euler(R[BONE.upperChest], 8 * DEG, 0, 0);
  for (let i = BONE.hips; i <= BONE.upperChest; i++) scale[i] *= 0.90;
  v3set(p[BONE.clavicleL], x - 0.024, 0.630 + lift, -0.192);
  v3set(p[BONE.clavicleR], x + 0.024, 0.630 + lift, -0.192);
  v3set(p[BONE.upperArmL], x - 0.167 * width, 0.593 + lift, -0.178);
  v3set(p[BONE.upperArmR], x + 0.167 * width, 0.593 + lift, -0.178);
  m3euler(R[BONE.clavicleL], 9 * DEG, -7 * DEG, 4 * DEG);
  m3euler(R[BONE.clavicleR], 9 * DEG,  7 * DEG, -4 * DEG);
  scale[BONE.clavicleL] *= 0.90; scale[BONE.clavicleR] *= 0.90;

  const hp = car.headPose, yaw = (hp?.[0] || 0) + headYaw, pitch = hp?.[1] || 0, roll = hp?.[2] || 0;
  const e = rig.eyeRelHead;
  v3set(p[BONE.head], x - hs * e[0], eye[1] + lift - hs * e[1], eye[2] - hs * e[2]);
  v3set(p[BONE.neck], x, 0.680 + lift, -0.146);
  m3euler(R[BONE.neck], -0.09 + 0.4 * pitch, 0.4 * yaw, 0.4 * roll);
  m3euler(R[BONE.head], pitch, yaw, roll);
}

// Press through the ball of each boot. The ribs are 11 mm above the
// inclined pedal plate, with the heels on the footrest at y = 0.251.
function pedal(rig, side, sign, load, ls, plate, blend = 1) {
  const p = rig._posePos, hip = p[BONE.hips], thigh = BONE['thigh' + side], f = BONE['foot' + side];
  const origin = rig._sV[4];
  if (blend < 1) v3copy(origin, p[thigh]);
  v3set(p[thigh], hip[0] + sign * 0.073, hip[1], hip[2]);
  if (blend < 1) mix3(p[thigh], origin, blend);
  const [target, pole] = rig._sV;
  const press = clamp(load || 0, 0, 1);
  const angle = plate.travel * press, pitch = 69.5 * DEG + angle;
  const y = 0.252 + (0.080 * Math.cos(pitch) + 0.061 * Math.sin(pitch)) * ls;
  const z0 = -1.04255 + (ls - 1) * 0.055;
  const y0 = 0.252 + (0.080 * Math.cos(69.5 * DEG) + 0.061 * Math.sin(69.5 * DEG)) * ls;
  // Constrain the heel height and the sole'thigh distance along the normal
  // of the rotating tread. Rotating the ankle alone lifts the heel.
  const c = Math.cos(angle), s = Math.sin(angle), [, py, pz] = plate.pivot;
  const reach = 0.35 * (y0 - py) + 0.937 * (z0 - pz);
  const z = pz + (reach - (0.35 * c - 0.937 * s) * (y - py)) / (0.35 * s + 0.937 * c);
  v3set(target, plate.pivot[0] + sign * 0.020, y, z);
  v3set(pole, sign * 0.13, 1, -0.10);
  const fit = lerp(ls, 0.936 + (ls - 1) * 0.46, blend);
  if (blend < 1) {
    const S = rig._sV[6], K = rig._sV[7];
    mix3(target, S, blend); mix3(pole, K, blend);
  }
  rig._boneScale[thigh] = fit * lerp(1, 0.91, blend);
  rig._boneScale[BONE['shin' + side]] = fit;
  rig._solveLimbIK(thigh, BONE['shin' + side], f, target, pole, rig.lenThighL * fit, rig.lenShinL * fit);
  const tip = blend < 1 ? lerp(rig._kf[4] * DEG, pitch, blend) : pitch;
  const yaw = blend < 1 ? lerp(rig._kf[3] * DEG, sign * 0.12, blend) : sign * 0.12;
  m3euler(rig._poseRot[f], tip, yaw, 0);
  rig._placeToes(side, tip);
}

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
function steer(rig, wheel, angle, side, sign, hs, travel = 0, weight = 1) {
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
  const upper = rig.lenUpperArmL * hs, lower = rig.lenForearmL * hs;
  const ex = H[0] + sign * (0.177 - 0.038 * smoothstep(0, 1, rise));
  elbowPole(pole, rig._posePos[u], wrist, upper, lower, ex);
  if (travel < 0) {
    const sweep = smoothstep(-.99, -.41, travel);
    v3set(local, .74, lerp(.71, -.76, sweep), .04 + .29 * Math.sin(Math.PI * sweep));
    mix3(pole, local, smoothstep(-.41, -.05, travel));
  }
  if (weight < 1) {
    mix3(wrist, rig._seatHandPosL, weight);
    mix3(pole, rig._pl, weight);
    m3blend(rig._poseRot[h], rig._seatHandRotL, rig._poseRot[h], weight);
  }
  rig._solveLimbIK(u, f, h, wrist, pole, upper, lower);
  twistCuff(rig, f, h, weight * smoothstep(-.40, -.04, travel));
}

function poseRB17Seated(rig, profile, car, headYaw = 0) {
  const hs = profile?.heightScale ?? 1, ls = profile?.legScale ?? hs;
  rig._applyProfile(profile);
  sit(rig, profile, car, headYaw);
  const plates = car.model.driverRig.pedals;
  pedal(rig, 'L', -1, car.brake, ls, plates[0]);
  pedal(rig, 'R',  1, car.throttle, ls, plates[1]);
  const w = steerWheelInfo(car.model);
  const angle = lerp(w.angle0, w.angle1, car.wheelSteer || 0);
  steer(rig, w, angle, 'L', -1, hs);
  steer(rig, w, angle, 'R',  1, hs);
}

function mix3(point, from, weight) {
  for (let k = 0; k < 3; k++) point[k] = lerp(from[k], point[k], weight);
  return point;
}


// Standing proportions until weight transfers from the sill to the seat.
// Blend the upper body first, then solve both arms against the live holds.
function climb(rig, profile, car, t, drop) {
  const ls = profile?.legScale ?? 1, b = sampleKeys(torso, 10, t, rig._k);
  const L = rig._localRot, p = rig._posePos, R = rig._poseRot;
  m3euler(L[BONE.hips], b[4] * DEG, b[3] * DEG, b[5] * DEG);
  m3euler(L[BONE.spine], b[6] * .44 * DEG, b[7] * .42 * DEG, 0);
  m3euler(L[BONE.chest], b[6] * .36 * DEG, b[7] * .58 * DEG, 0);
  m3euler(L[BONE.upperChest], b[6] * .20 * DEG, 0, 0);
  m3euler(L[BONE.neck], (b[8] - b[4] - b[6]) * .45 * DEG, (b[9] - b[3] - b[7]) * .45 * DEG, -b[5] * .4 * DEG);
  rig._solveFK(b[0], b[1] + .94 * (ls - 1) * (1 - smoothstep(.34, .51, t)), b[2]);
  m3euler(R[BONE.head], b[8] * DEG, b[9] * DEG, .32 * b[5] * DEG);
  if (!drop) return;
  for (let i = 0; i <= BONE.upperArmR; i++) {
    v3copy(rig._xPos[i], p[i]); m3copy(rig._xRot[i], R[i]);
  }
  sit(rig, profile, car, 0);
  for (let i = 0; i <= BONE.upperArmR; i++) {
    mix3(p[i], rig._xPos[i], drop);
    m3blend(R[i], rig._xRot[i], R[i], drop);
    if (i <= BONE.upperChest || i === BONE.clavicleL || i === BONE.clavicleR) rig._boneScale[i] *= lerp(1 / .90, 1, drop);
  }
}

function boardBoot(rig, car, t, ls, side, sign) {
  const F = sampleKeys(sign < 0 ? leftBoot : rightBoot, 8, t, rig._kf);
  const target = v3set(rig._sV[6], F[0], F[1] * (1 + (ls - 1) * (1 - smoothstep(.1, .3, F[1]))), F[2]);
  const pole = v3set(rig._sV[7], F[5], F[6], F[7]);
  const weight = smoothstep(.771, .862, t);
  if (weight) return pedal(rig, side, sign, 0, ls, car.model.driverRig.pedals[sign < 0 ? 0 : 1], weight);
  const f = BONE['foot' + side];
  rig._solveLimbIK(BONE['thigh' + side], BONE['shin' + side], f, target, pole, rig.lenThighL * ls, rig.lenShinL * ls);
  m3euler(rig._poseRot[f], F[4] * DEG, F[3] * DEG, 0);
  rig._placeToes(side, F[4] * DEG);
}

// Lean across to lift the yoke, then protract the left shoulder to
// pull down on the door return. Pelvis and feet remain planted.
function reachControls(rig, enter, t) {
  const p = rig._posePos, R = rig._poseRot;
  const pick = enter ? smoothstep(.780, .837, t) * (1 - smoothstep(.84, .961, t)) : 0;
  const reach = enter ? smoothstep(.838, .984, t) : 1 - smoothstep(.09, .42, t);
  if (!pick && !reach) return;
  const lean = pick + reach, turn = .32 * reach - .38 * pick;
  for (let i = BONE.spine; i <= BONE.upperArmR; i++) {
    const a = p[i], side = a[0] + .203, k = clamp((a[1] - .36) / .26, 0, 1);
    a[0] += k * (pick * .024 - reach * .021 - side * turn * turn * .5);
    a[2] -= k * (.102 * reach + .058 * pick - side * turn);
    a[1] += k * (.022 * reach + side * .13 * -lean - .020 * pick);
    if (i === BONE.head || i === BONE.neck) {
      a[1] -= .024 * lean;
      a[0] -= .019 * pick;
      a[2] += .078 * reach;
    }
    if (i === BONE.upperArmL) { a[2] -= .086 * reach; a[1] += .037 * reach; }
    m3euler(rig._tmpR, -k * (.20 * pick + .085 * reach), k * turn, -.09 * k * lean);
    m3mul(R[i], rig._tmpR, R[i]);
  }
}

function boardHand(rig, wheel, hs, side, sign, enter, t, door, travel) {
  const grip = sign === 1 ? (enter ? smoothstep(.789, .833, t) : 1) : (enter ? 0 : smoothstep(.16, .444, t));
  if (grip < 1) {
    const a = sampleKeys(sign === 1 ? rightPalm : enter ? leftPalm : pull, 9, t, rig._k);
    const [target, normal, up] = rig._sV;
    v3set(target, a[0], a[1], a[2]);
    if (sign < 0) {
      const outside = enter && t < .20;
      const weight = outside ? 1 - smoothstep(.108, .151, t) : enter ? smoothstep(.894, .984, t) : 1;
      if (weight > 0) mix3(target, doorPoint(wheel, outside ? PADDLE : RETURN, door, rig._sV[4]), 1 - weight);
    }
    if (!enter) {
      const clear = smoothstep(.135, .284, t) * (1 - smoothstep(.29, .444, t));
      target[0] += .142 * clear;
      target[1] += .060 * clear;
      target[2] += .165 * clear;
    }
    const M = m3euler(rig._wheelR, a[3] * DEG, a[4] * DEG, a[5] * DEG);
    v3set(normal, -sign * M[0], -sign * M[3], -sign * M[6]);
    v3set(up, M[1], M[4], M[7]);
    const wrist = rig._gripWrist(side, target, normal, up, hs);
    // Ease into extension on the approach to the release. A hard reach
    // limit snaps the elbow straight as the torso comes within reach.
    if (enter && t < .09 && sign < 0) {
      const root = rig._posePos[BONE.upperArmL];
      const d = Math.hypot(wrist[0]-root[0], wrist[1]-root[1], wrist[2]-root[2]);
      const end = (rig.lenUpperArmL + rig.lenForearmL) * .996 * hs;
      const soft = .048, a = d - (end - soft);
      if (a > 0) mix3(wrist, root, (end - soft * Math.exp(-a / soft)) / d);
    }
    const pole = v3set(rig._pl, a[6], a[7], a[8]);
    if (grip === 0) {
      rig._solveLimbIK(BONE['upperArm' + side], BONE['forearm' + side], BONE['hand' + side], wrist, pole,
        rig.lenUpperArmL * hs, rig.lenForearmL * hs);
      return;
    }
    v3copy(rig._seatHandPosL, wrist);
    m3copy(rig._seatHandRotL, rig._poseRot[BONE['hand' + side]]);
  }
  steer(rig, wheel, 0, side, sign, hs, travel, grip);
}

function poseRB17Board(rig, profile, car, stage, t, door) {
  const hs = profile?.heightScale ?? 1, ls = profile?.legScale ?? hs;
  const wheel = steerWheelInfo(car.model), enter = stage === 'enter';
  const travel = cabinTravel(stage, t);
  rig._applyProfile(profile);
  if (enter && t < .855) {
    climb(rig, profile, car, t, smoothstep(.714, .855, t));
    boardBoot(rig, car, t, ls, 'R', 1);
    boardBoot(rig, car, t, ls, 'L', -1);
  } else {
    sit(rig, profile, car, 0);
    pedal(rig, 'L', -1, 0, ls, car.model.driverRig.pedals[0]);
    pedal(rig, 'R',  1, 0, ls, car.model.driverRig.pedals[1]);
  }
  if (enter && t > .736 && t < .835) {
    const duck = smoothstep(.736, .779, t) * (1 - smoothstep(.795, .835, t));
    for (let i = BONE.spine; i <= BONE.upperArmR; i++) {
      const p = rig._posePos[i];
      p[0] -= .047 * duck * smoothstep(.52, .83, p[1]);
    }
  }
  reachControls(rig, enter, t);
  boardHand(rig, wheel, hs, 'L', -1, enter, t, door, travel);
  boardHand(rig, wheel, hs, 'R',  1, enter, t, door, travel);
  if (enter && t < .06) rig._crossfadeFrom(1 - smoothstep(0, .06, t));
}

export { poseRB17Seated, poseRB17Board };
