// Climbing in and out of reach of the wheel: a Le Mans start's 'enter' (the door up, over the sill, into the seat) and
// 'fire' (the door shut, hands to the wheel), for any car with a table of holds (rb17entry.js, lmhentry.js).
//
// Car MODEL frame, metres and degrees. A table gives where the body, each boot and each palm is at a time t (0..1 of the
// stage); between its rows everything eases (rigmath.js sampleKeys). A palm lies on a surface: the point it presses, that
// surface's normal, and where the fingers point. Limbs follow by inverse kinematics, so a boot or a hand that is planted
// stays where it was put while the body moves over it. From `settle` on, the climbing body becomes the seated one, whose
// boots and hands the limbs then take over in their own time.
import { DEG, lerp, clamp, smoothstep } from '../../core/math.js';
import { BONE, BONE_COUNT } from './skeleton.js';
import { v3set, v3copy, v3norm, v3cross, v3sub, m3copy, m3euler, m3mul, m3blend, sampleKeys, doorPoint, steerWheelInfo } from './rigmath.js';

const track = (rows) => Float64Array.from(rows.flat());
const mix = (out, a, b, w) => { for (let k = 0; k < 3; k++) out[k] = lerp(a[k], b[k], w); return out; };
const during = (span, t) => smoothstep(span[0], span[1], t);

// The seated pose just solved, kept aside.
function keepSeat(rig) {
  const S = rig._seat ||= { pos: Array.from({ length: BONE_COUNT }, () => new Float64Array(3)), rot: Array.from({ length: BONE_COUNT }, () => new Float64Array(9)), scale: new Float64Array(BONE_COUNT), pole: new Float64Array(3) };
  for (let i = 0; i < BONE_COUNT; i++) { v3copy(S.pos[i], rig._posePos[i]); m3copy(S.rot[i], rig._poseRot[i]); S.scale[i] = rig._boneScale[i]; }
  return S;
}
// Which way a seated limb's elbow or knee points from the line between its ends.
function seatedPole(S, upper) {
  const a = S.pos[upper], b = S.pos[upper + 2], c = S.pos[upper + 4], u = v3norm(new Float64Array(3), v3sub(new Float64Array(3), c, a)), o = S.pole;
  const d = v3sub(o, b, a), along = d[0] * u[0] + d[1] * u[1] + d[2] * u[2];
  for (let k = 0; k < 3; k++) d[k] -= along * u[k];
  return v3norm(o, d);
}

// The climbing body: [t, pelvis x y z, its yaw pitch roll, the spine's bend twist side, gaze pitch yaw], then `w` of the
// seated one.
function body(rig, entry, profile, t, S, w) {
  rig._applyProfile(profile);
  const ls = profile.legScale, L = rig._localRot, P = rig._posePos, R = rig._poseRot, b = sampleKeys(entry.body, 11, t, rig._k);
  const [x, y, z, yaw, pitch, roll, bend, twist, side, gazePitch, gazeYaw] = b;
  m3euler(L[BONE.hips], pitch * DEG, yaw * DEG, roll * DEG);
  m3euler(L[BONE.spine], bend * 0.40 * DEG, twist * 0.34 * DEG, side * 0.40 * DEG);
  m3euler(L[BONE.chest], bend * 0.36 * DEG, twist * 0.40 * DEG, side * 0.38 * DEG);
  m3euler(L[BONE.upperChest], bend * 0.24 * DEG, twist * 0.26 * DEG, side * 0.22 * DEG);
  m3euler(L[BONE.neck], clamp((gazePitch - pitch - bend) * 0.45, -26, 32) * DEG, clamp((gazeYaw - yaw - twist) * 0.45, -32, 32) * DEG, -(roll + side) * 0.35 * DEG);
  // (the legs' length raises the standing pelvis, not the one on the sill)
  rig._solveFK(x, y + 0.93 * (ls - 1) * (1 - during(entry.sit, t)), z);
  m3euler(R[BONE.head], gazePitch * DEG, gazeYaw * DEG, (roll + side) * 0.30 * DEG);
  if (w <= 0) return;
  for (let i = 0; i <= BONE.upperArmR; i++) {
    mix(P[i], P[i], S.pos[i], w); m3blend(R[i], R[i], S.rot[i], w);
    rig._boneScale[i] = lerp(rig._boneScale[i], S.scale[i], w);
  }
  for (const i of [BONE.thighL, BONE.thighR]) mix(P[i], P[i], S.pos[i], w);
}

// Seated, leaning out: `shift` (metres, at the shoulders), the trunk turned by `turn` (+ left) and tipped `tip` forward.
function lean(rig, S, shift, turn, tip, w) {
  if (Math.abs(w) < 1e-3) return;
  const P = rig._posePos, R = rig._poseRot, hips = S.pos[BONE.hips], neck = S.pos[BONE.neck], high = neck[1] - hips[1];
  for (let i = BONE.spine; i <= BONE.upperArmR; i++) {
    const p = P[i], k = clamp((p[1] - hips[1]) / high, 0, 1.1) * w, a = k * turn * DEG, c = Math.cos(a), s = Math.sin(a), dx = p[0] - neck[0], dz = p[2] - neck[2];
    p[0] += dx * (c - 1) + dz * s + shift[0] * k; p[1] += shift[1] * k; p[2] += dz * (c - 1) - dx * s + shift[2] * k;
    const share = i === BONE.head ? 0.35 : 1;
    m3euler(rig._tmpR, -k * tip * DEG * share, a * share, 0);
    m3mul(R[i], rig._tmpR, R[i]);
  }
}

// [t, ankle x y z, the boot's yaw pitch, the knee's direction x y z]
function boot(rig, entry, profile, s, t, S) {
  const upper = BONE['thigh' + s], foot = BONE['foot' + s], w = during(entry.pedals, t), ls = profile.legScale;
  const F = sampleKeys(s === 'L' ? entry.bootL : entry.bootR, 8, t, rig._kf);
  const [T, pole] = rig._sV, near = 1 - smoothstep(0.1, 0.3, F[1]);
  v3set(T, F[0], F[1] * (1 + (ls - 1) * near), F[2]);
  v3norm(pole, v3set(pole, F[5], F[6], F[7]));
  let pitch = F[4] * DEG;
  const yaw = F[3] * DEG, fit = lerp(ls, entry.legs(ls), w);
  if (w > 0) {
    mix(T, T, S.pos[foot], w); mix(pole, pole, seatedPole(S, upper), w);
    rig._boneScale[upper] = lerp(ls, S.scale[upper], w); rig._boneScale[upper + 2] = lerp(ls, S.scale[upper + 2], w);
  }
  rig._solveLimbIK(upper, T, pole, fit);
  m3euler(rig._poseRot[foot], pitch, yaw, 0);
  if (w > 0) { m3blend(rig._poseRot[foot], rig._poseRot[foot], S.rot[foot], w); pitch = lerp(pitch, 0, w); }
  rig._placeToes(s, pitch);
}

// [t, palm x y z, the surface's normal x y z, fingers x y z, elbow's direction x y z]; `hold`: a point that moves (the
// door's) and how much of the palm is on it; `w` of the seated hand.
function hand(rig, keys, profile, s, t, S, hold, held, w) {
  const hs = profile.heightScale, upper = BONE['upperArm' + s], h = BONE['hand' + s], [palm, normal, thumb, pole, wrist] = rig._sV;
  if (w < 1) {
    const K = sampleKeys(keys, 12, t, rig._k), sign = s === 'L' ? 1 : -1;
    v3set(palm, K[0], K[1], K[2]);
    if (held > 0) mix(palm, palm, hold, held);
    v3set(normal, -K[3], -K[4], -K[5]);
    v3cross(thumb, normal, v3set(pole, K[6] * sign, K[7] * sign, K[8] * sign));
    v3copy(wrist, rig._gripWrist(s, palm, normal, thumb, hs));
    // a straight arm is approached, never snapped to: the last few centimetres of reach ease off
    const root = rig._posePos[upper], d = v3sub(normal, wrist, root), l = Math.hypot(d[0], d[1], d[2]), end = (rig.len[upper] + rig.len[upper + 2]) * 0.994 * hs, soft = 0.03;
    if (l > end - soft) { const q = (end - soft * Math.exp(-(l - end + soft) / soft)) / l; for (let k = 0; k < 3; k++) wrist[k] = root[k] + d[k] * q; }
    v3norm(pole, v3set(pole, K[9], K[10], K[11]));
  }
  if (w > 0) {
    if (w === 1) { v3copy(wrist, S.pos[h]); v3copy(pole, seatedPole(S, upper)); m3copy(rig._poseRot[h], S.rot[h]); }
    else { mix(wrist, wrist, S.pos[h], w); mix(pole, pole, seatedPole(S, upper), w); m3blend(rig._poseRot[h], rig._poseRot[h], S.rot[h], w); }
  }
  rig._solveLimbIK(upper, wrist, pole, hs);
}

// Pose stage 'enter' or 'fire' at t, the door `open` (0..1). entry.seat(rig, profile, car, stage, t) solves the seated body.
function poseBoarding(rig, entry, profile, car, stage, t, open) {
  const enter = stage === 'enter', wheel = steerWheelInfo(car.model);
  entry.seat(rig, profile, car, stage, t);
  const S = keepSeat(rig), w = enter ? during(entry.settle, t) : 1;
  if (w < 1) body(rig, entry, profile, t, S, w);
  for (const o of entry.leans) lean(rig, S, o.shift, o.turn, o.tip, enter === (o.stage === 'enter') ? during(o.on, t) * (1 - during(o.off, t)) : 0);
  if (w < 1 || (enter && t < entry.pedals[1])) for (const s of ['L', 'R']) boot(rig, entry, profile, s, t, S);
  const at = rig._sV[5], shut = !wheel.hasDoor;
  if (enter) {
    const out = 1 - during(entry.letGo, t), inside = during(entry.take, t);
    doorPoint(wheel, out > 0 ? wheel.handle : entry.inside, open, at);
    hand(rig, entry.handL, profile, 'L', t, S, at, shut ? 0 : Math.max(out, inside), 0);
    hand(rig, entry.handR, profile, 'R', t, S, at, 0, during(entry.gripR, t));
  } else {
    doorPoint(wheel, entry.inside, open, at);
    hand(rig, entry.pull, profile, 'L', t, S, at, shut ? 0 : 1, during(entry.gripL, t));
    hand(rig, entry.pull, profile, 'R', t, S, at, 0, 1);
  }
  entry.cuffs?.(rig, stage, t, enter ? 0 : during(entry.gripL, t), enter ? during(entry.gripR, t) : 1);
}

export { track, poseBoarding };
