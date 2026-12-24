// The driver on foot: at ease on the mark, set to go, sprinting, slowing into a walk, reaching for the door.
//
// Runner-local frame: the origin on the ground under the pelvis, -Z ahead, +X right, +Y up. Angles of a leg are from
// straight down, + ahead: the thigh's, and the knee's bend. While a boot is down it travels back exactly with the road
// (rigmath.js strideLength) and the leg follows by inverse kinematics; in the air the thigh and knee swing through the
// joint angles of a runner at that speed, joined to the stance at both ends with its own angular speeds.
//
// What makes a sprint read as one (measured on athletes; the numbers here are round ones): leaving the mark the whole
// body leans into its acceleration and the boots land under the hips, not ahead of them; the free knee is driven up to
// near level while the other leg straightens behind; the heel comes up to the seat; the arms work from the shoulder,
// elbows near a right angle, against the legs; the trunk rises to nearly upright at speed; and stopping reverses it: boots
// planted ahead, hips low, trunk back.
import { PI, TAU, DEG, clamp, lerp, smoothstep } from '../../core/math.js';
import { BONE } from './skeleton.js';
import { v3sub, v3len, m3vec, m3euler, strideLength } from './rigmath.js';

const G = 9.81;
const PALM = 0.085;                       // wrist to the middle of the palm (m)
const PUSH = 0.38;                        // the stride starts here: left boot leaving the ground, right about to land

// The swing: [share of it, thigh, knee, ankle (+ toes down)] in degrees, walking, jogging, sprinting; `drive`: added while
// accelerating hard.
const SWING = {
  walk: [[0.26, 0, 54, 14], [0.52, 23, 56, 2], [0.80, 27, 22, -3]],
  jog: [[0.24, -4, 76, 22], [0.48, 38, 98, 6], [0.78, 54, 56, -4]],
  sprint: [[0.22, -8, 98, 26], [0.48, 52, 126, 8], [0.75, 76, 80, -6]],
  drive: [[0, 6, -18, 0], [0, 10, -22, 0], [0, 4, 12, 0]],
};
const KEYS = SWING.walk.length;

// Hermite through (x0, y0, slope m0) and (x1, y1, m1) at x.
function hermite(x, x0, y0, m0, x1, y1, m1) {
  const h = x1 - x0, t = (x - x0) / h, u = 1 - t;
  return y0 * u * u * (1 + 2 * t) + m0 * h * t * u * u + y1 * t * t * (3 - 2 * t) - m1 * h * t * t * u;
}

class Leg {
  constructor() { this.x = new Float64Array(KEYS + 2); this.y = [0, 1, 2].map(() => new Float64Array(KEYS + 2)); this.a = [0, 0]; this.b = [0, 0]; }
  // The curve through the ends and keys at s, for channel c, with end slopes m0, m1.
  at(c, s, m0, m1) {
    const X = this.x, Y = this.y[c], n = KEYS + 1;
    let i = 0;
    while (i < n - 1 && s > X[i + 1]) i++;
    const slope = (k) => k === 0 ? m0 : k === n ? m1 : ((Y[k + 1] - Y[k]) * (X[k] - X[k - 1]) / (X[k + 1] - X[k]) + (Y[k] - Y[k - 1]) * (X[k + 1] - X[k]) / (X[k] - X[k - 1])) / (X[k + 1] - X[k - 1]);
    return hermite(s, X[i], Y[i], slope(i), X[i + 1], Y[i + 1], slope(i + 1));
  }
}
const LEG = new Leg();

// Thigh and knee angles that put the ankle `ahead` of the hip joint and `below` it.
function legAngles(out, ahead, below, L1, L2) {
  const d = clamp(Math.hypot(ahead, below), Math.abs(L1 - L2) + 1e-3, (L1 + L2) * 0.9995);
  out[1] = PI - Math.acos(clamp((L1 * L1 + L2 * L2 - d * d) / (2 * L1 * L2), -1, 1));
  out[0] = Math.atan2(ahead, below) + Math.acos(clamp((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d), -1, 1));
  return out;
}

// p: speed (m/s), phase (strides since the mark), accel (m/s^2), turnRate (rad/s), ready (0..1: set to go), breath (-1..1),
// headYaw, headPitch, lean (rad, extra), reach (0..1) and reachTarget: the left palm's goal, runner-local.
function poseOnFoot(rig, profile, p) {
  rig._applyProfile(profile);
  const { heightScale: hs, legScale: ls } = profile, L = rig._localRot, P = rig._posePos, R = rig._poseRot;
  const v = Math.max(0, p.speed || 0), accel = p.accel || 0, reach = p.reach || 0, breath = p.breath || 0;
  const go = smoothstep(0.04, 0.42, v), loose = smoothstep(0.05, 2.0, v), run = smoothstep(1.3, 2.7, v), fast = smoothstep(2.6, 6.2, v);
  const drive = clamp(accel / 5.5, 0, 1) * go, brake = clamp(-accel / 6, 0, 1) * go;
  const set = (p.ready || 0) * (1 - go) * (1 - reach), ease = (1 - go) * (1 - set) * (1 - reach);      // standing: set, or at ease
  const ws = profile.stanceSeed < 0.5 ? 1 : -1;                                                        // at ease, the leg that bears the weight

  // ---- the stride
  const stride = strideLength(v), duty = lerp(lerp(0.60, 0.39, run), 0.285, fast) + 0.05 * drive, ground = duty * stride;
  const strike = clamp(lerp(lerp(0.48, 0.40, run), 0.36, fast) - 0.27 * drive + 0.22 * brake, 0.10, 0.72);                // how much of the contact lies ahead of the hips
  const toeOff = lerp(lerp(0.62, 0.72, run), 0.92, fast) + 0.12 * drive, land = lerp(lerp(0.26, 0.06, run), -0.07, Math.max(fast, drive)) + 0.12 * brake;
  const ph = (((p.phase || 0) + PUSH) % 1 + 1) % 1, beat = (at) => Math.cos(TAU * (ph - at));
  const kneeUp = duty + 0.70 * (1 - duty) - 0.5;                                                      // the phase of the right knee's drive

  // ---- the trunk
  const lean = clamp(0.045 + 0.020 * v + 0.085 * Math.max(0, accel) * go - 0.050 * Math.max(0, -accel) * go, -0.24, 0.70) + 0.44 * set + (p.lean || 0);
  const bank = clamp(Math.atan(v * (p.turnRate || 0) / G) * 0.85, -0.34, 0.34) * go * (1 - reach);
  const pelvis = lerp(lerp(0.09, 0.10, run), 0.17, fast) * go, chest = lerp(lerp(0.10, 0.17, run), 0.30, fast) * go;
  const turn = pelvis * beat(kneeUp), twist = -(pelvis + chest) * beat(kneeUp + 0.02);
  const mid = beat(duty / 2), sag = lerp(0.055, 0.075, run) * go * mid;                                // + over the left boot: the right hip sags
  const tilt = ws * 4.5 * DEG * ease;
  m3euler(L[BONE.hips], -lean * 0.42 - 0.05 * drive, turn - 0.16 * set, bank - sag + tilt);
  m3euler(L[BONE.spine], -lean * 0.24, twist * 0.30, sag * 0.7 - tilt * 0.9);
  m3euler(L[BONE.chest], -lean * 0.20, twist * 0.42 + 0.10 * set, sag * 0.5 - tilt * 0.6);
  m3euler(L[BONE.upperChest], -lean * 0.14 + 0.014 * breath, twist * 0.28 + 0.12 * set, -tilt * 0.3);
  // the head rides level and looks where the driver is going; a helmet and its restraint let it back only so far
  const level = Math.min(lean, 0.52) * 0.88 + (p.headPitch || 0), yaw = -(turn + twist) + (p.headYaw || 0) - 0.06 * set;
  m3euler(L[BONE.neck], level * 0.45, yaw * 0.45, -bank * 0.35 + tilt * 0.3);
  m3euler(L[BONE.head], level * 0.55, yaw * 0.55, -bank * 0.45 + tilt * 0.3);

  // ---- the arms' swing (left with the right leg), and the shoulders with it
  const swing = lerp(lerp(17, 34, run), 50, fast) * DEG + 7 * DEG * drive, middle = lerp(lerp(-1, -9, run), -11, fast) * DEG;
  const armPhase = kneeUp + 0.015, armL = beat(armPhase), armR = -armL;
  m3euler(L[BONE.clavicleL], 0, -(0.13 * go * armL + 0.05 * set), -2 * DEG + 0.03 * run);
  m3euler(L[BONE.clavicleR], 0, 0.13 * go * armR - 0.05 * set, 2 * DEG - 0.03 * run);

  // ---- the pelvis: low while driving, stopping or set; lowest as it passes over each boot, highest in the air
  const hip0 = rig.restHead[BONE.hips][1] * ls, bob = lerp(lerp(-0.014, 0.020, run), 0.034, fast) * go;
  const low = lerp(0.006, lerp(0.022, 0.050, run) + 0.045 * drive + 0.055 * brake, go) + 0.085 * set;
  const hipsX = (0.024 * ws * ease - 0.014 * go * mid) * hs, hipsZ = -0.055 * set;
  let hipsY = hip0 - low * ls - bob * Math.cos(TAU * (2 * ph - duty)) + 0.002 * breath;

  const T = rig._tgt, L1 = rig.len[BONE.thighL] * ls, L2 = rig.len[BONE.shinL] * ls, ankle = rig.ankleH * ls;
  const [, toeDown, toeAhead] = rig._scaledOff[BONE.toeL];                                             // the toe joint from the ankle's
  // The ankle over a boot planted `z` behind the hips and pitched by `pitch`: heel up (< 0) it hinges at the toe joint, the
  // toes staying flat on the road; toes up it rolls on the back of the heel.
  const planted = (z, pitch) => {
    const c = Math.cos(pitch), n = Math.sin(pitch);
    if (pitch < 0) { T[1] = ankle + toeDown * (1 - c) + n * toeAhead + 0.002; T[2] = z + toeAhead * (1 - c) - n * toeDown; }
    else { T[1] = ankle * c + 0.068 * ls * n + 0.002; T[2] = z + ankle * n + 0.068 * ls * (1 - c); }
  };
  // How high the ankle must be for a boot at this pitch not to touch the road: its heel, or its toes, bent by `toes`.
  const clear = (pitch, toes) => {
    const c = Math.cos(pitch), n = Math.sin(pitch);
    return 0.002 + (pitch < 0 ? lerp(ankle * c - 0.207 * ls * n, ankle + toeDown * (1 - c) + n * toeAhead, clamp(toes / pitch, 0, 1)) : ankle * c + 0.068 * ls * n);
  };
  const stanceAt = (st) => {
    const pitch = land * (1 - smoothstep(0, 0.30, st)) - toeOff * smoothstep(lerp(0.52, 0.40, fast), 1.04, st) / smoothstep(lerp(0.52, 0.40, fast), 1.04, 1);
    planted((st - strike) * ground, pitch);
    return pitch;
  };
  // Where a boot stands before the off.
  const standAt = (s) => {
    const right = s === 'R', bears = (right ? 1 : -1) === ws, pitch = right ? 0 : -0.42 * set;
    planted((lerp(bears ? 0 : -0.045, right ? -0.195 : 0.235, set) * (1 - reach) + (right ? 0 : 0)) * hs, pitch);
    T[0] = lerp(lerp(0.080, bears ? 0.068 : 0.088, ease), 0.085, set) * hs;
    return pitch;
  };
  // Keep the bearing leg from being pulled straight: the pelvis comes down to it.
  const reachDown = (s, u) => {
    const st = u / duty; if (st > 1 && go > 0.5) return;
    const H = P[BONE['thigh' + s]];
    if (go > 0.5) stanceAt(st); else standAt(s);
    const flat = Math.hypot(H[2] - T[2], 0.04), most = (L1 + L2) * lerp(0.994, 0.997, fast), room = Math.sqrt(Math.max(0.05, most * most - flat * flat)) - (H[1] - T[1]);
    if (room < 0) hipsY += room;
  };
  const uL = ph, uR = (ph + 0.5) % 1;
  rig._solveFK(hipsX, hipsY, hipsZ);
  reachDown('L', uL); reachDown('R', uR);
  rig._solveFK(hipsX, hipsY, hipsZ);

  for (const s of ['L', 'R']) {
    const sgn = s === 'L' ? -1 : 1, u = s === 'L' ? uL : uR, H = P[BONE['thigh' + s]], foot = BONE['foot' + s];
    let pitch, toes, bow = 0;
    if (u < duty) toes = pitch = stanceAt(u / duty);
    else {
      const sw = (u - duty) / (1 - duty), e = 0.03, rate = (1 - duty) / duty / e;       // (per share of the swing)
      const angles = (st, out) => { const f = stanceAt(st); legAngles(out, H[2] - T[2], H[1] - T[1], L1, L2); out[2] = out[0] - out[1] - f; return out; };
      const a = angles(1, LEG.a), a0 = angles(1 - e, [0, 0, 0]), b = angles(0, LEG.b), b0 = angles(e, [0, 0, 0]);
      LEG.x[0] = 0; LEG.x[KEYS + 1] = 1;
      for (let c = 0; c < 3; c++) { LEG.y[c][0] = a[c]; LEG.y[c][KEYS + 1] = b[c]; }
      for (let k = 0; k < KEYS; k++) {
        const W = SWING.walk[k], J = SWING.jog[k], F = SWING.sprint[k], D = SWING.drive[k];
        LEG.x[k + 1] = lerp(lerp(W[0], J[0], run), F[0], fast);
        for (let c = 0; c < 3; c++) LEG.y[c][k + 1] = (lerp(lerp(W[c + 1], J[c + 1], run), F[c + 1], fast) + D[c + 1] * drive * run) * DEG;
      }
      const at = (c) => LEG.at(c, sw, clamp((a[c] - a0[c]) * rate, -9, 9), clamp((b0[c] - b[c]) * rate, -9, 9));
      const thigh = at(0), knee = Math.max(0.03, at(1)), shin = thigh - knee;
      T[2] = H[2] - (L1 * Math.sin(thigh) + L2 * Math.sin(shin));
      T[1] = H[1] - (L1 * Math.cos(thigh) + L2 * Math.cos(shin));
      pitch = shin - at(2);
      toes = pitch * (1 - smoothstep(0, 0.16, sw));
      T[1] = Math.max(T[1], clear(pitch, toes) + 0.020 * Math.min(1, 1.6 * Math.sin(PI * sw)));      // (a walker's toes pass 2 cm over it)
      bow = Math.sin(PI * sw);
    }
    // boots land near the middle line; the free leg passes a little outside the other
    T[0] = sgn * (lerp(lerp(0.075, 0.052, run), 0.040, fast) + lerp(0.012, 0.026, run) * bow) * hs;
    if (go < 1) {
      const x = T[0], y = T[1], z = T[2], q = pitch;
      pitch = standAt(s);
      T[0] = lerp(sgn * T[0], x, go); T[1] = lerp(T[1], y, go); T[2] = lerp(T[2], z, go);
      const stood = pitch;
      pitch = lerp(stood, q, go); toes = lerp(stood, toes, go);
      T[1] = Math.max(T[1], clear(pitch, toes));
    }
    const out = lerp(lerp(0.13, 0.20, ease * (sgn === ws ? 0.3 : 1)), 0.05, go), kneeOut = lerp(lerp(0.10, 0.05, ease), 0.05 + 0.05 * bow, go);
    rig._solveLimbIK(BONE['thigh' + s], T, [sgn * kneeOut, 0.12, -1], ls);
    m3euler(R[foot], pitch, -sgn * out, 0);
    rig._placeToes(s, toes);
  }

  // ---- the arms: upper arm from straight down (+ ahead), elbow's bend; hanging, set, or swinging
  const Rc = R[BONE.upperChest], U = rig.len[BONE.upperArmL] * hs, F = rig.len[BONE.forearmL] * hs;
  for (const s of ['L', 'R']) {
    const sgn = s === 'L' ? -1 : 1, w = s === 'L' ? armL : armR, ahead = 0.5 + 0.5 * w, shoulder = P[BONE['upperArm' + s]];
    const bend = lerp(lerp(24 + 12 * ahead, 82 + 8 * w, run), 96 + 18 * w, fast) * DEG;
    const setUp = (s === 'L' ? 34 : -46) * DEG, setBend = (s === 'L' ? 78 : 70) * DEG;
    const upper = lerp(lerp(3 * DEG, setUp, set), middle + swing * w, loose) + 0.3 * lean * (1 - loose) * set, elbow = lerp(lerp(20 * DEG, setBend, set), bend, loose);
    const wide = lerp(lerp(0.10 + 0.05 * (sgn === ws ? ease : 0), 0.20, set), lerp(0.13, 0.24, run) + profile.armCarry, loose);
    const inward = lerp(lerp(0.02, 0.10, set), lerp(0.04, lerp(-0.02, 0.36, ahead), run), loose), fore = upper + elbow;
    const e = m3vec(rig._tmpV, Rc, [sgn * Math.sin(wide) * U, -Math.cos(wide) * Math.cos(upper) * U, -Math.cos(wide) * Math.sin(upper) * U]);
    const n = Math.hypot(inward, 1), f = m3vec(rig._tmpV2, Rc, [-sgn * inward / n * F, -Math.cos(fore) / n * F, -Math.sin(fore) / n * F]);
    const pole = rig._pl, D = rig._tgt2;
    for (let k = 0; k < 3; k++) { D[k] = shoulder[k] + e[k] + f[k]; pole[k] = e[k] - 0.5 * (e[k] + f[k]); }
    if (s === 'L' && reach > 0.001 && p.reachTarget) {
      // the palm onto the handle, no further than the arm goes; the elbow out and down
      const d = v3sub(rig._tmpV3, p.reachTarget, shoulder), l = v3len(d) || 1, far = Math.min(l - PALM * hs, (U + F) * 0.976) / l, m = Math.hypot(pole[0], pole[1], pole[2]) || 1;
      for (let k = 0; k < 3; k++) { D[k] = lerp(D[k], shoulder[k] + d[k] * far, reach); pole[k] = lerp(pole[k] / m, [-0.6, -0.8, 0.2][k], reach); }
    }
    rig._solveLimbIK(BONE['upperArm' + s], D, pole, hs);
    rig._orientHandNatural(s);
  }
}

export { poseOnFoot };
