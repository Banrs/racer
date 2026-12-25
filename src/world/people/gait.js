// The driver on foot: at ease on the mark, set to go, sprinting, slowing into a walk, reaching for the door. It writes a
// goal (goal.js) in the runner's frame: the origin on the ground under the pelvis, -Z ahead, +X right, +Y up. Angles of a
// leg are from straight down, + ahead: the thigh's, and the knee's bend.
//
// What makes a sprint read as one (measured on athletes; the numbers here are round ones): leaving the mark the whole
// body leans into its acceleration and the boots land under the hips, not ahead of them; the free knee is driven up to
// near level while the other leg straightens behind; the heel comes up to the seat; the arms work from the shoulder,
// elbows near a right angle, against the legs; the trunk rises to nearly upright at speed; and stopping reverses it: boots
// planted ahead, hips low, trunk back.
//
// A boot on the road stays where it came down, whatever the body over it does; its swing starts from there and is back on
// the stride's own timetable by the next landing.
import { PI, TAU, DEG, clamp, lerp, smoothstep, wrapAngle } from '../../core/math.js';
import { BONE } from './skeleton.js';
import { v3set, m3copy, m3vec, m3Tmul, m3euler, strideLength, paceOf } from './rigmath.js';
import { GRASP, mixGrasp } from './hands.js';
import { reachDoor } from './board.js';
import { Goal } from './goal.js';

const GRAVITY = 9.81;
const PUSH = 0.44;                       // the stride starts here: the left boot, behind, about to leave the ground

// The swing: [share of it, thigh, knee, ankle (+ toes down)] in degrees, walking, jogging, sprinting; `drive`: added while
// accelerating hard.
const SWING = {
  walk: [[0.26, 0, 54, 14], [0.52, 23, 56, 2], [0.80, 27, 22, -3]],
  jog: [[0.24, -4, 76, 22], [0.48, 38, 98, 6], [0.78, 54, 56, -4]],
  sprint: [[0.22, -9, 90, 26], [0.48, 52, 126, 8], [0.75, 76, 80, -6]],
  drive: [[0, 6, -18, 0], [0, 10, -22, 0], [0, 4, 12, 0]],
};
const KEYS = 3, X = new Float64Array(KEYS + 2), Y = [0, 1, 2].map(() => new Float64Array(KEYS + 2));
// The curve through X and Y[c] at s, its end slopes m0 and m1.
function swingAt(c, s, m0, m1) {
  const y = Y[c], n = KEYS + 1;
  let i = 0;
  while (i < n - 1 && s > X[i + 1]) i++;
  const slope = (k) => k === 0 ? m0 : k === n ? m1 : ((y[k + 1] - y[k]) * (X[k] - X[k - 1]) / (X[k + 1] - X[k]) + (y[k] - y[k - 1]) * (X[k + 1] - X[k]) / (X[k] - X[k - 1])) / (X[k + 1] - X[k - 1]);
  const h = X[i + 1] - X[i], t = (s - X[i]) / h, u = 1 - t;
  return y[i] * u * u * (1 + 2 * t) + slope(i) * h * t * u * u + y[i + 1] * t * t * (3 - 2 * t) - slope(i + 1) * h * t * t * u;
}
// Thigh and knee angles that put the ankle `ahead` of the hip joint and `below` it.
function legAngles(out, ahead, below, L1, L2) {
  const d = clamp(Math.hypot(ahead, below), Math.abs(L1 - L2) + 1e-3, (L1 + L2) * 0.9995);
  out[1] = PI - Math.acos(clamp((L1 * L1 + L2 * L2 - d * d) / (2 * L1 * L2), -1, 1));
  out[0] = Math.atan2(ahead, below) + Math.acos(clamp((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d), -1, 1));
  return out;
}

// What the boots remember from frame to frame: where each stands in the world, whether it is down, how far through a step
// on the spot it is, and in the air how far off its timetable it left, [x, z, yaw] in the runner's frame.
const makeSteps = () => ({ at: -9, feet: [0, 1].map(() => ({ x: 0, z: 0, yaw: 0, down: true, step: 1, off: [0, 0, 0] })) });

const door = new Goal(), P = Array.from({ length: 4 }, () => new Float64Array(3)), M = [0, 1].map(() => new Float64Array(9));
function poseOnFoot(rig, G, state, carR, steps) {
  const { profile, time = 0, runner, car, doorOpen = 0 } = state, { heightScale: hs, legScale: ls, stanceSeed: seed } = profile;
  const on = !runner.dsq, v = on ? Math.max(0, runner.speed || 0) : 0, accel = on ? runner.accel || 0 : 0, turning = runner.turnRate || 0, reach = on ? runner.doorReach || 0 : 0;
  const pace = on ? paceOf(runner) : 0;
  const go = smoothstep(0.04, 0.42, pace), drive = clamp(accel / 5.5, 0, 1) * go, brake = clamp(-accel / 6, 0, 1) * go;
  const loose = smoothstep(0.05, 2.0, v + 1.2 * drive), run = smoothstep(1.3, 2.7, v + 1.6 * drive), fast = smoothstep(2.6, 6.2, v);      // (from the mark it is a run at once)
  const crouch = on ? smoothstep(0, 1, runner.ready || 0) * (1 - reach) : 0, set = crouch * (1 - go), off = smoothstep(0, 1.3, pace), down = crouch * (1 - off), ease = (1 - go) * (1 - set) * (1 - reach);      // standing: set, or at ease
  const ws = seed < 0.5 ? 1 : -1;                                                        // at ease, the leg that bears the weight
  const breath = Math.sin(time * (2.1 + seed * 0.6) + seed * TAU), sway = 0.06 * Math.sin(time * 0.37 + seed * 9.1) * (1 - go);

  // ---- the stride
  const duty = lerp(lerp(0.60, 0.39, run), 0.285, fast) + 0.05 * drive, ground = duty * strideLength(pace);
  const strike = clamp(lerp(lerp(0.48, 0.40, run), 0.36, fast) - 0.27 * drive + 0.22 * brake, 0.10, 0.72);      // how much of the contact lies ahead of the hips
  const toeOff = lerp(lerp(0.62, 0.72, run), 0.92, fast) + 0.12 * drive, land = lerp(lerp(0.26, 0.06, run), -0.07, Math.max(fast, drive)) + 0.12 * brake;
  const ph = (((runner.phase || 0) + PUSH) % 1 + 1) % 1, beat = (at) => Math.cos(TAU * (ph - at));
  const kneeUp = duty + 0.70 * (1 - duty) - 0.5;                                         // the phase of the right knee's drive

  // ---- the trunk: the pelvis goes with the leading leg and the chest against it; the head rides level and looks ahead
  const lean = 0.46 * down + lerp(0.045, clamp(0.045 + 0.020 * v + 0.098 * Math.max(0, accel) - 0.056 * Math.max(0, -accel), -0.26, 0.72), off) + 0.30 * reach * (1 - 0.7 * brake);
  const bank = clamp(Math.atan(v * turning / GRAVITY) * 0.85, -0.34, 0.34) * go * (1 - reach), tilt = ws * 4.5 * DEG * ease, mid = beat(duty / 2);
  const pelvis = lerp(lerp(0.09, 0.10, run), 0.17, fast) * go, chest = lerp(lerp(0.10, 0.17, run), 0.30, fast) * go, sag = lerp(0.055, 0.075, run) * go * mid;
  m3euler(G.hipsTurn, -lean * 0.52 - 0.05 * drive, pelvis * beat(kneeUp) - 0.16 * set, bank - sag + tilt);
  G.bend[0] = -lean * 0.24; G.bend[1] = -lean * 0.24 + 0.014 * breath; G.bend[2] = -(pelvis + chest) * beat(kneeUp + 0.02) + 0.22 * set; G.bend[3] = sag * 1.2 - tilt * 1.8;
  m3euler(G.head, -0.10 * set - 0.12 * drive - (on ? 0.16 * reach : 0.35), sway - 0.06 * set, bank * 0.35);

  // ---- the pelvis: low while driving, stopping or set; lowest as it passes over each boot, highest in the air
  const L1 = rig.len[BONE.thighL] * ls, L2 = rig.len[BONE.shinL] * ls, ankle = rig.ankleH * ls, hip = [0, 1].map((i) => rig._posePos[BONE.thighL + i]);
  const bob = lerp(lerp(-0.014, 0.020, run), 0.034, fast) * go, low = lerp(0.006, lerp(0.022, 0.050, run) + 0.045 * drive + 0.055 * brake, go) + 0.095 * down;
  v3set(G.hips, (0.024 * ws * ease - 0.014 * go * mid) * hs, rig.restHead[0][1] * ls - low * ls - bob * Math.cos(TAU * (2 * ph - duty)) + 0.002 * breath, -0.055 * down);
  rig.lay(G);

  // ---- the boots
  const [, toeDown, toeAhead] = rig._off[BONE.toeL], T = P[0];                           // the toe joint from the ankle's
  // The ankle over a boot planted at `z` and pitched by `pitch`: heel up (< 0) it hinges at the toe joint, the toes staying
  // flat on the road; toes up it rolls on the back of the heel.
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
  const heel = lerp(0.52, 0.40, fast), pitchAt = (st) => land * (1 - smoothstep(0, 0.30, st)) - toeOff * smoothstep(heel, 1.04, st) / smoothstep(heel, 1.04, 1);
  const cy = Math.cos(runner.yaw), sy = Math.sin(runner.yaw), dt = time - steps.at, fresh = !(dt >= 0 && dt < 0.15), moving = go > 0.02;
  steps.at = time;
  let drop = 0;
  const feet = steps.feet.map((F, i) => {
    const s = i ? 1 : -1, bears = s === ws, u = (ph + i * 0.5) % 1, sw = (u - duty) / (1 - duty), still = i ? 0 : -0.42 * set;
    // where the timetable has it: under way, and before the off (a boot's width out, the left one back when set)
    const base = moving ? [s * lerp(lerp(0.075, 0.052, run), 0.040, fast) * hs, (clamp(u / duty, 0, 1) - strike) * ground, -s * 0.05]
      : [s * lerp(lerp(0.080, bears ? 0.085 : 0.112, ease), 0.100, set) * hs, lerp(bears ? 0 : -0.045, i ? -0.195 : 0.235, set) * (1 - reach) * hs, -s * lerp(0.13, 0.20, ease * (bears ? 0.3 : 1))];
    const dx = F.x - runner.x, dz = F.z - runner.z, stood = fresh ? base : [dx * cy - dz * sy, dx * sy + dz * cy, wrapAngle(F.yaw - runner.yaw)], f = { base, sw, at: stood, pitch: still };
    if (fresh) { F.down = !moving || sw <= 0; F.off.fill(0); F.step = 1; }
    if (moving) {
      const flies = sw > 0 && !(F.down && sw > 0.8);
      if (flies && F.down) F.off = [stood[0] - base[0], stood[1] - (1 - strike) * ground, stood[2] - base[2]];
      if (!flies && !F.down) f.at = base;
      F.down = !flies; F.step = 1; f.pitch = lerp(still, pitchAt(sw > 0 ? 0 : u / duty), go);
    } else {                                              // a boot too far from its place is lifted and put there, one at a time
      if (F.down && Math.hypot(stood[0] - base[0], stood[1] - base[1]) + 0.2 * Math.abs(stood[2] - base[2]) > 0.07 && steps.feet[1 - i].down) { F.down = false; F.step = 0; F.off = stood.map((a, k) => a - base[k]); }
      if (!F.down) { F.step = Math.min(1, F.step + dt / 0.26); if (F.step >= 1) { F.down = true; f.at = base; } }
    }
    if (F.down) {                                         // the pelvis comes down before a bearing leg is pulled straight
      planted(f.at[1], f.pitch);
      const most = (L1 + L2) * lerp(0.994, 0.997, fast), H = hip[i], flat = Math.hypot(H[2] - T[2], 0.04);
      drop = Math.min(drop, Math.sqrt(Math.max(0.05, most * most - flat * flat)) - (H[1] - T[1]));
    }
    return f;
  });
  G.hips[1] += Math.max(-0.16, drop); rig.lay(G);
  feet.forEach(({ base, sw, at, pitch }, i) => {
    const F = steps.feet[i], s = i ? 1 : -1, H = hip[i], goal = G.foot[i];
    let [x, z, yaw] = base, y = 0, toes = pitch, bow = 0;
    if (F.down) { [x, z, yaw] = at; planted(z, pitch); y = T[1]; z = T[2]; }
    else {
      if (F.step < 1) { bow = Math.sin(PI * F.step); planted(z, pitch); y = T[1] + 0.045 * bow; z = T[2]; }
      else {
        const e = 0.03, rate = (1 - duty) / duty / e;                                    // (per share of the swing)
        const angles = (st) => { const q = pitchAt(st), out = [0, 0, 0]; planted((st - strike) * ground, q); legAngles(out, H[2] - T[2], H[1] - T[1], L1, L2); out[2] = out[0] - out[1] - q; return out; };
        const a = angles(1), a0 = angles(1 - e), b = angles(0), b0 = angles(e);
        X[0] = 0; X[KEYS + 1] = 1;
        for (let c = 0; c < 3; c++) { Y[c][0] = a[c]; Y[c][KEYS + 1] = b[c]; }
        for (let k = 0; k < KEYS; k++) {
          const W = SWING.walk[k], J = SWING.jog[k], S = SWING.sprint[k], D = SWING.drive[k];
          X[k + 1] = lerp(lerp(W[0], J[0], run), S[0], fast);
          for (let c = 0; c < 3; c++) Y[c][k + 1] = (lerp(lerp(W[c + 1], J[c + 1], run), S[c + 1], fast) + D[c + 1] * drive * run) * DEG;
        }
        const turnOf = (c) => swingAt(c, sw, clamp((a[c] - a0[c]) * rate, -9, 9), clamp((b0[c] - b[c]) * rate, -9, 9)), thigh = turnOf(0), shin = thigh - Math.max(0.03, turnOf(1));
        bow = Math.sin(PI * sw);
        pitch = (shin - turnOf(2)) * go; toes = pitch * (1 - smoothstep(0, 0.16, sw));
        x += s * lerp(0.012, 0.026, run) * bow * hs;                                     // (the free leg passes a little outside the other)
        z = lerp(z, H[2] - (L1 * Math.sin(thigh) + L2 * Math.sin(shin)), go);
        y = Math.max(lerp(ankle, H[1] - (L1 * Math.cos(thigh) + L2 * Math.cos(shin)), go), clear(pitch, toes) + 0.020 * Math.min(1, 1.6 * bow));      // (a walker's toes pass 2 cm over the road)
      }
      const back = 1 - smoothstep(0, 1, F.step < 1 ? F.step : sw);
      x += F.off[0] * back; z += F.off[1] * back; yaw += F.off[2] * back;
    }
    const [px, pz] = F.down ? at : [x, z];
    F.x = runner.x + px * cy + pz * sy; F.z = runner.z - px * sy + pz * cy; F.yaw = runner.yaw + yaw;
    v3set(goal.at, x, y, z); m3euler(goal.turn, pitch, yaw, 0);
    v3set(goal.knee, s * lerp(lerp(0.10, 0.05, ease), 0.05 + 0.05 * bow, go), 0.12, -1);
    goal.own[0] = +F.down; goal.own[1] = -Math.min(0, toes);
  });

  // ---- the arms, left with the right leg: upper arm from straight down (+ ahead), elbow's bend; hanging, set, or swinging
  const swing = lerp(lerp(17, 34, run), 50, fast) * DEG + 7 * DEG * drive, middle = lerp(lerp(-1, -9, run), -11, fast) * DEG, armL = beat(kneeUp + 0.015);
  const chestR = rig._poseRot[BONE.spine5], U = rig.len[BONE.upperArmL] * hs, L = rig.len[BONE.forearmL] * hs, [, e, f, at] = P;
  for (const i of [0, 1]) {
    const s = i ? 1 : -1, H = G.hand[i], w = -s * armL, ahead = 0.5 + 0.5 * w, bend = lerp(lerp(24 + 12 * ahead, 82 + 8 * w, run), 96 + 18 * w, fast) * DEG;
    const upper = lerp(lerp(3, i ? -30 : 16, set) * DEG, middle + swing * w, loose) + 0.3 * lean * (1 - loose) * set, elbow = lerp(lerp(20, i ? 44 : 58, set) * DEG, bend, loose);
    const wide = lerp(lerp(0.13 + 0.05 * (s === ws ? ease : 0), 0.20, set), lerp(0.13, 0.24, run), loose) + profile.armCarry;
    const inward = lerp(lerp(0.02, 0.10, set), lerp(0.04, lerp(-0.02, 0.36, ahead), run), loose), fore = upper + elbow, n = Math.hypot(inward, 1);
    m3vec(e, chestR, v3set(e, s * Math.sin(wide) * U, -Math.cos(wide) * Math.cos(upper) * U, -Math.cos(wide) * Math.sin(upper) * U));
    m3vec(f, chestR, v3set(f, -s * inward / n * L, -Math.cos(fore) / n * L, -Math.sin(fore) / n * L));
    for (let k = 0; k < 3; k++) { H.at[k] = rig._posePos[BONE.upperArmL + i][k] + e[k] + f[k]; H.elbow[k] = (e[k] - f[k]) / L; }
    m3copy(H.turn, chestR); v3set(H.own, 0, 1, 0.5); mixGrasp(H.grasp, GRASP.easy, GRASP.run, Math.max(run, 0.6 * set));
  }
  if (reach > 0) {                                                                       // the left hand onto the door
    const dx = car.pos[0] - runner.x, dz = car.pos[2] - runner.z;
    reachDoor(rig, door.copy(G), car, doorOpen, m3Tmul(M[0], m3euler(M[1], 0, runner.yaw, 0), carR), v3set(at, dx * cy - dz * sy, 0, dx * sy + dz * cy));
    G.arm(door, 0, reach);
  }
}

export { makeSteps, poseOnFoot };
