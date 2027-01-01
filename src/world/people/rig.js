// The driver's body: 73 joints (skeleton.js) moved by a full-body solve from a few goals (goal.js): where the pelvis is and
// how the spine is bent over it, where the head looks, what each hand holds and what each foot stands on. gait.js (on
// foot), board.js (climbing in) and seat.js (driving) only write goals; everything a body does on its own is here:
//  - an arm that has to reach first brings its shoulder blade, then the spine, last the pelvis, each joint within its own
//    range (after Unreal's position-based full-body IK: per-joint stiffness and limits, pulled by all goals at once, from
//    the authored pose and with a fixed count of rounds, so that the same goals always give the same body);
//  - the elbow turns about the line from shoulder to wrist until the hand sits easily on its forearm;
//  - the turn of a hand is spread along its forearm, that of an arm or leg along itself, by the twist joints;
//  - fingers and toes bend as their goal says.
//
// Conventions: right-handed metres, +X right, +Y up, -Z forward. Rotations (m3euler) are (pitch, yaw, roll): pitch > 0
// leans back, yaw > 0 turns left, roll > 0 leans left.
import { DEG, clamp, lerp, smoothstep } from '../../core/math.js';
import { v3set, v3copy, v3add, v3sub, v3dot, v3len, v3dist, v3norm, v3cross, m3copy, m3mul, m3mulT, m3Tmul, m3vec, m3euler, m3fromQuat, m3fromAxisAngle, m3turn, m3fromCols, m3frame, m3blend, solveTwoBoneIK, twistAbout } from './rigmath.js';
import { BONE_COUNT, BONE_NAMES, BONE, DIGITS, HELMET_SLOT, FLEX_AT, PALETTE_FLOATS } from './skeleton.js';
import { Goal, Trail } from './goal.js';
import { REST_CURL } from './hands.js';
import { makeSteps, poseOnFoot } from './gait.js';
import { poseBoarding } from './board.js';
import { poseSeated } from './seat.js';

const { hips, spine1, spine3, spine4, spine5, neck1, neck2, head, clavicleL, upperArmL, forearmL, handL, thighL, shinL, footL, toeL, armRollL, armMidL, foreMidL, foreWristL, thighRollL, thighMidL, shinLowL, ring0L } = BONE;
const vec = (n) => Array.from({ length: n }, () => new Float64Array(3)), mat = (n) => Array.from({ length: n }, () => new Float64Array(9));

// The spine: each joint's share of the low and the high bend, of the turn and of the lean; its range each way from
// upright (degrees: pitch, yaw, roll; lumbar joints bend and hardly turn, thoracic ones turn); and how readily it gives.
const SHARE = [[0.36, 0, 0.06, 0.20], [0.34, 0, 0.08, 0.22], [0.30, 0, 0.16, 0.22], [0, 0.5, 0.34, 0.18], [0, 0.5, 0.36, 0.18]];
const RANGE = [[-22, 10, 3, 8], [-20, 10, 3, 8], [-16, 10, 5, 8], [-16, 8, 14, 7], [-16, 8, 14, 7]].map((r) => r.map((x) => x * DEG));
const GIVE = [0.08, 0.08, 0.11, 0.15, 0.16], GIVE_BLADE = 0.55;
const BLADE = [-15, 28, -6, 34].map((x) => x * DEG);      // the shoulder blade: back .. round the ribs, down .. up
const WRIST = 74 * DEG;                                   // as far as a gloved wrist bends any way
const GLOVE = 0.005;                                      // the palm's leather, pressed, over the point that stands for it
const HELMET_MOUNT = [0, 0.0097, 0.008];                  // from the head centre anchor: the eyes sit mid-visor

class DriverRig {
  constructor({ bones, anchors }) {
    this.eyes = new WeakMap();
    this.anchors = anchors;
    this.parent = bones.map((b) => b.parent);
    this.restHead = bones.map((b) => Float64Array.from(b.head));
    this.offset = bones.map((b) => Float64Array.from(b.head, (x, k) => (b.parent < 0 ? 0 : x - bones[b.parent].head[k])));
    this._off = vec(BONE_COUNT); this._scale = new Float64Array(BONE_COUNT);
    this._posePos = vec(BONE_COUNT); this._poseRot = mat(BONE_COUNT);
    this.leg = BONE_NAMES.map((n) => /^(thigh|shin|foot|toe)/.test(n));
    // Each limb bone's rest frame: along it, and toward the bend of its limb; and its axis alone.
    this.len = new Float64Array(BONE_COUNT); this.restFrame = mat(BONE_COUNT); this.axis = vec(BONE_COUNT);
    for (const a of [upperArmL, upperArmL + 1, thighL, thighL + 1]) {
      const A = this.restHead[a], B = this.restHead[a + 2], C = this.restHead[a + 4], hint = a < thighL ? B.map((x, k) => x - (A[k] + C[k]) / 2) : [0, 0, -1];
      for (const [b, p, q] of [[a, A, B], [a + 2, B, C]]) { this.len[b] = v3dist(p, q); v3norm(this.axis[b], v3sub([0, 0, 0], q, p)); m3frame(this.restFrame[b], this.axis[b], hint); }
    }
    this.ankleH = this.restHead[footL][1];                // ~0.0816 m above the ground
    // A hand's rest frame: [out of the palm, wrist to knuckles, across]; the palm from the wrist, and each finger joint's
    // hinge (the fingers rest half closed, so three joints and a tip give the plane they bend in).
    this.palm = ['L', 'R'].map((s, i) => v3sub([0, 0, 0], anchors['palm' + s], this.restHead[handL + i]));
    this.handFrame = ['L', 'R'].map((s, i) => {
      const n = v3norm([0, 0, 0], anchors['grip' + s]), f = v3sub([0, 0, 0], this.restHead[BONE['middle1' + s]], this.restHead[handL + i]), d = v3dot(n, f);
      v3norm(f, f.map((x, k) => x - n[k] * d));
      return m3fromCols(new Float64Array(9), n, f, v3cross([0, 0, 0], n, f));
    });
    this.fingers = [0, 1].map((i) => DIGITS.map((d) => {
      const s = 'LR'[i], j = BONE[d + 1 + s], P = [j, j + 2, j + 4].map((b) => this.restHead[b]), tail = bones[j + 4].tail, F = this.handFrame[i];
      const hinge = v3norm([0, 0, 0], v3cross([0, 0, 0], v3sub([0, 0, 0], P[1], P[0]), v3sub([0, 0, 0], tail, P[1])));
      return { j, hinge, side: [F[1], F[4], F[7]], face: [F[0], F[3], F[6]] };
    }));
    this.grips = [0, 1].map(() => ({ last: new Float64Array(20).fill(NaN), turn: mat((BONE_COUNT - ring0L) / 2) }));
    const from = (p) => v3sub([0, 0, 0], p, this.restHead[head]);
    this.eyeRelHead = from(anchors.eye); this.helmetRelHead = from(anchors.headCentre.map((x, k) => x + HELMET_MOUNT[k]));
    this.goal = new Goal(); this.last = new Goal();
    this._bend = new Float64Array(15); this._blade = new Float64Array(4);        // the spine's and the shoulder blades' angles
    this._hips = new Float64Array(3); this._v = vec(12); this._m = mat(5); this._rootR = new Float64Array(9); this._rootP = new Float64Array(3);
  }

  // Bone offsets and scales for a driver's build; `press`: how short the trunk is pressed into a low car's seat and belts
  fit(profile, press = 1) {
    const { heightScale: hs, shoulderScale: ss, torsoScale: ts, legScale: ls } = profile;
    this.hs = hs; this.ls = ls;
    for (let i = 0; i < BONE_COUNT; i++) {
      const o = this.offset[i], so = this._off[i], leg = this.leg[i], trunk = i <= spine5, blade = i === clavicleL || i === clavicleL + 1, shoulder = this.parent[i] === clavicleL || this.parent[i] === clavicleL + 1;
      this._scale[i] = leg ? ls : trunk ? ts * lerp(1, press, 0.5) : hs;
      so[0] = o[0] * hs * (blade || shoulder ? ss : 1); so[1] = o[1] * (leg ? ls : trunk || blade ? ts : hs); so[2] = o[2] * (leg ? ls : trunk ? ts : hs);
      if (i && i <= neck1) { so[1] *= press; so[2] *= press; }
    }
  }

  _child(i, local) {
    const p = this.parent[i], P = this._posePos[i], A = this._posePos[p], R = this._poseRot[p], o = this._off[i], x = o[0], y = o[1], z = o[2];
    P[0] = A[0] + R[0] * x + R[1] * y + R[2] * z; P[1] = A[1] + R[3] * x + R[4] * y + R[5] * z; P[2] = A[2] + R[6] * x + R[7] * y + R[8] * z;
    if (local) m3mul(this._poseRot[i], this._poseRot[p], local);
  }

  // The trunk from the pelvis to the shoulder and hip joints, as its angles are now.
  _trunk(G) {
    const M = this._m[0], B = this._bend, S = this._blade;
    v3copy(this._posePos[hips], this._hips); m3copy(this._poseRot[hips], G.hipsTurn);
    for (let j = 0; j < 5; j++) this._child(spine1 + j, m3euler(M, B[j * 3], B[j * 3 + 1], B[j * 3 + 2]));
    for (let i = 0; i < 2; i++) {
      const s = i ? 1 : -1;
      this._child(clavicleL + i, m3euler(M, 0, s * S[i * 2], s * S[i * 2 + 1]));
      this._child(upperArmL + i, null); this._child(thighL + i, null);
    }
  }

  // The trunk as its goal has it, with nothing pulling yet; gait and seat hang their hands and hips on it.
  lay(G) {
    const B = this._bend, b = G.bend;
    v3copy(this._hips, G.hips);
    for (let j = 0; j < 5; j++) { const s = SHARE[j]; B[j * 3] = b[0] * s[0] + b[1] * s[1]; B[j * 3 + 1] = b[2] * s[2]; B[j * 3 + 2] = b[3] * s[3]; }
    this._blade.fill(0);
    this._trunk(G);
  }

  // The eye with the head turned as its goal has it.
  eye(out, G) { this._neck(G); return v3add(out, this._posePos[head], m3vec(out, this._poseRot[head], v3set(out, this.eyeRelHead[0] * this.hs, this.eyeRelHead[1] * this.hs, this.eyeRelHead[2] * this.hs))); }
  _neck(G) {
    const R = this._poseRot;
    m3blend(R[neck1], R[spine5], G.head, 0.36); m3blend(R[neck2], R[spine5], G.head, 0.7); m3copy(R[head], G.head);
    for (let i = neck1; i <= head; i++) this._child(i, null);
  }

  // Every goal at once: a few rounds in which each hand that holds something draws on the joints between it and the
  // pelvis, and each planted foot on the pelvis; then the limbs, which are exact. `seated`: how firmly the pelvis is belted in.
  solve(G, seated = 0, rounds = 3) {
    this.lay(G);
    const P = this._posePos, R = this._poseRot, B = this._bend, S = this._blade, [e, r, w] = this._v;
    for (let round = 0, pulled = true; round <= rounds && pulled; round++) {
      pulled = round === 0;
      for (let i = 0; i < 2; i++) {
        const { at, pull } = G.hand[i], L = (this.len[upperArmL] + this.len[forearmL]) * this.hs, s = i ? 1 : -1, C = R[spine5], shoulder = P[upperArmL + i];
        v3sub(e, at, shoulder);
        const d = v3len(e) || 1e-9;
        if (round === 0) {                                // the blade goes with the arm: round the ribs as it reaches ahead or across, up as it is raised
          const x = (C[0] * e[0] + C[3] * e[1] + C[6] * e[2]) / L, y = (C[1] * e[0] + C[4] * e[1] + C[7] * e[2]) / L, z = (C[2] * e[0] + C[5] * e[1] + C[8] * e[2]) / L, far = smoothstep(0.35, 1, d / L);
          S[i * 2] = ((z < 0 ? 15 : -11) * Math.abs(z) + 10 * Math.max(0, -s * x)) * far * DEG; S[i * 2 + 1] = 20 * smoothstep(-0.45, 0.85, y) * far * DEG;
          continue;
        }
        const short = d - 0.93 * L;                       // an arm at work is never quite straight
        if (short <= 0 || pull <= 0) continue;
        pulled = true;
        const k = pull * Math.min(short, 0.25) / d; e[0] *= k; e[1] *= k; e[2] *= k;
        const turn = (j, give) => {                       // the turn about joint j that takes the shoulder along e
          v3sub(r, shoulder, P[j]);
          const l = give / (v3dot(r, r) + 0.004);
          return v3set(w, (r[1] * e[2] - r[2] * e[1]) * l, (r[2] * e[0] - r[0] * e[2]) * l, (r[0] * e[1] - r[1] * e[0]) * l);
        };
        turn(clavicleL + i, GIVE_BLADE);
        S[i * 2] += s * (C[1] * w[0] + C[4] * w[1] + C[7] * w[2]); S[i * 2 + 1] += s * (C[2] * w[0] + C[5] * w[1] + C[8] * w[2]);
        for (let j = 0; j < 5; j++) {
          const Q = R[j ? spine1 + j - 1 : hips]; turn(spine1 + j, GIVE[j]);
          for (let c = 0; c < 3; c++) B[j * 3 + c] += Q[c] * w[0] + Q[3 + c] * w[1] + Q[6 + c] * w[2];
        }
        for (let c = 0; c < 3; c++) this._hips[c] += 0.30 * (1 - seated) * e[c];
      }
      for (let i = 0; i < 2 && seated < 1; i++) {            // the pelvis comes to a foot that stands too far off
        const F = G.foot[i], L = (this.len[thighL] + this.len[shinL]) * this.ls * 0.994, d = v3dist(F.at, P[thighL + i]);
        if (!(F.pull > 0 && d > L)) continue;
        pulled = true;
        for (let c = 0; c < 3; c++) this._hips[c] += (F.at[c] - P[thighL + i][c]) * (1 - L / d) * F.pull * (1 - seated);
      }
      for (let i = 0; i < 2; i++) { S[i * 2] = clamp(S[i * 2], BLADE[0], BLADE[1]); S[i * 2 + 1] = clamp(S[i * 2 + 1], BLADE[2], BLADE[3]); }
      for (let j = 0; j < 5; j++) { const [back, fore, turn, lean] = RANGE[j]; B[j * 3] = clamp(B[j * 3], back, fore); B[j * 3 + 1] = clamp(B[j * 3 + 1], -turn, turn); B[j * 3 + 2] = clamp(B[j * 3 + 2], -lean, lean); }
      this._trunk(G);
    }
    this._neck(G);
    for (let i = 0; i < 2; i++) { this._arm(G, i); this._leg(G, i); }
  }

  // Two bones from joint a to `target`, bent toward `pole`; their frames share the plane they bend in.
  _limb(a, target, pole, scale) {
    const P = this._posePos, R = this._poseRot, [, , , B, C, u, l, bend] = this._v, A = P[a], F = this._m[0];
    solveTwoBoneIK(B, C, A, target, this.len[a] * scale, this.len[a + 2] * scale, pole);
    v3norm(u, v3sub(u, B, A)); v3norm(l, v3sub(l, C, B));
    for (let k = 0; k < 3; k++) bend[k] = B[k] - 0.5 * (A[k] + C[k]);
    const far = v3len(bend), k = smoothstep(0.012, 0.04, far), m = v3len(pole) || 1;        // nearly straight, the pole tells
    for (let c = 0; c < 3; c++) bend[c] = lerp(pole[c] / m, bend[c] / (far || 1), k);
    m3mulT(R[a], m3frame(F, u, bend), this.restFrame[a]); m3mulT(R[a + 2], m3frame(F, l, bend), this.restFrame[a + 2]);
    v3copy(P[a + 2], B); v3copy(P[a + 4], C);
  }

  // `out` a share of the way back from bone b's full turn about its own axis, `turn`.
  _roll(out, b, turn, share) { v3copy(this._posePos[out], this._posePos[b]); const a = this.axis[b]; m3mul(this._poseRot[out], this._poseRot[b], m3turn(this._m[0], a[0], a[1], a[2], turn * share)); }

  _arm(G, i) {
    const { at, turn, elbow, loose, grasp } = G.hand[i], R = this._poseRot, a = upperArmL + i, f = forearmL + i, h = handL + i, hs = this.hs, M = this._m[1], Q = this._m[2];
    this._limb(a, at, loose < 1 ? this._easy(i, G) : elbow, hs);
    // the hand as asked, or loose: as it hangs on the forearm; and never past its wrist
    if (loose >= 1) m3copy(R[h], R[f]); else if (loose > 0) m3blend(R[h], turn, R[f], loose); else m3copy(R[h], turn);
    const H = this.handFrame[i], knuckles = m3vec(this._v[3], R[h], v3set(this._v[3], H[1], H[4], H[7])), along = m3vec(this._v[4], R[f], this.axis[f]), over = Math.acos(clamp(v3dot(knuckles, along), -1, 1)) - WRIST;
    if (over > 0) { const c = v3cross(this._v[5], knuckles, along); m3mul(M, m3fromAxisAngle(Q, c[0], c[1], c[2], over), R[h]); m3copy(R[h], M); }
    const turned = twistAbout(m3Tmul(M, R[f], R[h]), this.axis[f]), swung = twistAbout(m3Tmul(M, R[clavicleL + i], R[a]), this.axis[a]);
    this._roll(foreMidL + i, f, turned, 0.5); this._roll(foreWristL + i, f, turned, 1);
    this._roll(armRollL + i, a, swung, -1); this._roll(armMidL + i, a, swung, -0.5);
    const grip = this.grips[i], local = grip.turn;
    for (let k = 0; k < grasp.length; k++) if (grasp[k] !== grip.last[k]) {
      grip.last.set(grasp);
      this._grasp(i, grasp, local);
      break;
    }
    for (let k = 0; k < local.length; k++) this._child(ring0L + 2 * k + i, local[k]);
  }

  // A grip fixes a hand's local joint rotations, shared across drivers.
  // The wrist and each finger's position still follow the wheel every frame.
  _grasp(i, grasp, local) {
    const s = i ? 1 : -1;
    for (let d = 0; d < 5; d++) {
      const { hinge, side, face } = this.fingers[i][d], ax = d ? face : side, o = d * 4;
      if (d >= 3) {        // the palm cups as the ring and little fingers close
        const cup = Math.max(0, grasp[o] - 20) * (d === 3 ? 0.09 : 0.16) * DEG;
        m3turn(local[d - 3], hinge[0], hinge[1], hinge[2], cup);
      }
      for (let k = 0; k < 3; k++) {
        const M = local[2 + 3 * d + k];
        m3turn(M, hinge[0], hinge[1], hinge[2], (grasp[o + k] - REST_CURL[d ? 1 : 0][k]) * DEG);
        if (k === 0 && grasp[o + 3]) m3mul(M, m3turn(this._m[0], ax[0], ax[1], ax[2], s * grasp[o + 3] * DEG), M);
      }
    }
  }

  // Which way the elbow points: from where it is asked to be, turned about the line from the shoulder to the wrist toward
  // where the hand is in line with the forearm and turned least on it, and out of the car's side.
  _easy(i, G) {
    const { at, turn, elbow, pull, loose, room } = G.hand[i], A = this._posePos[upperArmL + i], hs = this.hs, L1 = this.len[upperArmL] * hs, L2 = this.len[forearmL] * hs, H = this.handFrame[i];
    const [, , , u, v, axis, F, T, E, f, best] = this._v, s = i ? -1 : 1, out = -s * (A[0] - this._posePos[spine5][0]);
    v3sub(axis, at, A); const d = clamp(v3len(axis), 0.02, (L1 + L2) * 0.996); v3norm(axis, axis);
    const c = clamp((L1 * L1 + d * d - L2 * L2) / (2 * d), -L1, L1), rad = Math.sqrt(Math.max(0, L1 * L1 - c * c)), p = v3dot(elbow, axis);
    for (let k = 0; k < 3; k++) u[k] = elbow[k] - axis[k] * p;
    v3norm(u, u); v3cross(v, axis, u);
    m3vec(F, turn, v3set(F, H[1], H[4], H[7])); m3vec(T, turn, v3set(T, H[2] * s, H[5] * s, H[8] * s));      // to the knuckles, to the thumb
    const cost = (a) => {
      const cs = Math.cos(a), sn = Math.sin(a);
      for (let k = 0; k < 3; k++) { E[k] = u[k] * cs + v[k] * sn; f[k] = (axis[k] * (d - c) - E[k] * rad) / L2; }
      const t = v3dot(T, f), b = -v3dot(E, f); let tt = 0, bb = 0, tb = 0;             // thumb and elbow, square to the forearm
      for (let k = 0; k < 3; k++) { const x = T[k] - f[k] * t, y = -E[k] - f[k] * b; tt += x * x; bb += y * y; tb += x * y; }
      const over = Math.max(0, out - s * (axis[0] * c + E[0] * rad) - room);
      return 240 * over * over + 1.5 * (1 - v3dot(f, F)) + 0.8 * (1 - tb / Math.sqrt(tt * bb + 1e-9)) + 1.1 * (1 - cs);
    };
    let a = 0, all = 0;                                    // the mean of the angles tried, by how easy each is: it never jumps
    for (let k = -3; k <= 3; k++) { const w = Math.exp(-6 * cost(k * 0.42)); a += w * k * 0.42; all += w; }
    a *= (1 - loose) * Math.min(1, 1.5 * pull) / all;      // (a hand on its way somewhere is not asking)
    const cs = Math.cos(a), sn = Math.sin(a);
    for (let k = 0; k < 3; k++) best[k] = u[k] * cs + v[k] * sn;
    return best;
  }

  _leg(G, i) {
    const { at, turn, knee, ball } = G.foot[i], a = thighL + i, s = shinL + i, foot = footL + i, M = this._m[1], R = this._poseRot;
    this._limb(a, at, knee, this.ls); m3copy(R[foot], turn);
    this._child(toeL + i, m3euler(M, ball, 0, 0));
    const swung = twistAbout(m3Tmul(M, R[hips], R[a]), this.axis[a]), turned = twistAbout(m3Tmul(M, R[s], R[foot]), this.axis[s]);
    this._roll(thighRollL + i, a, swung, -1); this._roll(thighMidL + i, a, swung, -0.5); this._roll(shinLowL + i, s, turned, 0.6);
  }

  // A hand laid on a thing: its palm on `point`, facing along `normal`, the thumb toward `thumb`, the knuckles tipped to it
  // by `tilt` (a bar lies askew in a fist) and `past` the point (m from the middle of the palm).
  hold(G, i, point, normal, thumb, tilt = 0, past = 0) {
    const g = G.hand[i], [, , , n, f, t] = this._v, s = i ? -1 : 1, palm = this.palm[i];
    v3norm(n, normal); v3cross(f, v3set(t, thumb[0] * s, thumb[1] * s, thumb[2] * s), n); v3norm(f, f); v3cross(t, n, f);
    if (tilt) { const c = Math.cos(tilt), q = Math.sin(tilt) * s; for (let k = 0; k < 3; k++) { const x = f[k], y = t[k]; f[k] = x * c + y * q; t[k] = y * c - x * q; } }
    m3mulT(g.turn, m3fromCols(this._m[1], n, f, t), this.handFrame[i]);
    const x = m3vec(this._v[6], g.turn, palm);
    for (let k = 0; k < 3; k++) g.at[k] = point[k] - (x[k] + n[k] * GLOVE + f[k] * past) * this.hs;
  }

  // The skinning matrices, helmet, eye and gaze in the world, from the solved body and its root.
  _emit(out, rootP, rootR) {
    const bones = out.bones, W = this._m[0], [p, q] = this._v;
    for (let i = 0; i < BONE_COUNT; i++) {
      m3mul(W, rootR, this._poseRot[i]); m3vec(p, rootR, this._posePos[i]);
      const sc = this._scale[i], H = this.restHead[i], x = H[0], y = H[1], z = H[2], o = i * 12;
      const a = W[0] * sc, b = W[1] * sc, c = W[2] * sc, d = W[3] * sc, e = W[4] * sc, f = W[5] * sc, g = W[6] * sc, h = W[7] * sc, k = W[8] * sc;
      bones[o] = a; bones[o + 1] = b; bones[o + 2] = c; bones[o + 3] = p[0] + rootP[0] - (a * x + b * y + c * z);
      bones[o + 4] = d; bones[o + 5] = e; bones[o + 6] = f; bones[o + 7] = p[1] + rootP[1] - (d * x + e * y + f * z);
      bones[o + 8] = g; bones[o + 9] = h; bones[o + 10] = k; bones[o + 11] = p[2] + rootP[2] - (g * x + h * y + k * z);
    }
    m3mul(W, rootR, this._poseRot[head]); v3add(p, m3vec(p, rootR, this._posePos[head]), rootP);
    m3vec(q, W, this.eyeRelHead);
    for (let k = 0; k < 3; k++) { out.eye[k] = p[k] + q[k] * this.hs; out.headFwd[k] = -W[k * 3 + 2]; out.headUp[k] = W[k * 3 + 1]; out.root[k] = rootP[k]; }
    m3vec(q, W, this.helmetRelHead);
    const size = lerp(1, this.hs, 0.35);                  // helmets come in two shell sizes
    for (let r = 0; r < 3; r++) { for (let c = 0; c < 3; c++) out.helmet[r * 4 + c] = W[r * 3 + c] * size; out.helmet[r * 4 + 3] = p[r] + q[r] * this.hs; }
    this._flex(out.flex);
  }

  // How far the joints that crease the overall are bent, 0 at its standing shape and 1 at its seated one (the poses it is
  // draped in: tools/tailor_driver.mjs): the shoulder's and hip's angle to the trunk, the elbow's and knee's own.
  _flex(out) {
    const P = this._posePos, between = (a, b, c, d) => {
      let dot = 0, l = 0, m = 0;
      for (let k = 0; k < 3; k++) { const u = P[b][k] - P[a][k], v = P[d][k] - P[c][k]; dot += u * v; l += u * u; m += v * v; }
      return Math.acos(clamp(dot / Math.sqrt(l * m || 1), -1, 1));
    };
    for (let s = 0; s < 2; s++) {
      const arm = upperArmL + s, leg = thighL + s;
      out[s * 4] = clamp((between(spine4, spine3, arm, arm + 2) - 0.30) / 0.80, 0, 1.1);
      out[s * 4 + 1] = clamp((between(arm, arm + 2, arm + 2, arm + 4) - 0.40) / 1.15, 0, 1.15);
      out[s * 4 + 2] = clamp((between(spine3, spine1, leg, leg + 2) - 0.16) / 1.30, 0, 1.15);
      out[s * 4 + 3] = clamp((between(leg, leg + 2, leg + 2, leg + 4) - 0.10) / 1.45, 0, 1.2);
    }
  }

  // state: { profile, mode: 'wait' | 'run' | 'dsq' on foot, 'enter' | 'fire' climbing in, 'drive' | 'away'; t: 0..1 through
  // the climb; time, runner, doorOpen, groundY, car }. The body, solved and in the world, into `out` (makeDriverPose).
  pose(out, state) {
    const { profile, mode = 'drive', time = 0, car, runner, groundY } = state, G = this.goal;
    m3fromQuat(this._rootR, car.quat); v3copy(this._rootP, car.pos);
    if (mode === 'enter' || mode === 'fire') this.solve(G, poseBoarding(this, G, state, out.trail));
    else if (mode === 'drive' || mode === 'away') { poseSeated(this, G, profile, car); this.solve(G, 1); }
    else {
      this.fit(profile);
      const y = groundY ? groundY(runner.x, runner.z) : car.pos[1];
      m3fromQuat(this._m[3], car.quat); m3euler(this._rootR, 0, runner.yaw, 0); v3set(this._rootP, runner.x, y, runner.z);
      poseOnFoot(this, G, state, this._m[3], out.steps ||= makeSteps()); this.solve(G);
      (out.trail ||= new Trail()).keep(G, this._rootP, this._rootR, car.pos, this._m[3], time);
    }
    this._emit(out, this._rootP, this._rootR);
    return out;
  }
}

function makeDriverPose() {
  const bones = new Float64Array(PALETTE_FLOATS), v3 = () => new Float64Array(3);
  return { bones, helmet: bones.subarray(HELMET_SLOT * 12, FLEX_AT), flex: bones.subarray(FLEX_AT, FLEX_AT + 8), root: v3(), eye: v3(), headFwd: v3(), headUp: v3() };
}

export { BONE_COUNT, BONE, DriverRig, makeDriverPose };
