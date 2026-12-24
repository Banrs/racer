// 22-bone skeletal rig for the racing drivers:
//  - analytic 2-bone IK for hands and feet;
//  - on foot, the stance on the mark, the sprint and the turn to the car at the door (gait.js);
//  - the climb into the 499P and the RB17, each from a table of holds and steps on the car's own surfaces (board.js);
//  - the seated 499P, SF-26 and RB17 (rb17.js) driving postures with both hands on the turning wheel.
//
// Conventions: right-handed metres, +X right, +Y up, -Z forward. Rotations (m3euler) are (pitch, yaw, roll): pitch > 0
// leans back, yaw > 0 turns left, roll > 0 leans left. Facing direction for a yaw is (-sin yaw, -cos yaw).
// Output skinning matrices are 22 x 12 floats (row-major 3x4 affine matrices mapping rest-pose vertex -> world space),
// matching the instance matrix packing in render/people.js.
import { PI, TAU, DEG, clamp, lerp, smoothstep } from '../../core/math.js';
import { v3set, v3copy, v3add, v3sub, v3len, v3dist, v3norm, v3cross, m3id, m3copy, m3mul, m3mulT, m3vec, m3euler, m3fromQuat, m3fromAxisAngle, m3fromCols, m3frame, m3blend, solveTwoBoneIK, steerWheelInfo, doorPoint } from './rigmath.js';
import { BONE_COUNT, BONE, HELMET_SLOT, FLEX_AT, PALETTE_FLOATS } from './skeleton.js';
import { poseRB17Seated, RB17_BOARDING } from './rb17.js';
import { LMH_ENTRY } from './lmhentry.js';
import { poseBoarding } from './board.js';
import { poseOnFoot } from './gait.js';
// Seated LMH (499P) posture: the lower back reclined ~35 deg from upright (the FIA LMH seat's dorsal support is ~55 deg
// from horizontal at L1), the upper back rounding forward to the wheel (hips to shoulders ~31 deg) since the eye stays on
// the cockpit camera, and the neck and head bringing the gaze level down the road (the pitches sum to zero).
const SEAT_LMH = { hips: 27 * DEG, spine: 9 * DEG, chest: 0, upperChest: -8 * DEG, neck: -15 * DEG, head: -13 * DEG, forward: 10 * DEG, down: 4 * DEG, elbow: [0.30, -0.90, 0.30] };
const SEAT_F1 = { hips: 30 * DEG, spine: 4 * DEG, chest: 0, upperChest: -4 * DEG, neck: -15 * DEG, head: -15 * DEG, forward: 18 * DEG, down: -24 * DEG, elbow: [0.10, -0.78, 0.28] };

// Helmet fit on the head bone: a touch larger than the scanned shell (shoulder-to-helmet proportions of a real driver),
// seated ~8 mm lower so the eyes sit mid-visor.
const HELMET_MOUNT = [0, 0.0097, 0.008];         // from the head centre anchor

const FOOT_COAST = 0.08;                          // (s) how long the runner's last motion carries into the boarding


class DriverRig {
  constructor(bodyMeta) {
    this.bones = bodyMeta.bones;
    this.anchors = bodyMeta.anchors;
    // Rest joint heads, parent indices, and local offsets
    this.parent = new Int8Array(BONE_COUNT);
    this.restHead = Array.from({ length: BONE_COUNT }, () => new Float64Array(3));
    this.restTail = Array.from({ length: BONE_COUNT }, () => new Float64Array(3));
    this.restOffset = Array.from({ length: BONE_COUNT }, () => new Float64Array(3));
    for (let i = 0; i < BONE_COUNT; i++) {
      const b = this.bones[i];
      this.parent[i] = b.parent;
      v3set(this.restHead[i], b.head[0], b.head[1], b.head[2]);
      v3set(this.restTail[i], b.tail[0], b.tail[1], b.tail[2]);
      if (b.parent >= 0) v3sub(this.restOffset[i], this.restHead[i], this.restHead[b.parent]);
    }
    // Exact bone lengths in rest pose (of the limb bones: the head of the next bone along)
    this.len = this.restHead.map((h, i) => (i >= BONE.upperArmL && i <= BONE.forearmR || i >= BONE.thighL && i <= BONE.shinR ? v3dist(h, this.restHead[i + 2]) : 0));
    this.ankleH = this.restHead[BONE.footL][1]; // ~0.0816 m above sole ground

    // Rest-pose local frames for upper/lower limbs (so IK maps rest frame -> posed frame with exact twist)
    this.restFrame = Array.from({ length: BONE_COUNT }, () => new Float64Array(9));
    // Arms: the bend plane in the rest A-pose has the elbow back (+Z) and out
    const armRestFrame = (uIdx, fIdx, hIdx, sgn) => {
      const uDir = new Float64Array(3), fDir = new Float64Array(3), hint = new Float64Array(3);
      v3norm(uDir, v3sub(uDir, this.restHead[fIdx], this.restHead[uIdx]));
      v3norm(fDir, v3sub(fDir, this.restHead[hIdx], this.restHead[fIdx]));
      v3set(hint, sgn * 0.4, 0, 1);
      m3frame(this.restFrame[uIdx], uDir, hint);
      m3frame(this.restFrame[fIdx], fDir, hint);
    };
    armRestFrame(BONE.upperArmL, BONE.forearmL, BONE.handL, -1);
    armRestFrame(BONE.upperArmR, BONE.forearmR, BONE.handR, 1);

    // Legs: knee bends forward (-Z)
    const legRestFrame = (tIdx, sIdx, fIdx) => {
      const tDir = new Float64Array(3), sDir = new Float64Array(3);
      v3norm(tDir, v3sub(tDir, this.restHead[sIdx], this.restHead[tIdx]));
      v3norm(sDir, v3sub(sDir, this.restHead[fIdx], this.restHead[sIdx]));
      const fwd = [0, 0, -1];
      m3frame(this.restFrame[tIdx], tDir, fwd);
      m3frame(this.restFrame[sIdx], sDir, fwd);
    };
    legRestFrame(BONE.thighL, BONE.shinL, BONE.footL);
    legRestFrame(BONE.thighR, BONE.shinR, BONE.footR);

    // Hand rest grip frames (palm on the steering wheel):
    // Column 0: gripNormal (points out of palm toward wheel rim)
    // Column 1: fingerAxis (wrist -> middle knuckle)
    // Column 2: thumbAxis = cross(gripNormal, fingerAxis) (along wheel rim tangent)
    this.handRestFrame = {};
    this.palmRelWrist = {};
    for (const s of ['L', 'R']) {
      const hIdx = BONE['hand' + s];
      const palm = this.anchors['palm' + s];
      const grip = this.anchors['grip' + s];
      const gN = v3norm(new Float64Array(3), grip);
      const fA = v3norm(new Float64Array(3), v3sub(new Float64Array(3), this.restTail[hIdx], this.restHead[hIdx]));
      const d = gN[0] * fA[0] + gN[1] * fA[1] + gN[2] * fA[2];
      v3norm(fA, [fA[0] - gN[0] * d, fA[1] - gN[1] * d, fA[2] - gN[2] * d]);
      const tA = v3norm(new Float64Array(3), v3cross(new Float64Array(3), gN, fA));
      const F = new Float64Array(9);
      m3fromCols(F, gN, fA, tA);
      this.handRestFrame[s] = F;
      this.palmRelWrist[s] = v3sub(new Float64Array(3), palm, this.restHead[hIdx]);
    }

    // Eye and helmet mount offsets relative to head bone in rest pose
    this.eyeRelHead = v3sub(new Float64Array(3), this.anchors.eye, this.restHead[BONE.head]);
    const hc = this.anchors.headCentre;
    const helmetMount = [hc[0] + HELMET_MOUNT[0], hc[1] + HELMET_MOUNT[1], hc[2] + HELMET_MOUNT[2]];
    this.helmetRelHead = v3sub(new Float64Array(3), helmetMount, this.restHead[BONE.head]);

    // Working scratch arrays (zero per-frame GC allocation)
    this._localRot = Array.from({ length: BONE_COUNT }, () => new Float64Array(9));
    this._posePos = Array.from({ length: BONE_COUNT }, () => new Float64Array(3));
    this._poseRot = Array.from({ length: BONE_COUNT }, () => new Float64Array(9));
    this._xPos = Array.from({ length: BONE_COUNT }, () => new Float64Array(3));   // crossfade source pose
    this._xRot = Array.from({ length: BONE_COUNT }, () => new Float64Array(9));
    this._boneScale = new Float64Array(BONE_COUNT);
    this._scaledOff = Array.from({ length: BONE_COUNT }, () => new Float64Array(3));
    this._carR = new Float64Array(9);
    this._worldR = new Float64Array(9);
    this._tmpR = new Float64Array(9);
    this._tmpR2 = new Float64Array(9);
    this._tmpV = new Float64Array(3);
    this._tmpV2 = new Float64Array(3);
    this._tmpV3 = new Float64Array(3);
    this._tgt = new Float64Array(3);
    this._tgt2 = new Float64Array(3);
    this._pl = new Float64Array(3);
    this._ikB = new Float64Array(3);
    this._ikC = new Float64Array(3);
    this._pole = new Float64Array(3);
    this._rootPos = new Float64Array(3);
    this._rootRot = new Float64Array(9);
    this._k = new Float64Array(16);
    this._kf = new Float64Array(8);
    this._kp = new Float64Array(8);
    this._kh = new Float64Array(8);
    this._wheelR = new Float64Array(9);
    this._sV = Array.from({ length: 10 }, () => new Float64Array(3));
  }

  // Compute per-bone rest offset & scale for a driver profile
  _applyProfile(profile) {
    const { heightScale: hs, shoulderScale: ss, torsoScale: ts, legScale: ls } = profile;
    for (let i = 0; i < BONE_COUNT; i++) {
      let sc = hs;
      if (i >= BONE.thighL) sc = ls;
      else if (i <= BONE.upperChest) sc = ts;
      this._boneScale[i] = sc;
      const o = this.restOffset[i], so = this._scaledOff[i];
      if (i === BONE.clavicleL || i === BONE.clavicleR) {
        so[0] = o[0] * hs * ss; so[1] = o[1] * ts; so[2] = o[2] * hs;
      } else if (i === BONE.upperArmL || i === BONE.upperArmR) {
        so[0] = o[0] * hs * ss; so[1] = o[1] * hs; so[2] = o[2] * hs;
      } else if (i >= BONE.thighL) {
        so[0] = o[0] * hs; so[1] = o[1] * ls; so[2] = o[2] * ls;
      } else if (i <= BONE.upperChest) {
        so[0] = o[0] * hs; so[1] = o[1] * ts; so[2] = o[2] * ts;
      } else {
        so[0] = o[0] * hs; so[1] = o[1] * hs; so[2] = o[2] * hs;
      }
      m3id(this._localRot[i]);
    }
  }

  // Propagate FK from hips (in driver-local frame: +X right, +Y up, -Z forward)
  _solveFK(hipsX, hipsY, hipsZ) {
    v3set(this._posePos[0], hipsX, hipsY, hipsZ);
    m3copy(this._poseRot[0], this._localRot[0]);
    for (let i = 1; i < BONE_COUNT; i++) {
      const p = this.parent[i];
      m3vec(this._tmpV, this._poseRot[p], this._scaledOff[i]);
      v3add(this._posePos[i], this._posePos[p], this._tmpV);
      m3mul(this._poseRot[i], this._poseRot[p], this._localRot[i]);
    }
  }

  // Solve a 2-bone limb in driver-local space, its bones uIdx (upperArm or thigh, left or right), + 2 and + 4, at `scale`
  // (updates upper, lower, and child end bone positions & rotations)
  _solveLimbIK(uIdx, target, poleDir, scale) {
    const A = this._posePos[uIdx], lIdx = uIdx + 2, eIdx = uIdx + 4, L1 = this.len[uIdx] * scale, L2 = this.len[lIdx] * scale;
    solveTwoBoneIK(this._ikB, this._ikC, A, target, L1, L2, poleDir);
    const uDir = v3norm(this._tmpV, v3sub(this._tmpV, this._ikB, A));
    const lDir = v3norm(this._tmpV2, v3sub(this._tmpV2, this._ikC, this._ikB));
    // Bend hint: the true bend vector (B - midpoint(A, C)) when flexed, the pole when nearly straight
    const bend = this._tmpV3;
    bend[0] = this._ikB[0] - 0.5 * (A[0] + this._ikC[0]);
    bend[1] = this._ikB[1] - 0.5 * (A[1] + this._ikC[1]);
    bend[2] = this._ikB[2] - 0.5 * (A[2] + this._ikC[2]);
    const bl = v3len(bend);
    const hint = this._pole;
    if (bl > 0.012) {
      const k = smoothstep(0.012, 0.04, bl);
      hint[0] = lerp(poleDir[0], bend[0] / bl, k);
      hint[1] = lerp(poleDir[1], bend[1] / bl, k);
      hint[2] = lerp(poleDir[2], bend[2] / bl, k);
    } else {
      v3copy(hint, poleDir);
    }
    m3frame(this._tmpR, uDir, hint);
    m3mulT(this._poseRot[uIdx], this._tmpR, this.restFrame[uIdx]);
    v3copy(this._posePos[lIdx], this._ikB);
    m3frame(this._tmpR2, lDir, hint);
    m3mulT(this._poseRot[lIdx], this._tmpR2, this.restFrame[lIdx]);
    v3copy(this._posePos[eIdx], this._ikC);
  }

  // Lock a gloved hand onto a target palm position & grip orientation in driver-local space
  _gripWrist(s, palmPos, gripNormal, thumbAxis, hs) {
    const hIdx = BONE['hand' + s];
    // Target hand orientation: cols = [gripNormal, fingerAxis, col2] matching handRestFrame[s].
    // On handL, cross(gripNormal, fingerAxis) points toward the thumb (+thumbAxis); on handR (mirror image) to the
    // little finger (-thumbAxis).
    const gN = v3norm(this._tmpV, gripNormal);
    const tSign = s === 'L' ? 1 : -1;
    const c2 = v3set(this._tmpV2, thumbAxis[0] * tSign, thumbAxis[1] * tSign, thumbAxis[2] * tSign);
    v3norm(c2, c2);
    const fA = v3norm(this._tmpV3, v3cross(this._tmpV3, c2, gN));
    v3norm(c2, v3cross(c2, gN, fA));
    m3fromCols(this._tmpR, gN, fA, c2);
    m3mulT(this._poseRot[hIdx], this._tmpR, this.handRestFrame[s]);
    // Back-solve the wrist so the palm centre lands on palmPos
    m3vec(this._tmpV, this._poseRot[hIdx], this.palmRelWrist[s]);
    return v3set(this._tgt, palmPos[0] - this._tmpV[0] * hs, palmPos[1] - this._tmpV[1] * hs, palmPos[2] - this._tmpV[2] * hs);
  }

  _solveHandToGrip(s, palmPos, gripNormal, thumbAxis, elbowPole, hs) {
    this._solveLimbIK(BONE['upperArm' + s], this._gripWrist(s, palmPos, gripNormal, thumbAxis, hs), elbowPole, hs);
  }

  // A runner's hand: in line with the forearm, loosely closed, thumb up and palm toward the body.
  _orientHandNatural(s) {
    const hIdx = BONE['hand' + s], fIdx = BONE['forearm' + s];
    const fA = v3norm(this._tmpV3, v3sub(this._tmpV3, this._posePos[hIdx], this._posePos[fIdx]));
    // In runner space the thumb points forwards as the hand hangs
    // down. Projecting world up alone flips the wrist as the arm swings
    // through vertical. At a sideways reach, up is well conditioned.
    const lateral = smoothstep(.70, .97, Math.abs(fA[0])), dUp = fA[1], tDir = this._tmpV2;
    tDir[0] = -fA[0] * dUp * lateral;
    tDir[1] = lerp(-fA[2], 1 - fA[1] * dUp, lateral);
    tDir[2] = lerp(fA[1], -fA[2] * dUp, lateral);
    if (v3len(tDir) < 1e-4) v3set(tDir, 0, 0, -1);
    v3norm(tDir, tDir);
    const tSign = s === 'L' ? 1 : -1;
    tDir[0] *= tSign; tDir[1] *= tSign; tDir[2] *= tSign;
    const gNo = v3norm(this._tmpV, v3cross(this._tmpV, fA, tDir));
    m3fromCols(this._tmpR, gNo, fA, tDir);
    m3mulT(this._poseRot[hIdx], this._tmpR, this.handRestFrame[s]);
  }

  // Toes follow the foot; with the heel lifted (pitch < 0) they bend at the ball to stay flat on the ground.
  _placeToes(s, pitch) {
    const fIdx = BONE['foot' + s], tIdx = BONE['toe' + s];
    m3vec(this._tmpV, this._poseRot[fIdx], this._scaledOff[tIdx]);
    v3add(this._posePos[tIdx], this._posePos[fIdx], this._tmpV);
    if (pitch < 0) {
      m3euler(this._tmpR, -pitch, 0, 0);
      m3mul(this._poseRot[tIdx], this._poseRot[fIdx], this._tmpR);
    } else {
      m3copy(this._poseRot[tIdx], this._poseRot[fIdx]);
    }
  }

  // Build final world-space 3x4 skinning matrices + helmet matrix from driver-local posed bones + root transform
  _emitWorld(out, rootPos, rootRot) {
    const bonesOut = out.bones;
    const W = this._worldR;
    const wp = this._tmpV;
    const rh = this._tmpV2;
    for (let i = 0; i < BONE_COUNT; i++) {
      m3mul(W, rootRot, this._poseRot[i]);
      m3vec(wp, rootRot, this._posePos[i]);
      wp[0] += rootPos[0]; wp[1] += rootPos[1]; wp[2] += rootPos[2];
      const sc = this._boneScale[i];
      // Skinning matrix: p_world = wp + W * (sc * (p_rest - restHead)) = (sc * W) * p_rest + (wp - sc * W * restHead)
      const w0 = W[0] * sc, w1 = W[1] * sc, w2 = W[2] * sc;
      const w3 = W[3] * sc, w4 = W[4] * sc, w5 = W[5] * sc;
      const w6 = W[6] * sc, w7 = W[7] * sc, w8 = W[8] * sc;
      const H = this.restHead[i];
      const o = i * 12;
      bonesOut[o]     = w0; bonesOut[o + 1] = w1; bonesOut[o + 2]  = w2; bonesOut[o + 3]  = wp[0] - (w0 * H[0] + w1 * H[1] + w2 * H[2]);
      bonesOut[o + 4] = w3; bonesOut[o + 5] = w4; bonesOut[o + 6]  = w5; bonesOut[o + 7]  = wp[1] - (w3 * H[0] + w4 * H[1] + w5 * H[2]);
      bonesOut[o + 8] = w6; bonesOut[o + 9] = w7; bonesOut[o + 10] = w8; bonesOut[o + 11] = wp[2] - (w6 * H[0] + w7 * H[1] + w8 * H[2]);
    }
    // Helmet rigid world matrix + world eye & gaze vectors attached to posed head bone
    const hi = BONE.head;
    m3mul(W, rootRot, this._poseRot[hi]);
    m3vec(wp, rootRot, this._posePos[hi]);
    wp[0] += rootPos[0]; wp[1] += rootPos[1]; wp[2] += rootPos[2];
    const hs = this._boneScale[hi];
    m3vec(rh, W, this.eyeRelHead);
    if (out.eye) {
      out.eye[0] = wp[0] + rh[0] * hs;
      out.eye[1] = wp[1] + rh[1] * hs;
      out.eye[2] = wp[2] + rh[2] * hs;
    }
    if (out.headFwd) {
      out.headFwd[0] = -W[2]; out.headFwd[1] = -W[5]; out.headFwd[2] = -W[8];
    }
    if (out.headUp) {
      out.headUp[0] = W[1]; out.headUp[1] = W[4]; out.headUp[2] = W[7];
    }
    m3vec(rh, W, this.helmetRelHead);
    const hScale = lerp(1, hs, 0.35); // FIA helmets come in 2 shell sizes; scale subtly with stature
    const hm = out.helmet;
    hm[0] = W[0] * hScale; hm[1] = W[1] * hScale; hm[2]  = W[2] * hScale; hm[3]  = wp[0] + rh[0] * hs;
    hm[4] = W[3] * hScale; hm[5] = W[4] * hScale; hm[6]  = W[5] * hScale; hm[7]  = wp[1] + rh[1] * hs;
    hm[8] = W[6] * hScale; hm[9] = W[7] * hScale; hm[10] = W[8] * hScale; hm[11] = wp[2] + rh[2] * hs;
    out.root[0] = rootPos[0]; out.root[1] = rootPos[1]; out.root[2] = rootPos[2];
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
      const arm = BONE.upperArmL + s, leg = BONE.thighL + s;
      out[s * 4] = clamp((between(BONE.upperChest, BONE.chest, arm, arm + 2) - 0.30) / 0.80, 0, 1.1);
      out[s * 4 + 1] = clamp((between(arm, arm + 2, arm + 2, arm + 4) - 0.40) / 1.15, 0, 1.15);
      out[s * 4 + 2] = clamp((between(BONE.chest, BONE.spine, leg, leg + 2) - 0.16) / 1.30, 0, 1.15);
      out[s * 4 + 3] = clamp((between(leg, leg + 2, leg + 2, leg + 4) - 0.10) / 1.45, 0, 1.2);
    }
  }

  // ---------------------------------------------------------------- SEATED DRIVING POSE (in car MODEL space)
  _poseSeated(profile, car) {
    if (car.model.driverRig) return poseRB17Seated(this, profile, car);
    this._applyProfile(profile);
    const { heightScale: hs, legScale: ls } = profile;
    const wheel = steerWheelInfo(car.model);
    const isF1 = wheel.isF1;
    const eye = car.model.anchors.seatEye ?? car.model.anchors.driverEye;
    const headPose = car.headPose;
    const hp0 = headPose ? headPose[0] : 0, hp1 = headPose ? headPose[1] : 0, hp2 = headPose ? headPose[2] : 0;
    const S = isF1 ? SEAT_F1 : SEAT_LMH;

    m3euler(this._localRot[BONE.hips], S.hips, 0, 0);
    m3euler(this._localRot[BONE.spine], S.spine, 0, 0);
    m3euler(this._localRot[BONE.chest], S.chest, 0, 0);
    m3euler(this._localRot[BONE.upperChest], S.upperChest, 0, 0);
    m3euler(this._localRot[BONE.neck], S.neck, 0, 0);
    m3euler(this._localRot[BONE.head], S.head, 0, 0);
    // Shoulders a little forward to reach the wheel; in the single-seater rolled in between the cockpit's sides
    m3euler(this._localRot[BONE.clavicleL], 4 * DEG, -S.forward, -S.down);
    m3euler(this._localRot[BONE.clavicleR], 4 * DEG,  S.forward,  S.down);

    // First FK pass at the origin measures the hip-to-eye vector for this posture, the head still level: it then turns and
    // tips on the neck, and the belted body, the feet and the shoulders stay in the seat.
    this._solveFK(0, 0, 0);
    m3vec(this._tmpV, this._poseRot[BONE.head], this.eyeRelHead);
    const eyeRelHipsX = this._posePos[BONE.head][0] + this._tmpV[0] * hs;
    const eyeRelHipsY = this._posePos[BONE.head][1] + this._tmpV[1] * hs;
    const eyeRelHipsZ = this._posePos[BONE.head][2] + this._tmpV[2] * hs;

    const eyeX = eye[0], hipsX = eyeX - eyeRelHipsX, hipsY = eye[1] + (hs - 1) * 0.20 * 0.35 - eyeRelHipsY, hipsZ = eye[2] - eyeRelHipsZ;
    m3euler(this._localRot[BONE.neck], S.neck + hp1 * 0.35, hp0 * 0.35, hp2 * 0.35);
    m3euler(this._localRot[BONE.head], S.head + hp1 * 0.65, hp0 * 0.65, hp2 * 0.65);
    this._solveFK(hipsX, hipsY, hipsZ);

    // ---- Legs & feet onto pedals (left foot on the brake, right foot on the throttle)
    const thr = clamp(car.throttle || 0, 0, 1);
    const brk = clamp(car.brake || 0, 0, 1);
    const pedalY = isF1 ? hipsY + 0.14 : hipsY + 0.12;
    const pedalZ = isF1 ? hipsZ - 0.72 : hipsZ - 0.68;
    const footX = isF1 ? eyeX : eyeX - 0.03;
    const footHalf = isF1 ? 0.105 : 0.075;
    const [v0, v1, v2, v3, v4, v5, v6, v7, v8, v9] = this._sV;
    const kx = isF1 ? 0.12 : -0.05;
    v3set(v0, footX - footHalf, pedalY + 0.02 - brk * 0.025, pedalZ - brk * 0.035);
    v3set(v1, -kx, 1.0, -0.18);
    this._solveLimbIK(BONE.thighL, v0, v1, ls);
    v3set(v0, footX + footHalf, pedalY + 0.01 - thr * 0.020, pedalZ - thr * 0.045);
    v3set(v1, kx, 1.0, -0.18);
    this._solveLimbIK(BONE.thighR, v0, v1, ls);
    // Feet upright against the pedal faces (dorsiflexed, flexing with brake/throttle)
    m3euler(this._poseRot[BONE.footL], (68 - brk * 14) * DEG, -4 * DEG, 0);
    m3euler(this._poseRot[BONE.footR], (66 - thr * 18) * DEG,  4 * DEG, 0);
    this._placeToes('L', 0);
    this._placeToes('R', 0);

    // ---- Hands locked onto the rotating 9-and-3 steering wheel grips (zero allocation)
    const steerAng = lerp(wheel.angle0, wheel.angle1, car.wheelSteer || 0);
    const rotW = m3fromAxisAngle(this._wheelR, wheel.axis[0], wheel.axis[1], wheel.axis[2], steerAng);
    const wAxis = wheel.axis;
    v3set(v0, 0, 1, 0);
    v3set(v1, -wAxis[0], -wAxis[1], -wAxis[2]);
    const wRight = v3norm(v2, v3cross(v2, v0, v1));
    const wUp = v3norm(v3, v3cross(v3, v1, wRight));
    const R = wheel.gripR + 0.011;
    const rimUp = m3vec(v4, rotW, wUp);
    const [ex, ey, ez] = S.elbow;
    // Grips at 9 o'clock (-wRight) and 3 o'clock (+wRight)
    for (const s of ['L', 'R']) {
      const sgn = s === 'L' ? -1 : 1, q = sgn * R;
      m3vec(v6, rotW, v3set(v5, wRight[0] * q, wRight[1] * q, wRight[2] * q));
      v3set(v7, wheel.pivot[0] + v6[0], wheel.pivot[1] + v6[1], wheel.pivot[2] + v6[2] + 0.008);
      v3norm(v8, v3set(v8, -v6[0] + wAxis[0] * 0.04, -v6[1] + wAxis[1] * 0.04, -v6[2] + wAxis[2] * 0.04));
      this._solveHandToGrip(s, v7, v8, rimUp, v3set(v9, sgn * ex, ey, ez), hs);
    }
  }

  // Blend the current pose toward the one saved in _xPos/_xRot (w = 1: all of it).
  _crossfadeFrom(w) {
    if (w <= 0.001) return;
    for (let i = 0; i < BONE_COUNT; i++) {
      const p = this._posePos[i], q = this._xPos[i];
      p[0] = lerp(p[0], q[0], w); p[1] = lerp(p[1], q[1], w); p[2] = lerp(p[2], q[2], w);
      m3blend(this._poseRot[i], this._poseRot[i], this._xRot[i], w);
    }
  }

  // The on-foot pose just posed (runner-local, placed by _rootPos/_rootRot) saved in car MODEL space on `out`, with the
  // one before it, so the climb-in blends out of exactly what was last on screen and carries on with how it was moving:
  // the runner reaches the door still walking, mid-stride, braking and turning, never quite the squared-up arrival pose.
  _keepFootPose(out, carPos, time) {
    const F = out.foot || (out.foot = {
      pos: new Float64Array(BONE_COUNT * 3), rot: new Float64Array(BONE_COUNT * 9), time: 0,
      prevPos: new Float64Array(BONE_COUNT * 3), prevRot: new Float64Array(BONE_COUNT * 9), prevTime: -1, valid: false,
    });
    if (!F.valid) F.prevTime = -1;
    else if (time > F.time) {
      // (double-buffered: the last pose becomes the previous one)
      [F.pos, F.prevPos] = [F.prevPos, F.pos]; [F.rot, F.prevRot] = [F.prevRot, F.rot];
      F.prevTime = F.time;
    }
    const C = this._carR, R = this._rootRot, p = this._tmpV;
    for (let i = 0; i < BONE_COUNT; i++) {
      m3vec(p, R, this._posePos[i]);
      const dx = this._rootPos[0] + p[0] - carPos[0], dy = this._rootPos[1] + p[1] - carPos[1], dz = this._rootPos[2] + p[2] - carPos[2];
      // model = C^T (world - carPos)
      F.pos[i * 3] = C[0] * dx + C[3] * dy + C[6] * dz;
      F.pos[i * 3 + 1] = C[1] * dx + C[4] * dy + C[7] * dz;
      F.pos[i * 3 + 2] = C[2] * dx + C[5] * dy + C[8] * dz;
      m3mul(this._tmpR2, R, this._poseRot[i]);
      const Q = this._tmpR2, o = i * 9;
      for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) F.rot[o + r * 3 + c] = C[r] * Q[c] + C[3 + r] * Q[3 + c] + C[6 + r] * Q[6 + c];
    }
    F.time = time; F.valid = true;
  }

  // Into _xPos/_xRot: the last on-foot pose kept on `out`, if it is recent (else false: nothing to blend from). The kept
  // pose coasts on along each bone's last velocity (linear and angular), dying away over FOOT_COAST, so what the blend
  // into the boarding starts from keeps moving as the runner was (an inertialized transition, lite: no stall at the
  // switch while the boarding keys get going from rest).
  _enterFrom(out, time) {
    const F = out.foot, tau = F ? time - F.time : -1;
    if (!F?.valid || tau < 0 || tau > 0.5) return false;
    const dt = F.time - F.prevTime;
    // drift per unit of last-frame motion: integral of exp(-s / FOOT_COAST) over the time since that pose, / dt
    const k = F.prevTime >= 0 && dt > 1e-4 && dt < 0.1 ? FOOT_COAST * (1 - Math.exp(-tau / FOOT_COAST)) / dt : 0;
    const D = this._tmpR, E = this._tmpR2;
    for (let i = 0; i < BONE_COUNT; i++) {
      const o3 = i * 3, o9 = i * 9, X = this._xPos[i], XR = this._xRot[i];
      for (let c = 0; c < 3; c++) X[c] = F.pos[o3 + c] + (F.pos[o3 + c] - F.prevPos[o3 + c]) * k;
      for (let c = 0; c < 9; c++) XR[c] = F.rot[o9 + c];
      if (k === 0) continue;
      // last frame's turn D = R * Rprev^T as a rotation vector, carried on by k
      for (let c = 0; c < 9; c++) E[c] = F.prevRot[o9 + c];
      m3mulT(D, XR, E);
      const ang = Math.acos(clamp((D[0] + D[4] + D[8] - 1) * 0.5, -1, 1));
      if (ang < 1e-6 || ang > 1) continue;
      m3fromAxisAngle(E, D[7] - D[5], D[2] - D[6], D[3] - D[1], ang * k);
      m3mul(D, E, XR);
      m3copy(XR, D);
    }
    return true;
  }

  // ---------------------------------------------------------------- MAIN PUBLIC POSE ENTRYPOINT
  // Writes 22 x 12 skinning matrices + 12 helmet floats + eye/gaze vectors into `out` in WORLD space.
  pose(out, state) {
    const { profile, mode = 'drive', t = 0, time = 0, runner, doorOpen = 0, groundY, car } = state;
    m3fromQuat(this._carR, car.quat);
    const carPos = car.pos;

    // 1. In the car (MODEL space -> car world transform)
    if (out.foot && (mode === 'drive' || mode === 'away' || mode === 'fire')) out.foot.valid = false;
    if (mode === 'drive' || mode === 'away') {
      this._poseSeated(profile, car);
      this._emitWorld(out, carPos, this._carR);
      return out;
    }
    if (mode === 'fire') {
      poseBoarding(this, car.model.driverRig ? RB17_BOARDING : LMH_ENTRY, profile, car, mode, clamp(t, 0, 1), doorOpen);
      this._emitWorld(out, carPos, this._carR);
      return out;
    }
    // 2. Climbing in
    if (mode === 'enter') {
      const te = clamp(t, 0, 1);
      // out of the runner's last stride, whatever it left, into the boarding
      const from = te < 0.06 && this._enterFrom(out, time);
      poseBoarding(this, car.model.driverRig ? RB17_BOARDING : LMH_ENTRY, profile, car, mode, te, doorOpen);
      if (from) this._crossfadeFrom(1 - smoothstep(0, 0.06, te));
      this._emitWorld(out, carPos, this._carR);
      return out;
    }

    // 3. On foot: the live runner (human WASD or AI: 'wait' | 'run' | 'dsq')
    const seed = profile.stanceSeed;
    const breath = Math.sin(time * (2.1 + seed * 0.6) + seed * TAU);
    const sway = 0.06 * Math.sin(time * 0.37 + seed * 9.1);
    const reachTargetLocal = (px, py, pz, yaw) => {
      const wheel = steerWheelInfo(car.model);
      const ext = doorPoint(wheel, wheel.handle, doorOpen, [0, 0, 0]);
      m3vec(this._tmpV, this._carR, ext);
      const wx = carPos[0] + this._tmpV[0] - px, wy = carPos[1] + this._tmpV[1] - py, wz = carPos[2] + this._tmpV[2] - pz;
      const cy = Math.cos(-yaw), sy = Math.sin(-yaw);
      return [wx * cy + wz * sy, wy, -wx * sy + wz * cy];
    };

    const { x: px, z: pz, yaw } = runner, py = groundY ? groundY(px, pz) : carPos[1];
    if (runner.dsq) {
      // jump start: stood up off the mark, head down
      poseOnFoot(this, profile, { speed: 0, breath, headPitch: -0.35, lean: 0.04 });
    } else {
      const reach = runner.doorReach || 0;
      poseOnFoot(this, profile, {
        speed: runner.speed || 0, phase: runner.phase || 0, accel: runner.accel || 0, turnRate: runner.turnRate || 0,
        breath, ready: smoothstep(0, 1, runner.ready || 0), headYaw: (runner.speed || 0) < 0.05 ? sway : 0,
        lean: 0.34 * reach, reach, reachTarget: reach > 0.001 ? reachTargetLocal(px, py, pz, yaw) : null,
      });
    }
    v3set(this._rootPos, px, py, pz);
    m3euler(this._rootRot, 0, yaw, 0);
    this._emitWorld(out, this._rootPos, this._rootRot);
    this._keepFootPose(out, carPos, time);
    return out;
  }
}

function makeDriverPose() {
  const bones = new Float32Array(PALETTE_FLOATS);
  return {
    bones, helmet: bones.subarray(HELMET_SLOT * 12, FLEX_AT), flex: bones.subarray(FLEX_AT, FLEX_AT + 8),
    root: new Float32Array(3),
    eye: new Float32Array(3),
    headFwd: new Float32Array(3),
    headUp: new Float32Array(3),
  };
}

export { BONE_COUNT, BONE, DriverRig, makeDriverPose };
