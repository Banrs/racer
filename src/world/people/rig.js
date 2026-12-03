// 22-bone skeletal rig for the racing drivers:
//  - analytic 2-bone IK for hands and feet;
//  - a procedural run cycle whose planted boot travels exactly with the road (see boarding.js strideLength), an upright
//    stance on the mark, and the turn to face the car at the door;
//  - the Le Mans start boarding of the Ferrari 499P, keyframed against the car's own geometry: open the door from
//    outside, turn to face forward, right leg over the sidepod into the cockpit while sitting onto its edge, left leg
//    after it, slide across the sill and drop into the seat, take the door's inside handle and pull it shut;
//  - the seated LMH (499P) and F1 (SF-26) driving postures with both hands on the turning wheel.
//
// Conventions: right-handed metres, +X right, +Y up, -Z forward. Rotations (m3euler) are (pitch, yaw, roll): pitch > 0
// leans back, yaw > 0 turns left, roll > 0 leans left. Facing direction for a yaw is (-sin yaw, -cos yaw).
// Output skinning matrices are 22 x 12 floats (row-major 3x4 affine matrices mapping rest-pose vertex -> world space),
// matching the instance matrix packing in render/cars.js.
import { PI, TAU, DEG, clamp, lerp, smoothstep } from '../../core/math.js';
import { v3set, v3copy, v3add, v3sub, v3len, v3dist, v3norm, v3cross, m3id, m3copy, m3mul, m3mulT, m3vec, m3euler, m3fromQuat, m3fromAxisAngle, m3fromCols, m3frame, m3blend, sampleKeys, solveTwoBoneIK, steerWheelInfo, DOOR_EXT_HANDLE, DOOR_INT_HANDLE, doorPoint, sampleSprintProfile } from './rigmath.js';
import { ARRIVAL, strideLength } from './boarding.js';

const BONE_NAMES = [
  'hips', 'spine', 'chest', 'upperChest', 'neck', 'head',
  'clavicleL', 'clavicleR', 'upperArmL', 'upperArmR', 'forearmL', 'forearmR', 'handL', 'handR',
  'thighL', 'thighR', 'shinL', 'shinR', 'footL', 'footR', 'toeL', 'toeR',
];
const BONE_COUNT = BONE_NAMES.length;
const BONE = Object.fromEntries(BONE_NAMES.map((n, i) => [n, i]));

// Seated LMH (499P) posture: the lower back reclined ~35 deg from upright (the FIA LMH seat's dorsal support is ~55 deg
// from horizontal at L1), the upper back rounding forward to the wheel (hips to shoulders ~31 deg) since the eye stays on
// the cockpit camera, and the neck and head bringing the gaze level down the road (the pitches sum to zero).
const SEAT_LMH = { hips: 27 * DEG, spine: 9 * DEG, chest: 0, upperChest: -8 * DEG, neck: -15 * DEG, head: -13 * DEG };
const SEAT_F1 = { hips: 42 * DEG, spine: 8 * DEG, chest: 4 * DEG, upperChest: -8 * DEG, neck: -24 * DEG, head: -22 * DEG };

// Helmet fit on the head bone: a touch larger than the scanned shell (shoulder-to-helmet proportions of a real driver),
// seated ~8 mm lower so the eyes sit mid-visor.
const HELMET_SCALE = 1.06;
const HELMET_MOUNT = [0, 0.0097, 0.008];         // from the head centre anchor

// Holds during the boarding (car MODEL frame, where the palm goes): the top rear corner of the door opening (the
// B-pillar, the right hand's), the sidepod's top behind the hips and the sill's lip at the back of the opening (the
// left hand's, pushing down while the body goes across and in).
const SUP_PILLAR_R = [-0.40, 1.01, 0.05];
const SUP_POD_L = [-0.90, 0.63, 0.12];
const SUP_SILL_L = [-0.58, 0.67, 0.02];
const PALM_REACH = 0.085;                         // wrist -> middle of the palm (m, at heightScale 1)
const FOOT_COAST = 0.08;                          // (s) how long the runner's last motion carries into the boarding

const flat = (rows) => Float64Array.from(rows.flat());

class DriverRig {
  constructor(bodyMeta, helmetMeta) {
    this.bones = bodyMeta.bones;
    this.anchors = bodyMeta.anchors;
    this.height = bodyMeta.height || 1.77;
    this.helmetRimY = helmetMeta?.anchors?.rimY ?? -0.121;
    // Rest joint heads, parent indices, bone lengths, and rest directions
    this.parent = new Int8Array(BONE_COUNT);
    this.restHead = Array.from({ length: BONE_COUNT }, () => new Float64Array(3));
    this.restTail = Array.from({ length: BONE_COUNT }, () => new Float64Array(3));
    this.restOffset = Array.from({ length: BONE_COUNT }, () => new Float64Array(3));
    this.restDir = Array.from({ length: BONE_COUNT }, () => new Float64Array(3));
    this.restLen = new Float64Array(BONE_COUNT);
    for (let i = 0; i < BONE_COUNT; i++) {
      const b = this.bones[i];
      this.parent[i] = b.parent;
      v3set(this.restHead[i], b.head[0], b.head[1], b.head[2]);
      v3set(this.restTail[i], b.tail[0], b.tail[1], b.tail[2]);
      if (b.parent >= 0) v3sub(this.restOffset[i], this.restHead[i], this.restHead[b.parent]);
      const d = new Float64Array(3);
      v3sub(d, this.restTail[i], this.restHead[i]);
      this.restLen[i] = v3len(d);
      v3norm(this.restDir[i], d);
    }
    // Exact limb lengths in rest pose
    this.lenUpperArmL = v3dist(this.restHead[BONE.upperArmL], this.restHead[BONE.forearmL]);
    this.lenForearmL = v3dist(this.restHead[BONE.forearmL], this.restHead[BONE.handL]);
    this.lenUpperArmR = v3dist(this.restHead[BONE.upperArmR], this.restHead[BONE.forearmR]);
    this.lenForearmR = v3dist(this.restHead[BONE.forearmR], this.restHead[BONE.handR]);
    this.lenThighL = v3dist(this.restHead[BONE.thighL], this.restHead[BONE.shinL]);
    this.lenShinL = v3dist(this.restHead[BONE.shinL], this.restHead[BONE.footL]);
    this.lenThighR = v3dist(this.restHead[BONE.thighR], this.restHead[BONE.shinR]);
    this.lenShinR = v3dist(this.restHead[BONE.shinR], this.restHead[BONE.footR]);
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
    this._swing = new Float64Array(16);
    this._seatHandRot = { L: new Float64Array(9), R: new Float64Array(9) };
    this._seatHandPos = { L: new Float64Array(3), R: new Float64Array(3) };
    this._boardCache = new Map();
  }

  // Compute per-bone rest offset & scale for a driver profile
  _applyProfile(profile) {
    const hs = profile?.heightScale ?? 1;
    const ss = profile?.shoulderScale ?? 1;
    const ts = profile?.torsoScale ?? hs;
    const ls = profile?.legScale ?? hs;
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

  // Solve a 2-bone limb in driver-local space (updates upper, lower, and child end bone positions & rotations)
  _solveLimbIK(uIdx, lIdx, eIdx, target, poleDir, L1, L2) {
    const A = this._posePos[uIdx];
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
  _solveHandToGrip(side, palmPos, gripNormal, thumbAxis, elbowPole, hs) {
    const s = side;
    const uIdx = BONE['upperArm' + s], fIdx = BONE['forearm' + s], hIdx = BONE['hand' + s];
    // Target hand orientation: cols = [gripNormal, fingerAxis, col2] matching handRestFrame[s].
    // On handL, cross(gripNormal, fingerAxis) points toward the thumb (+thumbAxis); on handR (mirror image) to the
    // little finger (-thumbAxis).
    const gN = v3norm(this._tmpV, gripNormal);
    const tSign = s === 'L' ? 1 : -1;
    const c2 = v3norm(this._tmpV2, [thumbAxis[0] * tSign, thumbAxis[1] * tSign, thumbAxis[2] * tSign]);
    const fA = v3norm(this._tmpV3, v3cross(this._tmpV3, c2, gN));
    v3norm(c2, v3cross(c2, gN, fA));
    m3fromCols(this._tmpR, gN, fA, c2);
    m3mulT(this._poseRot[hIdx], this._tmpR, this.handRestFrame[s]);
    // Back-solve the wrist so the palm centre lands on palmPos
    m3vec(this._tmpV, this._poseRot[hIdx], this.palmRelWrist[s]);
    const wristTarget = [palmPos[0] - this._tmpV[0] * hs, palmPos[1] - this._tmpV[1] * hs, palmPos[2] - this._tmpV[2] * hs];
    const L1 = (s === 'L' ? this.lenUpperArmL : this.lenUpperArmR) * hs;
    const L2 = (s === 'L' ? this.lenForearmL : this.lenForearmR) * hs;
    this._solveLimbIK(uIdx, fIdx, hIdx, wristTarget, elbowPole, L1, L2);
  }

  // Hand in line with the forearm, loosely closed, thumb up and palm toward the body: running, reaching, holding a
  // door edge or a roof rail. blendRot/blend: part-way toward another hand rotation (a wheel grip).
  _orientHandNatural(s, blendRot = null, blend = 0) {
    const hIdx = BONE['hand' + s], fIdx = BONE['forearm' + s];
    const fA = v3norm(this._tmpV3, v3sub(this._tmpV3, this._posePos[hIdx], this._posePos[fIdx]));
    const dUp = fA[1];
    const tDir = this._tmpV2;
    tDir[0] = -fA[0] * dUp; tDir[1] = 1 - fA[1] * dUp; tDir[2] = -fA[2] * dUp;
    if (v3len(tDir) < 1e-4) v3set(tDir, 0, 0, -1);
    v3norm(tDir, tDir);
    const tSign = s === 'L' ? 1 : -1;
    tDir[0] *= tSign; tDir[1] *= tSign; tDir[2] *= tSign;
    const gNo = v3norm(this._tmpV, v3cross(this._tmpV, fA, tDir));
    m3fromCols(this._tmpR, gNo, fA, tDir);
    m3mulT(this._poseRot[hIdx], this._tmpR, this.handRestFrame[s]);
    if (blendRot && blend > 0.001) m3blend(this._poseRot[hIdx], this._poseRot[hIdx], blendRot, blend);
  }

  // Reach a hand so the middle of its palm lands on `palm` (driver-local), elbow bent toward `pole`.
  _reachPalm(s, palm, pole, hs) {
    const sh = this._posePos[BONE['upperArm' + s]];
    const d = v3sub(this._tgt2, palm, sh), l = v3len(d) || 1;
    const r = PALM_REACH * hs / l;
    const w = this._tgt;
    w[0] = palm[0] - d[0] * r; w[1] = palm[1] - d[1] * r; w[2] = palm[2] - d[2] * r;
    const L1 = (s === 'L' ? this.lenUpperArmL : this.lenUpperArmR) * hs;
    const L2 = (s === 'L' ? this.lenForearmL : this.lenForearmR) * hs;
    this._solveLimbIK(BONE['upperArm' + s], BONE['forearm' + s], BONE['hand' + s], w, pole, L1, L2);
  }

  // Toes follow the foot; with the heel lifted (pitch < 0) they bend at the ball to stay flat on the ground.
  _placeToes(s, pitch) {
    const fIdx = BONE['foot' + s], tIdx = BONE['toe' + s];
    m3vec(this._tmpV, this._poseRot[fIdx], this._scaledOff[tIdx]);
    v3add(this._posePos[tIdx], this._posePos[fIdx], this._tmpV);
    if (pitch < 0) {
      m3euler(this._tmpR, -pitch * 0.9, 0, 0);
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
    const hScale = HELMET_SCALE * lerp(1, hs, 0.35); // FIA helmets come in 2 shell sizes; scale subtly with stature
    const hm = out.helmet;
    hm[0] = W[0] * hScale; hm[1] = W[1] * hScale; hm[2]  = W[2] * hScale; hm[3]  = wp[0] + rh[0] * hs;
    hm[4] = W[3] * hScale; hm[5] = W[4] * hScale; hm[6]  = W[5] * hScale; hm[7]  = wp[1] + rh[1] * hs;
    hm[8] = W[6] * hScale; hm[9] = W[7] * hScale; hm[10] = W[8] * hScale; hm[11] = wp[2] + rh[2] * hs;
    out.root[0] = rootPos[0]; out.root[1] = rootPos[1]; out.root[2] = rootPos[2];
    out.visible = true;
  }

  // ---------------------------------------------------------------- SEATED DRIVING POSE (in car MODEL space)
  // headYaw: extra look to the side (rad, + = left), e.g. at the door while pulling it shut.
  _poseSeated(profile, car, headYaw = 0) {
    this._applyProfile(profile);
    const hs = profile?.heightScale ?? 1;
    const ls = profile?.legScale ?? hs;
    const wheel = steerWheelInfo(car.model);
    const isF1 = wheel.isF1;
    const cockpit = car.model?.anchors?.cockpit || (isF1 ? [0, 0.845, -0.373] : [-0.143, 0.714, -0.365]);
    const headPose = car.headPose || [0, 0, 0];
    const S = isF1 ? SEAT_F1 : SEAT_LMH;

    m3euler(this._localRot[BONE.hips], S.hips, 0, 0);
    m3euler(this._localRot[BONE.spine], S.spine, 0, 0);
    m3euler(this._localRot[BONE.chest], S.chest, 0, 0);
    m3euler(this._localRot[BONE.upperChest], S.upperChest, 0, 0);
    m3euler(this._localRot[BONE.neck], S.neck + headPose[1] * 0.35, headPose[0] * 0.35 + headYaw * 0.4, headPose[2] * 0.35);
    m3euler(this._localRot[BONE.head], S.head + headPose[1] * 0.65, headPose[0] * 0.65 + headYaw * 0.6, headPose[2] * 0.65);
    // Slight forward shoulder protraction for comfortable reach to the steering wheel
    m3euler(this._localRot[BONE.clavicleL], 4 * DEG, -10 * DEG, -4 * DEG);
    m3euler(this._localRot[BONE.clavicleR], 4 * DEG,  10 * DEG,  4 * DEG);

    // First FK pass at origin to measure hips -> eye vector so we seat the driver's eyes right at anchors.cockpit
    this._solveFK(0, 0, 0);
    m3vec(this._tmpV, this._poseRot[BONE.head], this.eyeRelHead);
    const eyeRelHipsX = this._posePos[BONE.head][0] + this._tmpV[0] * hs;
    const eyeRelHipsY = this._posePos[BONE.head][1] + this._tmpV[1] * hs;
    const eyeRelHipsZ = this._posePos[BONE.head][2] + this._tmpV[2] * hs;

    // Target eye position in car MODEL space aligned with the raised driving cockpit cam (high sightline + roof clearance)
    const hOff = (hs - 1) * 0.20;
    const eyeX = isF1 ? 0 : cockpit[0];
    const eyeY = isF1 ? (cockpit[1] + 0.020 + hOff * 0.35) : (cockpit[1] + 0.085 + hOff * 0.35);
    const eyeZ = isF1 ? (cockpit[2] + 0.020) : (cockpit[2] - 0.010);
    const hipsX = eyeX - eyeRelHipsX;
    const hipsY = eyeY - eyeRelHipsY;
    const hipsZ = eyeZ - eyeRelHipsZ;
    this._solveFK(hipsX, hipsY, hipsZ);

    // ---- Legs & feet onto pedals (left foot on the brake, right foot on the throttle)
    const thr = clamp(car.throttle || 0, 0, 1);
    const brk = clamp(car.brake || 0, 0, 1);
    const Lthigh = this.lenThighL * ls, Lshin = this.lenShinL * ls;
    const pedalY = isF1 ? hipsY + 0.14 : hipsY + 0.12;      // (LMH: heels on the footwell floor, ~0.2 m up)
    const pedalZ = isF1 ? hipsZ - 0.72 : hipsZ - 0.68;
    const footX = isF1 ? eyeX : eyeX - 0.03;      // (LMH: the footwell's middle, left of the seat's)
    const footHalf = isF1 ? 0.105 : 0.075;        // (LMH: knees together in a footwell ~30 cm wide)
    const footTargetL = [footX - footHalf, pedalY + 0.02 - brk * 0.025, pedalZ - brk * 0.035];
    const footTargetR = [footX + footHalf, pedalY + 0.01 - thr * 0.020, pedalZ - thr * 0.045];
    const kx = isF1 ? 0.12 : -0.05;
    this._solveLimbIK(BONE.thighL, BONE.shinL, BONE.footL, footTargetL, [-kx, 1.0, -0.18], Lthigh, Lshin);
    this._solveLimbIK(BONE.thighR, BONE.shinR, BONE.footR, footTargetR, [ kx, 1.0, -0.18], Lthigh, Lshin);
    // Feet upright against the pedal faces (dorsiflexed, flexing with brake/throttle)
    m3euler(this._poseRot[BONE.footL], (68 - brk * 14) * DEG, -4 * DEG, 0);
    m3euler(this._poseRot[BONE.footR], (66 - thr * 18) * DEG,  4 * DEG, 0);
    this._placeToes('L', 0);
    this._placeToes('R', 0);

    // ---- Hands locked onto the rotating 9-and-3 steering wheel grips
    const steerAng = lerp(wheel.angle0, wheel.angle1, car.wheelSteer || 0);
    const rotW = m3fromAxisAngle(this._tmpR2, wheel.axis[0], wheel.axis[1], wheel.axis[2], steerAng);
    // Wheel plane basis: wRight across, wUp up the rim, wheel.axis forward through the column
    const wAxis = wheel.axis;
    const wRight = v3norm([0, 0, 0], v3cross([0, 0, 0], [0, 1, 0], [-wAxis[0], -wAxis[1], -wAxis[2]]));
    const wUp = v3norm([0, 0, 0], v3cross([0, 0, 0], [-wAxis[0], -wAxis[1], -wAxis[2]], wRight));
    const R = wheel.gripR + 0.011;
    // Left grip = 9 o'clock (-wRight), right grip = 3 o'clock (+wRight), rotated with the wheel
    const gripOffsetL = m3vec([0, 0, 0], rotW, [-wRight[0] * R, -wRight[1] * R, -wRight[2] * R]);
    const gripOffsetR = m3vec([0, 0, 0], rotW, [ wRight[0] * R,  wRight[1] * R,  wRight[2] * R]);
    const gripPosL = [wheel.pivot[0] + gripOffsetL[0], wheel.pivot[1] + gripOffsetL[1], wheel.pivot[2] + gripOffsetL[2] + 0.008];
    const gripPosR = [wheel.pivot[0] + gripOffsetR[0], wheel.pivot[1] + gripOffsetR[1], wheel.pivot[2] + gripOffsetR[2] + 0.008];
    // Thumbs up along the rim (turning with it); palms in toward the hub, a little forward along the column
    const rimUp = m3vec([0, 0, 0], rotW, wUp);
    const palmInL = v3norm([0, 0, 0], [-gripOffsetL[0] + wAxis[0] * 0.04, -gripOffsetL[1] + wAxis[1] * 0.04, -gripOffsetL[2] + wAxis[2] * 0.04]);
    const palmInR = v3norm([0, 0, 0], [-gripOffsetR[0] + wAxis[0] * 0.04, -gripOffsetR[1] + wAxis[1] * 0.04, -gripOffsetR[2] + wAxis[2] * 0.04]);
    // Elbows low and tucked in (the LMH cockpit is ~45 cm wide at the elbows), clear of the side walls
    const ex = isF1 ? 0.55 : 0.30, ey = isF1 ? -0.78 : -0.90, ez = isF1 ? 0.28 : 0.30;
    this._solveHandToGrip('L', gripPosL, palmInL, rimUp, [-ex, ey, ez], hs);
    this._solveHandToGrip('R', gripPosR, palmInR, rimUp, [ ex, ey, ez], hs);
  }

  // ---------------------------------------------------------------- STANDING / RUNNING (in runner-local space)
  // Runner-local frame: origin on the ground under the pelvis, facing -Z (the way it runs), +X right, +Y up.
  //   speed (m/s), phase (gait cycle, 1 = a full left + right stride, advanced by distance / strideLength(speed)),
  //   accel (m/s^2: driving lean), turnRate (rad/s: lean into the turn), ready (0..1 set to go), breath (-1..1),
  //   headYaw / headPitch (gaze), lean (extra trunk lean, rad), reach (0..1) + reachTarget (runner-local [x, y, z]):
  //   the left hand reaching for the door.
  _poseRunner(profile, p) {
    this._applyProfile(profile);
    const hs = profile?.heightScale ?? 1;
    const ls = profile?.legScale ?? hs;
    const Lthigh = this.lenThighL * ls, Lshin = this.lenShinL * ls;
    const a = this.ankleH * ls;
    const hip0 = this.restHead[BONE.hips][1] * ls;
    const carry = profile?.armCarry ?? 0;
    const v = Math.max(0, p.speed || 0), accel = p.accel || 0, turnRate = p.turnRate || 0;
    const ready = p.ready || 0, breath = p.breath || 0, reach = p.reach || 0;
    const run = smoothstep(0.2, 1.5, v);              // standing .. running gait
    const k = smoothstep(2.5, 7.0, v);                 // jog .. flat out
    const L = strideLength(v), duty = lerp(0.40, 0.27, k), Ls = duty * L;
    const ph = (((p.phase || 0) % 1) + 1) % 1, ang = ph * TAU;
    const mid = Math.cos(ang - PI * duty);             // +1 at the left boot's mid-stance, -1 at the right's
    // Overlapping action: the thorax turns a beat after the pelvis, the arms after the thorax, the head settles last
    const lag = 0.04 * TAU;
    // Standing at ease: contrapposto, the weight on one leg (each driver his own side), squared up to reach for the door
    // or get set, gone once running
    const ws = (profile?.stanceSeed ?? 0.25) < 0.5 ? 1 : -1;     // the weight leg: +1 right, -1 left
    const at = (1 - ready) * (1 - reach), cp = at * (1 - run);
    const tilt = ws * 4 * DEG * cp;                               // (the free side of the pelvis dropped)

    // Pelvis: lower while running, lowest at each mid-stance and highest in flight, swaying out over each planted boot;
    // standing, shifted out over the weight leg
    const bounce = -lerp(0.012, 0.032, k) * run * Math.cos(TAU * (2 * ph - duty));
    const hipsX = (0.022 * ws * cp - 0.012 * lerp(1, 0.5, k) * run * mid) * hs;
    let hipsY = hip0 - 0.006 - lerp(0.03, 0.06, k) * run - 0.05 * ready + bounce;
    // Trunk: a little lean at a steady speed, a lot while driving hard off the mark, back when pulling up
    const lean = clamp(0.03 + (0.016 * v + 0.05 * clamp(accel, -6, 8)) * run + 0.16 * ready + (p.lean || 0), -0.2, 0.62);
    // (none while squaring up to the door: that turn is the body's, not the path's)
    const bank = clamp(Math.atan(v * turnRate / 9.81) * 0.8, -0.35, 0.35) * run * (1 - reach);
    // Pelvis turns with the leg swinging through and the thorax counter-rotates with the arms; the swing side's hip dips
    // ~5 deg over each stance with the trunk bending back against it a beat later. Standing, the shoulders tilt
    // against the dropped hip.
    const pelvA = lerp(0.08, 0.14, k) * run, chestA = lerp(0.12, 0.22, k) * run;
    const pelvYaw = -pelvA * Math.cos(ang), chestYaw = chestA * Math.cos(ang - lag);
    const hipDrop = -0.085 * run * mid, trunkDrop = -0.085 * run * Math.cos(ang - PI * duty - lag);
    m3euler(this._localRot[BONE.hips], -lean * 0.45, pelvYaw, bank + hipDrop + tilt);
    m3euler(this._localRot[BONE.spine], -lean * 0.22, chestYaw * 0.35, -trunkDrop * 0.6 - tilt * 0.9);
    m3euler(this._localRot[BONE.chest], -lean * 0.18, chestYaw * 0.4, -trunkDrop * 0.4 - tilt * 0.6);
    m3euler(this._localRot[BONE.upperChest], -lean * 0.15 + 0.012 * breath, chestYaw * 0.25, -tilt * 0.3);
    // The head stays level (steadied a beat late) and looks where the runner goes
    const headYaw = p.headYaw || 0, headPitch = p.headPitch || 0;
    const trunkYaw = -pelvA * Math.cos(ang - lag) + chestA * Math.cos(ang - 2 * lag);
    m3euler(this._localRot[BONE.neck], lean * 0.42 + headPitch * 0.4, -trunkYaw * 0.45 + headYaw * 0.4, -bank * 0.35 + tilt * 0.3);
    m3euler(this._localRot[BONE.head], lean * 0.48 + headPitch * 0.6, -trunkYaw * 0.55 + headYaw * 0.6, -bank * 0.4 + tilt * 0.3);
    const shrug = 0.04 * run * Math.cos(ang - lag);
    m3euler(this._localRot[BONE.clavicleL], 0, -shrug, -2 * DEG);
    m3euler(this._localRot[BONE.clavicleR], 0, -shrug,  2 * DEG);

    // ---- Legs. Stance: the boot lands a third of a stance ahead of the hips and leaves two thirds behind, travelling
    // back exactly with the road (strideLength), rolling heel to toe, on a narrow track (~9 cm between the boots' centre
    // lines, as runners land near the midline). Swing: heel kicked up behind, knee driven through, the boot bowing out
    // round the planted leg and pawed back down onto the road. Standing: boots under the hips, toed out a little with
    // the knees over the toes; the weight leg slanting in under the shifted pelvis, the free one a touch forward.
    const K = this._swing;
    K[0] = 0;    K[1] = 0.66 * Ls;              K[2] = 0;                       K[3] = -lerp(0.40, 0.62, k);
    K[4] = 0.32; K[5] = 0.10 * L + 0.06;        K[6] = lerp(0.14, 0.44, k);     K[7] = -lerp(0.70, 1.05, k);
    K[8] = 0.70; K[9] = -(0.11 * L + 0.05);     K[10] = lerp(0.09, 0.22, k);    K[11] = 0.06;
    K[12] = 1;   K[13] = -0.34 * Ls;            K[14] = 0;                      K[15] = 0.06;
    // ankle target into _tgt for gait position u; returns the boot's pitch
    const footAt = (s, u) => {
      const sgn = s === 'L' ? -1 : 1, wLeg = sgn === ws;
      let z, lift, pitch, bow = 0;
      if (u < duty) {
        const st = u / duty;
        z = lerp(-0.34, 0.66, st) * Ls;
        lift = 0;
        pitch = 0.06 * (1 - smoothstep(0, 0.25, st)) - lerp(0.40, 0.62, k) * smoothstep(0.5, 1, st);
      } else {
        const sw = (u - duty) / (1 - duty);
        sampleKeys(K, 3, sw, this._kf);
        z = this._kf[0]; lift = this._kf[1] * ls; pitch = this._kf[2];
        bow = Math.sin(PI * sw);
      }
      // standing (ready: left ahead, right back on its toes)
      const standX = lerp(0.08, wLeg ? 0.068 : 0.085, at);
      const standZ = lerp(wLeg ? 0 : -0.05 * (1 - reach), s === 'L' ? -0.10 : 0.14, ready) * hs;
      const standPitch = s === 'R' ? -0.35 * ready : 0;
      const fp = lerp(standPitch, pitch, run);
      // the lowest point of the boot (ball with the heel up, heel with the toes up) stays on or above the road
      const floor = a * Math.cos(fp) + Math.max(Math.sin(-fp) * 0.145, Math.sin(fp) * 0.068, 0) * ls + 0.002;
      const T = this._tgt;
      T[0] = sgn * lerp(standX, lerp(0.05, 0.04, k) + 0.035 * bow, run) * hs;
      T[1] = floor + lift * run;
      T[2] = lerp(standZ, z, run);
      return fp;
    };
    const legIK = (s, fp) => {
      const sgn = s === 'L' ? -1 : 1, wLeg = sgn === ws;
      const toeOut = lerp(lerp(0.10, wLeg ? 0.12 : 0.17, at), 0.07, run);
      // (knees over the toes; the free knee, bent, comes forward rather than out)
      const kx = lerp(lerp(0.10, wLeg ? 0.12 : 0.03, at), 0.04, run);
      const fIdx = BONE['foot' + s];
      this._solveLimbIK(BONE['thigh' + s], BONE['shin' + s], fIdx, this._tgt, [sgn * kx, 0.12, -1.0], Lthigh, Lshin);
      m3euler(this._poseRot[fIdx], fp, -sgn * toeOut, 0);
      this._placeToes(s, fp);
    };
    const uL = ph, uR = ph + 0.5 - Math.floor(ph + 0.5);
    // standing, the weight knee just soft (~9 deg): the pelvis height follows from where that boot stands
    if (cp > 0.001) {
      this._solveFK(hipsX, hipsY, 0);
      const wS = ws > 0 ? 'R' : 'L';
      footAt(wS, ws > 0 ? uR : uL);
      const H = this._posePos[BONE['thigh' + wS]], T = this._tgt, dx = H[0] - T[0], dz = H[2] - T[2];
      const d2 = Lthigh * Lthigh + Lshin * Lshin + 2 * Lthigh * Lshin * Math.cos(9 * DEG);
      hipsY += (Math.sqrt(Math.max(0, d2 - dx * dx - dz * dz)) - (H[1] - T[1])) * cp;
    }
    this._solveFK(hipsX, hipsY + 0.002 * breath, 0);
    legIK('L', footAt('L', uL));
    legIK('R', footAt('R', uR));

    // ---- Arms: swing from the shoulder against the legs (left hand forward as the right leg comes through, a beat
    // behind the thorax), elbows at about a right angle, hands loosely closed and swinging in toward (not across) the
    // midline. Standing: hanging relaxed beside the thighs, elbows a little bent, palms in; getting set: already into
    // the first stride's swing.
    const Rc = this._poseRot[BONE.upperChest];
    const swingW = Math.max(run, 0.8 * ready);
    const evalArm = (s, swing, rch) => {
      const sgn = s === 'L' ? -1 : 1;
      const f = 0.5 + 0.5 * swing;
      const ox = sgn * lerp(lerp(0.035, 0.03, k), lerp(-0.04, -0.06, k), f) + sgn * carry * 0.08;
      const oy = lerp(lerp(-0.43, -0.41, k), lerp(-0.31, -0.22, k), f);
      const oz = lerp(lerp(0.10, 0.20, k), lerp(-0.15, -0.27, k), f);
      // (the weight side's hand hangs a little wider, round the hip pushed out over that leg)
      const sx = sgn * (0.035 + (sgn === ws ? 0.02 : 0) * cp), sy = -0.515, sz = -0.045;
      const off = this._tmpV2;
      off[0] = lerp(sx, ox, swingW) * hs; off[1] = lerp(sy, oy, swingW) * hs; off[2] = lerp(sz, oz, swingW) * hs;
      const sh = this._posePos[BONE['upperArm' + s]];
      const T = m3vec(this._tgt2, Rc, off);
      T[0] += sh[0]; T[1] += sh[1]; T[2] += sh[2];
      const pole = m3vec(this._pl, Rc, [sgn * 0.3, -0.35, 1.0]);
      if (rch > 0.001 && p.reachTarget) {
        const rt = p.reachTarget;
        // reach: the palm onto the target, elbow out and down
        const d = v3sub(this._tmpV3, rt, sh), l = v3len(d) || 1, r = PALM_REACH * hs / l;
        T[0] = lerp(T[0], rt[0] - d[0] * r, rch); T[1] = lerp(T[1], rt[1] - d[1] * r, rch); T[2] = lerp(T[2], rt[2] - d[2] * r, rch);
        pole[0] = lerp(pole[0], sgn * 0.6, rch); pole[1] = lerp(pole[1], -0.8, rch); pole[2] = lerp(pole[2], 0.2, rch);
      }
      const L1 = (s === 'L' ? this.lenUpperArmL : this.lenUpperArmR) * hs;
      const L2 = (s === 'L' ? this.lenForearmL : this.lenForearmR) * hs;
      this._solveLimbIK(BONE['upperArm' + s], BONE['forearm' + s], BONE['hand' + s], T, pole, L1, L2);
      this._orientHandNatural(s);
    };
    evalArm('L', -Math.cos(ang - 2 * lag), reach);
    evalArm('R', Math.cos(ang - 2 * lag), 0);
  }

  // ---------------------------------------------------------------- LE MANS BOARDING OF THE 499P (car MODEL space)
  // Keyframes (enter stage t) against the car as modelled: the sidepod's flank at x = -1.00 and top at y ~0.58, the
  // sill's inner wall at x = -0.37 (top ~0.61), the door opening z = -0.57 .. 0 at sill height, the roof's cut-out over
  // the seat (x = -0.37 .. -0.08, z = -0.42 .. 0) with the door up, the open door hanging out ahead of z = -0.40, the
  // seat cushion at y ~0.17 between bolsters at x = -0.32 and -0.03. Pelvis heights while sitting on the sidepod and
  // sliding across the sill keep the seat of the overall on the bodywork; boots go over the sidepod above y = 0.70.
  _boardKeys(profile, car) {
    const key = (profile?.id ?? -1) + '|' + (car.model?.id ?? '');
    let C = this._boardCache.get(key);
    if (C) return C;
    const hs = profile?.heightScale ?? 1, ls = profile?.legScale ?? hs;
    const a = this.ankleH * ls, Hst = this.restHead[BONE.hips][1] * ls - 0.006;
    // the end of the climb-in: seated, wheel straight, feet resting on the pedals
    this._poseSeated(profile, { model: car.model, wheelSteer: 0, throttle: 0, brake: 0, headPose: null });
    const S = this._posePos[BONE.hips].slice(), FL = this._posePos[BONE.footL].slice(), FR = this._posePos[BONE.footR].slice();
    const seat = {
      handL: this._posePos[BONE.handL].slice(), handR: this._posePos[BONE.handR].slice(),
      rotL: this._poseRot[BONE.handL].slice(), rotR: this._poseRot[BONE.handR].slice(),
    };
    // (w: the boots' half-spread as the runner stands squared up at the door, toed out 0.10 rad: see _poseRunner)
    const X = ARRIVAL.x, Z = ARRIVAL.z, Y0 = -PI / 2, w = 0.08 * hs;
    const T = SEAT_LMH;
    // The 499P's door opening is a window about 40 cm long between the B-pillar (z = 0) and the open door hanging ahead
    // of it (z < -0.40 below y = 1.1, its roof panel over x -0.45..-0.25 near the hinge), above a 55 cm sidepod ledge
    // (flank x = -1.00, top y = 0.55) and the sill lip (x -0.55..-0.33, top 0.63). So: right leg up and over while
    // holding the door and the B-pillar, sit on the sidepod (the right boot reaching forward for the seat, the outside
    // boot stepping in under the knee and forward so the legs straddle the edge rather than split across it), shuffle
    // onto the sill, bring the left leg in behind the door, slide down off the sill leaning back and outboard (the head
    // passes beside the roof's edge, behind the door), then duck under the roof into the seat.
    // [t, hipX, hipY, hipZ, yaw, pelvisPitch, pelvisRoll, spine, chest, upperChest pitch, spine roll, chest twist,
    //  neck pitch, head pitch, head yaw]
    const body = flat([
      [0.00, X,        Hst,         Z,         Y0,         -0.03,  0,     0,     0,     0,     0,     0,     0.00,  -0.08,  0],
      [0.10, X + 0.07, Hst - 0.05,  Z,         Y0 + 0.04,  -0.30,  0,     -0.12, -0.09, -0.05, 0,     -0.20, 0.16,  0.12,   0.05],
      [0.17, X + 0.06, Hst - 0.04,  Z + 0.01,  Y0 + 0.10,  -0.24,  0,     -0.09, -0.07, -0.03, 0,     -0.08, 0.14,  0.12,   0.20],
      [0.24, X + 0.02, Hst - 0.02,  Z + 0.02,  Y0 + 0.22,  -0.10,  0,     -0.04, -0.02, 0,     0,     0.05,  0.05,  0.15,   0.35],
      [0.30, X + 0.02, Hst - 0.02,  Z + 0.03,  -0.95,      -0.08,  0,     -0.03, -0.02, 0,     0,     0.05,  0.02,  0.05,   0.25],
      [0.36, X + 0.04, Hst - 0.03,  Z + 0.04,  -0.50,      -0.14,  -0.06, -0.05, -0.03, 0,     -0.05, 0,     0.06,  0.02,   -0.10],
      [0.42, X + 0.08, Hst - 0.06,  Z + 0.03,  -0.42,      -0.22,  -0.14, -0.08, -0.05, -0.02, -0.10, 0,     0.12,  0.05,   -0.05],
      [0.48, -1.00,    0.80,        0.01,      -0.36,      -0.12,  -0.10, -0.06, -0.04, 0,     -0.06, 0,     0.06,  0.00,   0.10],
      [0.54, -0.84,    0.715,       -0.02,     -0.26,      0.02,   -0.02, -0.04, -0.03, 0,     0,     0,     0.00,  -0.08,  0.20],
      [0.60, -0.66,    0.73,        -0.08,     -0.16,      0.08,   0.04,  0,     0,     0,     0.04,  0,     -0.02, -0.10,  0.15],
      [0.66, -0.43,    0.785,       -0.13,     -0.06,      0.14,   0.10,  0.01,  0,     -0.01, 0.08,  0,     -0.06, -0.12,  -0.05],
      [0.72, -0.37,    0.775,       -0.15,     0,          0.16,   0.12,  0.02,  0,     -0.02, 0.08,  0,     -0.08, -0.14,  -0.10],
      [0.745, -0.27,   0.72,        -0.19,     0,          0.18,   0.14,  0.02,  0,     -0.02, 0.09,  0,     -0.07, -0.13,  0.0],
      [0.77, -0.21,    0.50,        -0.25,     0,          0.23,   0.16,  0.02,  0,     -0.02, 0.10,  0,     -0.06, -0.12,  0.10],
      [0.81, -0.18,    0.31,        -0.35,     0,          0.33,   0.16,  0.02,  0,     -0.02, 0.09,  0,     -0.08, -0.12,  0.10],
      [0.85, -0.15,    0.22,        -0.43,     0,          0.36,   0.0,   0.04,  0.02,  -0.04, -0.02, 0,     -0.12, -0.12,  0.05],
      [0.89, -0.15,    0.18,        -0.50,     0,          0.38,   0.02,  0.10,  0.04,  -0.07, 0.01,  0,     -0.20, -0.20,  0],
      [0.94, S[0],     S[1],        S[2],      0,          T.hips, 0,     T.spine, T.chest, T.upperChest, 0, 0, T.neck, T.head, 0],
      [1.00, S[0],     S[1],        S[2],      0,          T.hips, 0,     T.spine, T.chest, T.upperChest, 0, 0, T.neck, T.head, 0],
    ]);
    // [t, x, y, z (ankle), foot yaw, foot pitch]
    const footR = flat([
      [0.00, X,        a,        Z + w,     Y0 - 0.10, 0],
      [0.30, X,        a,        Z + w,     -1.00,  0],
      [0.33, X + 0.02, a,        Z + w,     -0.90,  0],
      [0.37, X + 0.02, a + 0.03, Z + w - 0.02, -0.60, -0.35],
      [0.40, X + 0.01, 0.42,     Z + 0.02,  -0.50,  0.15],
      [0.43, -1.10,    0.72,     -0.02,     -0.45,  0.20],
      [0.46, -0.85,    0.80,     -0.08,     -0.35,  0.05],
      [0.49, -0.55,    0.80,     -0.21,     -0.22,  0],
      [0.52, -0.32,    0.52,     -0.38,     -0.12,  0.10],
      [0.56, -0.22,    0.34,     -0.58,     -0.08,  0.20],
      [0.62, -0.17,    0.33,     -0.75,     -0.04,  0.30],
      [0.70, -0.12,    0.31,     -0.97,     0,      0.45],
      [0.80, -0.10,    0.31,     -1.12,     0.02,   0.55],
      [0.87, -0.10,    0.31,     -1.18,     0.04,   0.62],
      [0.94, FR[0],    FR[1],    FR[2],     4 * DEG, 66 * DEG],
      [1.00, FR[0],    FR[1],    FR[2],     4 * DEG, 66 * DEG],
    ]);
    const footL = flat([
      [0.00, X,        a,        Z - w,     Y0 + 0.10, 0],
      [0.30, X,        a,        Z - w,     -0.80,  0],
      [0.36, X - 0.01, a,        Z - w,     -0.60,  0],
      [0.48, X - 0.01, a,        Z - w,     -0.45,  0],
      [0.51, X + 0.03, a + 0.05, Z - 0.14,  -0.30,  0.10],
      [0.54, X + 0.08, a,        Z - 0.22,  -0.18,  0],
      [0.57, X + 0.08, a,        Z - 0.23,  -0.18,  0],
      [0.62, X + 0.06, 0.34,     -0.19,     -0.25,  -0.30],
      [0.65, -1.08,    0.72,     -0.17,     -0.60,  0],
      [0.68, -0.82,    0.84,     -0.17,     -0.90,  0.10],
      [0.71, -0.62,    0.78,     -0.24,     -0.90,  0.10],
      [0.73, -0.48,    0.70,     -0.34,     -0.70,  0.10],
      [0.75, -0.36,    0.52,     -0.42,     -0.40,  0.15],
      [0.78, -0.25,    0.34,     -0.62,     -0.10,  0.35],
      [0.83, -0.23,    0.32,     -0.95,     0,      0.50],
      [0.88, -0.23,    0.31,     -1.12,     -0.04,  0.62],
      [0.94, FL[0],    FL[1],    FL[2],     -4 * DEG, 68 * DEG],
      [1.00, FL[0],    FL[1],    FL[2],     -4 * DEG, 68 * DEG],
    ]);
    // knee poles [t, right xyz, left xyz]: along the feet while standing, the right knee up and forward over the
    // sidepod, the left knee forward and out over the sidepod's edge while sitting on it, then up (still forward) and in
    // behind the door
    const kf = (yaw) => [-Math.sin(yaw), 0.25, -Math.cos(yaw)];
    const poles = flat([
      [0.00, ...kf(Y0), ...kf(Y0)],
      [0.30, ...kf(-0.9), ...kf(-0.8)],
      [0.36, ...kf(-0.6), ...kf(-0.6)],
      [0.40, 0.20, 1.0, -0.60, ...kf(-0.5)],
      [0.46, 0.30, 1.0, -0.40, ...kf(-0.45)],
      [0.52, 0.20, 1.0, -0.60, -0.60, 0.30, -0.70],
      [0.58, 0.05, 1.0, -0.40, -0.80, 0.30, -0.45],
      [0.62, 0.00, 1.0, -0.30, -0.55, 0.70, -0.05],
      [0.66, 0.00, 1.0, -0.30, -0.30, 0.90, -0.15],
      [0.72, 0.00, 1.0, -0.30, -0.10, 0.70, -0.70],
      [0.78, 0.00, 1.0, -0.30, -0.05, 1.0, -0.25],
      [0.86, 0.02, 1.0, -0.25, -0.02, 1.0, -0.25],
      [0.94, -0.05, 1.0, -0.18, 0.05, 1.0, -0.18],
      [1.00, -0.05, 1.0, -0.18, 0.05, 1.0, -0.18],
    ]);
    // Hands (weights; whatever is left over: hanging). Left [t, door's outside edge, door's inside handle, sidepod top,
    // sill lip]: opens the door and holds it while the right leg goes over, then bears weight on the sidepod and the
    // sill behind the hips while the body goes across and down, then takes the inside handle. Right [t, B-pillar top,
    // wheel]: on the top rear corner of the door opening from the leg-over until the seat, then onto the wheel.
    const handL = flat([[0, 1, 0, 0, 0], [0.36, 1, 0, 0, 0], [0.46, 0, 0, 1, 0], [0.58, 0, 0, 1, 0], [0.64, 0, 0, 0, 1],
      [0.80, 0, 0, 0, 1], [0.92, 0, 1, 0, 0], [1, 0, 1, 0, 0]]);
    const handR = flat([[0, 0, 0], [0.30, 0, 0], [0.42, 1, 0], [0.75, 1, 0], [0.88, 0, 1], [1, 0, 1]]);
    C = { body, footR, footL, poles, handL, handR, seat };
    this._boardCache.set(key, C);
    return C;
  }

  _poseEnter(profile, car, t, doorOpen) {
    const hs = profile?.heightScale ?? 1, ls = profile?.legScale ?? hs;
    const C = this._boardKeys(profile, car);
    const wheel = steerWheelInfo(car.model);
    this._applyProfile(profile);
    const B = sampleKeys(C.body, 14, t, this._k);
    const roll = B[5], sRoll = B[9], twist = B[10];
    m3euler(this._localRot[BONE.hips], B[4], B[3], roll);
    m3euler(this._localRot[BONE.spine], B[6], twist * 0.4, sRoll * 0.5);
    m3euler(this._localRot[BONE.chest], B[7], twist * 0.6, sRoll * 0.5);
    m3euler(this._localRot[BONE.upperChest], B[8], 0, 0);
    m3euler(this._localRot[BONE.neck], B[11], B[13] * 0.4, -(roll + sRoll) * 0.3);
    m3euler(this._localRot[BONE.head], B[12], B[13] * 0.6, -(roll + sRoll) * 0.3);
    const sw = smoothstep(0.82, 0.95, t);
    m3euler(this._localRot[BONE.clavicleL], 4 * DEG * sw, -10 * DEG * sw, lerp(-2, -4, sw) * DEG);
    m3euler(this._localRot[BONE.clavicleR], 4 * DEG * sw,  10 * DEG * sw, lerp( 2,  4, sw) * DEG);
    this._solveFK(B[0], B[1], B[2]);

    // ---- legs
    const Lthigh = this.lenThighL * ls, Lshin = this.lenShinL * ls;
    const P = sampleKeys(C.poles, 6, t, this._kp);
    for (const s of ['R', 'L']) {
      const F = sampleKeys(s === 'R' ? C.footR : C.footL, 5, t, this._kf);
      const pole = s === 'R' ? [P[0], P[1], P[2]] : [P[3], P[4], P[5]];
      this._solveLimbIK(BONE['thigh' + s], BONE['shin' + s], BONE['foot' + s], [F[0], F[1], F[2]], pole, Lthigh, Lshin);
      m3euler(this._poseRot[BONE['foot' + s]], F[4], F[3], 0);
      this._placeToes(s, F[4]);
    }

    // ---- arms: palms onto the holds (blended by weight, hanging for whatever weight is left), the right wrist then
    // onto the wheel where the seated pose grips it
    const Rc = this._poseRot[BONE.upperChest];
    const idle = (s) => {
      const sgn = s === 'L' ? -1 : 1, sh = this._posePos[BONE['upperArm' + s]];
      const T = m3vec(this._tgt, Rc, [sgn * 0.06 * hs, -0.48 * hs, -0.08 * hs]);
      T[0] += sh[0]; T[1] += sh[1]; T[2] += sh[2];
      return [T[0], T[1], T[2]];
    };
    const HL = sampleKeys(C.handL, 4, t, this._kh);
    const ext = doorPoint(wheel, DOOR_EXT_HANDLE, doorOpen, [0, 0, 0]);
    const int = doorPoint(wheel, DOOR_INT_HANDLE, doorOpen, [0, 0, 0]);
    const holdsL = [ext, int, SUP_POD_L, SUP_SILL_L], iL = idle('L');
    const palmL = [0, 1, 2].map((k) => {
      let v = 0, wsum = 0;
      for (let h = 0; h < 4; h++) { const wt = clamp(HL[h], 0, 1); v += holdsL[h][k] * wt; wsum += wt; }
      return v + iL[k] * clamp(1 - wsum, 0, 1);
    });
    // elbow: down and out holding the door's edge, up and back reaching for its inside handle over the sill, back
    // while pushing on the sidepod and sill, down hanging
    const polesL = [[-0.6, -0.7, 0.1], [-0.25, 1.0, 0.25], [-0.2, 0.0, 1.0], [-0.5, 0.2, 0.8]], poleL = [0, 0, 0];
    let wPole = 0;
    for (let h = 0; h < 4; h++) { const wt = clamp(HL[h], 0, 1); wPole += wt; for (let k = 0; k < 3; k++) poleL[k] += polesL[h][k] * wt; }
    const idlePole = [-0.35, -0.7, 0.7];
    for (let k = 0; k < 3; k++) poleL[k] += idlePole[k] * clamp(1 - wPole, 0, 1);
    this._reachPalm('L', palmL, poleL, hs);
    this._orientHandNatural('L');
    const HR = sampleKeys(C.handR, 2, t, this._kh), wRoof = clamp(HR[0], 0, 1), wWheel = clamp(HR[1], 0, 1);
    // (the right elbow on the B-pillar: down and in, into the open roof cut-out, clear of the roof's rear hump)
    const pillarPole = [0.6, -0.8, -0.1];
    const iR = idle('R'), palmR = [0, 1, 2].map((k) => lerp(iR[k], SUP_PILLAR_R[k], wRoof));
    const shR = this._posePos[BONE.upperArmR];
    const dR = v3sub(this._tgt2, palmR, shR), lR = v3len(dR) || 1, rR = PALM_REACH * hs / lR;
    const TR = this._tgt;
    for (let k = 0; k < 3; k++) TR[k] = lerp(palmR[k] - dR[k] * rR, C.seat.handR[k], wWheel);
    this._solveLimbIK(BONE.upperArmR, BONE.forearmR, BONE.handR, TR,
      [lerp(lerp(0.35, pillarPole[0], wRoof), 0.30, wWheel), lerp(lerp(-0.75, pillarPole[1], wRoof), -0.90, wWheel), lerp(lerp(0.6, pillarPole[2], wRoof), 0.30, wWheel)],
      this.lenUpperArmR * hs, this.lenForearmR * hs);
    this._orientHandNatural('R', C.seat.rotR, wWheel);

    // ---- out of the runner's arrival pose (whatever the last stride left) into the boarding
    if (t < 0.06) this._crossfadeFrom(1 - smoothstep(0, 0.06, t));
  }

  // The runner standing at the door, reaching for its edge, in car MODEL space (into _xPos/_xRot): where the boarding
  // starts from when there is no last on-foot pose to take over (see _keepFootPose).
  _arrivalPose(profile, car, doorOpen) {
    const wheel = steerWheelInfo(car.model);
    const ext = doorPoint(wheel, DOOR_EXT_HANDLE, doorOpen, [0, 0, 0]);
    // runner-local: facing +X in the car, so local (x, z) = (car z, -car x) about the arrival point
    const reachTarget = [ext[2] - ARRIVAL.z, ext[1], -(ext[0] - ARRIVAL.x)];
    this._poseRunner(profile, { speed: 0, phase: 0, reach: 1, reachTarget });
    m3euler(this._rootRot, 0, -PI / 2, 0);
    for (let i = 0; i < BONE_COUNT; i++) {
      m3vec(this._xPos[i], this._rootRot, this._posePos[i]);
      this._xPos[i][0] += ARRIVAL.x; this._xPos[i][2] += ARRIVAL.z;
      m3mul(this._xRot[i], this._rootRot, this._poseRot[i]);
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

  // Into _xPos/_xRot: the last on-foot pose kept on `out` if it is recent, else the synthetic arrival pose. The kept
  // pose coasts on along each bone's last velocity (linear and angular), dying away over FOOT_COAST, so what the blend
  // into the boarding starts from keeps moving as the runner was (an inertialized transition, lite: no stall at the
  // switch while the boarding keys get going from rest).
  _enterFrom(out, profile, car, doorOpen, time) {
    const F = out.foot, tau = F ? time - F.time : -1;
    if (!F || !F.valid || tau < 0 || tau > 0.5) { this._arrivalPose(profile, car, doorOpen); return; }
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
  }

  // Fire: seated, the left hand pulls the door down by its inside handle (looking at it), then goes to the wheel.
  _poseFire(profile, car, t, doorOpen) {
    const hs = profile?.heightScale ?? 1;
    const wheel = steerWheelInfo(car.model);
    const wDoor = wheel.isF1 ? 0 : 1 - smoothstep(0.24, 0.50, t);      // (let go half way down: it drops shut and latches)
    this._poseSeated(profile, car, 0.45 * wDoor * (1 - smoothstep(0.20, 0.40, t)));
    if (wDoor < 0.001) return;
    const seatPos = v3copy(this._seatHandPos.L, this._posePos[BONE.handL]);
    const seatRot = m3copy(this._seatHandRot.L, this._poseRot[BONE.handL]);
    const int = doorPoint(wheel, DOOR_INT_HANDLE, doorOpen, [0, 0, 0]);
    if (wDoor >= 0.999) {
      this._reachPalm('L', int, [-0.25, 1.0, 0.25], hs);
      this._orientHandNatural('L');
      return;
    }
    // back onto the wheel: the wrist from the handle to where the seated pose holds it
    const sh = this._posePos[BONE.upperArmL];
    const d = v3sub(this._tgt2, int, sh), l = v3len(d) || 1, r = PALM_REACH * hs / l;
    const T = this._tgt;
    for (let k = 0; k < 3; k++) T[k] = lerp(seatPos[k], int[k] - d[k] * r, wDoor);
    // elbow: from up (pulling the door down) round the front (in toward the wheel) to low and tucked
    const u1 = Math.min(1, 2 * (1 - wDoor)), u2 = Math.max(0, 1 - 2 * wDoor);
    const pole = [lerp(lerp(-0.25, 0.3, u1), -0.30, u2), lerp(lerp(1.0, 0.0, u1), -0.90, u2), lerp(lerp(0.25, -0.6, u1), 0.30, u2)];
    this._solveLimbIK(BONE.upperArmL, BONE.forearmL, BONE.handL, T, pole, this.lenUpperArmL * hs, this.lenForearmL * hs);
    this._orientHandNatural('L', seatRot, 1 - wDoor);
  }

  // ---------------------------------------------------------------- MAIN PUBLIC POSE ENTRYPOINT
  // Writes 22 x 12 skinning matrices + 12 helmet floats + eye/gaze vectors into `out` in WORLD space.
  pose(out, state) {
    const { profile, mode = 'drive', t = 0, time = 0, board, runner, doorOpen = 0, mark, groundY, car } = state;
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
      this._poseFire(profile, car, clamp(t, 0, 1), doorOpen);
      this._emitWorld(out, carPos, this._carR);
      return out;
    }
    // 2. Climbing into the 499P cockpit
    if (mode === 'enter') {
      const te = clamp(t, 0, 1);
      if (te < 0.06) this._enterFrom(out, profile, car, doorOpen, time);
      this._poseEnter(profile, car, te, doorOpen);
      this._emitWorld(out, carPos, this._carR);
      return out;
    }

    // 3. On foot: the live runner (human WASD or AI) or, without one, the timetable ('wait' | 'react' | 'run' | 'dsq')
    const seed = profile?.stanceSeed ?? 0.25;
    const breath = Math.sin(time * (2.1 + seed * 0.6) + seed * TAU);
    const sway = 0.06 * Math.sin(time * 0.37 + seed * 9.1);
    const reachTargetLocal = (px, py, pz, yaw) => {
      const wheel = steerWheelInfo(car.model);
      const ext = doorPoint(wheel, DOOR_EXT_HANDLE, doorOpen, [0, 0, 0]);
      m3vec(this._tmpV, this._carR, ext);
      const wx = carPos[0] + this._tmpV[0] - px, wy = carPos[1] + this._tmpV[1] - py, wz = carPos[2] + this._tmpV[2] - pz;
      const cy = Math.cos(-yaw), sy = Math.sin(-yaw);
      return [wx * cy + wz * sy, wy, -wx * sy + wz * cy];
    };

    if (runner) {
      const px = runner.x, pz = runner.z, yaw = runner.yaw;
      const py = groundY ? groundY(px, pz) : (mark ? mark[1] : carPos[1]);
      if (mode === 'dsq' || runner.dsq) {
        // jump start: stood up off the mark, head down
        this._poseRunner(profile, { speed: 0, breath, headPitch: -0.35, lean: 0.04 });
      } else {
        const reach = runner.doorReach || 0;
        this._poseRunner(profile, {
          speed: runner.speed || 0, phase: runner.phase || 0, accel: runner.accel || 0, turnRate: runner.turnRate || 0,
          breath, headYaw: (runner.speed || 0) < 0.05 ? sway : 0,
          reach, reachTarget: reach > 0.001 ? reachTargetLocal(px, py, pz, yaw) : null,
        });
      }
      v3set(this._rootPos, px, py, pz);
      m3euler(this._rootRot, 0, yaw, 0);
      this._emitWorld(out, this._rootPos, this._rootRot);
      this._keepFootPose(out, carPos, time);
      return out;
    }

    // Without a live runner (tests, replays): from the mark straight to the door on the timetable
    const doorLocal = [ARRIVAL.x, 0, ARRIVAL.z];
    m3vec(this._tmpV, this._carR, doorLocal);
    const doorX = carPos[0] + this._tmpV[0], doorZ = carPos[2] + this._tmpV[2];
    const startX = mark ? mark[0] : doorX - 10, startZ = mark ? mark[2] : doorZ;
    const dx = doorX - startX, dz = doorZ - startZ;
    const totalDist = Math.hypot(dx, dz) || 1;
    const runYaw = Math.atan2(-dx / totalDist, -dz / totalDist);
    const doorFaceYaw = Math.atan2(-this._carR[0], -this._carR[6]);
    let px = startX, pz = startZ, yaw = runYaw;
    if (mode === 'wait' || mode === 'dsq') {
      this._poseRunner(profile, { speed: 0, breath, headYaw: sway, headPitch: mode === 'dsq' ? -0.35 : 0 });
    } else if (mode === 'react') {
      this._poseRunner(profile, { speed: 0, ready: smoothstep(0, 1, clamp(t, 0, 1)), breath: 0 });
    } else {
      const sp = sampleSprintProfile(t);
      const runDur = Math.max(0.5, board?.run || 2.5);
      const dist = sp.u * totalDist, speed = (sp.du * totalDist) / runDur;
      px = startX + (dx / totalDist) * dist;
      pz = startZ + (dz / totalDist) * dist;
      const turnK = smoothstep(0.76, 1.0, t);
      const dYaw = ((doorFaceYaw - runYaw + PI) % TAU + TAU) % TAU - PI;
      yaw = runYaw + dYaw * turnK;
      const reach = smoothstep(0.80, 0.99, t);
      const pyNow = groundY ? groundY(px, pz) : (mark ? mark[1] : carPos[1]);
      this._poseRunner(profile, {
        speed, phase: dist / strideLength(Math.max(1, totalDist / runDur)), accel: 0,
        reach, reachTarget: reach > 0.001 ? reachTargetLocal(px, pyNow, pz, yaw) : null,
      });
    }
    const py = groundY ? groundY(px, pz) : (mark ? mark[1] : carPos[1]);
    v3set(this._rootPos, px, py, pz);
    m3euler(this._rootRot, 0, yaw, 0);
    this._emitWorld(out, this._rootPos, this._rootRot);
    this._keepFootPose(out, carPos, time);
    return out;
  }
}

function makeDriverPose() {
  return {
    bones: new Float32Array(BONE_COUNT * 12),
    helmet: new Float32Array(12),
    root: new Float32Array(3),
    eye: new Float32Array(3),
    headFwd: new Float32Array(3),
    headUp: new Float32Array(3),
    visible: false,
  };
}

export { BONE_COUNT, BONE, solveTwoBoneIK, steerWheelInfo, DriverRig, makeDriverPose };
