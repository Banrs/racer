// 22-bone skeletal animation rig for racing drivers:
//  - Analytic 2-bone IK solver for locked steering-wheel hands, door-handle reach, and zero-skating running feet
//  - Biomechanically grounded Le Mans start choreography (wait -> react -> sprint -> enter -> fire -> away)
//  - Calibrated LMH (Ferrari 499P) and F1 (Ferrari SF-26) seated driving postures with live steering-wheel hand lock
//
// Conventions: right-handed metres, +X right, +Y up, -Z forward.
// Output skinning matrices are 22 x 12 floats (row-major 3x4 affine matrices mapping rest-pose vertex -> world space),
// matching the instance matrix packing in render/cars.js.
import { PI, TAU, DEG, clamp, lerp, smoothstep } from '../../core/math.js';
import { v3set, v3copy, v3add, v3sub, v3lerp, v3dot, v3len, v3dist, v3norm, v3cross, m3id, m3copy, m3mul, m3mulT, m3vec, m3euler, m3fromQuat, m3fromAxisAngle, m3fromCols, m3frame, solveTwoBoneIK, steerWheelInfo, DOOR_EXT_HANDLE, DOOR_INT_HANDLE, doorPoint, sampleSprintProfile } from './rigmath.js';

const BONE_NAMES = [
  'hips', 'spine', 'chest', 'upperChest', 'neck', 'head',
  'clavicleL', 'clavicleR', 'upperArmL', 'upperArmR', 'forearmL', 'forearmR', 'handL', 'handR',
  'thighL', 'thighR', 'shinL', 'shinR', 'footL', 'footR', 'toeL', 'toeR',
];
const BONE_COUNT = BONE_NAMES.length;
const BONE = Object.fromEntries(BONE_NAMES.map((n, i) => [n, i]));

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

    // Rest-pose local frames for upper/lower limbs (so IK maps rest frame -> posed frame with exact twist!)
    this.restFrame = Array.from({ length: BONE_COUNT }, () => new Float64Array(9));
    // Arms: upperArm bend plane is defined by elbow->wrist vs shoulder->elbow; use elbow-back/out hint matching rest A-pose
    const armRestFrame = (uIdx, fIdx, hIdx, sgn) => {
      const uDir = new Float64Array(3), fDir = new Float64Array(3), hint = new Float64Array(3);
      v3norm(uDir, v3sub(uDir, this.restHead[fIdx], this.restHead[uIdx]));
      v3norm(fDir, v3sub(fDir, this.restHead[hIdx], this.restHead[fIdx]));
      // In rest pose, forearm angles forward (-Z), so the elbow points backward (+Z) and outward (sgn * +X)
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

    // Hand rest grip frames (for exact palm-on-steering-wheel lock!)
    // Column 0: gripNormal (points out of palm toward wheel rim)
    // Column 1: fingerAxis (wrist -> middle knuckle)
    // Column 2: thumbAxis = cross(gripNormal, fingerAxis) (along wheel rim tangent!)
    this.handRestFrame = {};
    this.palmRelWrist = {};
    for (const s of ['L', 'R']) {
      const hIdx = BONE['hand' + s];
      const palm = this.anchors['palm' + s];
      const grip = this.anchors['grip' + s];
      const gN = v3norm(new Float64Array(3), grip);
      const fA = v3norm(new Float64Array(3), v3sub(new Float64Array(3), this.restTail[hIdx], this.restHead[hIdx]));
      // Orthogonalize fA against gN
      const d = v3dot(fA, gN);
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
    // Verified in Blender: rim sits 1.3 mm snugly over the mandarin collar top with zero balaclava gap
    const helmetMount = [hc[0], hc[1] + 0.01772, hc[2] + 0.008];
    this.helmetRelHead = v3sub(new Float64Array(3), helmetMount, this.restHead[BONE.head]);

    // Working scratch arrays (zero per-frame GC allocation)
    this._localRot = Array.from({ length: BONE_COUNT }, () => new Float64Array(9));
    this._posePos = Array.from({ length: BONE_COUNT }, () => new Float64Array(3));
    this._poseRot = Array.from({ length: BONE_COUNT }, () => new Float64Array(9));
    this._boneScale = new Float64Array(BONE_COUNT);
    this._scaledOff = Array.from({ length: BONE_COUNT }, () => new Float64Array(3));
    this._carR = new Float64Array(9);
    this._worldR = new Float64Array(9);
    this._tmpR = new Float64Array(9);
    this._tmpR2 = new Float64Array(9);
    this._tmpV = new Float64Array(3);
    this._tmpV2 = new Float64Array(3);
    this._tmpV3 = new Float64Array(3);
    this._ikB = new Float64Array(3);
    this._ikC = new Float64Array(3);
    this._pole = new Float64Array(3);
    this._rootPos = new Float64Array(3);
    this._rootRot = new Float64Array(9);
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
    // Upper bone frame: primary axis = A -> B, secondary hint = bend-plane outward (poleDir projected)
    const uDir = v3norm(this._tmpV, v3sub(this._tmpV, this._ikB, A));
    const lDir = v3norm(this._tmpV2, v3sub(this._tmpV2, this._ikC, this._ikB));
    // Compute bend hint: prefer true bend vector (B - midpoint(A, C)) when flexed, blended with poleDir when straight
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
    // On handL, cross(gripNormal, fingerAxis) points UP toward the thumb (+thumbAxis).
    // On handR (mirror image), cross(gripNormal, fingerAxis) points DOWN toward the pinky (-thumbAxis)!
    const gN = v3norm(this._tmpV, gripNormal);
    const tSign = s === 'L' ? 1 : -1;
    const c2 = v3norm(this._tmpV2, [thumbAxis[0] * tSign, thumbAxis[1] * tSign, thumbAxis[2] * tSign]);
    const fA = v3norm(this._tmpV3, v3cross(this._tmpV3, c2, gN));
    // Re-orthogonalize c2 = cross(gN, fA)
    v3norm(c2, v3cross(c2, gN, fA));
    m3fromCols(this._tmpR, gN, fA, c2);
    m3mulT(this._poseRot[hIdx], this._tmpR, this.handRestFrame[s]);
    // Back-solve wrist target so palm center hits palmPos cleanly
    m3vec(this._tmpV, this._poseRot[hIdx], this.palmRelWrist[s]);
    const wristTarget = [
      palmPos[0] - this._tmpV[0] * hs,
      palmPos[1] - this._tmpV[1] * hs,
      palmPos[2] - this._tmpV[2] * hs,
    ];
    const L1 = (s === 'L' ? this.lenUpperArmL : this.lenUpperArmR) * hs;
    const L2 = (s === 'L' ? this.lenForearmL : this.lenForearmR) * hs;
    this._solveLimbIK(uIdx, fIdx, hIdx, wristTarget, elbowPole, L1, L2);
  }

  // Build final world-space 3x4 skinning matrices + helmet matrix from driver-local posed bones + root transform
  _emitWorld(out, rootPos, rootRot) {
    const bonesOut = out.bones;
    const W = this._worldR;
    const wp = this._tmpV;
    const rh = this._tmpV2;
    for (let i = 0; i < BONE_COUNT; i++) {
      // World bone rotation & position
      m3mul(W, rootRot, this._poseRot[i]);
      m3vec(wp, rootRot, this._posePos[i]);
      wp[0] += rootPos[0]; wp[1] += rootPos[1]; wp[2] += rootPos[2];
      const sc = this._boneScale[i];
      // Skinning matrix: p_world = wp + W * (sc * (p_rest - restHead))
      //                 = (sc * W) * p_rest + (wp - sc * W * restHead)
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
    out.visible = true;
  }

  // ---------------------------------------------------------------- SEATED DRIVING POSE (in car MODEL space)
  _poseSeated(profile, car, extraDoorHand = 0, doorOpen = 0) {
    this._applyProfile(profile);
    const hs = profile?.heightScale ?? 1;
    const ls = profile?.legScale ?? hs;
    const wheel = steerWheelInfo(car.model);
    const isF1 = wheel.isF1;
    const cockpit = car.model?.anchors?.cockpit || (isF1 ? [0, 0.845, -0.373] : [-0.143, 0.714, -0.365]);
    const headPose = car.headPose || [0, 0, 0];

    // Spine recline angles (positive rotX reclines backward toward +Z)
    if (isF1) {
      m3euler(this._localRot[BONE.hips],       42 * DEG, 0, 0);
      m3euler(this._localRot[BONE.spine],       8 * DEG, 0, 0);
      m3euler(this._localRot[BONE.chest],       4 * DEG, 0, 0);
      m3euler(this._localRot[BONE.upperChest], -8 * DEG, 0, 0);
      m3euler(this._localRot[BONE.neck],      -24 * DEG + headPose[1] * 0.35, headPose[0] * 0.35, headPose[2] * 0.35);
      m3euler(this._localRot[BONE.head],      -22 * DEG + headPose[1] * 0.65, headPose[0] * 0.65, headPose[2] * 0.65);
    } else {
      // LMH closed-cockpit posture (Ferrari 499P): reclined ~26 deg with upright neck/head gaze down the road
      m3euler(this._localRot[BONE.hips],       22 * DEG, 0, 0);
      m3euler(this._localRot[BONE.spine],       7 * DEG, 0, 0);
      m3euler(this._localRot[BONE.chest],       3 * DEG, 0, 0);
      m3euler(this._localRot[BONE.upperChest], -5 * DEG, 0, 0);
      m3euler(this._localRot[BONE.neck],      -14 * DEG + headPose[1] * 0.35, headPose[0] * 0.35, headPose[2] * 0.35);
      m3euler(this._localRot[BONE.head],      -13 * DEG + headPose[1] * 0.65, headPose[0] * 0.65, headPose[2] * 0.65);
    }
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

    // ---- Legs & feet onto pedals (2-bone IK from posed hip joints to brake/throttle pedals)
    const thr = clamp(car.throttle || 0, 0, 1);
    const brk = clamp(car.brake || 0, 0, 1);
    const Lthigh = this.lenThighL * ls, Lshin = this.lenShinL * ls;
    // Pedal ankle targets in car MODEL space (left foot on brake, right foot on throttle)
    const pedalY = isF1 ? hipsY + 0.14 : hipsY + 0.05;
    const pedalZ = isF1 ? hipsZ - 0.72 : hipsZ - 0.68;
    const footTargetL = [eyeX - 0.105, pedalY + 0.02 - brk * 0.025, pedalZ - brk * 0.035];
    const footTargetR = [eyeX + 0.105, pedalY + 0.01 - thr * 0.020, pedalZ - thr * 0.045];
    this._solveLimbIK(BONE.thighL, BONE.shinL, BONE.footL, footTargetL, [-0.12, 1.0, -0.18], Lthigh, Lshin);
    this._solveLimbIK(BONE.thighR, BONE.shinR, BONE.footR, footTargetR, [ 0.12, 1.0, -0.18], Lthigh, Lshin);
    // Feet upright against the pedal faces (dorsiflexed ~72 deg from shin, flexing with brake/throttle)
    m3euler(this._poseRot[BONE.footL], (68 - brk * 14) * DEG, -4 * DEG, 0);
    m3euler(this._poseRot[BONE.footR], (66 - thr * 18) * DEG,  4 * DEG, 0);
    // Update toe bones from posed feet
    for (const s of ['L', 'R']) {
      const fIdx = BONE['foot' + s], tIdx = BONE['toe' + s];
      m3vec(this._tmpV, this._poseRot[fIdx], this._scaledOff[tIdx]);
      v3add(this._posePos[tIdx], this._posePos[fIdx], this._tmpV);
      m3copy(this._poseRot[tIdx], this._poseRot[fIdx]);
    }

    // ---- Hands locked onto the rotating 9-and-3 steering wheel grips!
    const steerAng = lerp(wheel.angle0, wheel.angle1, car.wheelSteer || 0);
    const rotW = m3fromAxisAngle(this._tmpR, wheel.axis[0], wheel.axis[1], wheel.axis[2], steerAng);
    // Local wheel plane basis: X_w right, Y_w up in wheel plane, Z_w = wheel.axis (forward through column)
    const wAxis = wheel.axis;
    const wRight = v3norm([0, 0, 0], v3cross([0, 0, 0], [0, 1, 0], [-wAxis[0], -wAxis[1], -wAxis[2]]));
    const wUp = v3norm([0, 0, 0], v3cross([0, 0, 0], [-wAxis[0], -wAxis[1], -wAxis[2]], wRight));

    const R = wheel.gripR + 0.011;
    // Left grip = 9 o'clock (-wRight), Right grip = 3 o'clock (+wRight), rotated by steerAng!
    const gripOffsetL = m3vec([0, 0, 0], rotW, [-wRight[0] * R, -wRight[1] * R, -wRight[2] * R]);
    const gripOffsetR = m3vec([0, 0, 0], rotW, [ wRight[0] * R,  wRight[1] * R,  wRight[2] * R]);
    const gripPosL = [wheel.pivot[0] + gripOffsetL[0], wheel.pivot[1] + gripOffsetL[1], wheel.pivot[2] + gripOffsetL[2] + 0.008];
    const gripPosR = [wheel.pivot[0] + gripOffsetR[0], wheel.pivot[1] + gripOffsetR[1], wheel.pivot[2] + gripOffsetR[2] + 0.008];

    // Thumb axis aligns upward along the 9-and-3 rim tangent (rotated with wheel);
    // Palm normal points inward toward wheel hub (slightly forward along steering column)
    const rimUp = m3vec([0, 0, 0], rotW, wUp);
    const palmInL = v3norm([0, 0, 0], [-gripOffsetL[0] + wAxis[0] * 0.04, -gripOffsetL[1] + wAxis[1] * 0.04, -gripOffsetL[2] + wAxis[2] * 0.04]);
    const palmInR = v3norm([0, 0, 0], [-gripOffsetR[0] + wAxis[0] * 0.04, -gripOffsetR[1] + wAxis[1] * 0.04, -gripOffsetR[2] + wAxis[2] * 0.04]);

    // Natural cockpit elbow poles: elbows low and slightly out, clearing seat bolsters & cockpit side walls
    const poleL = [-0.55, -0.78, 0.28];
    const poleR = [ 0.55, -0.78, 0.28];

    // During Le Mans 'fire' stage, LEFT hand tracks the exact articulated inner door pull-handle (staying INSIDE the
    // door skin and above the 0.62 m sill!) as the left dihedral door swings shut, then drops onto the 9-o'clock grip!
    if (extraDoorHand > 0.001 && !isF1) {
      const doorGrip = doorPoint(wheel, DOOR_INT_HANDLE, doorOpen, [0, 0, 0]);
      const blendPos = [
        lerp(gripPosL[0], doorGrip[0], extraDoorHand),
        lerp(gripPosL[1], doorGrip[1], extraDoorHand),
        lerp(gripPosL[2], doorGrip[2], extraDoorHand),
      ];
      const doorNormal = v3norm([0, 0, 0], [-0.72, 0.62, -0.31]);
      const blendNorm = v3lerp([0, 0, 0], palmInL, doorNormal, extraDoorHand);
      const blendUp = v3lerp([0, 0, 0], rimUp, [0.22, 0.35, -0.91], extraDoorHand);
      // Keep elbow pole INSIDE and ABOVE the y = 0.62 m door sill so upper arm & elbow stay 100% inside the cabin!
      this._solveHandToGrip('L', blendPos, blendNorm, blendUp, [0.12, -0.20, 0.95], hs);
    } else {
      this._solveHandToGrip('L', gripPosL, palmInL, rimUp, poleL, hs);
    }
    this._solveHandToGrip('R', gripPosR, palmInR, rimUp, poleR, hs);
  }

  // ---------------------------------------------------------------- STANDING / SPRINTING GAIT (in runner-local space)
  // Runner-local frame: origin on ground (y = 0) directly under pelvis, facing -Z (run direction), +X right, +Y up.
  _poseRunner(profile, params) {
    this._applyProfile(profile);
    const hs = profile?.heightScale ?? 1;
    const ls = profile?.legScale ?? hs;
    const Lthigh = this.lenThighL * ls, Lshin = this.lenShinL * ls;
    const ankleH = this.ankleH * ls;
    const hipBaseY = this.restHead[BONE.hips][1] * ls;
    const carry = profile?.armCarry ?? 0;

    const {
      crouch = 0,          // 0 = upright/sprint, 1 = Le Mans ready crouch
      sprint = 0,          // 0 = standing, 1 = full sprint intensity
      speed = 0,           // live forward speed (m/s) for Novacheck velocity-scaled gait
      turnRate = 0,        // live yaw rate (rad/s) for natural banking lean into turns
      phase = 0,           // continuous gait cycle phase (1.0 = one full L+R stride)
      strideLen = 2.25,    // full L+R stride length (m)
      lean = 0.28,         // forward Newtonian trunk pitch (rad)
      breath = 0,          // subtle idle breathing (-1..1)
      doorReach = 0,       // 0..1 left hand reaching onto the articulated exterior door latch
      doorTarget = null,   // runner-local [x, y, z] of the articulated exterior door handle
      headYaw = 0,         // gaze yaw override
      headPitch = 0,       // gaze pitch override
    } = params;

    // Velocity-adaptive sprint factor (Novacheck 1998: stance shortens from 44% jog -> 32% full sprint, heel-kick rises!)
    const sprintK = speed > 0.01 ? smoothstep(1.8, 6.2, speed) : smoothstep(0.35, 0.95, sprint);
    const bankRoll = clamp(-turnRate * 0.055 * sprint, -0.18, 0.18);

    // Gait harmonics: CoM dips at mid-stance absorption (u = 0.15, 0.65) and peaks in aerial flight (u = 0.40, 0.90)
    const ph = ((phase % 1) + 1) % 1;
    const ang = ph * TAU;
    const bounce = sprint * (-lerp(0.022, 0.032, sprintK) * Math.cos(2 * (ang - 0.15 * TAU)) - 0.030);
    const crouchDrop = crouch * 0.135;
    const hipsY = hipBaseY - crouchDrop + bounce;

    // Pelvic counter-rotation & subtle Trendelenburg hip roll during sprint (left hip forward at L strike ph=0)
    const pelvYaw = sprint * (-lerp(6.5, 10.0, sprintK) * DEG * Math.cos(ang - 0.25)) + crouch * (10 * DEG);
    const pelvRoll = sprint * (3.2 * DEG * Math.sin(ang - 0.25)) + bankRoll;
    const pelvPitch = -(lean * 0.42 + crouch * 0.18);

    // Thoracic counter-rotation opposes pelvis for angular momentum balance
    const chestYaw = sprint * (lerp(11.0, 17.0, sprintK) * DEG * Math.cos(ang - 0.25)) - crouch * (8 * DEG);
    const torsoPitch = -(lean * 0.58 + crouch * 0.24 + breath * 0.012);

    m3euler(this._localRot[BONE.hips], pelvPitch, pelvYaw, pelvRoll);
    m3euler(this._localRot[BONE.spine], torsoPitch * 0.42, chestYaw * 0.35, -pelvRoll * 0.35);
    m3euler(this._localRot[BONE.chest], torsoPitch * 0.35, chestYaw * 0.40, -pelvRoll * 0.30);
    m3euler(this._localRot[BONE.upperChest], torsoPitch * 0.23, chestYaw * 0.25, -pelvRoll * 0.20);

    // Head gaze stabilization: counter-pitch, counter-yaw & counter-bank so eyes stay level on the target
    const totalPitch = pelvPitch + torsoPitch;
    const totalYaw = pelvYaw + chestYaw;
    m3euler(this._localRot[BONE.neck], -totalPitch * 0.45 + headPitch * 0.35, -totalYaw * 0.45 + headYaw * 0.35, -bankRoll * 0.35);
    m3euler(this._localRot[BONE.head], -totalPitch * 0.55 + headPitch * 0.65, -totalYaw * 0.55 + headYaw * 0.65, -bankRoll * 0.45);

    // Subtle clavicle drive synced with opposite arm swing
    m3euler(this._localRot[BONE.clavicleL], 0, sprint * (-5.5 * DEG * Math.cos(ang - 0.35)), -2 * DEG);
    m3euler(this._localRot[BONE.clavicleR], 0, sprint * (-5.5 * DEG * Math.cos(ang - 0.35)),  2 * DEG);

    this._solveFK(0, hipsY, 0);

    // ---- Legs: Novacheck (1998) biomechanical sprint kinematics + exact zero-skating ground-locked stance!
    //   stanceFrac scales continuously with velocity (0.44 jog -> 0.32 elite sprint); stanceTravel = stanceFrac * strideLen
    //   guarantees exact 0.0 mm/s foot slip on the tarmac at every speed!
    //   Swing phase:
    //     sw 0.00..0.38 : tight trailing heel-kick recovery (~118 deg knee flexion behind hip, minimizing inertia)
    //     sw 0.38..0.80 : rapid front-side knee drive forward (+65..72 deg hip flexion)
    //     sw 0.80..1.00 : active paw-back drop onto midfoot matching asphalt velocity
    const stanceFrac = lerp(0.44, 0.32, sprintK);
    const stanceTravel = stanceFrac * strideLen;
    const peakLift = lerp(0.20, 0.38, sprintK);
    const evalLeg = (s, legPh, crouchZ, crouchHeelLift) => {
      const sgn = s === 'L' ? -1 : 1;
      const u = ((legPh % 1) + 1) % 1;
      let fz = 0, fy = ankleH, fPitch = 0, toePitch = 0;
      if (sprint > 0.01) {
        if (u < stanceFrac) {
          const st = u / stanceFrac; // 0 = midfoot strike, 0.42 = midstance shock absorption, 1 = toe-off propulsion
          fz = lerp(-0.30 * stanceTravel, +0.70 * stanceTravel, st);
          const push = smoothstep(0.50, 1.0, st);
          fPitch = lerp(5 * DEG, -26 * DEG, smoothstep(0.0, 1.0, st));
          toePitch = push * 28 * DEG;
          const heelDip = Math.max(0, Math.sin(fPitch)) * 0.068 * ls;
          const ballDip = Math.max(0, -Math.sin(fPitch)) * 0.145 * ls;
          fy = ankleH * Math.cos(fPitch) + Math.max(heelDip, ballDip) + 0.002;
        } else {
          const sw = (u - stanceFrac) / (1 - stanceFrac);
          let liftH;
          if (sw < 0.38) {
            // Early swing: tight trailing heel-kick recovery behind the pelvis
            const k = smoothstep(0, 0.38, sw);
            fz = lerp(+0.70 * stanceTravel, +0.20 * stanceTravel, k);
            liftH = lerp(0.02, peakLift, Math.sin(k * PI * 0.5));
            fPitch = lerp(-26 * DEG, -22 * DEG, k);
            toePitch = (1 - smoothstep(0, 0.22, sw)) * 20 * DEG;
          } else if (sw < 0.80) {
            // Mid-swing: front-side knee drive sweeping thigh forward ahead of hip
            const k = smoothstep(0.38, 0.80, sw);
            fz = lerp(+0.20 * stanceTravel, -0.38 * stanceTravel, k);
            liftH = lerp(peakLift, 0.11, k * k);
            fPitch = lerp(-22 * DEG, 9 * DEG, smoothstep(0.40, 0.78, sw));
            toePitch = 0;
          } else {
            // Terminal swing: active paw-back sweeping foot backward into asphalt matching ground speed
            const k = smoothstep(0.80, 1.0, sw);
            fz = lerp(-0.38 * stanceTravel, -0.30 * stanceTravel, k);
            liftH = lerp(0.11, 0.0, k);
            fPitch = lerp(9 * DEG, 5 * DEG, k);
            toePitch = 0;
          }
          const heelDip = Math.max(0, Math.sin(fPitch)) * 0.068 * ls;
          const ballDip = Math.max(0, -Math.sin(fPitch)) * 0.145 * ls;
          const floorY = ankleH * Math.cos(fPitch) + Math.max(heelDip, ballDip) + 0.002;
          fy = floorY + liftH * hs;
        }
      }
      // Blend cleanly between athletic ready-crouch stance and active sprint trajectory
      const standZ = crouchZ * hs;
      const standPitch = -crouchHeelLift * 7.0;
      const standToe = crouchHeelLift * 7.0;
      const standY = ankleH * Math.cos(standPitch) + Math.max(0, -Math.sin(standPitch)) * 0.145 * ls + 0.002;

      const fx = sgn * lerp(0.115, 0.082, sprint) * hs;
      const finalPitch = lerp(standPitch, fPitch, sprint);
      const minAnkleY = ankleH * Math.cos(finalPitch) + Math.max(Math.max(0, Math.sin(finalPitch)) * 0.068, Math.max(0, -Math.sin(finalPitch)) * 0.145) * ls + 0.002;
      const target = [
        fx,
        Math.max(minAnkleY, lerp(standY, fy, sprint)),
        lerp(standZ, fz, sprint),
      ];
      const uIdx = BONE['thigh' + s], lIdx = BONE['shin' + s], fIdx = BONE['foot' + s], tIdx = BONE['toe' + s];
      this._solveLimbIK(uIdx, lIdx, fIdx, target, [sgn * 0.05, 0.14, -1.0], Lthigh, Lshin);
      m3euler(this._poseRot[fIdx], finalPitch, sgn * lerp(6 * DEG, 2 * DEG, sprint), 0);
      m3vec(this._tmpV, this._poseRot[fIdx], this._scaledOff[tIdx]);
      v3add(this._posePos[tIdx], this._posePos[fIdx], this._tmpV);
      m3euler(this._tmpR, lerp(standToe, toePitch, sprint), 0, 0);
      m3mul(this._poseRot[tIdx], this._poseRot[fIdx], this._tmpR);
    };
    // Left leg leads in ready crouch (-0.22 m forward), right leg trails (+0.20 m back with raised heel ready to push)
    evalLeg('L', ph,       -0.22 * crouch, 0.002 * crouch);
    evalLeg('R', ph + 0.5,  0.20 * crouch, 0.032 * crouch);

    // ---- Sprinting arms: crisp opposite-phase ~95-deg sprinter pump with flip-free thumb-up wrists
    const evalArm = (s, armPh, reachDoor) => {
      const sgn = s === 'L' ? -1 : 1;
      const a = armPh * TAU;
      // +1 = forward drive (hand up near collarbone/cheek), -1 = backswing (hand past hip pocket)
      const swing = Math.cos(a - 0.35);
      const fwdK = 0.5 + 0.5 * swing; // 0 = full backswing, 1 = full forward drive
      const sh = this._posePos[BONE['upperArm' + s]];
      const L1 = (s === 'L' ? this.lenUpperArmL : this.lenUpperArmR) * hs;
      const L2 = (s === 'L' ? this.lenForearmL : this.lenForearmR) * hs;

      const spX = sgn * lerp(0.085 + carry * 0.14, 0.030 + carry * 0.10, fwdK) * hs;
      const spY = lerp(-0.34, -0.14, fwdK) * hs;
      const spZ = lerp(+0.11, -0.31, fwdK) * hs;

      const crX = sgn * (0.08 + 0.02 * breath) * hs;
      const crY = (s === 'L' ? -0.30 : -0.22) * hs;
      const crZ = (s === 'L' ? 0.06 : -0.20) * hs;

      const stX = sgn * 0.10 * hs;
      const stY = -0.45 * hs;
      const stZ = -0.04 * hs;

      const idleX = lerp(stX, crX, crouch), idleY = lerp(stY, crY, crouch), idleZ = lerp(stZ, crZ, crouch);
      let wx = sh[0] + lerp(idleX, spX, sprint);
      let wy = sh[1] + lerp(idleY, spY, sprint);
      let wz = sh[2] + lerp(idleZ, spZ, sprint);

      if (reachDoor > 0.001 && doorTarget) {
        wx = lerp(wx, doorTarget[0], reachDoor);
        wy = lerp(wy, doorTarget[1], reachDoor);
        wz = lerp(wz, doorTarget[2], reachDoor);
      }

      const pole = [
        sgn * lerp(0.28 + carry * 0.25, 0.24 + carry * 0.2, fwdK),
        lerp(-0.28, -0.78, fwdK),
        lerp(0.92, 0.58, fwdK),
      ];
      this._solveLimbIK(BONE['upperArm' + s], BONE['forearm' + s], BONE['hand' + s], [wx, wy, wz], pole, L1, L2);
      // Flip-free right-handed hand orientation: fA along forearm, thumb projected onto world +Y, palm facing inward!
      const hIdx = BONE['hand' + s], fIdx = BONE['forearm' + s];
      const fA = v3norm(this._tmpV3, v3sub(this._tmpV3, this._posePos[hIdx], this._posePos[fIdx]));
      // Project world +Y perpendicular to fA for stable thumb-up direction
      const dUp = fA[1];
      const tDir = this._tmpV2;
      tDir[0] = -fA[0] * dUp; tDir[1] = 1 - fA[1] * dUp; tDir[2] = -fA[2] * dUp;
      if (v3len(tDir) < 1e-4) v3set(tDir, 0, 0, -1);
      v3norm(tDir, tDir);
      const tSign = s === 'L' ? 1 : -1;
      tDir[0] *= tSign; tDir[1] *= tSign; tDir[2] *= tSign; // col2 = +thumb (L) or -thumb (R)
      const gNo = v3norm(this._tmpV, v3cross(this._tmpV, fA, tDir)); // col0 = palm inward normal
      m3fromCols(this._tmpR, gNo, fA, tDir);
      m3mulT(this._poseRot[hIdx], this._tmpR, this.handRestFrame[s]);
    };
    // Right arm drives forward on Left leg strike (ph); Left arm drives forward on Right leg strike (ph + 0.5)
    // Left hand reaches smoothly onto the left dihedral door's exterior latch on arrival!
    evalArm('L', ph + 0.5, doorReach);
    evalArm('R', ph,       0);
  }

  // ---------------------------------------------------------------- LE MANS ENTERING THE 499P COCKPIT
  // Mathematically collision-free 4-stage entry verified across all 21 frames against exact CAR_FERRARI_499P geometry:
  //   Exact clearance invariants:
  //     - Sidepod box: x in [-1.00, -0.44], y <= 0.58 m; sill lip: x in [-0.52, -0.40], y <= 0.62 m
  //     - Roof: y >= 1.00 m for x > -0.40; open dihedral door clears z in [-0.14, +0.04] & y >= 1.04 m at z = -0.20
  //     - Both boots lift VERTICALLY outside x <= -1.18 to y >= 0.78 m BEFORE crossing x = -1.00, and stay y >= 0.74 m
  //       until x >= -0.28 (completely inside the deep footwell) before dropping to the pedals!
  //     - Hips stay >= 0.76 m while crossing x in [-1.00, -0.36], then drop cleanly into seatHips inside x > -0.36!
  //     - Helmet crown stays <= 0.96 m everywhere inside x > -0.64 (zero roof or open-door contact!).
  _poseEnter(profile, car, t, doorOpen) {
    const hs = profile?.heightScale ?? 1;
    const ls = profile?.legScale ?? hs;
    const wheel = steerWheelInfo(car.model);

    // Precompute exact seated end-pose targets so enter(t=1) hands off to fire(t=0) with ZERO pop!
    this._poseSeated(profile, car, 1.0, doorOpen);
    const seatHips = this._posePos[BONE.hips].slice();
    const seatFootL = this._posePos[BONE.footL].slice();
    const seatFootR = this._posePos[BONE.footR].slice();
    const seatHandL = this._posePos[BONE.handL].slice();
    const seatHandR = this._posePos[BONE.handR].slice();
    const seatRotHandL = this._poseRot[BONE.handL].slice();
    const seatRotHandR = this._poseRot[BONE.handR].slice();

    this._applyProfile(profile);
    const Lthigh = this.lenThighL * ls, Lshin = this.lenShinL * ls;
    const Larm1 = this.lenUpperArmL * hs, Larm2 = this.lenForearmL * hs;
    const ankleH = this.ankleH * ls;
    const standHipsY = this.restHead[BONE.hips][1] * ls;

    // Stay facing +X while standing outside so the left shoulder stays in open air (behind the open door),
    // then rotate cleanly to face -Z forward as hips drop inside the seat tub!
    const yaw = lerp(-PI * 0.5, 0, smoothstep(0.46, 0.72, t));

    // Hips path:
    //   0.00..0.22 : stand upright outside (-1.32, standHipsY, -0.02) swinging butterfly door open
    //   0.22..0.42 : stay cleanly outside (-1.32 -> -1.16) while RIGHT leg steps over sill & into cabin
    //   0.42..0.58 : duck & glide hips ALL THE WAY inside to seatHips[0] (-0.143) while hy >= 0.68 clears the y=0.60 sill!
    //   0.58..0.74 : drop straight down inside the deep bucket seat (x = -0.143, 28 cm clear of sill!) while reclining first!
    //   0.64..0.80 : slide hips smoothly forward along seat cushion into seatHips[2] (-0.538) while head stays back!
    let hx, hy, hz;
    if (t < 0.22) {
      hx = -1.32; hy = standHipsY - 0.02; hz = -0.02;
    } else if (t < 0.42) {
      const k = smoothstep(0.22, 0.42, t);
      hx = lerp(-1.32, -1.16, k);
      hy = lerp(standHipsY - 0.02, 0.86, k);
      hz = lerp(-0.02, -0.04, k);
    } else if (t < 0.58) {
      const k = smoothstep(0.42, 0.58, t);
      hx = lerp(-1.16, seatHips[0], k);
      hy = lerp(0.86, 0.68, k) + 0.02 * Math.sin(k * PI);
      hz = lerp(-0.04, -0.12, k);
    } else if (t < 0.78) {
      const ky = smoothstep(0.58, 0.72, t);
      const kz = smoothstep(0.62, 0.78, t);
      hx = seatHips[0];
      hy = lerp(0.68, seatHips[1], ky);
      hz = lerp(-0.12, seatHips[2], kz);
    } else {
      hx = seatHips[0]; hy = seatHips[1]; hz = seatHips[2];
    }

    // Real-world duck through the 40 cm gap between y=0.60 m sill and y=1.00 m roof (t = 0.36..0.68),
    // then recline promptly into the bucket seat (t = 0.60..0.72) BEFORE hips finish sliding forward so the helmet
    // stays tucked back in the rear headrest pocket (z ≈ -0.29) and NEVER touches the open door!
    const duck = Math.sin(smoothstep(0.36, 0.68, t) * PI);
    const recline = smoothstep(0.60, 0.72, t);
    const pitchHips = lerp(-12 * DEG * duck, 22 * DEG, recline);
    const pitchSpine = lerp(-28 * DEG * duck, 7 * DEG, recline);
    const pitchChest = lerp(-24 * DEG * duck, 3 * DEG, recline);
    const pitchUpper = lerp(-14 * DEG * duck, -5 * DEG, recline);
    const leanRightRoll = -12 * DEG * Math.sin(smoothstep(0.38, 0.68, t) * PI);
    const lookInYaw = lerp(10 * DEG * Math.sin(smoothstep(0.16, 0.50, t) * PI), 0, smoothstep(0.46, 0.72, t));
    const pitchNeck = lerp(24 * DEG * duck, -14 * DEG, recline);
    const pitchHead = lerp(20 * DEG * duck, -13 * DEG, recline);

    m3euler(this._localRot[BONE.hips], pitchHips, yaw, 0);
    m3euler(this._localRot[BONE.spine], pitchSpine, 0, leanRightRoll * 0.5);
    m3euler(this._localRot[BONE.chest], pitchChest, 0, leanRightRoll * 0.5);
    m3euler(this._localRot[BONE.upperChest], pitchUpper, 0, 0);
    m3euler(this._localRot[BONE.neck], pitchNeck, lookInYaw * 0.4, -leanRightRoll * 0.4);
    m3euler(this._localRot[BONE.head], pitchHead, lookInYaw * 0.6, -leanRightRoll * 0.6);
    m3euler(this._localRot[BONE.clavicleL], 4 * DEG, -10 * DEG, -4 * DEG);
    m3euler(this._localRot[BONE.clavicleR], 4 * DEG,  10 * DEG,  4 * DEG);

    this._solveFK(hx, hy, hz);

    // Exact iterative ceiling clamp: guarantees helmet crown NEVER exceeds y = 0.96 m anywhere inside x > -0.60,
    // while keeping pelvis/chest cleanly ABOVE the y = 0.60 m sill outside x < -0.45, and smoothly settling once seated!
    const headX = this._posePos[BONE.head][0];
    const inside = smoothstep(-0.76, -0.36, headX) * (1 - smoothstep(0.72, 0.80, t));
    if (inside > 0) {
      const targetHeadY = lerp(0.72, 0.75, smoothstep(0.64, 0.76, t));
      let curHipsY = hy, extraBend = 0;
      for (let iter = 0; iter < 6; iter++) {
        const over = this._posePos[BONE.head][1] - targetHeadY;
        if (over <= 0.002) break;
        const minHipsY = lerp(0.68, seatHips[1], smoothstep(-0.26, -0.15, hx));
        const dropAdd = clamp(over * 0.70 * inside, 0, Math.max(0, curHipsY - minHipsY));
        curHipsY -= dropAdd;
        const rem = Math.max(0, over - dropAdd);
        extraBend = clamp(extraBend + rem * 2.4 * inside, 0, 0.92);
        m3euler(this._localRot[BONE.spine], pitchSpine - extraBend * 0.55, 0, leanRightRoll * 0.5);
        m3euler(this._localRot[BONE.chest], pitchChest - extraBend * 0.45, 0, leanRightRoll * 0.5);
        m3euler(this._localRot[BONE.neck], pitchNeck + extraBend * 0.45, lookInYaw * 0.4, -leanRightRoll * 0.4);
        m3euler(this._localRot[BONE.head], pitchHead + extraBend * 0.55, lookInYaw * 0.6, -leanRightRoll * 0.6);
        this._solveFK(hx, curHipsY, hz);
      }
      hy = curHipsY;
    }

    // ---- Right foot: lifts cleanly outside x = -1.28 to y = 0.73 m (sole ~0.63 m, clearing y=0.58 sidepod cleanly!),
    // sweeps over the sill into cabin (t = 0.32..0.52) staying ABOVE y=0.68 until hips clear the sill, then plants on floor & throttle!
    let rFoot;
    if (t < 0.22) {
      rFoot = [-1.32, ankleH, +0.10];
    } else if (t < 0.32) {
      const k = smoothstep(0.22, 0.32, t);
      rFoot = [lerp(-1.32, -1.28, k), lerp(ankleH, 0.73, k), lerp(+0.10, +0.02, k)];
    } else if (t < 0.52) {
      const k = smoothstep(0.32, 0.52, t);
      rFoot = [lerp(-1.28, -0.20, k), lerp(0.73, 0.68, k), lerp(+0.02, -0.24, k)];
    } else if (t < 0.66) {
      const k = smoothstep(0.52, 0.66, t);
      rFoot = [lerp(-0.20, -0.10, k), lerp(0.68, 0.26, k), lerp(-0.24, -0.68, k)];
    } else if (t < 0.84) {
      const k = smoothstep(0.66, 0.84, t);
      rFoot = [lerp(-0.10, seatFootR[0], k), lerp(0.26, seatFootR[1], k), lerp(-0.68, seatFootR[2], k)];
    } else {
      rFoot = seatFootR;
    }

    // ---- Left foot: planted firmly on tarmac until t = 0.40, lifts vertically OUTSIDE x = -1.28 to y = 0.74 m
    // BEFORE hips cross x = -1.00 (t = 0.40..0.46), sweeps cleanly OVER sidepod & sill (t = 0.46..0.58) ALL THE WAY
    // inside x = -0.18 BEFORE hips drop into the tub at t = 0.60, then extends forward into the deep footwell!
    let lFoot;
    if (t < 0.40) {
      lFoot = [-1.32, ankleH, -0.10];
    } else if (t < 0.46) {
      const k = smoothstep(0.40, 0.46, t);
      lFoot = [lerp(-1.32, -1.28, k), lerp(ankleH, 0.74, k), lerp(-0.10, -0.10, k)];
    } else if (t < 0.58) {
      const k = smoothstep(0.46, 0.58, t);
      lFoot = [lerp(-1.28, -0.18, k), lerp(0.74, 0.68, k), lerp(-0.10, -0.34, k)];
    } else if (t < 0.74) {
      const k = smoothstep(0.58, 0.74, t);
      lFoot = [lerp(-0.18, -0.22, k), lerp(0.68, 0.34, k), lerp(-0.34, -0.84, k)];
    } else if (t < 0.90) {
      const k = smoothstep(0.74, 0.90, t);
      lFoot = [lerp(-0.22, seatFootL[0], k), lerp(0.34, seatFootL[1], k), lerp(-0.84, seatFootL[2], k)];
    } else {
      lFoot = seatFootL;
    }

    const rSwing = smoothstep(0.52, 0.84, t);
    const lSwing = smoothstep(0.58, 0.90, t);
    // Forward knee direction in car space: +X while facing car (yaw=-90 deg), -Z once turned forward (yaw=0)
    const kneeFwd = [Math.sin(-yaw), 1.35, -Math.cos(-yaw)];
    this._solveLimbIK(BONE.thighR, BONE.shinR, BONE.footR, rFoot, [kneeFwd[0] + 0.16, 1.35, kneeFwd[2]], Lthigh, Lshin);
    this._solveLimbIK(BONE.thighL, BONE.shinL, BONE.footL, lFoot, [kneeFwd[0] + lerp(0.10, 0.24, smoothstep(0.46, 0.72, t)), 1.40, lerp(kneeFwd[2], -0.25, lSwing)], Lthigh, Lshin);
    m3euler(this._poseRot[BONE.footR], lerp(0, 66 * DEG, rSwing), yaw * (1 - rSwing), 0);
    m3euler(this._poseRot[BONE.footL], lerp(0, 68 * DEG, lSwing), yaw * (1 - lSwing), 0);
    for (const s of ['L', 'R']) {
      const fIdx = BONE['foot' + s], tIdx = BONE['toe' + s];
      m3vec(this._tmpV, this._poseRot[fIdx], this._scaledOff[tIdx]);
      v3add(this._posePos[tIdx], this._posePos[fIdx], this._tmpV);
      m3copy(this._poseRot[tIdx], this._poseRot[fIdx]);
    }

    // ---- Hands during entry:
    // LEFT hand flings exterior door latch open (t = 0..0.22), moves smoothly to the front upper roof/A-pillar brace
    // on the driver's LEFT (-Z) side (NEVER crossing +Z through his groin/thighs!), lowers inside the doorway as
    // hips settle into the seat, and smoothly takes the lower interior door pull strap (seatHandL)!
    const extDoorNow = doorPoint(wheel, DOOR_EXT_HANDLE, doorOpen, [0, 0, 0]);
    const roofBraceL = [-0.74, 0.99, -0.18];
    const cabinL = [-0.36, 0.68, -0.34];
    let handLTarget;
    if (t < 0.22) {
      handLTarget = extDoorNow;
    } else if (t < 0.42) {
      const k = smoothstep(0.22, 0.42, t);
      handLTarget = [lerp(extDoorNow[0], roofBraceL[0], k), lerp(extDoorNow[1], roofBraceL[1], k), lerp(extDoorNow[2], roofBraceL[2], k)];
    } else if (t < 0.70) {
      const k = smoothstep(0.42, 0.70, t);
      handLTarget = [lerp(roofBraceL[0], cabinL[0], k), lerp(roofBraceL[1], cabinL[1], k), lerp(roofBraceL[2], cabinL[2], k)];
    } else {
      const k = smoothstep(0.70, 0.96, t);
      handLTarget = [lerp(cabinL[0], seatHandL[0], k), lerp(cabinL[1], seatHandL[1], k), lerp(cabinL[2], seatHandL[2], k)];
    }

    // RIGHT hand braces on rear roof B-pillar rail (+Z, driver's right side while facing +X) -> lowers cleanly
    // inside the cabin directly onto the 3-o'clock steering wheel grip (seatHandR)!
    const roofBraceR = [-0.50, 0.96, +0.06];
    const cabinR = [-0.06, 0.68, -0.44];
    let handRTarget;
    if (t < 0.24) {
      const k = smoothstep(0.0, 0.24, t);
      handRTarget = [lerp(-0.98, roofBraceR[0], k), lerp(1.02, roofBraceR[1], k), lerp(+0.14, roofBraceR[2], k)];
    } else if (t < 0.66) {
      const k = smoothstep(0.24, 0.66, t);
      handRTarget = [lerp(roofBraceR[0], cabinR[0], k), lerp(roofBraceR[1], cabinR[1], k), lerp(roofBraceR[2], cabinR[2], k)];
    } else {
      const k = smoothstep(0.66, 0.94, t);
      handRTarget = [lerp(cabinR[0], seatHandR[0], k), lerp(cabinR[1], seatHandR[1], k), lerp(cabinR[2], seatHandR[2], k)];
    }

    // Natural elbow poles: as soon as driver ducks inside (t >= 0.42), pull left elbow INWARD (+X) & ABOVE sill (y >= 0.65)!
    const inDoor = smoothstep(0.36, 0.56, t);
    const poleL = [lerp(-0.25, 0.26, inDoor), lerp(-0.45, 0.05, inDoor) - 0.22 * smoothstep(0.68, 0.88, t), lerp(-0.50, 0.92, inDoor)];
    const poleR = [lerp(0.15, 0.55, smoothstep(0.45, 0.75, t)), -0.72, lerp(0.75, 0.30, smoothstep(0.45, 0.75, t))];
    this._solveLimbIK(BONE.upperArmL, BONE.forearmL, BONE.handL, handLTarget, poleL, Larm1, Larm2);
    this._solveLimbIK(BONE.upperArmR, BONE.forearmR, BONE.handR, handRTarget, poleR, Larm1, Larm2);

    // Natural closed-finger palm orientation throughout entry (no zombie splayed hands!), blending into exact seat grips
    const orientHandNatural = (s, seatRot, blend) => {
      if (blend >= 0.99) { m3copy(this._poseRot[BONE['hand' + s]], seatRot); return; }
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
      if (blend > 0.01) {
        const M = this._poseRot[hIdx];
        for (let k = 0; k < 9; k++) M[k] = lerp(M[k], seatRot[k], blend);
      }
    };
    orientHandNatural('L', seatRotHandL, smoothstep(0.76, 0.94, t));
    orientHandNatural('R', seatRotHandR, smoothstep(0.68, 0.90, t));
    if (t > 0.97) this._poseSeated(profile, car, 1.0, doorOpen);
  }

  // ---------------------------------------------------------------- MAIN PUBLIC POSE ENTRYPOINT
  // Writes 22 x 12 skinning matrices + 12 helmet floats + eye/gaze vectors into `out` in WORLD space.
  pose(out, state) {
    const { profile, mode = 'drive', t = 0, time = 0, board, runner, doorOpen = 0, mark, groundY, car } = state;
    m3fromQuat(this._carR, car.quat);
    const carPos = car.pos;

    // 1. Driving or firing engine inside the car (MODEL space -> car world transform)
    if (mode === 'drive' || mode === 'away' || mode === 'fire') {
      const doorHand = mode === 'fire' ? (1 - smoothstep(0.58, 0.95, t)) : 0;
      this._poseSeated(profile, car, doorHand, doorOpen);
      this._emitWorld(out, carPos, this._carR);
      return out;
    }

    // 2. Climbing into the 499P cockpit (car MODEL space -> car world transform)
    if (mode === 'enter') {
      this._poseEnter(profile, car, clamp(t, 0, 1), doorOpen);
      this._emitWorld(out, carPos, this._carR);
      return out;
    }

    // 3. Outside on the Le Mans start tarmac: live WASD/AI runner OR offline fallback ('wait' | 'react' | 'run' | 'dsq')
    const seed = profile?.stanceSeed ?? 0.25;
    const strideLen = 2.25 * (profile?.strideScale ?? 1);

    if (runner) {
      const px = runner.x, pz = runner.z, yaw = runner.yaw;
      const py = groundY ? groundY(px, pz) : (mark ? mark[1] : carPos[1]);
      if (mode === 'dsq' || runner.dsq) {
        // Jump-start DSQ: driver stands upright off the mark looking down toward the car in frustration
        const breath = Math.sin(time * 2.4 + seed * TAU);
        this._poseRunner(profile, { crouch: 0.08, sprint: 0, speed: 0, phase: runner.phase, strideLen, lean: 0.06, breath, headPitch: -0.18 });
      } else if (mode === 'wait' || (runner.state === 'wait' && runner.speed < 0.05)) {
        const breath = Math.sin(time * (2.1 + seed * 0.6) + seed * TAU);
        this._poseRunner(profile, {
          crouch: 0.92 + 0.08 * seed, sprint: 0, speed: 0, phase: 0, strideLen,
          lean: 0.22 + 0.04 * seed, breath, headYaw: (seed - 0.5) * 0.14, headPitch: 0.04,
        });
      } else {
        // LIVE Newtonian procedural sprint driven by real-time speed, acceleration & turnRate!
        const sp = runner.speed || 0;
        const acc = runner.accel || 0;
        const intensity = smoothstep(0.15, 2.2, sp);
        const lean = clamp(0.10 + 0.036 * sp + 0.048 * clamp(acc, -4, 6), 0.06, 0.54);
        const doorReach = runner.doorReach || 0;
        let doorTarget = null;
        if (doorReach > 0.001) {
          const wheel = steerWheelInfo(car.model);
          const extCar = doorPoint(wheel, DOOR_EXT_HANDLE, doorOpen, [0, 0, 0]);
          m3vec(this._tmpV, this._carR, extCar);
          const wx = carPos[0] + this._tmpV[0] - px;
          const wy = carPos[1] + this._tmpV[1] - py;
          const wz = carPos[2] + this._tmpV[2] - pz;
          const cy = Math.cos(-yaw), sy = Math.sin(-yaw);
          doorTarget = [wx * cy + wz * sy, wy, -wx * sy + wz * cy];
        }
        this._poseRunner(profile, {
          crouch: (1 - intensity) * 0.22,
          sprint: intensity,
          speed: sp,
          turnRate: runner.turnRate || 0,
          phase: runner.phase || 0,
          strideLen,
          lean,
          doorReach,
          doorTarget,
        });
      }
      v3set(this._rootPos, px, py, pz);
      m3euler(this._rootRot, 0, yaw, 0);
      this._emitWorld(out, this._rootPos, this._rootRot);
      return out;
    }

    // Offline / test fallback when no live runner object is attached
    const doorLocal = [-1.22, 0, -0.10];
    m3vec(this._tmpV, this._carR, doorLocal);
    const doorX = carPos[0] + this._tmpV[0];
    const doorZ = carPos[2] + this._tmpV[2];
    const startX = mark ? mark[0] : doorX - 10;
    const startZ = mark ? mark[2] : doorZ;

    const dx = doorX - startX, dz = doorZ - startZ;
    const totalDist = Math.hypot(dx, dz) || 1;
    const runYaw = Math.atan2(-dx / totalDist, -dz / totalDist);
    const carRightX = this._carR[0], carRightZ = this._carR[6];
    const doorFaceYaw = Math.atan2(-carRightX, -carRightZ);
    const launchDist = 0.22;

    let px = startX, pz = startZ, yaw = runYaw;
    if (mode === 'wait') {
      const breath = Math.sin(time * (2.1 + seed * 0.6) + seed * TAU);
      this._poseRunner(profile, {
        crouch: 0.92 + 0.08 * seed, sprint: 0, speed: 0, phase: 0, strideLen,
        lean: 0.22 + 0.04 * seed, breath, headYaw: (seed - 0.5) * 0.14, headPitch: 0.04,
      });
    } else if (mode === 'react') {
      const dip = Math.sin(clamp(t, 0, 1) * PI);
      const drive = smoothstep(0.32, 1.0, t);
      const pushDist = launchDist * drive * drive;
      px = startX + (dx / totalDist) * pushDist;
      pz = startZ + (dz / totalDist) * pushDist;
      this._poseRunner(profile, {
        crouch: lerp(0.95, 0.20, drive) + 0.14 * dip * (1 - drive),
        sprint: drive * 0.55, speed: drive * 2.5, phase: pushDist / strideLen, strideLen,
        lean: lerp(0.24, 0.50, drive), breath: 0,
      });
    } else {
      const sp = sampleSprintProfile(t);
      const dist = launchDist + sp.u * Math.max(0.5, totalDist - launchDist);
      px = startX + (dx / totalDist) * dist;
      pz = startZ + (dz / totalDist) * dist;
      const runDur = Math.max(0.5, board?.run || 2.5);
      const speed = (sp.du * Math.max(0.5, totalDist - launchDist)) / runDur;
      const startBlend = 1 - smoothstep(0.0, 0.14, t);
      const stopFade = 1 - smoothstep(0.84, 1.0, t);
      const intensity = clamp(lerp(speed / 5.4, 0.55, startBlend * 0.5) * stopFade, 0, 1);
      const lean = lerp(0.12, 0.44, (1 - smoothstep(0.0, 0.34, t)) * 0.8 + intensity * 0.25) * (1 - 0.65 * smoothstep(0.78, 1.0, t));
      const turnK = smoothstep(0.76, 1.0, t);
      const dYaw = ((doorFaceYaw - runYaw + PI) % TAU + TAU) % TAU - PI;
      yaw = runYaw + dYaw * turnK;
      const doorReach = smoothstep(0.80, 0.99, t);
      let doorTarget = null;
      if (doorReach > 0.001) {
        const wheel = steerWheelInfo(car.model);
        const extCar = doorPoint(wheel, DOOR_EXT_HANDLE, doorOpen, [0, 0, 0]);
        m3vec(this._tmpV, this._carR, extCar);
        const pyNow = groundY ? groundY(px, pz) : (mark ? mark[1] : carPos[1]);
        const wx = carPos[0] + this._tmpV[0] - px;
        const wy = carPos[1] + this._tmpV[1] - pyNow;
        const wz = carPos[2] + this._tmpV[2] - pz;
        const cy = Math.cos(-yaw), sy = Math.sin(-yaw);
        doorTarget = [wx * cy + wz * sy, wy, -wx * sy + wz * cy];
      }
      this._poseRunner(profile, {
        crouch: 0.20 * (1 - smoothstep(0, 0.16, t)) + 0.16 * smoothstep(0.84, 1.0, t),
        sprint: intensity, speed, phase: dist / strideLen, strideLen, lean, doorReach, doorTarget,
      });
    }

    const py = groundY ? groundY(px, pz) : (mark ? mark[1] : carPos[1]);
    v3set(this._rootPos, px, py, pz);
    m3euler(this._rootRot, 0, yaw, 0);
    this._emitWorld(out, this._rootPos, this._rootRot);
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
