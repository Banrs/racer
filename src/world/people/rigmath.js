// Pure 3x3/vec3 math, analytic 2-bone IK, steering-wheel/door geometry and the Le Mans boarding timings for DriverRig.
import { clamp, lerp, smoothstep } from '../../core/math.js';

// ---------------------------------------------------------------- 3x3 & vector math (allocation-free helpers)
const v3set = (o, x, y, z) => { o[0] = x; o[1] = y; o[2] = z; return o; };
const v3copy = (o, a) => { o[0] = a[0]; o[1] = a[1]; o[2] = a[2]; return o; };
const v3add = (o, a, b) => { o[0] = a[0] + b[0]; o[1] = a[1] + b[1]; o[2] = a[2] + b[2]; return o; };
const v3sub = (o, a, b) => { o[0] = a[0] - b[0]; o[1] = a[1] - b[1]; o[2] = a[2] - b[2]; return o; };
const v3dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const len3 = (x, y, z) => Math.sqrt(x * x + y * y + z * z);      // (Math.hypot guards against overflow, at ten times the time)
const v3len = (a) => len3(a[0], a[1], a[2]);
const v3dist = (a, b) => len3(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const v3norm = (o, a) => { const l = v3len(a) || 1; o[0] = a[0] / l; o[1] = a[1] / l; o[2] = a[2] / l; return o; };
const v3cross = (o, a, b) => {
  const ax = a[0], ay = a[1], az = a[2], bx = b[0], by = b[1], bz = b[2];
  o[0] = ay * bz - az * by; o[1] = az * bx - ax * bz; o[2] = ax * by - ay * bx; return o;
};

// Row-major 3x3 matrix helpers (9 floats: [r00,r01,r02, r10,r11,r12, r20,r21,r22])
const m3id = (o) => { o[0] = 1; o[1] = 0; o[2] = 0; o[3] = 0; o[4] = 1; o[5] = 0; o[6] = 0; o[7] = 0; o[8] = 1; return o; };
const m3copy = (o, a) => { for (let i = 0; i < 9; i++) o[i] = a[i]; return o; };
function m3mul(o, a, b) {
  const a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3], a4 = a[4], a5 = a[5], a6 = a[6], a7 = a[7], a8 = a[8];
  const b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3], b4 = b[4], b5 = b[5], b6 = b[6], b7 = b[7], b8 = b[8];
  o[0] = a0 * b0 + a1 * b3 + a2 * b6; o[1] = a0 * b1 + a1 * b4 + a2 * b7; o[2] = a0 * b2 + a1 * b5 + a2 * b8;
  o[3] = a3 * b0 + a4 * b3 + a5 * b6; o[4] = a3 * b1 + a4 * b4 + a5 * b7; o[5] = a3 * b2 + a4 * b5 + a5 * b8;
  o[6] = a6 * b0 + a7 * b3 + a8 * b6; o[7] = a6 * b1 + a7 * b4 + a8 * b7; o[8] = a6 * b2 + a7 * b5 + a8 * b8;
  return o;
}
function m3mulT(o, a, b) {
  // o = a * transpose(b)
  const a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3], a4 = a[4], a5 = a[5], a6 = a[6], a7 = a[7], a8 = a[8];
  const b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3], b4 = b[4], b5 = b[5], b6 = b[6], b7 = b[7], b8 = b[8];
  o[0] = a0 * b0 + a1 * b1 + a2 * b2; o[1] = a0 * b3 + a1 * b4 + a2 * b5; o[2] = a0 * b6 + a1 * b7 + a2 * b8;
  o[3] = a3 * b0 + a4 * b1 + a5 * b2; o[4] = a3 * b3 + a4 * b4 + a5 * b5; o[5] = a3 * b6 + a4 * b7 + a5 * b8;
  o[6] = a6 * b0 + a7 * b1 + a8 * b2; o[7] = a6 * b3 + a7 * b4 + a8 * b5; o[8] = a6 * b6 + a7 * b7 + a8 * b8;
  return o;
}
// o = transpose(a) * b
function m3Tmul(o, a, b) {
  const a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3], a4 = a[4], a5 = a[5], a6 = a[6], a7 = a[7], a8 = a[8];
  const b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3], b4 = b[4], b5 = b[5], b6 = b[6], b7 = b[7], b8 = b[8];
  o[0] = a0 * b0 + a3 * b3 + a6 * b6; o[1] = a0 * b1 + a3 * b4 + a6 * b7; o[2] = a0 * b2 + a3 * b5 + a6 * b8;
  o[3] = a1 * b0 + a4 * b3 + a7 * b6; o[4] = a1 * b1 + a4 * b4 + a7 * b7; o[5] = a1 * b2 + a4 * b5 + a7 * b8;
  o[6] = a2 * b0 + a5 * b3 + a8 * b6; o[7] = a2 * b1 + a5 * b4 + a8 * b7; o[8] = a2 * b2 + a5 * b5 + a8 * b8;
  return o;
}
function m3vec(o, m, v) {
  const x = v[0], y = v[1], z = v[2];
  o[0] = m[0] * x + m[1] * y + m[2] * z;
  o[1] = m[3] * x + m[4] * y + m[5] * z;
  o[2] = m[6] * x + m[7] * y + m[8] * z;
  return o;
}
// Euler Y * X * Z (yaw about +Y left, pitch about +X back, roll about +Z left)
function m3euler(o, pitch, yaw, roll) {
  const cx = Math.cos(pitch), sx = Math.sin(pitch);
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cz = Math.cos(roll), sz = Math.sin(roll);
  o[0] = cy * cz + sy * sx * sz; o[1] = -cy * sz + sy * sx * cz; o[2] = sy * cx;
  o[3] = cx * sz;                o[4] = cx * cz;                 o[5] = -sx;
  o[6] = -sy * cz + cy * sx * sz; o[7] = sy * sz + cy * sx * cz; o[8] = cy * cx;
  return o;
}
function m3fromQuat(o, q) {
  const x = q[0], y = q[1], z = q[2], w = q[3];
  o[0] = 1 - 2 * (y * y + z * z); o[1] = 2 * (x * y - w * z);     o[2] = 2 * (x * z + w * y);
  o[3] = 2 * (x * y + w * z);     o[4] = 1 - 2 * (x * x + z * z); o[5] = 2 * (y * z - w * x);
  o[6] = 2 * (x * z - w * y);     o[7] = 2 * (y * z + w * x);     o[8] = 1 - 2 * (x * x + y * y);
  return o;
}
function m3fromAxisAngle(o, ax, ay, az, a) { const l = len3(ax, ay, az) || 1; return m3turn(o, ax / l, ay / l, az / l, a); }
// the same, about a unit axis
function m3turn(o, x, y, z, a) {
  const c = Math.cos(a), s = Math.sin(a), t = 1 - c;
  o[0] = t * x * x + c;     o[1] = t * x * y - s * z; o[2] = t * x * z + s * y;
  o[3] = t * x * y + s * z; o[4] = t * y * y + c;     o[5] = t * y * z - s * x;
  o[6] = t * x * z - s * y; o[7] = t * y * z + s * x; o[8] = t * z * z + c;
  return o;
}
// Columns (x, y, z) -> row-major 3x3
function m3fromCols(o, x, y, z) {
  o[0] = x[0]; o[1] = y[0]; o[2] = z[0];
  o[3] = x[1]; o[4] = y[1]; o[5] = z[1];
  o[6] = x[2]; o[7] = y[2]; o[8] = z[2];
  return o;
}
// Build an orthonormal frame from primary axis u and secondary hint h -> columns [u, v, w]
const _fV = new Float64Array(3), _fW = new Float64Array(3);
function m3frame(o, u, h) {
  const ux = u[0], uy = u[1], uz = u[2];
  const d = ux * h[0] + uy * h[1] + uz * h[2];
  _fV[0] = h[0] - ux * d; _fV[1] = h[1] - uy * d; _fV[2] = h[2] - uz * d;
  if (v3len(_fV) < 1e-6) {
    if (Math.abs(uy) < 0.9) v3set(_fV, 0, 1, 0); else v3set(_fV, 1, 0, 0);
    const d2 = ux * _fV[0] + uy * _fV[1] + uz * _fV[2];
    _fV[0] -= ux * d2; _fV[1] -= uy * d2; _fV[2] -= uz * d2;
  }
  v3norm(_fV, _fV);
  v3cross(_fW, u, _fV);
  v3norm(_fW, _fW);
  return m3fromCols(o, u, _fV, _fW);
}

// ---------------------------------------------------------------- analytic 2-bone IK
const _ikD = new Float64Array(3), _ikP = new Float64Array(3), _ikU = new Float64Array(3), _ikV = new Float64Array(3);
function solveTwoBoneIK(outB, outC, A, target, L1, L2, pole) {
  v3sub(_ikD, target, A);
  const rawDist = v3len(_ikD);
  const minD = Math.abs(L1 - L2) + 1e-4;
  const maxD = (L1 + L2) * 0.996;
  const dist = clamp(rawDist, minD, maxD);
  if (rawDist > 1e-6) {
    _ikU[0] = _ikD[0] / rawDist; _ikU[1] = _ikD[1] / rawDist; _ikU[2] = _ikD[2] / rawDist;
  } else {
    v3set(_ikU, 0, -1, 0);
  }
  // Pole direction perpendicular to A->target
  const dp = v3dot(pole, _ikU);
  _ikP[0] = pole[0] - _ikU[0] * dp;
  _ikP[1] = pole[1] - _ikU[1] * dp;
  _ikP[2] = pole[2] - _ikU[2] * dp;
  if (v3len(_ikP) < 1e-5) {
    v3cross(_ikP, _ikU, Math.abs(_ikU[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]);
  }
  v3norm(_ikV, _ikP);
  const cosA = clamp((L1 * L1 + dist * dist - L2 * L2) / (2 * L1 * dist), -1, 1);
  const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA));
  outB[0] = A[0] + (_ikU[0] * cosA + _ikV[0] * sinA) * L1;
  outB[1] = A[1] + (_ikU[1] * cosA + _ikV[1] * sinA) * L1;
  outB[2] = A[2] + (_ikU[2] * cosA + _ikV[2] * sinA) * L1;
  outC[0] = A[0] + _ikU[0] * dist;
  outC[1] = A[1] + _ikU[1] * dist;
  outC[2] = A[2] + _ikU[2] * dist;
}

const _qa = new Float64Array(4), _qb = new Float64Array(4);
// Rotation matrix (row-major) -> unit quaternion [x, y, z, w], the inverse of m3fromQuat.
function quatFromM3(m, q) {
  const tr = m[0] + m[4] + m[8];
  if (tr > 0) {
    const s = Math.sqrt(tr + 1) * 2;
    q[3] = 0.25 * s; q[0] = (m[7] - m[5]) / s; q[1] = (m[2] - m[6]) / s; q[2] = (m[3] - m[1]) / s;
  } else if (m[0] > m[4] && m[0] > m[8]) {
    const s = Math.sqrt(1 + m[0] - m[4] - m[8]) * 2;
    q[3] = (m[7] - m[5]) / s; q[0] = 0.25 * s; q[1] = (m[1] + m[3]) / s; q[2] = (m[2] + m[6]) / s;
  } else if (m[4] > m[8]) {
    const s = Math.sqrt(1 + m[4] - m[0] - m[8]) * 2;
    q[3] = (m[2] - m[6]) / s; q[0] = (m[1] + m[3]) / s; q[1] = 0.25 * s; q[2] = (m[5] + m[7]) / s;
  } else {
    const s = Math.sqrt(1 + m[8] - m[0] - m[4]) * 2;
    q[3] = (m[3] - m[1]) / s; q[0] = (m[2] + m[6]) / s; q[1] = (m[5] + m[7]) / s; q[2] = 0.25 * s;
  }
  return q;
}
// How far a rotation turns about its (unit) axis `a`; what is left over is a swing of the axis alone. No joint turns past
// 2.2 rad: beyond, the answer goes back to 0 at half a turn, where left round and right round are the same.
function twistAbout(m, a) {
  quatFromM3(m, _qa);
  const t = 2 * Math.atan2(_qa[0] * a[0] + _qa[1] * a[1] + _qa[2] * a[2], _qa[3]);
  const turn = t > Math.PI ? t - 2 * Math.PI : t < -Math.PI ? t + 2 * Math.PI : t;
  return turn * (1 - smoothstep(2.2, Math.PI, Math.abs(turn)));
}
// o = rotation part-way from A to B (t = 0..1), the short way round and at an even rate.
function m3blend(o, A, B, t) {
  if (t === 0 || t === 1) return m3copy(o, t ? B : A);
  quatFromM3(A, _qa); quatFromM3(B, _qb);
  const d = _qa[0] * _qb[0] + _qa[1] * _qb[1] + _qa[2] * _qb[2] + _qa[3] * _qb[3], a = Math.acos(Math.min(1, Math.abs(d))), q = Math.sin(a);
  const u = a < 1e-4 ? 1 - t : Math.sin((1 - t) * a) / q, v = (d < 0 ? -1 : 1) * (a < 1e-4 ? t : Math.sin(t * a) / q);
  for (let k = 0; k < 4; k++) _qa[k] = u * _qa[k] + v * _qb[k];
  return m3fromQuat(o, _qa);
}

// Keyframed channels: keys is a flat list of rows [t, v1 .. vn] (t ascending). Sampled as a monotone cubic Hermite
// curve per channel (Fritsch-Butland tangents): the motion eases through every key, never overshoots one (a hand set on
// a door edge or a boot lifted over a sill stays where it was put), and comes to rest at the first and last keys.
function keySlope(keys, s, K, i, c) {
  if (i <= 0 || i >= K - 1) return 0;
  const tp = keys[(i - 1) * s], t = keys[i * s], tn = keys[(i + 1) * s];
  const dp = (keys[i * s + 1 + c] - keys[(i - 1) * s + 1 + c]) / (t - tp);
  const dn = (keys[(i + 1) * s + 1 + c] - keys[i * s + 1 + c]) / (tn - t);
  if (dp * dn <= 0) return 0;
  const hp = t - tp, hn = tn - t;
  return 3 * (hp + hn) / ((2 * hn + hp) / dp + (hn + 2 * hp) / dn);
}
function sampleKeys(keys, n, t, out) {
  const s = n + 1, K = (keys.length / s) | 0, last = (K - 1) * s;
  if (t <= keys[0]) { for (let c = 0; c < n; c++) out[c] = keys[1 + c]; return out; }
  if (t >= keys[last]) { for (let c = 0; c < n; c++) out[c] = keys[last + 1 + c]; return out; }
  let i = 0;
  while (keys[(i + 1) * s] <= t) i++;
  const a = i * s, b = a + s, h = keys[b] - keys[a], u = (t - keys[a]) / h, u2 = u * u, u3 = u2 * u;
  const h00 = 2 * u3 - 3 * u2 + 1, h10 = u3 - 2 * u2 + u, h01 = 3 * u2 - 2 * u3, h11 = u3 - u2;
  for (let c = 0; c < n; c++) {
    out[c] = h00 * keys[a + 1 + c] + h10 * h * keySlope(keys, s, K, i, c)
      + h01 * keys[b + 1 + c] + h11 * h * keySlope(keys, s, K, i + 1, c);
  }
  return out;
}

// Steering wheel metadata extracted once from a CarModel
function steerWheelInfo(model) {
  if (model._driverWheel) return model._driverWheel;
  const art = model.articulations.find((a) => a.channel === 'steer');
  // The wheel's own frame, right and up as the driver sees it, and the section of its grips at 9 and 3 o'clock: how far out
  // their middle is, how far toward the driver, and half their width and depth.
  const axis = v3norm(new Float64Array(3), Float64Array.from(art.axis)), right = v3norm(new Float64Array(3), v3cross([0, 0, 0], axis, [0, 1, 0])), up = v3cross(new Float64Array(3), right, axis);
  const { parts, positions } = model.body, near = [];
  for (let i = 0; i < parts.length; i++) {
    if (parts[i] !== art.part) continue;
    const d = [0, 1, 2].map((k) => positions[i * 3 + k] - art.pivot[k]);
    if (Math.abs(v3dot(d, up)) < 0.035) near.push([Math.abs(v3dot(d, right)), -v3dot(d, axis)]);
  }
  const out = Math.max(...near.map((p) => p[0])), bar = near.filter((p) => p[0] > out - 0.024).map((p) => p[1]), low = Math.min(...bar), high = Math.max(...bar);
  const grip = { r: out - 0.015, z: (low + high) / 2, half: [0.015, (high - low) / 2] };
  // (a car without a door on its rig: where the 499P's would be)
  const door = model.articulations.find((a) => a.channel === 'door');
  return model._driverWheel = {
    pivot: art.pivot, axis, right, up, grip, range: art.angle, hasDoor: !!door,
    doorPivot: door?.pivot ?? [-0.3186, 0.9438, -0.4444], doorAxis: v3norm(new Float64Array(3), Float64Array.from(door?.axis ?? [0, 1, 0])), doorAngle: door?.angle[1] ?? -1.3,
  };
}

// Articulated points on the left dihedral door (part 3) in car MODEL space for a given doorOpen in [0, 1].
const _doorRotM = new Float64Array(9);
function doorPoint(wheel, localPt, doorOpen, out = [0, 0, 0]) {
  const dAng = wheel.doorAngle * clamp(doorOpen, 0, 1);
  m3fromAxisAngle(_doorRotM, wheel.doorAxis[0], wheel.doorAxis[1], wheel.doorAxis[2], dAng);
  const rx = localPt[0] - wheel.doorPivot[0];
  const ry = localPt[1] - wheel.doorPivot[1];
  const rz = localPt[2] - wheel.doorPivot[2];
  out[0] = wheel.doorPivot[0] + _doorRotM[0] * rx + _doorRotM[1] * ry + _doorRotM[2] * rz;
  out[1] = wheel.doorPivot[1] + _doorRotM[3] * rx + _doorRotM[4] * ry + _doorRotM[5] * rz;
  out[2] = wheel.doorPivot[2] + _doorRotM[6] * rx + _doorRotM[7] * ry + _doorRotM[8] * rz;
  return out;
}

// Le Mans start boarding: the door's timing and the stride, shared by sim/race.js, game/camera.js and people/rig.js.
const ARRIVAL = { x: -1.24, z: 0.02 };
const DOOR_PULL = [0.045, 0.17, 0.25];
const DOOR_HANDED = 0.85;
const DOOR_SHUT = [0.06, 0.48];
function doorOpenAt(stage, t) {
  if (stage === 'enter') {
    if (t <= DOOR_PULL[1]) return DOOR_HANDED * smoothstep(DOOR_PULL[0], DOOR_PULL[1], t);
    return DOOR_HANDED + (1 - DOOR_HANDED) * smoothstep(DOOR_PULL[1], DOOR_PULL[2], t);
  }
  if (stage === 'fire') return 1 - smoothstep(DOOR_SHUT[0], DOOR_SHUT[1], t);
  return 0;
}
// Full left/right cycles a second at speed v. A walker's steps quicken with the pace; a runner's hardly do, from the first
// one off the mark: more speed is longer steps.
const cadence = (v) => lerp(0.60 + 0.42 * v, 1.78 + 0.035 * v, smoothstep(1.2, 2.3, v));
// Distance per cycle.
const strideLength = (v) => Math.max(0.04, v / cadence(v));
// What a runner's legs are doing in m/s: the speed; and a turn on the spot is walked too.
const paceOf = ({ speed = 0, turnRate = 0 }) => Math.max(speed, Math.min(0.9, 0.30 * Math.abs(turnRate)));

export { v3set, v3copy, v3add, v3sub, v3dot, v3len, v3dist, v3norm, v3cross, m3id, m3copy, m3mul, m3mulT, m3Tmul, m3vec, m3euler, m3fromQuat, m3fromAxisAngle, m3turn, m3fromCols, m3frame, m3blend, twistAbout, sampleKeys, solveTwoBoneIK, steerWheelInfo, doorPoint, ARRIVAL, doorOpenAt, strideLength, paceOf };
