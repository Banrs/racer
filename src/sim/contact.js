// Car-to-car contact: two boxes in plan with round corners, resolved with one impulse (rebound, friction) and a push
// apart. race: { cars, h, acc, tick, control, ghostHumans, events } (sim/race.js).
import { clamp, saturate } from '../core/math.js';

const SAT_AXES = new Float64Array(8);
const SAT_DEPTH = new Float64Array(8);  // per axis of SAT_AXES: how deep the two boxes overlap along it (m), and the side B is on (+-1)
const CORNER_R = 0.2;                   // radius of a car's corners in plan (m; the bodies' own are 0.2 to 0.5)
// How much of the closing speed vn (m/s) two cars part with again: about a quarter in a nudge, where the bodywork
// springs back, under a tenth in a crash, which crushes it, and nothing while they lean on each other.
const rebound = (vn) => Math.min(1, vn / 0.3) * (0.07 + 0.18 * Math.exp(-vn / 5));

function collideCars(race) {
  const cars = race.cars, n = cars.length;
  for (const c of cars) {
    centre(race, c);
    if (c._hitT > 0 && (!c.remote || (c._hitT -= race.h) <= 0)) { c._hitT = 0; c._hitX = c._hitZ = c._hitW = 0; }
  }
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) if (near(race, cars[i], cars[j])) boxContact(race, cars[i], cars[j]);
}

// The centre of the car's box in plan (bcx, bcz). A client has the other machines' cars at the end of the frame
// already, so they are taken back by the time this step still has to go to it (_lag, s).
function centre(race, c) {
  const z = c.p.cgLocal[2], lag = c._lag = c.remote && !race.control ? Math.max(0, race.acc - race.h) : 0;
  c.bcx = c.pos[0] - c.vel[0] * lag + c.fwd[0] * z; c.bcz = c.pos[2] - c.vel[2] * lag + c.fwd[2] * z;
}

// True for two cars that can touch and stand close enough to. (A car whose state is not a number touches nothing:
// another machine's, this one's are put back before this. A remote car is moved by its own machine; this one
// resolves the contact for its own car only.)
function near(race, A, B) {
  if (A === B || A.ghost > 0 || B.ghost > 0 || (A.remote && B.remote) || (race.ghostHumans && (A.isPlayer || B.isPlayer))) return false;
  const dx = B.bcx - A.bcx, dz = B.bcz - A.bcz, dy = B.pos[1] - A.pos[1], reach = A.p.reach + B.p.reach;
  return dx * dx + dz * dz <= reach * reach && Math.abs(dy) <= 1.4
    && Number.isFinite(A.vel[0] + A.vel[2] + A.angVel[1] + B.vel[0] + B.vel[2] + B.angVel[1]);
}

// True while car c's box overlaps in plan that of another car it can touch.
function inside(race, c) {
  centre(race, c);
  return race.cars.some((o) => { centre(race, o); return near(race, c, o) && boxContact(race, c, o, true); });
}

// Resolves the contact of two boxes, or with test only says whether they overlap.
function boxContact(race, A, B, test = false) {
  const dx = B.bcx - A.bcx, dz = B.bcz - A.bcz;
  const hx = A.p.halfExtents[0], hz = A.p.halfExtents[2], bx = B.p.halfExtents[0], bz = B.p.halfExtents[2];
  // horizontal axes of both boxes
  let l = Math.sqrt(A.fwd[0] ** 2 + A.fwd[2] ** 2) || 1;
  const afx = A.fwd[0] / l, afz = A.fwd[2] / l, arx = -afz, arz = afx;
  l = Math.sqrt(B.fwd[0] ** 2 + B.fwd[2] ** 2) || 1;
  const bfx = B.fwd[0] / l, bfz = B.fwd[2] / l, brx = -bfz, brz = bfx;
  // separating axis test over the four face normals
  let minO = 1e9, nx = 0, nz = 0, kf = 0;
  SAT_AXES[0] = afx; SAT_AXES[1] = afz; SAT_AXES[2] = arx; SAT_AXES[3] = arz;
  SAT_AXES[4] = bfx; SAT_AXES[5] = bfz; SAT_AXES[6] = brx; SAT_AXES[7] = brz;
  for (let k = 0; k < 8; k += 2) {
    const ax = SAT_AXES[k], az = SAT_AXES[k + 1];
    const ra = hz * Math.abs(afx * ax + afz * az) + hx * Math.abs(arx * ax + arz * az);
    const rb = bz * Math.abs(bfx * ax + bfz * az) + bx * Math.abs(brx * ax + brz * az);
    const dist = dx * ax + dz * az;
    const o = ra + rb - Math.abs(dist);
    if (o <= 0) return false;
    const sgn = dist >= 0 ? 1 : -1;
    SAT_DEPTH[k] = o; SAT_DEPTH[k + 1] = sgn;
    if (o < minO) { minO = o; nx = sgn * ax; nz = sgn * az; kf = k & 4; }
  }
  // corner on corner, the cars about parallel or square to each other: the corners are round, so a few centimetres
  // of overlap glance off (or miss) where two sharp boxes would meet head on. (kf: the axes of the box whose face it is)
  const square = Math.max(Math.abs(afx * bfx + afz * bfz), Math.abs(afx * brx + afz * brz));
  const r2 = 2 * CORNER_R * saturate((square - 0.94) / 0.04), qf = r2 - SAT_DEPTH[kf], qr = r2 - SAT_DEPTH[kf + 2];
  if (qf > 0 && qr > 0) {
    const q = Math.sqrt(qf * qf + qr * qr);
    if (q >= r2) return false;
    const f = qf * SAT_DEPTH[kf + 1] / q, g = qr * SAT_DEPTH[kf + 3] / q;
    nx = f * SAT_AXES[kf] + g * SAT_AXES[kf + 2]; nz = f * SAT_AXES[kf + 1] + g * SAT_AXES[kf + 3];
    minO = r2 - q;
  }
  if (test) return true;
  // contact point: mean of the corners of each box that lie inside the other
  let cx = 0, cz = 0, cnt = 0;
  for (let k = 0; k < 4; k++) {
    const sx = (k & 1) ? hx : -hx, sz = (k & 2) ? hz : -hz;
    let vx = A.bcx + arx * sx + afx * sz, vz = A.bcz + arz * sx + afz * sz;
    let rx = vx - B.bcx, rz = vz - B.bcz;
    if (Math.abs(rx * bfx + rz * bfz) <= bz + 0.02 && Math.abs(rx * brx + rz * brz) <= bx + 0.02) { cx += vx; cz += vz; cnt++; }
    const sbx = (k & 1) ? bx : -bx, sbz = (k & 2) ? bz : -bz;
    vx = B.bcx + brx * sbx + bfx * sbz; vz = B.bcz + brz * sbx + bfz * sbz;
    rx = vx - A.bcx; rz = vz - A.bcz;
    if (Math.abs(rx * afx + rz * afz) <= hz + 0.02 && Math.abs(rx * arx + rz * arz) <= hx + 0.02) { cx += vx; cz += vz; cnt++; }
  }
  if (cnt > 0) { cx /= cnt; cz /= cnt; } else { cx = A.bcx + dx * 0.5; cz = A.bcz + dz * 0.5; }
  // impulses in the yaw plane (n points from A to B)
  const mA = A.p.mass, mB = B.p.mass, IA = A.p.inertia[1], IB = B.p.inertia[1];
  const rAx = cx - A.pos[0] + A.vel[0] * A._lag, rAz = cz - A.pos[2] + A.vel[2] * A._lag;
  const rBx = cx - B.pos[0] + B.vel[0] * B._lag, rBz = cz - B.pos[2] + B.vel[2] * B._lag;
  const wA = A.angVel[1], wB = B.angVel[1];
  const vax = A.vel[0] + wA * rAz, vaz = A.vel[2] - wA * rAx, vbx = B.vel[0] + wB * rBz, vbz = B.vel[2] - wB * rBx;
  let rvx = vax - vbx, rvz = vaz - vbz;
  // (another machine's car does not show its share of a hit until its driver's machine answers: count it here, or
  // every step would give the same hit again)
  if (A._hitT > 0) { rvx += A._hitX + A._hitW * rAz; rvz += A._hitZ - A._hitW * rAx; }
  if (B._hitT > 0) { rvx -= B._hitX + B._hitW * rBz; rvz -= B._hitZ - B._hitW * rBx; }
  const vn = rvx * nx + rvz * nz;
  if (vn > 0) {
    const rnA = rAz * nx - rAx * nz, rnB = rBz * nx - rBx * nz;
    const kn = 1 / mA + 1 / mB + rnA * rnA / IA + rnB * rnB / IB;
    const jn = (1 + rebound(vn)) * vn / kn;
    const tx = -nz, tz = nx;
    const rtA = rAz * tx - rAx * tz, rtB = rBz * tx - rBx * tz;
    const kt = 1 / mA + 1 / mB + rtA * rtA / IA + rtB * rtB / IB;
    // (the sliding speed the normal impulse leaves, which turns both cars: friction stops that at most, so the pair
    // never adds energy)
    const vt = rvx * tx + rvz * tz - jn * (rnA * rtA / IA + rnB * rtB / IB);
    const mu = 0.3, jt = clamp(vt / kt, -mu * jn, mu * jn);
    const jx = nx * jn + tx * jt, jz = nz * jn + tz * jt;
    if (!A.remote) { A.vel[0] -= jx / mA; A.vel[2] -= jz / mA; A._yawImpulse(-(rnA * jn + rtA * jt) / IA); }
    else owe(A, -jx / mA, -jz / mA, -(rnA * jn + rtA * jt) / IA);
    if (!B.remote) { B.vel[0] += jx / mB; B.vel[2] += jz / mB; B._yawImpulse((rnB * jn + rtB * jt) / IB); }
    else owe(B, jx / mB, jz / mB, (rnB * jn + rtB * jt) / IB);
    if (jn / mA > 0.7) race.events.push({ type: 'collision', a: A.index, b: B.index, x: cx, y: A.pos[1] + 0.25, z: cz, impulse: jn });
  }
  // a person's car that rubs: sparks and sound as along a wall, as often as there (every 0.045 s), softer for the
  // bodywork (raised by the machine that moves the car only, so nobody gets it twice)
  const slide = Math.abs(rvz * nx - rvx * nz), own = A.isPlayer && !A.remote ? A : B.isPlayer && !B.remote ? B : null;
  if (own && slide > 2 && !(race.control && (A.remote || B.remote)) && !(own._rubT > race.tick)) {
    own._rubT = race.tick + 16;
    race.events.push({ type: 'wallScrape', car: own.index, x: cx, y: A.pos[1] + 0.1, z: cz, speed: 6 * slide });
  }
  // push apart
  const pushA = minO * 0.85 * mB / (mA + mB), pushB = minO * 0.85 * mA / (mA + mB);
  if (!A.remote) { A.pos[0] -= nx * pushA; A.pos[2] -= nz * pushA; }
  if (!B.remote) { B.pos[0] += nx * pushB; B.pos[2] += nz * pushB; }
}

// Notes the change of velocity (x, z) and yaw rate (w) a hit gave remote car c, for as long as its answer may take.
function owe(c, x, z, w) {
  if (!(c._hitT > 0)) c._hitX = c._hitZ = c._hitW = 0;
  c._hitX += x; c._hitZ += z; c._hitW += w; c._hitT = 0.25;
}

export { collideCars, inside, centre, boxContact };
