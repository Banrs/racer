// Planar contacts. Cars have rounded corners. A surveyed rail is a
// finite segment of zero radius. Impulses act at the height of the CG.
import { clamp } from '../core/math.js';

const CORNER_R = 0.2;                   // radius of a car's corners in plan (m; the bodies' own are 0.2 to 0.5)
// How much of the closing speed vn (m/s) two cars part with again: about a quarter in a nudge, where the bodywork
// springs back, under a tenth in a crash, which crushes it, and nothing while they lean on each other.
const rebound = (vn) => Math.min(1, vn / 0.3) * (0.07 + 0.18 * Math.exp(-vn / 5));

// Planar Routh construction. Per unit normal impulse the relative
// velocity falls by K * (1, slope), with K the inverse effective mass
// at the patch. Follow sliding friction until the slip stops, then
// stick, or reverse if the impulse to stick lies outside the cone.
function contactImpulse(vn, vt, kn, kt, cross, mu, soft = false) {
  const slide = vt < 0 ? -mu : mu;
  const normal = kn + cross * slide, tangential = cross + kt * slide;
  const stop = vt === 0 ? 0 : vt * tangential > 0 ? vt / tangential : Infinity;
  const target = vn * (1 + (soft ? 0.3 : 1) * rebound(vn));
  if (target <= normal * stop) {
    const jn = target / normal;
    return { jn, jt: jn * slide };
  }
  const hold = clamp(-cross / kt, -mu, mu);
  const rest = (target - normal * stop) / (kn + cross * hold);
  return { jn: stop + rest, jt: slide * stop + hold * rest };
}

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

// The two cores dilated by their corner radii. A wall has zero width
// and radius. The contact patch is scratch, valid until the next pair.
const shape = () => ({ x: 0, z: 0, fx: 0, fz: 0, width: 0, length: 0, radius: 0 });
const a = shape(), b = shape(), patch = { x: 0, z: 0, nx: 0, nz: 0, depth: 0 };

function carBox(out, car, x, z) {
  const f = car.fwd, l = Math.sqrt(f[0] ** 2 + f[2] ** 2);
  out.x = x; out.z = z; out.fx = l ? f[0] / l : 0; out.fz = l ? f[2] / l : -1;
  out.width = car.p.halfExtents[0] - CORNER_R;
  out.length = car.p.halfExtents[2] - CORNER_R;
  out.radius = CORNER_R;
}

// SAT over the four axes of the Minkowski difference, then the
// circular arc joining the nearest two. No iteration or angle cutoff.
function overlap(seg) {
  const dx = b.x - a.x, dz = b.z - a.z, skin = a.radius + b.radius;
  const co = Math.abs(a.fx*b.fx + a.fz*b.fz), si = Math.abs(a.fz*b.fx - a.fx*b.fz);
  const aF = Math.abs(dx*a.fx + dz*a.fz) - a.length - co*b.length - si*b.width;
  const aR = Math.abs(dz*a.fx - dx*a.fz) - a.width - co*b.width - si*b.length;
  if (aF >= skin || aR >= skin) return false;
  const axis = dx*b.fx + dz*b.fz;
  const bF = Math.abs(axis) - b.length - co*a.length - si*a.width;
  const bR = Math.abs(dz*b.fx - dx*b.fz) - b.width - co*a.width - si*a.length;
  if (bF >= skin || bR >= skin) return false;
  // At a shared seam the rail continues beyond the joint. Keep the
  // finite overlap tests above but snap to its face (Catto, Ghost
  // Collisions). Only a genuinely exposed end has a corner region.
  const joint = seg && !(axis > 0 ? seg.head : seg.tail);
  const gap = joint ? bR : Math.max(aF, aR, bF, bR);
  const first = !joint && (gap === aF || gap === aR);
  const ref = first ? a : b, inc = first ? b : a;
  const end = !joint && gap === (first ? aF : bF);
  const span = end ? ref.width : ref.length, depth = end ? ref.length : ref.width;
  const x = end ? ref.fx : -ref.fz, z = end ? ref.fz : ref.fx;
  const sign = (dx * x + dz * z >= 0) === first ? 1 : -1;
  // n points from reference face to incident box, t=(-nz,nx) along
  // the face. Project the incident support vertex or edge onto t.
  const nx = x * sign, nz = z * sign;
  const offset = (dz * nx - dx * nz) * (first ? 1 : -1);
  const c = nx * inc.fx + nz * inc.fz, s = nz * inc.fx - nx * inc.fz;
  const u = (c > 0 ? inc.length : -inc.length) * s, v = (s > 0 ? -inc.width : inc.width) * c;
  const tip = offset + u + v;
  const nearest = Math.abs(c) < 1e-12 ? offset - clamp(offset, -inc.length, inc.length)
    : Math.abs(s) < 1e-12 ? offset - clamp(offset, -inc.width, inc.width) : tip;
  const across = gap > 0 && !joint ? nearest - clamp(nearest, -span, span) : 0;
  const d = across ? Math.sqrt(gap * gap + across * across) : gap;
  if (d >= skin) return false;
  patch.depth = skin - d;
  let along = nearest - 0.5 * across;
  if (!across) {
    // Clip the incident edges to the overlap. An impulse at its midpoint
    // keeps a near-square shunt from spinning either car.
    const p = 2 * u * Math.min(1, patch.depth / (2 * inc.length * Math.abs(c)));
    const q = 2 * v * Math.min(1, patch.depth / (2 * inc.width * Math.abs(s)));
    along = 0.5 * (clamp(tip - p, -span, span) + clamp(tip - q, -span, span));
  }
  const mx = across ? (nx * gap - nz * across) / d : nx;
  const mz = across ? (nz * gap + nx * across) / d : nz;
  patch.x = ref.x + nx * (depth + gap * 0.5) - nz * along;
  patch.z = ref.z + nz * (depth + gap * 0.5) + nx * along;
  patch.nx = first ? mx : -mx; patch.nz = first ? mz : -mz;
  return true;
}

function collideSegments(car, segments, contact) {
  const pos = car.pos, zc = car.p.cgLocal[2];
  carBox(a, car, pos[0] + car.fwd[0]*zc, pos[2] + car.fwd[2]*zc);
  b.width = b.radius = 0;
  for (const seg of segments) {
    b.x = seg.x + 0.5*seg.dx; b.z = seg.z + 0.5*seg.dz;
    b.fx = seg.dx * seg.inv; b.fz = seg.dz * seg.inv; b.length = 0.5 / seg.inv;
    if (!overlap(seg)) continue;
    const u = clamp((patch.x - b.x)*b.fx + (patch.z - b.z)*b.fz, -b.length, b.length);
    const x = b.x + u*b.fx, z = b.z + u*b.fz;
    contact(x - pos[0], z - pos[2], x, z, -patch.nx, -patch.nz, patch.depth, seg.kind === 3, seg.side);
  }
}

function boxContact(race, A, B, test = false) {
  carBox(a, A, A.bcx, A.bcz); carBox(b, B, B.bcx, B.bcz);
  if (!overlap(null)) return false;
  if (test) return true;
  const { x: cx, z: cz, nx, nz, depth: minO } = patch;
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
    const tx = -nz, tz = nx;
    const rtA = rAz * tx - rAx * tz, rtB = rBz * tx - rBx * tz;
    const kt = 1 / mA + 1 / mB + rtA * rtA / IA + rtB * rtB / IB;
    const { jn, jt } = contactImpulse(vn, rvx * tx + rvz * tz, kn, kt, rnA * rtA / IA + rnB * rtB / IB, 0.3);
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
  if (!A.remote) { A.pos[0] -= nx * pushA; A.pos[2] -= nz * pushA; centre(race, A); }
  if (!B.remote) { B.pos[0] += nx * pushB; B.pos[2] += nz * pushB; centre(race, B); }
}

// Notes the change of velocity (x, z) and yaw rate (w) a hit gave remote car c, for as long as its answer may take.
function owe(c, x, z, w) {
  if (!(c._hitT > 0)) c._hitX = c._hitZ = c._hitW = 0;
  c._hitX += x; c._hitZ += z; c._hitW += w; c._hitT = 0.25;
}

export { rebound, contactImpulse, collideSegments, collideCars, inside, centre, boxContact };
