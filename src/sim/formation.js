// A formation lap before a standing start. Equal spacing along the centreline
// would put successive cars inside one another at La Source. Resample a common
// rear-axle path by distance and give each grid slot its own entry and exit.
import { boxSmooth, clamp, lerp, mod, quat, smoothstep, v3 } from '../core/math.js';
import { G, RAD_TO_RPM, aeroDrag } from './params.js';
import { SURFACE } from './tire.js';

const FAN = 85, back = new Float64Array(3), road = {};

function* formationLane(track, cars, grid) {
  const line = cars[0].line, m = line.m, frame = {}, slots = [], lane = [];
  const d = boxSmooth(line.d, 3, 2), arc = new Float64Array(m + 1);
  for (let i = 0; i < m; ++i) d[i] = clamp(0.73 * d[i], line.dMin[i] + 0.25, line.dMax[i] - 0.25);
  function point(s, offset) {
    const f = track.frame(s, frame), x = f.x + f.lx * offset, z = f.z + f.lz * offset;
    const { y, nx, ny, nz } = track.ground(x, z, f.i, road);
    return { x, y, z, nx, ny, nz, s, hint: f.i };
  }
  let a = point(0, d[0]);
  for (let i = 1; i <= m; i++) {
    if (!(i % 512)) yield;
    const b = point(i * line.ds, d[i % m]);
    arc[i] = arc[i - 1] + Math.hypot(b.x - a.x, b.y - a.y, b.z - a.z);
    a = b;
  }
  const length = arc[m], n = Math.round(length / 2), ds = length / n;
  for (let i = 0, j = 0; i < n; i++) {
    if (!(i % 512)) yield;
    while (arc[j + 1] < i * ds) j++;
    const t = (i * ds - arc[j]) / (arc[j + 1] - arc[j]);
    lane.push(point((j + t) * line.ds, lerp(d[j], d[(j + 1) % m], t)));
  }
  for (const c of cars) {
    const box = grid[c.index], start = box.s - c.p.b;
    const f = track.wrapS(start) / line.ds, j = Math.floor(f);
    const origin = lerp(arc[j], arc[j + 1], f - j) / ds - (start < 0 ? n : 0);
    const radius = Math.ceil(FAN / ds) + 4, base = Math.floor(origin) - radius, knots = [];
    for (let i = base; i <= base + 2 * radius; i++) {
      const q = (i - origin) * ds, t = Math.abs(q), ref = lane[mod(i, n)];
      const pt = t >= FAN ? ref : point(ref.s, lerp(box.d, line._lerp(d, ref.s), smoothstep(0, FAN, t)));
      // The knots either side of the stop lie on the painted box's axis,
      // even if the grid curves here. Arrive straight, with the rack centred.
      if (t < 16) {
        const w = smoothstep(3, 16, t);
        for (const [k, key] of ['x', 'y', 'z'].entries()) {
          pt[key] = lerp(c.pos[k] - c.up[k] * c.p.cgHeight + c.fwd[k] * (q - c.p.b), pt[key], w);
          pt['n' + key] = lerp(c.up[k], pt['n' + key], w);
        }
      }
      knots.push(pt);
    }
    slots.push({ origin, base, knots, last: -Infinity, start: box.s, before: {}, left: {}, right: {}, after: {} });
    yield;
  }
  return { lane, slots, length, ds };
}

// Sample the four actual tyre patches once per knot (~2 m). Both axles set
// ride height and pitch. Crossfall shared by the axles rolls the body, while
// a change in it across the wheelbase goes into differential wheel travel.
function support({ p, track }, a, b, c, out, gap) {
  const x = (a.x + 4 * b.x + c.x) / 6, z = (a.z + 4 * b.z + c.z) / 6;
  const L = Math.hypot(c.x - a.x, c.z - a.z), fx = (c.x - a.x) / L, fz = (c.z - a.z) / L;
  const pitch = (c.y - a.y) / L, roll = (b.nx * fz - b.nz * fx) / b.ny;
  const wb = p.wheelbase / Math.sqrt(1 + pitch * pitch), width = 1 / Math.sqrt(1 + roll * roll);
  const tf = p.trackF * width, tr = p.trackR * width, dx = x + wb * fx, dz = z + wb * fz;
  const fl = track.ground(dx + tf * fz / 2, dz - tf * fx / 2, b.hint, road).y;
  const fr = track.ground(dx - tf * fz / 2, dz + tf * fx / 2, b.hint, road).y;
  const rl = track.ground(x + tr * fz / 2, z - tr * fx / 2, b.hint, road).y;
  const rr = track.ground(x - tr * fz / 2, z + tr * fx / 2, b.hint, road).y;
  const sf = (fr - fl) / tf, sr = (rr - rl) / tr, w = smoothstep(3, 12, Math.abs(gap));
  out.y = lerp((a.y + 4 * b.y + c.y) / 6, (rl + rr) / 2, w);
  out.pitch = lerp(pitch, (fr + fl - rr - rl) / (2 * wb), w);
  out.roll = lerp(roll, (sf + sr) / 2, w);
  out.twist = (sf - sr) * w * width * b.ny / 2;
  track.locate(x + p.b * fx + b.nx * p.cgHeight, z + p.b * fz + b.nz * p.cgHeight, b.hint, out);
}

// Invert the longitudinal force balance for throttle and brake demand.
// Production ratios and shift times, with the automatic clutch below idle.
function powertrain(c, h, accel) {
  if (h !== c._dt) c._setDt(h);
  const { p, forwardSpeed: v, gear: g } = c, wheel = v / p.wheelRadiusR * RAD_TO_RPM;
  if (c.shiftTimer > 0) {
    c.shiftTimer -= h;
    if (c.shiftTimer <= 0) { c.gear = c.pendingGear; c.shiftCool = p.shiftCooldown; }
  } else if (c.shiftCool > 0) c.shiftCool -= h;
  else if (g < p.ratios.length && wheel * p.ratios[g - 1] > p.gearHoldRpm) c._startShift(1);
  else if (g > 1 && wheel * p.ratios[g - 2] < p.shiftDownCoastRpm) c._startShift(-1);
  const shifting = c.shiftTimer > 0, ratio = p.ratios[c.gear - 1];
  let rpm = wheel * ratio;
  if (shifting) {
    const cycle = c.pendingGear > g ? p.shiftUpTime : p.shiftDownTime;
    rpm = lerp(wheel * p.ratios[c.pendingGear - 1], rpm, c.shiftTimer / cycle);
  }
  c.rpm = Math.max(rpm, p.idleRpm); c.engW = c.rpm / RAD_TO_RPM;
  const force = p.mass * (accel + G * (c.fwd[1] + SURFACE[0].rr)) + aeroDrag(p, v);
  const torque = force * p.wheelRadiusR / (ratio * p.efficiency), full = c._engineTorque(c.rpm);
  c.throttle = shifting ? 0 : clamp(torque / Math.max(1, full), 0, 1);
  c.brake = clamp(-force / (p.mass * G * 1.6), 0, 1);
  if (p.turbo && !shifting) c.turboSpool += (c.throttle - c.turboSpool) * c._e.turbo * c.rpm / p.redline;
  c.combustionTorque = c.throttle * full;
  c.shaftPower = c.combustionTorque * c.engW;
}

// Cubic B-spline. Position, tangent and curvature come from the same four
// knots. The rear axle follows its tangent (Snider, CMU-RI-TR-09-08 `3.1).
function followFormation(c, { lane, slots, length, ds }, distance, speed, accel, h) {
  const slot = slots[c.index], n = lane.length, q = slot.origin + distance / ds, i = Math.floor(q), t = q - i;
  const k = mod(i - slot.base, n), local = k > 1 && k + 3 < slot.knots.length;
  const pts = local ? slot.knots : lane, j = local ? k : mod(i, n);
  const a = pts[j - 1] || lane[n - 1], b = pts[j], d = pts[j + 1] || lane[0], e = pts[j + 2] || lane[(j + 2) % n];
  if (slot.last !== i) {
    const gap = (i - slot.origin) * ds - (distance > length / 2 ? length : 0), reuse = slot.before;
    slot.before = slot.left; slot.left = slot.right; slot.right = slot.after; slot.after = reuse;
    if (slot.last !== i - 1) {
      support(c, pts[j - 2] || lane[n + j - 2], a, b, slot.before, gap - ds);
      support(c, a, b, d, slot.left, gap);
      support(c, b, d, e, slot.right, gap + ds);
    }
    support(c, d, e, pts[j + 3] || lane[(j + 3) % n], slot.after, gap + 2 * ds);
    slot.last = i;
  }
  const { before: P, left: A, right: B, after: Q } = slot, { fwd: F, right: R, up: U, p, track } = c;
  const l = 1 - t, w0 = l*l*l/6, w1 = (4 + t*t*(3*t-6))/6, w3 = t*t*t/6, w2 = 1 - w0 - w1 - w3;
  const x = w0*a.x + w1*b.x + w2*d.x + w3*e.x, z = w0*a.z + w1*b.z + w2*d.z + w3*e.z;
  const x1 = b.x - a.x, x2 = d.x - b.x, x3 = e.x - d.x, z1 = b.z - a.z, z2 = d.z - b.z, z3 = e.z - d.z;
  const u0 = l*l/2, u2 = t*t/2, u1 = 1 - u0 - u2;
  const vx = u0*x1 + u1*x2 + u2*x3, vz = u0*z1 + u1*z2 + u2*z3, hor = Math.sqrt(vx*vx + vz*vz);
  const ax = l*(x2-x1) + t*(x3-x2), az = l*(z2-z1) + t*(z3-z2);
  const y1 = A.y - P.y, y2 = B.y - A.y, y3 = Q.y - B.y;
  const y = w0*P.y + w1*A.y + w2*B.y + w3*Q.y;
  const vy = u0*y1 + u1*y2 + u2*y3, ay = l*(y2-y1) + t*(y3-y2);
  const pitch = w0*P.pitch + w1*A.pitch + w2*B.pitch + w3*Q.pitch;
  const roll = w0*P.roll + w1*A.roll + w2*B.roll + w3*Q.roll;
  const twist = w0*P.twist + w1*A.twist + w2*B.twist + w3*Q.twist;
  // Project the rear tangent into the car's road plane. The local rise
  // under that axle can differ from the slope across the wheelbase.
  c.savePrev();
  const fx = vx / hor, fz = vz / hor;
  v3.set(U, -pitch*fx + roll*fz, 1, -pitch*fz - roll*fx);
  v3.normalize(U, U);
  const normal = vx*U[0] + vy*U[1] + vz*U[2], span = Math.sqrt(hor*hor + vy*vy - normal*normal);
  v3.set(F, (vx - normal*U[0])/span, (vy - normal*U[1])/span, (vz - normal*U[2])/span);
  v3.cross(R, F, U);
  v3.set(c.pos, x, y, z);
  // Differentiate the orthonormal frame in distance along the spline.
  // The component of the normal's derivative along U drops out of both dot products.
  const turn = (vz*ax - vx*az) / (hor*hor), rate = speed / ds, v = rate * span;
  const dp = u0*(A.pitch-P.pitch) + u1*(B.pitch-A.pitch) + u2*(Q.pitch-B.pitch) + turn * roll;
  const dr = u0*(A.roll-P.roll) + u1*(B.roll-A.roll) + u2*(Q.roll-B.roll) - turn * pitch;
  const nx = (-dp*fx + dr*fz)*U[1], nz = (-dp*fz - dr*fx)*U[1], bank = -nx*R[0] - nz*R[2];
  const curvature = -(R[0]*ax + R[1]*ay + R[2]*az + normal*bank)/(span*span);
  const pitchRate = c.angVelB[0] = -(nx*F[0] + nz*F[2])*rate;
  const yaw = c.angVelB[1] = v * curvature, rollRate = c.angVelB[2] = bank * rate;
  const u = c.forwardSpeed = v - pitchRate * p.cgHeight, lift = pitchRate * p.b + normal * rate;
  const side = c.lateralSpeed = -yaw * p.b - rollRate * p.cgHeight;
  for (let r = 0; r < 3; r++) {
    back[r] = -F[r];
    c.pos[r] += F[r] * p.b + U[r] * p.cgHeight;
    c.angVel[r] = pitchRate * R[r] + yaw * U[r] - rollRate * F[r];
    c.vel[r] = u * F[r] + side * R[r] + lift * U[r];
    c.accel[r] = accel * F[r] + v * (pitchRate * U[r] - yaw * R[r]);
  }
  quat.fromBasis(c.quat, R, U, back);
  c.s = track.wrapS(lerp(A.s, B.s + (B.s < A.s ? track.length : 0), t));
  c.d = lerp(A.d, B.d, t); c.trackHint = A.i;
  c.raceDist = c.s + Math.round((slot.start + distance - c.s) / track.length) * track.length;
  c.speed = Math.sqrt(u*u + side*side + lift*lift);
  c.startPhase = true;
  // Ackermann geometry. Each hub describes its own circle about the
  // instantaneous centre of rotation on the extended rear axle.
  c.steerAngle = -Math.atan(p.wheelbase * curvature);
  c.steer = clamp(c.steerAngle / p.steerLock, -1, 1);
  for (const w of c.wheels) w.comp = (w.front ? twist : -twist) * w.bx;
  c._updateWheelCentres();
  for (const w of c.wheels) {
    const u = 1 + w.bx * curvature, side = w.front ? p.wheelbase * curvature : 0;
    w.contact = true;   // supported by the path, including for water displacement and spray
    w.steer = w.front ? -Math.atan(side / u) : 0;
    w.vl = v * Math.sqrt(u*u + side*side);
    w.omega = w.vl / w.radius; w.spin += w.omega * h;
    w.cx = w.px - U[0] * w.radius; w.cy = w.py - U[1] * w.radius; w.cz = w.pz - U[2] * w.radius;
    w.nx = U[0]; w.ny = U[1]; w.nz = U[2];
  }
  powertrain(c, h, accel);
}

export { formationLane, followFormation };
