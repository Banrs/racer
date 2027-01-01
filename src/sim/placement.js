// Approximate steady-state initial conditions for a flying lap. Only the initial state is set
// here. The first 1/360 s and every subsequent tick use the normal car solver.
import { clamp, quat } from '../core/math.js';
import { aeroDownforce, aeroDrag, G } from './params.js';

// Relative yaw from a chord in world space. In a bend a metre along the
// centreline covers a different distance at the inside and outside tyres.
function lineYaw(line, s) {
  const { track } = line, f = track.frame(s), a = track.frame(s - 2), b = track.frame(s + 2);
  const d0 = line.offsetAt(s - 2), d1 = line.offsetAt(s + 2);
  const x = b.x + b.lx * d1 - a.x - a.lx * d0, z = b.z + b.lz * d1 - a.z - a.lz * d0;
  return Math.atan2(x * f.lx + z * f.lz, x * f.tx + z * f.tz);
}

// Linearise the same springs, bars and heave actuators as Car._suspensionLoads.
// Wheel and tyre rates act in series. The roll stiffness of each axle is then
// half the resulting differential rate times track squared (Rouelle, Bar Talk).
function settle(c, k, lateral) {
  const { line, p, wheels, up, speed: v } = c, i = line.index(c.s), cfg = p.activeSuspension;
  const down = c.aero.downforce = aeroDownforce(p, v);
  const drag = aeroDrag(p, v) * p.aero.dragHeight / p.wheelbase;
  const normal = v * v * (line.vcurv[i] - line.slope[i] * k) + G * (up[1] - 1);
  const moment = p.mass * lateral * p.cgHeight;
  function height(w) {
    const sf = c.track.surface(w.cx, w.cz, w.hint, w.surf);
    return clamp((sf.y - w.cy) * sf.ny, -p.droop, w.bump + p.droop);
  }
  function axle(j, track, bar, weight, balance) {
    const left = wheels[2 * j], right = wheels[2 * j + 1], spring = left.spring;
    const load = (balance * down + weight * p.mass * normal + (j ? drag : -drag)) / 2;
    const force = clamp(load, -0.9 * left.staticLoad, spring * left.bump);
    const act = cfg ? 2 * cfg.rollGain * (j ? 1 - cfg.rollFront : cfg.rollFront) / (track * track) : 0;
    const heave = c.heaveForce[j] = cfg ? clamp((spring * cfg.aeroSupport * down * balance / 2
      + cfg.heightGain * force) / (spring + cfg.heightGain), -cfg.maxHeave, cfg.maxHeave) : 0;
    const a = height(left), b = height(right), comp = (force - heave) / spring;
    const wheel = spring + 2 * bar + act, rate = 1 / (1 / wheel + 1 / p.tyreRate);
    return { left, right, track, wheel, rate, act, force, comp, delta: b - a, drop: comp + force / p.tyreRate - (a + b) / 2 };
  }
  const f = axle(0, p.trackF, p.arbF, p.frontWeight, p.aero.balance);
  const r = axle(1, p.trackR, p.arbR, 1 - p.frontWeight, 1 - p.aero.balance);
  // Solve one common body roll for both axles, including any twist in the road.
  const kf = f.rate * f.track, kr = r.rate * r.track;
  const roll = clamp((kf * f.delta + kr * r.delta - 2 * moment) / (kf * f.track + kr * r.track), -0.08, 0.08);
  for (const a of [f, r]) {
    const load = a.left.staticLoad + a.force, transfer = clamp((a.delta - roll * a.track) * a.rate / 2, -load, load);
    c.rollForce[a === f ? 0 : 1] = -transfer / a.wheel * a.act;
    for (const w of [a.left, a.right]) {
      const share = w.left ? -transfer : transfer;
      w.comp = clamp(a.comp + share / a.wheel, -p.droop, w.bump);
      w.tyreF = w.rawLoad = w.load = load + share;
      w.defl = w.load / p.tyreRate;
    }
  }
  const pitch = (r.drop - f.drop) / p.wheelbase, sag = f.drop + p.a * pitch;
  for (let j = 0; j < 3; j++) c.pos[j] -= up[j] * sag;
  // Small rotation about the local pitch and roll axes.
  const [x, y, z, w] = c.quat, a = pitch / 2, b = roll / 2;
  quat.normalize(c.quat, [x + w * a + y * b, y + z * a - x * b, z + w * b - y * a, w - x * a - z * b]);
  c.updateBasis();
}

function flyingStart(c, s) {
  const { line, p, tire: t } = c, v = line.flyingSpeed(s, c.ai.profile), k = line.curvatureAt(s);
  // Invert the rising tyre curve for lateral slip. Point the velocity along
  // the line, allowing for the rear axle's distance behind the mass centre.
  const lateral = v * v * k + G * line.slope[line.index(s)];
  const use = clamp(lateral / Math.max(1, line.latAccelAt(v, s)), -0.94, 0.94);
  const slip = t.bPeak * Math.tan(Math.asin(use) / t.C) / t.B;
  const beta = slip - p.b * k, yaw = v * k;
  c.reset(s, line.offsetAt(s), v, lineYaw(line, s) + beta);
  c.forwardSpeed = v * Math.cos(beta); c.lateralSpeed = v * Math.sin(beta);
  for (let j = 0; j < 3; j++) c.vel[j] = c.fwd[j] * c.forwardSpeed + c.right[j] * c.lateralSpeed;
  const steer = c.steerAngle = c._steerCmd = clamp(-Math.atan(k * p.wheelbase), -p.steerLock, p.steerLock);
  c.input.steer = c.steer = steer / p.steerLock;
  settle(c, k, lateral);
  // A turn about world up also pitches a car running on a bank.
  c.angVelB[0] = yaw * c.right[1]; c.angVelB[1] = yaw * c.up[1]; c.angVelB[2] = -yaw * c.fwd[1];
  c.angVel[1] = yaw;
  const { fwd: F, right: R, vel: V, up: N } = c;
  c.forwardSpeed = F[0]*V[0] + F[1]*V[1] + F[2]*V[2];
  c.lateralSpeed = R[0]*V[0] + R[1]*V[1] + R[2]*V[2];
  for (const w of c.wheels) {
    if (w.front) w.steer = steer;
    const radius = w.radius + w.tyreStatic - w.defl;
    w.cx = w.px - N[0]*radius; w.cz = w.pz - N[2]*radius;
    const sf = c.track.surface(w.cx, w.cz, w.hint, w.surf);
    w.cy = sf.y; w.hint = sf.i; w.surface = sf.type; w.gravelFraction = sf.gravelFraction;
    w.nx = sf.nx; w.ny = sf.ny; w.nz = sf.nz; w.onGround = w.load > 0;
    const a = Math.sin(w.steer), b = Math.cos(w.steer);
    w.align(b*F[0] + a*R[0], b*F[1] + a*R[1], b*F[2] + a*R[2]);
    w.grip(t);
    const vx = V[0] + yaw * (w.cz - c.pos[2]), vz = V[2] - yaw * (w.cx - c.pos[0]);
    w.vl = vx*w.fx + V[1]*w.fy + vz*w.fz;
    w.omega = w.vl / w.radius;
    w.beta = slip; w.slipAngle = Math.atan(slip); w.slip = Math.abs(slip) / (t.bPeak * w.peak);
  }
  c.savePrev();
}

export { flyingStart };
