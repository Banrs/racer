// All views use the interpolated chassis pose, including bumps and kerbs.
// Chase follows yaw velocity with an exact damped spring on quick changes.
// Fixed mounts inherit the chassis horizon. DriverHead responds to loads
// and stabilises rapid pitch and roll for the driver's view.
import { m4, v3, quat, clamp, lerp, damp, wrapAngle, smoothstep, spring, track, DEG } from '../core/math.js';
import { ARRIVAL } from '../world/people/rigmath.js';

// Indices are stable (saved settings and the audio mix read them): new views are appended.
const CAMERA_MODES = ['chase', 'bonnet', 'nose', 'tcam', 'cockpit', 'wing'];
const CHASE = 0, BONNET = 1, NOSE = 2, TCAM = 3, COCKPIT = 4, WING = 5;
const CLOSED_CYCLE = [CHASE, COCKPIT, TCAM, BONNET, NOSE];
const F1_CYCLE = [CHASE, TCAM, COCKPIT, WING];

const FWD = [0, 0, -1], UP = [0, 1, 0], RIGHT = [1, 0, 0];
const G = 9.81;

// Driver and camera share one interpolated pose. Yaw, pitch and roll (rad), heave (m),
// then the two horizon angles stabilized by the driver's gaze.
const seatVelocity = [0, 0, 0];
class DriverHead {
  constructor(car) {
    const cg = car.p.cgLocal;
    this.arm = (car.model?.anchors?.driverEye ?? cg).map((x, i) => x - cg[i]);
    this.vel = [0, 0, 0];
    this.axes = Array.from({ length: 6 }, spring);
    this.last = []; this.pose = [];
    this.reset(car);
  }

  reset(car) {
    this.respawns = car.respawns;
    v3.copy(this.vel, this._velocity(car));
    this.axes.forEach((a, i) => {
      a.v = 0;
      this.pose[i] = this.last[i] = a.x = a.T = i === 4 ? climbOf(car.fwd) : i === 5 ? Math.atan2(car.right[1], car.up[1]) : 0;
    });
  }

  // World velocity at the neutral eye, v + ω × r. Differencing here includes
  // both the angular acceleration and centripetal pull of an off-centre seat.
  _velocity(car) {
    return quat.point(seatVelocity, car.vel, car.quat, v3.cross(seatVelocity, car.angVelB, this.arm));
  }

  update(dt, car) {
    if (car.respawns !== this.respawns) this.reset(car);
    if (!(dt > 0)) return;
    const v = this._velocity(car), was = this.vel;
    const gx = (v[0] - was[0]) / dt / G, gy = (v[1] - was[1]) / dt / G + 1, gz = (v[2] - was[2]) / dt / G;
    v3.copy(was, v);
    const along = (a) => gx * a[0] + gy * a[1] + gz * a[2], load = along(car.up) - 1;
    // Anticipate rotation about a second ahead (Land & Tatler 2001, van Leeuwen et al. 2017).
    const { line, speed, angVelB } = car, there = car.s + 0.9 * speed;
    const coming = line ? line.curvatureAt(there) * line.speedAt(there) : angVelB[1];
    this._to(0, clamp(0.24 * coming + 0.06 * angVelB[1] - 4 * DEG * car.steer, -16 * DEG, 16 * DEG) * smoothstep(2, 18, speed), dt);
    // Paddan & Griffin (1988), seated lateral response near 2 Hz. A faster
    // vertical mode follows short compressions. Critical damping for comfort.
    this._to(1, (0.95 * along(car.fwd) - 0.6 * load) * DEG, dt, 10, -4 * DEG, 2.5 * DEG);
    this._to(2, 0.65 * along(car.right) * DEG, dt, 10, -3.5 * DEG, 3.5 * DEG);
    this._to(3, -0.006 * load, dt, 22, -0.016, 0.010);
    this._to(4, climbOf(car.fwd), dt, 12);
    const bank = this.axes[5].T;
    this._to(5, bank + wrapAngle(Math.atan2(car.right[1], car.up[1]) - bank), dt, 12);
  }

  // Bound travel and the kick a single impulse can give. An impulse Δv in a
  // critically damped spring peaks at Δv / (e ω) after 1 / ω seconds.
  _to(axis, target, dt, w = 10, lo = -Infinity, hi = Infinity) {
    const a = this.axes[axis], k = Math.max(1, Math.E / (w * dt));
    this.last[axis] = a.x;
    track(a, clamp(target, lo * k, hi * k), 0, w, dt);
    if (a.x < lo || a.x > hi) { a.x = clamp(a.x, lo, hi); a.v = 0; }
  }

  sample(alpha) {
    for (let i = 0; i < this.axes.length; i++) this.pose[i] = lerp(this.last[i], this.axes[i].x, alpha);
    return this.pose;
  }
}
// The eyes swing with the trunk in its belts as well as with the neck: as if the lean came from this far below them (m).
const LEAN = 0.6;
// The view's share of the head's angles: most of its turn into a corner, half of its nod and roll, as a driver's own eyes
// hold the horizon.
const LOOK_IN = 0.75, LOOK = 0.5;

// What the camera needs from a car this frame. car: the sim Car; rs: its render state from car.sampleRender(alpha).
// Everything positional comes from rs, so the camera and the drawn car always agree on where the car is.
function cameraSubject(car, rs, headPose, out) {
  out.pos = rs.pos; out.quat = rs.quat; out.wheels = rs.wheels; out.headPose = headPose;
  out.speed = car.speed; out.forwardSpeed = car.forwardSpeed; out.vel = car.vel;
  out.slip = Math.atan2(car.lateralSpeed, Math.max(1, Math.abs(car.forwardSpeed)));   // body slip (rad, + = sliding right)
  out.vy = car.vel[1]; out.yawRate = car.angVel[1];                                // (m/s; rad/s, + = left)
  return out;
}

// The bolted cameras of a car model as [place (MODEL frame: +X right, +Y up, -Z forward), tilt (rad, + = up), lens (deg)],
// and the driver's eyes. What a CarModel's anchors leave out gets a default (src/world/carslot.js).
function onboardRig(A, D, carClass) {
  const tcam = [A.tcam, A.tcamPitch, A.tcamFov ?? 63];
  return {
    cycle: carClass === 'f1' ? F1_CYCLE : CLOSED_CYCLE,
    mounts: {
      [TCAM]: tcam, [BONNET]: [A.bonnet, -0.03, 68], [NOSE]: [A.nose ?? [0, 0.5, -2.48], -0.03, 74],
      [WING]: [A.wingcam, A.wingcamPitch, A.wingcamFov],
    },
    // looking back: the T-cam pod's other lens, over the tail; from the views at the car's front, one at its tail
    pod: [A.tcam, -0.17, tcam[2]], tail: [[0, 0.58, D.length * 0.52], -0.06, 74],
    cockpit: A.driverEye, cockpitPitch: A.cockpitPitch, cockpitFov: A.cockpitFov ?? 56,
    chaseY: A.chase[1], wheelbase: D.wheelbase,
  };
}

// The car's body in its MODEL frame (m), for keeping the Le Mans start's camera out of it: the least height over (x, z),
// falling away half a metre outside the car, so a camera that passes over is lifted gently.
const overBody = (x, z) => 1.42 * smoothstep(0.5, 0, Math.max(Math.abs(x) - 1.05, Math.abs(z) - 2.6));
// ... and its cabin (the driver's side window is at x = -1.0)
const inCabin = ([x, y, z]) => Math.abs(x) < 0.95 && z > -0.95 && z < 0.45 && y > 0.2 && y < 1.2;

const mix = (a, b, k) => a.map((v, i) => lerp(v, b[i], k));
// A view: where it stands (p) and how it looks. One of the way k from a to b.
const mixView = (a, b, k) => ({ p: mix(a.p, b.p, k), yaw: a.yaw + wrapAngle(b.yaw - a.yaw) * k, pitch: lerp(a.pitch, b.pitch, k), roll: lerp(a.roll, b.roll, k), fov: lerp(a.fov, b.fov, k) });
const headingOf = (f) => Math.atan2(-f[0], -f[2]);
const climbOf = (f) => Math.asin(clamp(f[1], -1, 1));

class CarCamera {
  // anchors, dims: the CarModel's (see src/world/carslot.js)
  constructor(anchors, dims, carClass) {
    this.world = new Float64Array(m4.create()); this.eye = new Float64Array(3); this.fovY = 58 * DEG;
    this.lemansView = 'chase';      // on foot at a Le Mans start: 'chase' or 'eye'
    this.panYaw = 0; this.panPitch = 0;      // the mouse's look there (rad, + = left, up)
    this.aspect = 16 / 9;           // viewport width / height, set by the host each frame
    this.lookBack = false;          // held: the view behind
    this.ground = () => -Infinity;  // (x, z) => terrain height, keeps the camera above the land
    this.yaw = spring(); this.pitch = spring(); this.height = spring(); this.pace = spring(); this.slip = spring();      // the chase
    this.arm = spring();
    this.clearance = 0;            // extra height to see over a crest
    this.turn = spring(); this.gazeYaw = spring(); this.gazePitch = spring(); this.glide = 0;      // the Le Mans start
    this.fresh = true;              // the next picture starts where its springs would settle
    this._f = v3.create(); this._u = v3.create(); this._r = v3.create();
    this._x = [0, 0, 0]; this._y = [0, 0, 0]; this._z = [0, 0, 0];
    this._want = CHASE;
    this.setModel(anchors, dims, carClass);
  }
  // A view this car does not have falls back to the chase; the chosen one comes back with a car that has it (setModel).
  get mode() { return this.rig.cycle.includes(this._want) ? this._want : CHASE; }
  set mode(m) { this._want = m; }
  setModel(anchors, dims, carClass) { this.rig = onboardRig(anchors, dims, carClass); this.fresh = true; }
  get view() { return CAMERA_MODES[this.mode]; }
  get views() { return this.rig.cycle.map((m) => CAMERA_MODES[m]); }
  cycle() {
    const { cycle } = this.rig;
    this._want = cycle[(cycle.indexOf(this.mode) + 1) % cycle.length]; this.fresh = true;
  }
  toggleLeMansView() {
    this.lemansView = this.lemansView === 'eye' ? 'chase' : 'eye';
    this.panYaw = 0; this.panPitch = 0;      // (glides across: see _lemans)
    return this.lemansView;
  }
  pan(dx, dy) {
    this.panYaw = wrapAngle(this.panYaw - dx * 0.0024);
    this.panPitch = clamp(this.panPitch - dy * 0.0022, -0.55, 0.72);
  }
  reset() { this.fresh = true; this.panYaw = 0; this.panPitch = 0; }

  // car: a cameraSubject() record; at a Le Mans start also lemans (game.js)
  update(dt, car) {
    const f = quat.rotate(this._f, car.quat, FWD), u = quat.rotate(this._u, car.quat, UP), r = quat.rotate(this._r, car.quat, RIGHT);
    // Two parallel mounts can be metres apart without ever tripping a
    // rotation or teleport threshold. Keep gliding views continuous.
    const mode = this.mode;
    this.cut = this.fresh = this.fresh || this.lookBack !== this._rear || mode !== this._mount;
    this._rear = this.lookBack; this._mount = mode;
    if (car.lemans && !this.lookBack) this._lemans(dt, car, f, u, r);
    else {
      // Finish the glide on the same lens. Changing the stored mount a
      // frame late would clear the temporal history on the next frame.
      if (this._boarding && !car.lemans && this.lemansView === 'eye') this._mount = this._want = COCKPIT;
      this.lmEyeWeight = 0; this.lmInCabin = false;
      this._drive(dt, this.mode, car, f, u, r, this.lookBack);
    }
    this._boarding = !!car.lemans;
    this.fresh = false;
  }

  _drive(dt, mode, car, f, u, r, back) {
    const { mounts, pod, tail } = this.rig;
    if (mode === CHASE) this._chase(dt, car, f, back ? -1 : 1);
    else if (mode === COCKPIT && !back) this._cockpit(car, f, u, r);
    else this._bolted(car.pos, !back ? mounts[mode] : mode === NOSE || mode === WING ? tail : pod, f, u, r, back ? -1 : 1);
  }

  // Follows `target` with spring s (track), or starts on it in a new view; returns where the spring is.
  _follow(s, target, rate, w, dt, angle) {
    if (this.fresh) { s.x = s.T = target; s.v = rate; }
    track(s, target, rate, w, dt, angle);
    return s.x;
  }

  // Vertical field of view (rad) of a lens of `deg` at 16:9. A narrower screen keeps 76 degrees across (the car's flanks,
  // the mirrors, the halo on a phone held upright), up to 100 degrees tall.
  _lens(deg) {
    return Math.max(deg * DEG, Math.min(2 * Math.atan(Math.tan(38 * DEG) / this.aspect), 100 * DEG));
  }

  // Looks along (x, y, z), rolled by `roll` (+ = left side down).
  _look(x, y, z, roll) {
    const b = v3.normalize(this._z, [-x, -y, -z]), r = v3.normalize(this._x, v3.cross(this._x, UP, b)), u = v3.cross(this._y, b, r);
    const c = Math.cos(roll), s = Math.sin(roll);
    for (let k = 0; k < 3; k++) { const rk = r[k]; r[k] = rk * c + u[k] * s; u[k] = u[k] * c - rk * s; }
    m4.fromBasis(this.world, r, u, b, this.eye);
  }
  _aim(yaw, pitch, roll) { this._look(-Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), -Math.cos(yaw) * Math.cos(pitch), roll); }

  _bolted(p, [at, tilt, deg], f, u, r, way) {
    const c = Math.cos(tilt), s = Math.sin(tilt), { eye, _x: x, _y: y, _z: z } = this;
    for (let k = 0; k < 3; k++) {
      eye[k] = p[k] + r[k] * at[0] + u[k] * at[1] - f[k] * at[2];
      x[k] = way * r[k]; y[k] = u[k] * c - way * f[k] * s; z[k] = -way * f[k] * c - u[k] * s;
    }
    m4.fromBasis(this.world, x, y, z, eye);
    this.fovY = this._lens(deg);
  }

  // Sample the swept camera arm up to a quarter-second ahead. Smooth
  // anticipation avoids a discontinuity as the arm crosses a fence end.
  _blocked(dt, car, y, ax, ay, az) {
    const walls = this.sightLines;
    if (!walls) return 0;
    const { pos, vel, yawRate } = car;
    const span = 0.25, steps = vel ? Math.min(40, Math.ceil(0.36*(car.speed+7*Math.abs(yawRate)))) : 0;
    const near = walls.trace(pos[0],y,pos[2],ax,ay,az);
    let block = near;
    for (let i = 1; i < steps; i++) {
      const t = span*i/steps, weight = smoothstep(span,0.10,t);
      if (weight <= block) break;
      const c = Math.cos(yawRate*t), s = Math.sin(yawRate*t);
      block = Math.max(block, weight*walls.trace(pos[0]+vel[0]*t, y+vel[1]*t, pos[2]+vel[2]*t, ax*c+az*s, ay, az*c-ax*s));
    }
    const arm = this.arm;
    this._follow(arm, Math.min(0.9, block*1.07), 0, block < arm.x ? 11 : 32, dt);
    if (arm.x < near) { arm.x = near; arm.v = 0; }
    return clamp(arm.x, 0, 0.9);
  }

  // On the car's own axis, so that the car is always in the middle of the picture. It turns at the car's own yaw rate: no
  // lag through a corner. It looks a little into a slide.
  // way: -1 looks back at the car from ahead of it.
  _chase(dt, car, f, way) {
    const p = car.pos, W = car.wheels, v = car.speed, fast = smoothstep(18, 100, v), eye = this.eye;
    // Farther back and wider as speed grows, clear of the diffuser's spray; it falls behind a little under power and
    // closes up under braking (12 mm per m/s^2).
    const dist = 5.95 + 0.76 * fast + 0.022 * (car.forwardSpeed - this._follow(this.pace, car.forwardSpeed, 0, 3.6, dt));
    const slide = clamp(-car.slip, -0.5, 0.5) * 0.6 * smoothstep(3, 10, v);
    const yaw = this._follow(this.yaw, headingOf(f), car.yawRate, 12, dt, true) + this._follow(this.slip, slide, 0, 4, dt);
    // The road's slope and the car's height, not the body's attitude: dive, squat and kerb hops show on the car.
    const rise = (W[0].pos[1] + W[1].pos[1] - W[2].pos[1] - W[3].pos[1]) / 2;
    const pitch = this._follow(this.pitch, 0.85 * Math.atan2(rise, this.rig.wheelbase), 0, 5, dt);
    const y = this._follow(this.height, p[1] + this.rig.chaseY, car.vy, 9, dt);
    const dx = -Math.sin(yaw) * Math.cos(pitch) * way, dy = Math.sin(pitch) * way, dz = -Math.cos(yaw) * Math.cos(pitch) * way;
    eye[0] = p[0] - dx * dist; eye[2] = p[2] - dz * dist;
    // A clear camera position alone can still hide the subject behind a bank.
    // Keep the whole sight line above the ground, release the lift gently,
    // and pitch with it so the car stays framed while the camera settles.
    const base = y - dy * dist + 0.89, target = p[1] + 0.85;
    let lift = 0;
    for (let i = 1; i <= 3; i++) {
      const t = i / 3, floor = this.ground(p[0] - dx * dist * t, p[2] - dz * dist * t);
      lift = Math.max(lift, (floor + 0.55 - lerp(target, base, t)) / t);
    }
    this.clearance = this.fresh ? lift : Math.max(lift, damp(this.clearance, 0, 7, dt));
    eye[1] = base + this.clearance;
    // Pull the boom inside the barrier and lift as it shortens. Restore
    // the original framing smoothly after the car clears the obstruction.
    const k = this._blocked(dt, car, target, -dx*dist, eye[1]-target, -dz*dist);
    let aim = dy*(dist+12) - 0.44 - this.clearance*(1+12/dist);
    if (k > 1e-5) {
      const reach = dist*Math.cos(pitch), h = eye[1]-target;
      eye[0] += dx*dist*k; eye[2] += dz*dist*k;
      eye[1] += k*dist*0.39;
      const forward = Math.cos(pitch)*(dist+12);
      const tilt = Math.atan2(eye[1]-target, reach*(1-k))-Math.atan2(h, reach);
      aim = forward*Math.tan(Math.atan2(aim, forward)-tilt);
    }
    this._look(dx*(dist+12), aim, dz*(dist+12), 0);
    this.fovY = this._lens(57 + 10 * fast);
  }

  _cockpit(car, f, u, r) {
    const { cockpit: at, cockpitPitch, cockpitFov } = this.rig;
    const [yaw, pitch, roll, heave, level = climbOf(f), bank = Math.atan2(r[1], u[1])] = car.headPose;
    const x = at[0] - LEAN * roll, y = at[1] + heave, z = at[2] + LEAN * pitch;
    for (let k = 0; k < 3; k++) this.eye[k] = car.pos[k] + r[k] * x + u[k] * y - f[k] * z;
    this._aim(headingOf(f) + LOOK_IN * yaw, level + cockpitPitch + LOOK * pitch, bank + LOOK * roll);
    this.fovY = this._lens(cockpitFov);
  }

  // Reach the driver 0.3 s before green. Eye passes through the open door,
  // Chase arcs over the car. End exactly on the first driving frame even
  // after switching views. lmEyeWeight hides the head, lmInCabin gates rain.
  _lemans(dt, car, f, u, r) {
    const { stage, t, driverPos, eyePos, headFwd: hf, headUp: hu, yaw, toGreen, map } = car.lemans, p = car.pos, R = this.rig;
    const at = (x, y, z) => p.map((v, k) => v + r[k] * x + u[k] * y - f[k] * z);           // MODEL frame to world ...
    const within = (q) => [r, u, f].map((a, i) => (i < 2 ? 1 : -1) * ((q[0] - p[0]) * a[0] + (q[1] - p[1]) * a[1] + (q[2] - p[2]) * a[2]));      // ... and back
    const visor = this.lemansView === 'eye', mode = visor ? COCKPIT : this.mode, seat = at(...R.cockpit);
    const aboard = stage === 'enter' || stage === 'fire';
    const seated = stage === 'enter' ? smoothstep(0, 0.2, t) : aboard ? 1 : 0;

    // Chase: an orbit about the driver, then about the cockpit from the door's side.
    const heading = this._follow(this.turn, aboard ? headingOf(r) : yaw, 0, 18, dt, true) + this.panYaw, tilt = clamp(this.panPitch - 0.16, -0.72, 0.35);
    const chest = aboard ? at(ARRIVAL.x, 1.24, ARRIVAL.z) : [driverPos[0], driverPos[1] + 1.24, driverPos[2]];
    const pivot = mix(chest, at(-0.55, 0.92, 0), seated), arm = lerp(2.55, 2.85, seated);
    let chase = {
      p: [pivot[0] + Math.sin(heading) * Math.cos(tilt) * arm, pivot[1] - Math.sin(tilt) * arm, pivot[2] + Math.cos(heading) * Math.cos(tilt) * arm],
      yaw: heading, pitch: tilt, roll: 0, fov: 58 * DEG,
    };
    // Eye: in the visor. The gaze steadies the stride's bob, the mouse turns it directly.
    let eye = {
      p: [...eyePos], yaw: this._follow(this.gazeYaw, headingOf(hf), 0, 24, dt, true) + this.panYaw,
      pitch: clamp(this._follow(this.gazePitch, climbOf(hf), 0, 24, dt) + this.panPitch, -1.1, 1.1),
      roll: clamp(Math.atan2(hf[2] * hu[0] - hf[0] * hu[2], Math.max(0.25, hu[1])) * 0.30, -0.20, 0.20), fov: this._lens(R.cockpitFov),
    };

    let onto = 0;                             // how far the chase has left its orbit for the driving view
    const door = () => { const q = at(-1.22, 0.92, R.cockpit[2] + 0.15), d = seat.map((v, k) => v - q[k] - (k === 1 ? 0.08 : 0)); v3.normalize(d, d); return { p: q, yaw: headingOf(d), pitch: climbOf(d), roll: 0, fov: 58 * DEG }; };
    if (stage === 'enter' && mode === COCKPIT) { onto = smoothstep(0.55, 1, t); chase = mixView(chase, door(), onto); }
    if (stage === 'fire') {
      const { fresh, world: m } = this;
      this.fresh = true;
      this._drive(0, mode, car, f, u, r, false);          // the driving camera's first frame (its springs settled on it)
      this.fresh = fresh;
      const end = { p: [...this.eye], yaw: Math.atan2(m[8], m[10]), pitch: Math.asin(clamp(-m[9], -1, 1)), roll: Math.atan2(m[1], m[5]), fov: this.fovY };
      if (mode === COCKPIT) { onto = 1; chase = mixView(door(), end, smoothstep(0, 0.7, t)); }
      else {
        const a = smoothstep(0.1, 0.9, t);
        onto = smoothstep(0, 0.5, a); chase = mixView(chase, end, a);
        chase.p[1] += 0.6 * Math.sin(Math.PI * a);          // (over the body and down onto its mount)
      }
      eye = mixView(eye, end, smoothstep(0.15, 0.85, t));
    }
    if (!visor && onto > 0 || stage === 'fire' && t > 0.45) { this.panYaw = damp(this.panYaw, 0, 5, dt); this.panPitch = damp(this.panPitch, 0, 5, dt); }
    const [cx, , cz] = within(chase.p);
    chase.p[1] = Math.max(chase.p[1], this.ground(chase.p[0], chase.p[2]) + 0.55, p[1] + overBody(cx, cz) * (1 - onto));

    // Chase <-> Eye (C): a short glide, never a cut
    this.glide = this.fresh ? +visor : clamp(this.glide + (visor ? dt : -dt) / 0.35, 0, 1);
    const v = mixView(chase, eye, smoothstep(0, 1, this.glide));
    const look = [-Math.sin(v.yaw) * Math.cos(v.pitch), Math.sin(v.pitch), -Math.cos(v.yaw) * Math.cos(v.pitch)];

    // Before the start: the circuit from above, over the near side of it, closing in by equal shares of the way left.
    const up = toGreen == null || aboard ? 0 : smoothstep(0.3, 4.2, toGreen);
    if (up > 0) {
      const lens = 50 * DEG, H = map.radius * 1.12 / Math.tan(Math.min(lens / 2, Math.atan(Math.tan(lens / 2) * this.aspect)));
      const slant = H * Math.tan(10 * DEG), high = [map.cx + Math.sin(heading) * slant, map.cy + H, map.cz + Math.cos(heading) * slant];
      const D = Math.hypot(...high.map((q, k) => q - v.p[k])), k = ((1 + D / 0.8) ** up - 1) / (D / 0.8);
      const from = mix(v.p, high, k), to = mix(v.p.map((q, i) => q + look[i] * 10), [map.cx, map.cy, map.cz], k);
      for (let i = 0; i < 3; i++) look[i] = to[i] - from[i];
      v.p = from; v.fov = lerp(v.fov, lens, k); v.roll *= 1 - k;
    }

    this.lmInCabin = inCabin(within(v.p));
    this.lmEyeWeight = smoothstep(0.36, 0.18, Math.min(...[eyePos, ...(aboard ? [seat] : [])].map((q) => Math.hypot(v.p[0] - q[0], v.p[1] - q[1], v.p[2] - q[2]))));
    v3.copy(this.eye, v.p); this.fovY = v.fov;
    this._look(...look, v.roll);
  }

  // Screen position of a world point as this camera last drew it: out = [x, y] in 0..1 of the viewport (y down);
  // returns the distance along the view axis (<= 0: behind the eye).
  project(wx, wy, wz, out) {
    const m = this.world, e = this.eye, dx = wx - e[0], dy = wy - e[1], dz = wz - e[2];
    const d = -(dx * m[8] + dy * m[9] + dz * m[10]);
    if (d > 1e-3) {
      const t = Math.tan(this.fovY / 2);
      out[0] = 0.5 + 0.5 * (dx * m[0] + dy * m[1] + dz * m[2]) / (d * t * this.aspect);
      out[1] = 0.5 - 0.5 * (dx * m[4] + dy * m[5] + dz * m[6]) / (d * t);
    }
    return d;
  }
}

export { CAMERA_MODES, DriverHead, cameraSubject, CarCamera };
