// Cameras: chase, bonnet, nose and wing views, the two onboards (T-cam and cockpit), and a slow orbit for the
// title screen.
//
// Smoothness rules:
//  - the camera reads ONLY the interpolated render pose of the car (Car.sampleRender at race.alpha), the same pose the
//    car is drawn with, plus smooth scalar telemetry; never raw fixed-step positions or accelerations
//  - every follow term is a critically damped spring advanced with its exact solution, so it is frame-rate independent
//    and has no overshoot; heading and height track the car's own rates (no steady lag on a ramp, a hill or a long
//    corner), so only quick changes are smoothed and the car rotates and squats in frame a little, smoothly
//  - pitch follows the ROAD (the wheel centres), not the body, so dive, squat and kerb hops show on the car instead of
//    shaking the view; the vertical anchor is low-passed for the same reason
//  - no procedural shake on the chase view: any shake moves the car in the frame, which reads as a twitchy car
//
// The onboards:
//  - T-cam: on the centre of the F1 roll hoop or the Le Mans roof. Its position is rigid on the body, so the car sits
//    still in the frame as on television; its attitude follows the body through a quick spring, which keeps the
//    horizon calm over kerbs, and a faint engine-and-road vibration rides on top. Hold "look back" for the
//    rear-facing camera of the same pod (the rear wing and whoever is behind).
//  - cockpit: the driver's eyes. The head is on a neck: it is pushed about by braking, traction and cornering loads
//    (a few centimetres), turns a little into the corner, and smooths the body's quick pitch and roll.
// Both hold their HORIZONTAL field of view on narrow (portrait) screens by opening the vertical one.
import { m4, v3, quat, clamp, lerp, damp, wrapAngle, smoothstep, DEG } from '../core/math.js';
import { ARRIVAL } from '../world/people/rigmath.js';

// Indices are stable (saved settings and the audio mix read them): new views are appended.
const CAMERA_MODES = ['chase', 'bonnet', 'nose', 'tcam', 'cockpit', 'wing'];
const CHASE = 0, BONNET = 1, NOSE = 2, TCAM = 3, COCKPIT = 4, WING = 5;
const LMH_CYCLE = [CHASE, COCKPIT, TCAM, BONNET, NOSE];
const F1_CYCLE = [CHASE, TCAM, COCKPIT, WING];

const FWD = [0, 0, -1], UP = [0, 1, 0], RIGHT = [1, 0, 0];
const F1_NEUTRAL_HEAD = [0, 0, 0];
const G = 9.81;

// Critically damped follower: x'' = w^2 (T - x) + 2w (tv - x'), where T is the target (moving linearly from its last
// value to `target` over this frame) and tv the rate the target is known to move at (its own smooth derivative, e.g.
// the car's yaw rate; 0 for a plain spring). Solved exactly over the frame, so any frame time gives the same path.
// With tv equal to the target's real rate a steady ramp is followed with no lag, while a quick step (a kerb hop, an
// assist correction) is smoothed. angle: wrap differences to +-pi.
function track(s, target, tv, w, dt, angle = false) {
  if (!(dt > 0)) return;
  const T1 = angle ? s.T + wrapAngle(target - s.T) : target;
  const sl = (T1 - s.T) / dt, c = 2 * (tv - sl) / w;
  let h0 = s.x - (s.T + c);
  if (angle) h0 = wrapAngle(h0);
  const hv0 = s.v - sl, ex = Math.exp(-w * dt), k = (hv0 + w * h0) * dt;
  s.x = T1 + c + (h0 + k) * ex; s.v = sl + (hv0 - w * k) * ex;
  s.T = T1;
  if (angle) { s.x = wrapAngle(s.x); s.T = wrapAngle(s.T); }
}
const spring = () => ({ x: 0, v: 0, T: 0 });
const settle = (s, x, v = 0) => { s.x = x; s.T = x; s.v = v; };

// What the camera needs from a car this frame. car: the sim Car; rs: its render state from car.sampleRender(alpha).
// Everything positional comes from rs, so the camera and the drawn car always agree on where the car is.
function cameraSubject(car, rs, out) {
  out.pos = rs.pos; out.quat = rs.quat; out.wheels = rs.wheels;
  out.speed = car.speed;
  out.yawRate = car.angVel[1];                                                  // world yaw rate (rad/s, + = left)
  out.slip = Math.atan2(car.lateralSpeed, Math.max(1, Math.abs(car.forwardSpeed)));   // body slip (rad, + = sliding right)
  out.vy = car.vel[1];                                                           // vertical velocity (m/s)
  out.lateralG = car.speed * car.angVel[1] / 9.81;                               // steady-state lateral g (+ = turning left)
  out.rumble = car.kerbRumble || 0;
  out.forwardSpeed = car.forwardSpeed;                                           // signed, for the longitudinal load on the head
  out.rpmN = car.p && car.p.limiterRpm ? car.rpm / car.p.limiterRpm : 0;         // engine speed 0..1 (T-cam vibration)
  return out;
}

// Where the onboard cameras sit on a car model (MODEL frame: +X right, +Y up, -Z forward). A CarModel may state them
// in its anchors; anything it leaves out gets a default from its size, so any model in the car slot has a T-cam.
// The F1 pod sits on the centreline, including when reading an older model with an offset T-cam anchor.
function onboardRig(anchors, dims, carClass) {
  const A = anchors || {}, D = dims || {};
  const h = D.height || 1.15, wb = D.wheelbase || 3.1;
  const f1 = carClass === 'f1';
  const tcam = A.tcam || [0, h + 0.07, wb * (f1 ? 0.04 : 0.06)];
  const rawCockpit = A.cockpit || (f1 ? [0, h * 0.72, -wb * 0.10] : null);
  // Older models give a nominal seat point. A fitted eye already accounts for helmet clearance.
  const legacyEye = rawCockpit
    ? (f1 ? [rawCockpit[0], rawCockpit[1] - 0.02, rawCockpit[2]]
      : [rawCockpit[0], rawCockpit[1] + 0.085, rawCockpit[2] - 0.010])
    : null;
  return {
    f1, cycle: f1 ? F1_CYCLE : LMH_CYCLE,
    tcam: f1 ? [0, tcam[1], tcam[2]] : tcam,
    tcamPitch: A.tcamPitch ?? (f1 ? -0.08 : -0.10), tcamFov: A.tcamFov ?? (f1 ? 67 : 62),
    cockpit: A.driverEye ?? legacyEye,
    cockpitPitch: A.driverEye ? (A.cockpitPitch ?? 0)
      : f1 ? (A.cockpitPitch ?? -0.13) : (A.cockpitPitch ? A.cockpitPitch - 0.04 : -0.055),
    cockpitFov: A.cockpitFov ?? (f1 ? 78 : 56),
    bonnet: A.bonnet || null,
    wingcam: A.wingcam || [0, h * 0.50, -Math.max(wb * 0.70, (D.length || 0) * 0.46)],
    wingcamPitch: A.wingcamPitch ?? -0.04, wingcamFov: A.wingcamFov ?? 90,
  };
}

// The car's body as a box in its MODEL frame (m), for keeping the Le Mans start camera out of it.
const ROOF = 1.32;
const inCarBox = (x, y, z, pad) => Math.abs(x) < 1.05 + pad && Math.abs(z) < 2.6 + pad && y < ROOF + pad && y > -0.3;
// ... and its cabin (the driver's side window is at x = -1.0)
const inCabin = (m) => Math.abs(m[0]) < 0.95 && m[2] > -0.95 && m[2] < 0.45 && m[1] > 0.2 && m[1] < 1.2;
const lerp3 = (o, a, b, k) => { o[0] = lerp(a[0], b[0], k); o[1] = lerp(a[1], b[1], k); o[2] = lerp(a[2], b[2], k); return o; };
function setAngles(o, x, y, z) { const l = Math.hypot(x, y, z) || 1; o.yaw = Math.atan2(-x, -z); o.pitch = Math.asin(clamp(y / l, -1, 1)); }
// o = a view (p, yaw, pitch, fov, roll) between views a and b at k, placed at p
function blendView(o, a, b, k, p) {
  if (o.p !== p) { o.p[0] = p[0]; o.p[1] = p[1]; o.p[2] = p[2]; }
  o.yaw = a.yaw + wrapAngle(b.yaw - a.yaw) * k; o.pitch = lerp(a.pitch, b.pitch, k);
  o.fov = lerp(a.fov, b.fov, k); o.roll = lerp(a.roll, b.roll, k);
  return o;
}

class CarCamera {
  // anchors, dims: the CarModel's (see src/world/carslot.js)
  constructor(anchors, dims, carClass) {
    this.anchors = anchors; this._dims = dims; this._class = carClass;
    this.rig = onboardRig(anchors, dims, carClass);
    this._want = 0;
    this.world = m4.create();
    this.eye = v3.create(); this.fovY = 58 * DEG;
    this._mode = 0;
    this.lemansView = 'chase';      // during Le Mans sprint: ONLY 'chase' or 'eye' cam!
    this.panYaw = 0;                // mouse camera pan yaw (rad, + = left)
    this.panPitch = 0;              // mouse camera pan pitch (rad, + = up)
    this.aspect = 16 / 9;           // viewport width / height, set by the host each frame
    this.lookBack = false;          // held: the rear-facing roll-hoop camera
    this.yaw = spring(); this.pitch = spring(); this.height = spring(); this.slip = spring();
    this.lookPitch = spring(); this.lookRoll = spring();
    // cockpit head: offsets in the body frame (m), look-into-the-corner yaw, load-induced pitch and roll (rad)
    this.headX = spring(); this.headZ = spring(); this.headYaw = spring(); this.headPitch = spring(); this.headRoll = spring();
    this.accel = spring();          // smooth longitudinal acceleration from the car's own speed
    this.fresh = true;
    this.t = 0; this.tcamRumble = 0;
    this._f = v3.create(); this._u = v3.create(); this._r = v3.create();
    this._lr = [0, 0, 0]; this._lu = [0, 0, 0]; this._lb = [0, 0, 0];
    this.orbit = 0;                 // > 0: orbit the car at this distance instead of following (title, results)
    this.orbitAngle = 0;
    this.orbitLift = 0;
    this.orbitClearance = null;
    this.ground = null;             // (x, z) => terrain height, keeps the camera above the land
  }
  // A view the car model cannot offer (no eye point for it) falls back to the chase camera; the chosen view comes back
  // when the camera moves to a car that has it (setModel).
  available(m) { const R = this.rig; return R.cycle.includes(m) && (m !== BONNET || !!R.bonnet) && (m !== COCKPIT || !!R.cockpit); }
  get mode() { return this._mode; }
  set mode(m) { this._want = m | 0; this._lmWant = null; this._mode = this.available(this._want) ? this._want : CHASE; }
  // the followed car changed model: its eye points
  setModel(anchors, dims, carClass) {
    if (anchors === this.anchors && dims === this._dims && carClass === this._class) return;
    this.anchors = anchors; this._dims = dims; this._class = carClass;
    this.rig = onboardRig(anchors, dims, carClass);
    this._mode = this.available(this._want) ? this._want : CHASE;
    this.fresh = true;
  }
  get view() { return CAMERA_MODES[this._mode]; }
  get views() { return this.rig.cycle.filter((m) => this.available(m)).map((m) => CAMERA_MODES[m]); }
  cycle() {
    const cycle = this.rig.cycle;
    let k = cycle.indexOf(this._mode);
    do { k = (k + 1) % cycle.length; } while (!this.available(cycle[k]));
    this._mode = this._want = cycle[k]; this.fresh = true;
  }
  toggleLeMansView() {
    this.lemansView = this.lemansView === 'eye' ? 'chase' : 'eye';
    this.panYaw = 0; this.panPitch = 0;      // (glides across: see _lemans)
    return this.lemansView;
  }
  pan(dx, dy) {
    if (dx || dy) {
      this.panYaw = wrapAngle(this.panYaw - dx * 0.0024);
      this.panPitch = clamp(this.panPitch - dy * 0.0022, -0.55, 0.72);
    }
  }
  reset() { this.fresh = true; this.panYaw = 0; this.panPitch = 0; }

  _look(eye, fx, fy, fz, roll) {
    const l = Math.hypot(fx, fy, fz) || 1; fx /= l; fy /= l; fz /= l;
    // right = fwd x up
    let rx = -fz, ry = 0, rz = fx;
    const rl = Math.hypot(rx, rz) || 1; rx /= rl; rz /= rl;
    let ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;
    if (roll) {
      const c = Math.cos(roll), s = Math.sin(roll);
      const nrx = rx * c + ux * s, nry = ry * c + uy * s, nrz = rz * c + uz * s;
      ux = ux * c - rx * s; uy = uy * c - ry * s; uz = uz * c - rz * s;
      rx = nrx; ry = nry; rz = nrz;
    }
    const lr = this._lr, lu = this._lu, lb = this._lb;
    lr[0] = rx; lr[1] = ry; lr[2] = rz;
    lu[0] = ux; lu[1] = uy; lu[2] = uz;
    lb[0] = -fx; lb[1] = -fy; lb[2] = -fz;
    m4.fromBasis(this.world, lr, lu, lb, eye);
  }

  // Vertical field of view (rad) for a view designed at 16:9 with `deg` vertical: narrower screens keep at least
  // `minH` degrees horizontally (so the car's flanks, the mirrors, the halo stay in frame on a phone held upright).
  _fov(deg, minH) {
    const v = deg * DEG, a = this.aspect || 16 / 9;
    if (2 * Math.atan(Math.tan(v / 2) * a) >= minH * DEG) return v;
    return Math.min(2 * Math.atan(Math.tan(minH * DEG / 2) / a), 100 * DEG);
  }

  // Target field of view (rad) of driving view `mode` at speed sp.
  _fovFor(mode, sp) {
    const fast = smoothstep(18, 100, sp);
    return mode === TCAM ? this._fov(this.rig.tcamFov + (this.rig.f1 ? 3 : 4) * fast, 84)
      : mode === COCKPIT ? this._fov(this.rig.cockpitFov + (this.rig.f1 ? 2 : 3) * fast, 76)
        : mode === WING ? this._fov(this.rig.wingcamFov + 4 * fast, 76)
          : (mode === CHASE ? 57 + 10 * fast : mode === BONNET ? 64 + 10 * fast : 70 + 12 * fast) * DEG;
  }

  // car: a cameraSubject() record { pos (model origin, world), quat, wheels, speed, yawRate, slip, vy, lateralG, rumble }
  update(dt, car) {
    this.t += dt;
    const f = quat.rotate(this._f, car.quat, FWD), u = quat.rotate(this._u, car.quat, UP), r = quat.rotate(this._r, car.quat, RIGHT);
    const p = car.pos;
    const rear = this.lookBack && !(this.orbit > 0);
    const fovT = this.orbit > 0 ? this._fov(38, 62) : this._fovFor(this._mode, car.speed);
    if (rear !== this._rear) { this._rear = rear; this.fresh = true; }
    this.fovY = this.fresh ? fovT : damp(this.fovY, fovT, 3, dt);
    const eye = this.eye;

    if (this.orbit > 0) {
      // Track the front quarter in the car's frame. A low, long-lens dolly keeps the car to
      // the right of the title menu, even when the straight runs in a different world direction.
      this.orbitAngle += dt * 0.093;
      const a = Math.cos(0.58 + this.orbitAngle) * 0.96;
      const d = this.orbit, along = Math.cos(a) * d;
      let left = Math.sin(a) * d;
      const extra = this.orbitClearance?.(car, f, r, along, left);
      if (extra) left = extra.left;
      const lift = extra?.lift || 0;
      this.orbitLift = this.fresh ? lift : damp(this.orbitLift, lift, lift > this.orbitLift ? 10 : 3, dt);
      eye[0] = p[0] + f[0] * along - r[0] * left;
      eye[2] = p[2] + f[2] * along - r[2] * left;
      eye[1] = p[1] + f[1] * along - r[1] * left + 1.06 + 0.55 * (1 - Math.cos(this.orbitAngle)) + this.orbitLift;
      if (this.ground) eye[1] = Math.max(eye[1], this.ground(eye[0], eye[2]) + 0.78);
      const dx = p[0] - eye[0], dz = p[2] - eye[2];
      const aspect = this.aspect || 16 / 9;
      const bias = (0.27 + 0.14 * left / d) * Math.min(2.1, aspect) * Math.tan(this.fovY / 2) * smoothstep(0.78, 1.65, aspect);
      this._look(eye, dx + dz * bias, p[1] + 0.75 - eye[1], dz - dx * bias, 0);
      this.fresh = false;
      return;
    }
    if (car.lemans && !rear) {
      this._lemans(dt, car, f, u, r);
      this.fresh = false;
      return;
    }
    this._lmActive = false; this._lmWant = null;
    this.lmEyeWeight = 0; this.lmInCabin = false;
    this._drive(dt, car, f, u, r, rear);
    this.fresh = false;
  }

  // The driving views (this._mode), written to this.eye and this.world. With this.fresh every spring settles on its
  // target first, so a call with dt = 0 gives exactly the view's first frame (the Le Mans hand-over aims at it).
  _drive(dt, car, f, u, r, rear) {
    const p = car.pos, sp = car.speed, mode = this._mode, eye = this.eye;
    const fast = smoothstep(18, 100, sp);
    const ch = this.anchors?.chase?.[1] ?? 0.7;
    if (mode === TCAM) this._tcam(dt, car, f, u, r, rear);
    else if (mode === COCKPIT) {
      if (rear) this._cockpitRear(dt, car, f, u, r);
      else if (this.rig.f1) this._f1Cockpit(dt, car, f, u, r);
      else this._cockpit(dt, car, f, u, r);
    }
    else if (mode === CHASE) {
      const bodyYaw = Math.atan2(-f[0], -f[2]);
      // road pitch from the wheel centres (front pair vs rear pair), so the body's own pitch shows on the car
      const W = car.wheels;
      let roadPitch = Math.asin(clamp(f[1], -1, 1));
      if (W) {
        const fx = (W[0].pos[0] + W[1].pos[0] - W[2].pos[0] - W[3].pos[0]) * 0.5, fy = (W[0].pos[1] + W[1].pos[1] - W[2].pos[1] - W[3].pos[1]) * 0.5;
        const fz = (W[0].pos[2] + W[1].pos[2] - W[2].pos[2] - W[3].pos[2]) * 0.5;
        roadPitch = Math.atan2(fy, Math.hypot(fx, fz));
      }
      const slipT = sp > 6 ? clamp(-(car.slip || 0), -0.5, 0.5) * 0.6 : 0;        // look a little into a slide
      const yawRate = car.yawRate || 0, hT = p[1] + ch;
      if (this.fresh) {
        settle(this.yaw, bodyYaw, yawRate); settle(this.slip, slipT); settle(this.pitch, roadPitch * 0.85);
        settle(this.height, hT, car.vy || 0);
      }
      track(this.yaw, bodyYaw, yawRate, 12, dt, true);
      track(this.slip, slipT, 0, 4, dt);
      track(this.pitch, roadPitch * 0.85, 0, 5, dt);
      track(this.height, hT, car.vy || 0, 9, dt);
      const yaw = this.yaw.x + this.slip.x, pitch = this.pitch.x;
      const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), spi = Math.sin(pitch);
      const dx = -sy * cp, dy = spi, dz = -cy * cp;
      // Keep the diffusers and contact patches visible as speed opens
      // the lens. Leave enough distance to see over the rear wing.
      const dist = 5.95 + 0.76 * fast, h = 1.59;
      const ax = p[0], ay = this.height.x, az = p[2];
      // Rear-view in chase mode mirrors ahead of the car looking back at the car and trailing pack
      const dir = rear ? -1 : 1;
      eye[0] = ax - dx * dist * dir; eye[1] = ay - dy * dist * dir + (h - 0.7); eye[2] = az - dz * dist * dir;
      if (this.ground) eye[1] = Math.max(eye[1], this.ground(eye[0], eye[2]) + 0.55);
      // A level chase horizon keeps the road's actual crossfall visible while cornering.
      this._look(eye, ax + dx * 12 * dir - eye[0], ay + dy * 12 * dir + 0.45 - eye[1], az + dz * 12 * dir - eye[2], 0);
    } else {
      // in-car / body-mounted views: bonnet, nose, wing — rear view reflects each view's mirrored longitudinal/height mount
      const D = this._dims || {};
      const a = !rear
        ? (mode === BONNET ? this.rig.bonnet : mode === WING ? this.rig.wingcam : [0, 0.5, -2.3])
        : (mode === BONNET ? [0, Math.max((this.rig.bonnet?.[1] ?? 0.96) + 0.16, (D.height || 1.15) + 0.04), -(this.rig.bonnet?.[2] ?? -1.23) * 0.85]
          : mode === WING ? [0, (this.rig.wingcam?.[1] ?? 0.6) + 0.32, -(this.rig.wingcam?.[2] ?? -2.2)]
            : [0, 0.58, (D.length || 4.8) * 0.52]);
      this._placeEye(p, a, f, u, r);
      const bodyPitch = Math.asin(clamp(f[1], -1, 1)), headRoll = this._headRoll(car, r);
      if (this.fresh) { settle(this.lookPitch, bodyPitch); settle(this.lookRoll, headRoll); }
      track(this.lookPitch, bodyPitch, 0, 12, dt);
      track(this.lookRoll, headRoll, 0, 10, dt);
      if (rear) this._aim(eye, f, Math.PI, -this.lookPitch.x - 0.06, -this.lookRoll.x);
      else this._aim(eye, f, 0, this.lookPitch.x + (mode === WING ? this.rig.wingcamPitch : -0.03), this.lookRoll.x);
    }
  }

  _placeEye(p, a, f, u, r) {
    for (let k = 0; k < 3; k++) this.eye[k] = p[k] + r[k] * a[0] + u[k] * a[1] - f[k] * a[2];
  }

  // Roll a head keeps: the road's steady bank in full, half of the chassis roll above it.
  _headRoll(car, r) {
    const bodyRoll = Math.atan2(r[1], Math.hypot(r[0], r[2]));
    let roadRoll = bodyRoll;
    if (car.wheels) {
      // Right minus left at both axles. Retain steady road bank and damp the chassis roll above it.
      const w = car.wheels, across = (k) => w[1].pos[k] + w[3].pos[k] - w[0].pos[k] - w[2].pos[k];
      roadRoll = Math.atan2(across(1), Math.hypot(across(0), across(2)));
    }
    return (roadRoll + bodyRoll) * 0.5;
  }

  // View along the body's heading turned by `yaw` (rad, + = left) and pitched by `pitch` (rad, + = up), rolled by `roll`.
  _aim(eye, f, yaw, pitch, roll) {
    const hl = Math.hypot(f[0], f[2]) || 1;
    let hx = f[0] / hl, hz = f[2] / hl;
    if (yaw) { const c = Math.cos(yaw), s = Math.sin(yaw), x = hx * c + hz * s; hz = hz * c - hx * s; hx = x; }
    const cp = Math.cos(pitch);
    this._look(eye, hx * cp, Math.sin(pitch), hz * cp, roll);
  }

  // T-cam (and its rear-facing twin). The pod is bolted to the car: the eye is rigid on the body. Attitude follows the
  // body through a quick spring (the car's own pitch and roll in full, so the car stays put in the frame; only the
  // chatter above a few hertz is taken out, which is what keeps the horizon steady over kerbs).
  _tcam(dt, car, f, u, r, rear) {
    const R = this.rig, eye = this.eye;
    this._placeEye(car.pos, R.tcam, f, u, r);
    const bodyPitch = Math.asin(clamp(f[1], -1, 1)), bodyRoll = Math.atan2(r[1], Math.hypot(r[0], r[2]));
    if (this.fresh) { settle(this.lookPitch, bodyPitch); settle(this.lookRoll, bodyRoll); }
    track(this.lookPitch, bodyPitch, 0, R.f1 ? 12 : 24, dt);
    track(this.lookRoll, bodyRoll, 0, R.f1 ? 10 : 20, dt);
    // vibration: the engine's buzz grows with revs, the road's with speed, kerbs add a rattle. A few hundredths of a
    // degree: enough to feel alive, never enough to blur the picture.
    const rumble = car.rumble || 0;
    if (R.f1) this.tcamRumble = this.fresh ? rumble : damp(this.tcamRumble, rumble, 14, dt);
    const t = this.t * (R.f1 ? 0.5 : 1), sp = car.speed;
    const amp = (0.012 + 0.03 * smoothstep(10, 90, sp) + 0.02 * (car.rpmN || 0) * smoothstep(1, 12, sp) + 0.2 * (R.f1 ? this.tcamRumble : rumble)) * DEG * (R.f1 ? 0.15 : 1);
    const n1 = Math.sin(t * 61.3) * 0.5 + Math.sin(t * 97.1 + 1.3) * 0.3 + Math.sin(t * 143.7 + 0.4) * 0.2;
    const n2 = Math.sin(t * 53.9 + 2.1) * 0.5 + Math.sin(t * 109.3) * 0.3 + Math.sin(t * 131.9 + 0.9) * 0.2;
    const pitch = this.lookPitch.x, roll = this.lookRoll.x;
    if (rear) this._aim(eye, f, Math.PI, -pitch - 0.17 + n1 * amp, -roll + n2 * amp * 0.6);
    else this._aim(eye, f, 0, pitch + R.tcamPitch + n1 * amp, roll + n2 * amp * 0.6);
  }

  _f1Cockpit(dt, car, f, u, r) {
    const bodyPitch = Math.asin(clamp(f[1], -1, 1)), bodyRoll = this._headRoll(car, r);
    const [yaw, pitch, roll] = car.headPose || F1_NEUTRAL_HEAD;
    // Use the rendered driver's pose at a reduced amplitude, with another spring to settle the eye line.
    if (this.fresh) {
      settle(this.lookPitch, bodyPitch); settle(this.lookRoll, bodyRoll);
      settle(this.headYaw, yaw * 0.24); settle(this.headPitch, pitch * 0.45); settle(this.headRoll, roll * 0.40);
    }
    track(this.lookPitch, bodyPitch, 0, 10, dt);
    track(this.lookRoll, bodyRoll, 0, 9, dt);
    track(this.headYaw, yaw * 0.24, 0, 8, dt);
    track(this.headPitch, pitch * 0.45, 0, 9, dt);
    track(this.headRoll, roll * 0.40, 0, 9, dt);
    this._placeEye(car.pos, this.rig.cockpit, f, u, r);
    this._aim(this.eye, f, this.headYaw.x, this.lookPitch.x + this.rig.cockpitPitch + this.headPitch.x, this.lookRoll.x + this.headRoll.x);
  }

  // Cockpit: the driver's eyes. Loads move the head (a few centimetres against the belts and the headrest), the gaze
  // leads into the corner, and the neck smooths what the tub does over kerbs.
  _cockpit(dt, car, f, u, r) {
    const R = this.rig, a = R.cockpit, p = car.pos, eye = this.eye, sp = car.speed;
    // longitudinal acceleration from the (smooth) speed itself; lateral from speed x yaw rate
    const vf = car.forwardSpeed ?? sp;
    if (this.fresh) settle(this.accel, vf);
    track(this.accel, vf, 0, 9, dt);
    const ax = clamp(this.accel.v / G, -6, 3), ay = clamp(car.lateralG || 0, -6, 6);          // g: + forward, + turning left
    const moving = smoothstep(2, 14, sp);
    // head thrown forward under braking, back under power; to the outside of the corner
    const hzT = clamp(-ax * 0.0075, -0.012, 0.04), hxT = clamp(ay * 0.0085, -0.034, 0.034);
    const yawT = clamp((car.yawRate || 0) * 0.3, -0.21, 0.21) * moving;                        // look into the corner
    const pitT = clamp(ax * 0.0045, -0.024, 0.008), rolT = clamp(-ay * 0.006, -0.026, 0.026);      // roll: + = right side up
    const bodyPitch = Math.asin(clamp(f[1], -1, 1)), headRoll = this._headRoll(car, r);
    if (this.fresh) {
      settle(this.headX, hxT); settle(this.headZ, hzT); settle(this.headYaw, yawT); settle(this.headPitch, pitT); settle(this.headRoll, rolT);
      settle(this.lookPitch, bodyPitch); settle(this.lookRoll, headRoll);
    }
    track(this.headX, hxT, 0, 7, dt); track(this.headZ, hzT, 0, 7, dt);
    track(this.headYaw, yawT, 0, 5, dt); track(this.headPitch, pitT, 0, 6, dt); track(this.headRoll, rolT, 0, 6, dt);
    track(this.lookPitch, bodyPitch, 0, 12, dt);
    track(this.lookRoll, headRoll, 0, 10, dt);
    // a little of the kerb comes through the seat
    const shake = (car.rumble || 0) * 0.0022, t = this.t;
    const x = a[0] + this.headX.x, y = a[1] + shake * (Math.sin(t * 71.3) * 0.6 + Math.sin(t * 113.9 + 0.7) * 0.4), z = a[2] - this.headZ.x;
    eye[0] = p[0] + r[0] * x + u[0] * y - f[0] * z;
    eye[1] = p[1] + r[1] * x + u[1] * y - f[1] * z;
    eye[2] = p[2] + r[2] * x + u[2] * y - f[2] * z;
    this._aim(eye, f, this.headYaw.x, this.lookPitch.x + R.cockpitPitch + this.headPitch.x, this.lookRoll.x + this.headRoll.x);
  }

  // Cockpit rear-view: reflects the cockpit's rear-view mirror camera position (just above the closed-cockpit
  // roof/bulkhead on LMH or headrest on F1 so the rear bulkhead never blocks the mirror view) using the cockpit lens.
  _cockpitRear(dt, car, f, u, r) {
    const R = this.rig, a = R.cockpit, p = car.pos, eye = this.eye;
    const rearMount = R.f1
      ? [0, R.tcam[1] - 0.06, a[2] - 0.04]
      : [a[0] * 0.35, Math.max(a[1] + 0.38, R.tcam[1] - 0.04), 0.16];
    this._placeEye(p, rearMount, f, u, r);
    const bodyPitch = Math.asin(clamp(f[1], -1, 1)), headRoll = this._headRoll(car, r);
    if (this.fresh) { settle(this.lookPitch, bodyPitch); settle(this.lookRoll, headRoll); }
    track(this.lookPitch, bodyPitch, 0, 12, dt);
    track(this.lookRoll, headRoll, 0, 10, dt);
    this._aim(eye, f, Math.PI, -this.lookPitch.x - 0.08, -this.lookRoll.x);
  }

  // Le Mans start camera, no cuts from the overview to the driving camera:
  //  - before the lights go out, the whole circuit from high above, descending (quickly at first, slowing as it nears)
  //    into the player's view of the driver, there 0.3 s before the green (lm.map: the circuit's centre and radius);
  //  - Chase (an orbit about the driver, then the car's flank) or Eye (the driver's visor); C glides between them; the
  //    mouse turns either directly (no smoothing on the look, only on the point followed);
  //  - the hand-over into the driving camera: Eye goes to the cockpit (never out to the chase), Chase to the player's own
  //    view, over the car rather than through it; a cockpit from Chase comes in at the open door (the end of 'enter')
  //    and through the doorway before it shuts early in 'fire'. Each ends on the driving camera's first frame exactly.
  // Also sets lmEyeWeight (1: the camera is in the driver's head, hide it) and lmInCabin (the eye is inside the car).
  _lemans(dt, car, f, u, r) {
    const lm = car.lemans, st = lm.stage, t = lm.t || 0, R = this.rig;
    const dp = lm.driverPos, cp = car.pos, eye = this.eye;
    const s = this._lm || (this._lm = {
      ep: [0, 0, 0], pivOff: [0, 0, 0], pivPrev: [0, 0, 0], hasPrev: false,
      chase: { p: [0, 0, 0], yaw: 0, pitch: 0, fov: 0, roll: 0 },
      eyeV: { p: [0, 0, 0], yaw: 0, pitch: 0, fov: 0, roll: 0 },
      doorV: { p: [0, 0, 0], yaw: 0, pitch: 0, fov: 58 * DEG, roll: 0 },
      endV: { p: [0, 0, 0], yaw: 0, pitch: 0, fov: 0, roll: 0 },
      v: { p: [0, 0, 0], yaw: 0, pitch: 0, fov: 0, roll: 0 },
      cEye: [0, 0, 0], mp: [0, 0, 0], sm: [0, 0, 0], em: [0, 0, 0],
      rtA: [0, 0, 0], rtB: [0, 0, 0], rtC: [0, 0, 0],
    });
    let ep = lm.eyePos;
    if (!ep) { ep = s.ep; ep[0] = dp[0]; ep[1] = dp[1] + 1.56; ep[2] = dp[2]; }
    const hf = lm.headFwd || f, hu = lm.headUp || UP;
    const snap = this.fresh || !this._lmActive;
    const onFoot = st === 'wait' || st === 'dsq' || st === 'react' || st === 'run';
    const toW = (mx, my, mz, o) => {
      o[0] = cp[0] + r[0] * mx + u[0] * my - f[0] * mz;
      o[1] = cp[1] + r[1] * mx + u[1] * my - f[1] * mz;
      o[2] = cp[2] + r[2] * mx + u[2] * my - f[2] * mz;
      return o;
    };
    const toM = (x, y, z, o) => {
      x -= cp[0]; y -= cp[1]; z -= cp[2];
      o[0] = x * r[0] + y * r[1] + z * r[2];
      o[1] = x * u[0] + y * u[1] + z * u[2];
      o[2] = -(x * f[0] + y * f[1] + z * f[2]);
      return o;
    };

    // The driving camera this start hands over to: the cockpit from the Eye view (the player's own choice comes back if
    // they toggle back to Chase before the end), else the player's own.
    if (this.lemansView === 'eye' && this.available(COCKPIT)) {
      if (this._mode !== COCKPIT) { this._lmWant = this._want; this._mode = this._want = COCKPIT; }
    } else if (this._lmWant != null) {
      this._want = this._lmWant; this._lmWant = null;
      this._mode = this.available(this._want) ? this._want : CHASE;
    }
    const tgt = this._mode, toCockpit = tgt === COCKPIT && !!R.cockpit;

    // ---- Chase: an orbit about the driver (the car's flank once climbing in), turned by the mouse directly
    const flankYaw = Math.atan2(-r[0], -r[2]);           // facing the left door from outside
    const baseT = onFoot && lm.yaw != null ? lm.yaw : flankYaw;
    this._lmBase = snap || this._lmBase == null ? baseT : this._lmBase + wrapAngle(baseT - this._lmBase) * (1 - Math.exp(-9 * dt));
    const baseYaw = this._lmBase;
    const wF = st === 'enter' ? smoothstep(0, 0.2, t) : st === 'fire' || st === 'away' ? 1 : 0;
    const onCar = st === 'enter' || st === 'fire' || st === 'away';
    const gx = onCar ? cp[0] + r[0] * ARRIVAL.x - f[0] * ARRIVAL.z : dp[0], gy = onCar ? cp[1] : dp[1];
    const gz = onCar ? cp[2] + r[2] * ARRIVAL.x - f[2] * ARRIVAL.z : dp[2];
    let pvX = lerp(gx, cp[0] - r[0] * 0.55, wF), pvY = lerp(gy + 1.24, cp[1] + 0.92, wF), pvZ = lerp(gz, cp[2] - r[2] * 0.55, wF);
    const po = s.pivOff, pp = s.pivPrev;
    if (snap || !s.hasPrev) po.fill(0);
    else if (onCar !== this._lmOnCar) { po[0] += pp[0] - pvX; po[1] += pp[1] - pvY; po[2] += pp[2] - pvZ; }
    pp[0] = pvX; pp[1] = pvY; pp[2] = pvZ; s.hasPrev = true; this._lmOnCar = onCar;
    const pk = Math.exp(-dt / 0.12);
    po[0] *= pk; po[1] *= pk; po[2] *= pk;
    pvX += po[0]; pvY += po[1]; pvZ += po[2];
    const orbitYaw = baseYaw + this.panYaw;
    const orbitPitch = clamp(0.16 - this.panPitch, -0.35, 0.72);
    const cpi = Math.cos(orbitPitch);
    const lookX = -Math.sin(orbitYaw) * cpi, lookY = -Math.sin(orbitPitch), lookZ = -Math.cos(orbitYaw) * cpi;
    // spring arm: pulled in (at once) to stay out of the car's body, let out again gently
    const want = lerp(2.55, 2.85, wF), mp = s.mp;
    const outside = (d) => { toM(pvX - lookX * d, pvY - lookY * d, pvZ - lookZ * d, mp); return !inCarBox(mp[0], mp[1], mp[2], 0.03); };
    let arm = want;
    if (!outside(want)) {
      let lo = 0.3, hi = want;
      for (let i = 0; i < 8; i++) { const m = (lo + hi) / 2; if (outside(m)) lo = m; else hi = m; }
      arm = lo;
    }
    this._lmArm = snap || arm < (this._lmArm ?? arm) ? arm : damp(this._lmArm, arm, 3, dt);
    const chase = s.chase;
    chase.p[0] = pvX - lookX * this._lmArm; chase.p[1] = pvY - lookY * this._lmArm; chase.p[2] = pvZ - lookZ * this._lmArm;
    chase.yaw = orbitYaw; chase.pitch = -orbitPitch; chase.fov = 58 * DEG; chase.roll = 0;

    // ---- Eye: in the driver's visor; the head's own heading smoothed (the stride's bob), the mouse added directly
    const hYaw = Math.atan2(-hf[0], -hf[2]), hPitch = Math.asin(clamp(hf[1], -0.98, 0.98));
    this._lmHYaw = snap || this._lmHYaw == null ? hYaw : this._lmHYaw + wrapAngle(hYaw - this._lmHYaw) * (1 - Math.exp(-12 * dt));
    this._lmHPitch = snap || this._lmHPitch == null ? hPitch : damp(this._lmHPitch, hPitch, 12, dt);
    const headRightY = hf[2] * hu[0] - hf[0] * hu[2];
    const helmRoll = clamp(Math.atan2(headRightY, Math.max(0.25, hu[1])) * 0.30, -0.20, 0.20);
    const cockpitFov = this._fov(R.cockpitFov, 76);
    const eyeV = s.eyeV;
    eyeV.p[0] = ep[0]; eyeV.p[1] = ep[1]; eyeV.p[2] = ep[2];
    eyeV.yaw = this._lmHYaw + this.panYaw; eyeV.pitch = clamp(this._lmHPitch + this.panPitch, -1.1, 1.1);
    eyeV.fov = cockpitFov; eyeV.roll = helmRoll;

    // ---- The hand-over: Chase into a cockpit comes up to the open door while the driver climbs in ...
    const cockpitEye = R.cockpit ? toW(R.cockpit[0], R.cockpit[1], R.cockpit[2], s.cEye) : null;
    const doorView = cockpitEye ? s.doorV : null;
    if (doorView) {
      toW(-1.22, 0.92, R.cockpit[2] + 0.15, doorView.p);
      setAngles(doorView, cockpitEye[0] - doorView.p[0], cockpitEye[1] - 0.08 - doorView.p[1], cockpitEye[2] - doorView.p[2]);
    }
    if (toCockpit && st === 'enter') {
      const a = smoothstep(0.55, 1, t);
      blendView(chase, chase, doorView, a, this._route(chase.p, doorView.p, a, toM, toW, 0, s));
    }
    // ... and on into the driver's eyes (Eye: from the visor to the cockpit camera) or over the car to the chosen view
    if (st === 'fire') {
      const fresh = this.fresh;
      this.fresh = true;
      this._drive(0, car, f, u, r, false);          // the driving camera's first frame (its springs settled on it)
      this.fresh = fresh;
      const m = this.world, end = s.endV;
      end.p[0] = eye[0]; end.p[1] = eye[1]; end.p[2] = eye[2];
      setAngles(end, -m[8], -m[9], -m[10]);
      end.fov = this._fovFor(tgt, car.speed);
      const fl = Math.hypot(m[8], m[10]) || 1, rx = m[10] / fl, rz = -m[8] / fl;
      const ux = rz * m[9], uy = rx * m[10] - rz * m[8], uz = -rx * m[9];
      end.roll = Math.atan2(m[0] * ux + m[1] * uy + m[2] * uz, m[0] * rx + m[2] * rz);
      if (toCockpit) {
        const a = smoothstep(0, 0.7, t);
        blendView(chase, doorView, end, a, lerp3(s.rtA, doorView.p, end.p, a));
      } else {
        const a = smoothstep(0.1, 0.9, t);
        const Em = toM(end.p[0], end.p[1], end.p[2], s.em);
        const off = !inCarBox(Em[0], Em[1], Em[2], 0.02) ? null : tgt === TCAM ? [0, 0.45, 0.8] : tgt === BONNET ? [0, 0.5, -0.4] : [0, 0.2, -0.9];
        let P;
        if (off) {
          const A = toW(Em[0] + off[0], Em[1] + off[1], Em[2] + off[2], s.rtB);
          const R0 = this._route(chase.p, A, a, toM, toW, 0.3, s);
          P = lerp3(s.rtC, lerp3(s.rtA, R0, A, a), lerp3(s.mp, A, end.p, a), a);
        } else P = this._route(chase.p, end.p, a, toM, toW, 0.3, s);
        blendView(chase, chase, end, a, P);
      }
      const a = smoothstep(0.15, 0.85, t);
      blendView(eyeV, eyeV, end, a, toCockpit ? lerp3(s.rtA, eyeV.p, end.p, a) : this._route(eyeV.p, end.p, a, toM, toW, 0.3, s));
      if (t > 0.45) { this.panYaw = damp(this.panYaw, 0, 5, dt); this.panPitch = damp(this.panPitch, 0, 5, dt); }
    }

    // ---- Chase <-> Eye (C): a short glide, never a cut
    const viewT = this.lemansView === 'eye' ? 1 : 0;
    this._lmView = snap || this._lmView == null ? viewT : viewT > this._lmView ? Math.min(viewT, this._lmView + dt / 0.35) : Math.max(viewT, this._lmView - dt / 0.35);
    const wv = smoothstep(0, 1, this._lmView);
    const v = s.v;
    blendView(v, chase, eyeV, wv, lerp3(v.p, chase.p, eyeV.p, wv));
    let tx = v.p[0], ty = v.p[1], tz = v.p[2];
    const cpv = Math.cos(v.pitch);
    let ax = tx - Math.sin(v.yaw) * cpv * 10, ay = ty + Math.sin(v.pitch) * 10, az = tz - Math.cos(v.yaw) * cpv * 10;
    let fov = v.fov, roll = v.roll, ovG = 0;

    // ---- Before the start: the whole circuit from above, descending into the view above by 0.3 s before the green
    const M = lm.map;
    if (lm.toGreen != null && onFoot && M && M.radius > 0) {
      const e = smoothstep(4.2, 0.3, lm.toGreen);
      if (e < 1) {
        const ovFov = 50 * DEG, half = Math.min(ovFov / 2, Math.atan(Math.tan(ovFov / 2) * (this.aspect || 16 / 9)));
        const H = M.radius * 1.12 / Math.tan(half), tilt = Math.tan(10 * DEG);
        const hx = -Math.sin(orbitYaw), hz = -Math.cos(orbitYaw);
        const sx = M.cx - hx * H * tilt, sy = M.cy + H, sz = M.cz - hz * H * tilt;
        const D = Math.hypot(sx - tx, sy - ty, sz - tz), lam = Math.log(1 + D / 0.8);
        ovG = D > 1e-3 ? (Math.exp(lam * (1 - e)) - 1) / (Math.exp(lam) - 1) : 0;
        tx = lerp(tx, sx, ovG); ty = lerp(ty, sy, ovG); tz = lerp(tz, sz, ovG);
        ax = lerp(ax, M.cx, ovG); ay = lerp(ay, M.cy, ovG); az = lerp(az, M.cz, ovG);
        fov = lerp(fov, ovFov, ovG); roll *= 1 - ovG;
      }
    }

    toM(tx, ty, tz, mp);
    this.lmInCabin = inCabin(mp);
    if (this.ground && !this.lmInCabin && (wv < 0.5 || ovG > 0)) ty = Math.max(ty, this.ground(tx, tz) + 0.55);
    eye[0] = tx; eye[1] = ty; eye[2] = tz;
    let dHead = Math.hypot(tx - ep[0], ty - ep[1], tz - ep[2]);
    if (cockpitEye && (st === 'enter' || st === 'fire')) dHead = Math.min(dHead, Math.hypot(tx - cockpitEye[0], ty - cockpitEye[1], tz - cockpitEye[2]));
    this.lmEyeWeight = smoothstep(0.36, 0.18, dHead);
    this.fovY = fov;
    this._lmActive = true;
    this._look(eye, ax - tx, ay - ty, az - tz, roll);
  }

  // A path from world point S to E at a (0..1), lifted over the car's body wherever the straight line would pass
  // through it (and by at least minLift at the middle): a sine bump, so it leaves S and lands on E along the line.
  _route(S, E, a, toM, toW, minLift, s) {
    const Sm = toM(S[0], S[1], S[2], s.sm), Em = toM(E[0], E[1], E[2], s.mp);
    let lift = minLift;
    for (let i = 1; i < 32; i++) {
      const k = i / 32, px = lerp(Sm[0], Em[0], k), py = lerp(Sm[1], Em[1], k), pz = lerp(Sm[2], Em[2], k);
      if (inCarBox(px, py, pz, 0.12)) lift = Math.max(lift, (ROOF + 0.12 - py) / Math.sin(Math.PI * k));
    }
    lift = Math.min(lift, 4);
    const y = lerp(Sm[1], Em[1], a) + lift * Math.sin(Math.PI * a);
    return toW(lerp(Sm[0], Em[0], a), y, lerp(Sm[2], Em[2], a), s.rtA);
  }

  // Screen position of a world point as this camera last drew it: out = [x, y] in 0..1 of the viewport (y down);
  // returns the distance along the view axis (<= 0: behind the eye).
  project(wx, wy, wz, out) {
    const m = this.world, e = this.eye, dx = wx - e[0], dy = wy - e[1], dz = wz - e[2];
    const d = -(dx * m[8] + dy * m[9] + dz * m[10]);
    if (d > 1e-3) {
      const t = Math.tan(this.fovY / 2);
      out[0] = 0.5 + 0.5 * (dx * m[0] + dy * m[1] + dz * m[2]) / (d * t * (this.aspect || 1));
      out[1] = 0.5 - 0.5 * (dx * m[4] + dy * m[5] + dz * m[6]) / (d * t);
    }
    return d;
  }
}

export { CAMERA_MODES, cameraSubject, CarCamera };
