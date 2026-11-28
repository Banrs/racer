// Cameras: chase, bonnet, nose and wing views, the two onboards (T-cam and cockpit), and a slow orbit for the
// title screen.
//
// Smoothness rules (tools/camtest.mjs measures them at 60 Hz, 144 Hz and an uneven frame time):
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
import { m4, v3, quat, clamp, damp, wrapAngle, smoothstep, DEG } from '../core/math.js';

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
  const cockpit = A.cockpit || (f1 ? [0, h * 0.72, -wb * 0.10] : null);
  return {
    f1, cycle: f1 ? F1_CYCLE : LMH_CYCLE,
    tcam: f1 ? [0, tcam[1], tcam[2]] : tcam,
    tcamPitch: A.tcamPitch ?? (f1 ? -0.08 : -0.10), tcamFov: A.tcamFov ?? (f1 ? 67 : 62),
    cockpit, cockpitPitch: A.cockpitPitch ?? (f1 ? -0.13 : -0.05),
    cockpitFov: A.cockpitFov ?? (f1 ? 78 : 56),
    bonnet: A.bonnet || null,
    wingcam: A.wingcam || [0, h * 0.50, -Math.max(wb * 0.70, (D.length || 0) * 0.46)],
    wingcamPitch: A.wingcamPitch ?? -0.04, wingcamFov: A.wingcamFov ?? 90,
  };
}

function modeAvailable(rig, m) {
  return rig.cycle.includes(m) && (m !== BONNET || !!rig.bonnet) && (m !== COCKPIT || !!rig.cockpit);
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
    this.orbit = 0;                 // > 0: orbit the car at this distance instead of following (title, results)
    this.orbitAngle = 0;
    this.ground = null;             // (x, z) => terrain height, keeps the camera above the land
  }
  // A view the car model cannot offer (no eye point for it) falls back to the chase camera; the chosen view comes back
  // when the camera moves to a car that has it (setModel).
  available(m) { return modeAvailable(this.rig, m); }
  get mode() { return this._mode; }
  set mode(m) { this._want = m | 0; this._mode = this.available(this._want) ? this._want : CHASE; }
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
  reset() { this.fresh = true; }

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
    m4.fromBasis(this.world, [rx, ry, rz], [ux, uy, uz], [-fx, -fy, -fz], eye);
  }

  // Vertical field of view (rad) for a view designed at 16:9 with `deg` vertical: narrower screens keep at least
  // `minH` degrees horizontally (so the car's flanks, the mirrors, the halo stay in frame on a phone held upright).
  _fov(deg, minH) {
    const v = deg * DEG, a = this.aspect || 16 / 9;
    if (2 * Math.atan(Math.tan(v / 2) * a) >= minH * DEG) return v;
    return Math.min(2 * Math.atan(Math.tan(minH * DEG / 2) / a), 100 * DEG);
  }

  // car: a cameraSubject() record { pos (model origin, world), quat, wheels, speed, yawRate, slip, vy, lateralG, rumble }
  update(dt, car) {
    this.t += dt;
    const f = quat.rotate(this._f, car.quat, FWD), u = quat.rotate(this._u, car.quat, UP), r = quat.rotate(this._r, car.quat, RIGHT);
    const p = car.pos, sp = car.speed, mode = this._mode;
    const fast = smoothstep(18, 100, sp);          // 100 m/s = 360 km/h, about the car's top speed
    const rear = this.lookBack && !(this.orbit > 0);
    const fovT = rear || mode === TCAM ? this._fov(this.rig.tcamFov + (this.rig.f1 ? 3 : 4) * fast, 84)
      : mode === COCKPIT ? this._fov(this.rig.cockpitFov + (this.rig.f1 ? 2 : 3) * fast, 76)
        : mode === WING ? this._fov(this.rig.wingcamFov + 4 * fast, 76)
          : (mode === CHASE ? 60 + 12 * fast : mode === BONNET ? 64 + 10 * fast : 70 + 12 * fast) * DEG;
    if (rear !== this._rear) { this._rear = rear; this.fresh = true; }
    this.fovY = this.fresh ? fovT : damp(this.fovY, fovT, 3, dt);
    const eye = this.eye;

    if (this.orbit > 0) {
      this.orbitAngle += dt * 0.11;
      const a = this.orbitAngle, d = this.orbit;
      eye[0] = p[0] + Math.cos(a) * d; eye[2] = p[2] + Math.sin(a) * d; eye[1] = p[1] + 1.1 + d * 0.16;
      if (this.ground) eye[1] = Math.max(eye[1], this.ground(eye[0], eye[2]) + 0.9);
      this._look(eye, p[0] - eye[0], p[1] + 0.7 - eye[1], p[2] - eye[2], 0);
      this.fresh = false;
      return;
    }
    const ch = this.anchors?.chase?.[1] ?? 0.7;
    if (rear || mode === TCAM) this._tcam(dt, car, f, u, r, rear);
    else if (mode === COCKPIT) {
      if (this.rig.f1) this._f1Cockpit(dt, car, f, u, r);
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
      const dist = 6.3 + 1.3 * fast, h = 1.62;
      const ax = p[0], ay = this.height.x, az = p[2];
      eye[0] = ax - dx * dist; eye[1] = ay - dy * dist + (h - 0.7); eye[2] = az - dz * dist;
      if (this.ground) eye[1] = Math.max(eye[1], this.ground(eye[0], eye[2]) + 0.55);
      // A level chase horizon keeps the road's actual crossfall visible while cornering.
      this._look(eye, ax + dx * 12 - eye[0], ay + dy * 12 + 0.45 - eye[1], az + dz * 12 - eye[2], 0);
    } else {
      // in-car views: the eye is fixed to the body; the view direction follows the body with its quick pitch and roll
      // smoothed (a head on a neck, not a camera bolted to the tub), so kerbs and gear-shift pitch do not shake the horizon
      const a = mode === BONNET ? this.rig.bonnet : mode === WING ? this.rig.wingcam : [0, 0.5, -2.3];
      this._placeEye(p, a, f, u, r);
      const bodyPitch = Math.asin(clamp(f[1], -1, 1)), headRoll = this._headRoll(car, r);
      if (this.fresh) { settle(this.lookPitch, bodyPitch); settle(this.lookRoll, headRoll); }
      track(this.lookPitch, bodyPitch, 0, 12, dt);
      track(this.lookRoll, headRoll, 0, 10, dt);
      this._aim(eye, f, 0, this.lookPitch.x + (mode === WING ? this.rig.wingcamPitch : -0.03), this.lookRoll.x);
    }
    this.fresh = false;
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
