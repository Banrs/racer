// The garage's camera: it circles the car at arm's length of the player's hand. A turn, a tilt and a distance, each eased
// toward what was asked for and carried on a little after a flick. Left alone it circles slowly by itself.
// The page's panels cover part of the screen; `frame` names the part left free (shares of the width and height), and the
// car stands in the middle of that and fills it. Lens and distance follow from the screen and the longest car alone: from
// every side, and from car to car, the picture is drawn to one scale, and only the zoom changes it.
import { m4, clamp, damp, DEG } from '../core/math.js';

const TILT = [1.5 * DEG, 46 * DEG], ZOOM = [0.5, 1.12];       // (zoom: 1 = the whole car in the free part of the screen)
const AIM = 0.52;                                             // height the camera looks at (m)
const START = { turn: 0.62, tilt: 9 * DEG };                  // a front quarter, about eye height of someone crouching
const IDLE = 5, DRIFT = 0.075;                                // seconds untouched before it circles, and how fast (rad/s)

class StudioCamera {
  constructor(maxReach) {
    this.maxReach = maxReach;                                 // how far from the middle the room lets it go (m)
    this.world = m4.create(); this.fovY = 30 * DEG; this.eye = [0, 0, 0];
    this.frame = { left: 0, right: 1, top: 0, bottom: 1 }; this.shown = null;       // (the part wanted, and the one it is gliding to)
    this.reset();
  }
  reset() {
    this.turn = this.wantTurn = START.turn; this.tilt = this.wantTilt = START.tilt; this.zoom = this.wantZoom = 1;
    this.spin = 0; this.idle = IDLE; this.held = false; this.fresh = true;
  }
  // dx, dy: how far a drag moved (shares of the screen's height)
  drag(dx, dy, dt = 1 / 60) {
    this.idle = 0; this.held = true;
    this.wantTurn -= dx * 3.4; this.wantTilt = clamp(this.wantTilt + dy * 1.9, ...TILT);
    this.spin = clamp(-dx * 3.4 / Math.max(dt, 1 / 240), -6, 6);
  }
  release() { this.held = false; }
  // rates: turn and tilt -1 .. 1, zoom -1 (closer) .. 1, held keys or sticks for dt seconds
  steer(turn, tilt, zoom, dt) {
    if (!turn && !tilt && !zoom) return;
    this.idle = 0; this.spin = 0;
    this.wantTurn += turn * 1.9 * dt; this.wantTilt = clamp(this.wantTilt + tilt * 0.9 * dt, ...TILT);
    this.zoomBy(Math.exp(zoom * 0.9 * dt));
  }
  zoomBy(k) { this.idle = 0; this.wantZoom = clamp(this.wantZoom * k, ...ZOOM); }

  // dims: the longest and widest car's to be shown; aspect: the picture's. still: no movement of its own (reduced motion)
  update(dt, dims, aspect, still = false) {
    this.idle += dt;
    if (!this.held && this.spin) { this.wantTurn += this.spin * dt; this.spin *= Math.exp(-dt * 3.2); if (Math.abs(this.spin) < 0.01) this.spin = 0; }
    if (this.idle > IDLE && !still) this.wantTurn += DRIFT * dt * clamp((this.idle - IDLE) / 1.5, 0, 1);
    const ease = (now, want, rate) => (this.fresh ? want : damp(now, want, rate, dt));
    this.turn = ease(this.turn, this.wantTurn, 14); this.tilt = ease(this.tilt, this.wantTilt, 14); this.zoom = ease(this.zoom, this.wantZoom, 9);
    const part = this.shown ??= { ...this.frame };
    for (const k in part) part[k] = ease(part[k], this.frame[k], 5);
    this.fresh = false;
    const F = part, w = Math.max(0.2, F.right - F.left), h = Math.max(0.2, F.bottom - F.top);
    // The car side on fills the free part's width, and nose on, where its near end comes closest, its height; seen from as high
    // as the camera goes, that end is still in the picture. The lens has 30 degrees, opened where the room is too small to step
    // back far enough for that.
    const len = dims.length || 5, half = 0.5 * len + 0.25, near = 0.5 * (dims.width || 2), tall = 0.5 * (dims.height || 1.2) + 0.12, reach = this.maxReach, room = reach / ZOOM[1];
    // (each: how much closer that part stands, how far it reaches from the middle, and the share of the picture it has, all as heights)
    const needs = [[near, half / aspect, w], [half, tall, h], [half * Math.cos(TILT[1]), half * Math.sin(TILT[1]) + AIM, 2 - F.top - F.bottom]];
    const ty = Math.max(Math.tan(15 * DEG), ...needs.map(([closer, size, share]) => size / (share * (room - closer)))), wide = ty * aspect;
    const dist = clamp(Math.max(...needs.map(([closer, size, share]) => closer + size / (share * ty))) * this.zoom, 0.5 * len + 0.55, reach);
    this.fovY = 2 * Math.atan(ty);
    const ct = Math.cos(this.tilt), away = [Math.sin(this.turn) * ct, Math.sin(this.tilt), -Math.cos(this.turn) * ct];
    const eye = this.eye;
    for (let k = 0; k < 3; k++) eye[k] = away[k] * dist;
    eye[1] = Math.max(0.22, eye[1] + AIM);
    // toward the car, then turned so that it stands in the middle of the free part
    let f = [-eye[0], AIM - eye[1], -eye[2]];
    const l = Math.hypot(...f); f = f.map((x) => x / l);
    const flat = Math.hypot(f[0], f[2]), right = [-f[2] / flat, 0, f[0] / flat], up = [-right[2] * f[1], right[2] * f[0] - right[0] * f[2], right[0] * f[1]];
    const x = (F.left + F.right - 1) * wide, y = (1 - F.top - F.bottom) * ty;
    f = f.map((v, k) => v - right[k] * x - up[k] * y);
    const m = Math.hypot(...f); f = f.map((v) => v / m);
    const g = Math.hypot(f[0], f[2]), r2 = [-f[2] / g, 0, f[0] / g], u2 = [-r2[2] * f[1], r2[2] * f[0] - r2[0] * f[2], r2[0] * f[1]];
    m4.fromBasis(this.world, r2, u2, f.map((v) => -v), eye);
  }
}

export { StudioCamera, TILT, ZOOM };
