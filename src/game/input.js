// Player input: keyboard and gamepad merged into one driving state, plus edge-triggered actions.
//   Keyboard  arrows / WASD steer, throttle, brake · Space also brakes · H handbrake · Shift hybrid boost · E / X shift up · Q / Z shift down
//             C camera · R respawn · Esc / P pause · Enter skip · F8 connection read-out (network races)
//   Gamepad   left stick steer · RT throttle · LT brake · A boost · B / RB shift up · X / LB shift down · Y camera
//             Back respawn · Start pause
import { clamp } from '../core/math.js';

// Digital keys -> analogue steer / throttle / brake. Pure (no DOM); keys: { left, right, up, down } booleans;
// speed in m/s.
//
// A key is on or off; the shaping only decides how the car gets from one to the other, and it is kept simple and
// predictable, like a well-behaved racing-game keyboard filter:
//  steering  held: builds at a speed-sensitive rate (slower at speed, where the steering help already scales full lock
//            to the grip available), starting gently over the first ~0.2 s so a short tap is a small nudge. Released:
//            eases back to centre with a time constant (an exponential return: no snap as it reaches the centre, and
//            a series of taps settles at a level instead of winding up). Opposite key: unwinds quickly to the
//            centre, then builds the other way from a soft start. The car adds the driver's hands on top
//            (params.steerRate, steerTau).
//  pedals    a linear two-stage low-pass of the key: S-shaped build-up and release, duty D gives a mean of D
const KEY_TAU = {
  steerRateLow: 3.2, steerRateHigh: 2.0, // build-up rate (per second) below 60 km/h / from 250 km/h
  steerSoft: 0.6, steerSoftT: 0.2,       // a press starts at steerSoft x the rate and reaches the full rate after steerSoftT s
  steerReturnLow: 0.12, steerReturnHigh: 0.2, // released: time constant (s) back to centre, below 60 km/h / from 250 km/h
  steerReverse: 6,                       // opposite key while steered: unwind rate (per second)
  throttle: 0.075,                       // per stage: ~0.3 s to full, the same to closed
  brake: 0.055,                          // per stage: ~0.21 s to full (an emergency stop), the same to off
};
// Per driving-aids steering level (KeyShaper.level = assists.steerHelp, 0..2): Off keeps the slow, speed-sensitive ramp
// above (a key is a full-lock request on the raw car). Medium and Full scale the request to the grip on the car side
// (src/sim/aids.js), so their ramps are fast with a soft start: the car starts turning within ~0.1 s, a tap stays small.
// Full is progressive (steerSoftPow): a press from the centre starts gently (a 100 ms tap stays a small correction, under
// 0.8 g of the ~4.5 g a held key asks at 250 km/h) and then builds fast (8-10 per second), so a held key has the car
// at half its cornering g within ~0.2 s at any speed: a decisive turn-in. A press that adds to steering already wound
// on that way is a correction and builds over a longer soft start (steerSoftRef / steerSoftTRef), the build eases off
// toward full lock (steerTaper), and a release eases back slowly for its first 0.15 s (steerHoldK), so the gaps between
// taps lose little: tapping holds an arc, and a key held through a long corner never winds on in jumps.
// Three things make Full answer at once without making it twitchy:
//  steerKick     a press from the centre puts this much on in its first frame (4 % of the grip, a nudge of about
//                0.2 g): the car is seen to answer the frame the key goes down, where the soft start alone took 60-70
//                ms to reach that. The soft start is lower by as much, so a 100 ms tap is the size it was.
//  steerFree     the slow first part of a release is there to bridge the gaps between taps; once a gap has outlasted
//                it (steerHoldT) the key is simply up, and the return quickens to steerFree x its time constant over
//                the next steerFreeT s: the car is straight again 0.3 s sooner than with the one time constant.
//  steerFlick    the opposite key unwinds to the centre and carries on through it with the kick and this much of the
//                soft start already behind it, so a change of direction does not pause at the centre.
const KEY_PROFILES = [KEY_TAU,
  { steerRateLow: 5, steerRateHigh: 3.4, steerSoft: 0.45, steerSoftT: 0.15, steerReturnLow: 0.1, steerReturnHigh: 0.13, steerReverse: 10, throttle: 0.065, brake: 0.032 },
  { steerRateLow: 10, steerRateHigh: 8, steerSoft: 0.12, steerSoftT: 0.14, steerSoftPow: 4, steerSoftRef: 0.12, steerSoftTRef: 0.22,
    steerKick: 0.04, steerFlick: 0.07, steerFree: 0.5, steerFreeT: 0.2,
    steerTaper: 0.6, steerHoldK: 0.8, steerHoldT: 0.15, steerReturnLow: 0.20, steerReturnHigh: 0.26, steerReverse: 9, throttle: 0.06, brake: 0.03 },
];
// Key travel a press has built after being held h seconds, per unit rate: the integral of the soft-start factor
// k = soft + (1 - soft) (h / softT)^pow, which reaches 1 at softT (pow 1: a linear soft start).
function softRamp(T, h, refine) {
  if (h <= 0) return 0;
  const s = refine ? T.steerSoftRef : T.steerSoft, Ts = refine ? T.steerSoftTRef : T.steerSoftT, n = T.steerSoftPow || 1;
  return h < Ts ? s * h + (1 - s) * Ts * Math.pow(h / Ts, n + 1) / (n + 1) : s * Ts + (1 - s) * Ts / (n + 1) + (h - Ts);
}
// Release time constant rel seconds after letting go: steerHoldK x longer at first, easing to tau over steerHoldT,
// then on down to steerFree x tau over steerFreeT.
const relTau = (T, tau, rel) => tau * (1 + T.steerHoldK * Math.max(0, 1 - rel / T.steerHoldT))
  * (T.steerFree ? 1 - (1 - T.steerFree) * clamp((rel - T.steerHoldT) / T.steerFreeT, 0, 1) : 1);
const lp2 = (st, i, x, k) => { st[i] += (x - st[i]) * k; st[i + 1] += (st[i] - st[i + 1]) * k; return st[i + 1]; };
class KeyShaper {
  constructor(level = 2) { this.level = level; this.s = new Float64Array(4); this._held = 0; this._refine = false; this._rel = 0; this.steer = 0; this.throttle = 0; this.brake = 0; this.out = { steer: 0, throttle: 0, brake: 0 }; }
  // sync(): adopt another device's values (gamepad / touch hand-over)
  sync(steer, throttle, brake) {
    const s = this.s; this.steer = steer; this._held = 0; s[0] = s[1] = this.throttle = throttle; s[2] = s[3] = this.brake = brake;
  }
  step(dt, speed, keys) {
    const T = KEY_PROFILES[this.level] || KEY_TAU, s = this.s, want = (keys.right ? 1 : 0) - (keys.left ? 1 : 0);
    const fast = clamp((speed * 3.6 - 60) / 190, 0, 1);
    const rate = T.steerRateLow + (T.steerRateHigh - T.steerRateLow) * fast, tau = T.steerReturnLow + (T.steerReturnHigh - T.steerReturnLow) * fast;
    let st = this.steer;
    const P = !!T.steerSoftPow;                                                 // progressive profile (Full, see softRamp)
    if (want !== 0 && want * st >= 0) {                                         // building
      if (this._held === 0) {
        this._refine = P && Math.abs(st) > 0.05;
        if (!this._refine && T.steerKick) st = want * Math.max(Math.abs(st), T.steerKick);
      }
      this._held += dt; this._rel = 0;
      if (P) st = clamp(st + want * rate * (softRamp(T, this._held, this._refine) - softRamp(T, this._held - dt, this._refine)) * (1 - T.steerTaper * Math.abs(st)), -1, 1);
      else {
        const k = T.steerSoft + (1 - T.steerSoft) * clamp(this._held / T.steerSoftT, 0, 1);
        st = clamp(st + want * rate * k * dt, -1, 1);
      }
    } else if (want !== 0) {                                                    // opposite key: unwind
      st = want > 0 ? Math.min(0, st + T.steerReverse * dt) : Math.max(0, st - T.steerReverse * dt);
      this._held = 0;                                                           // then builds from a soft start again
      if (st === 0 && T.steerFlick) { st = want * (T.steerKick || 0); this._held = T.steerFlick; this._refine = false; }
    } else {                                                                    // released: ease back
      this._held = 0; this._rel += dt;
      st *= Math.exp(-dt / (P ? relTau(T, tau, this._rel) : tau));
      if (Math.abs(st) < 0.002) st = 0;
    }
    this.steer = st;
    this.throttle = lp2(s, 0, keys.up ? 1 : 0, 1 - Math.exp(-dt / T.throttle));
    this.brake = lp2(s, 2, keys.down ? 1 : 0, 1 - Math.exp(-dt / T.brake));
    const o = this.out;
    o.steer = st; o.throttle = this.throttle < 0.002 ? 0 : this.throttle; o.brake = this.brake < 0.002 ? 0 : this.brake;
    return o;
  }
}

class Input {
  constructor(target = window) {
    this.keys = new Set();
    this.pressed = new Set();          // key codes that went down since the last poll
    this.shaper = new KeyShaper();
    this._kk = { left: false, right: false, up: false, down: false };
    this.padPrev = [];
    this.usingPad = false;
    this.device = null;                // the connected gamepad, as of the last poll
    this.touch = null;                 // optional { active, steer, throttle, brake, boost } supplied by the UI
    this.mouseCapture = false;         // true on foot at a Le Mans start: the mouse turns the camera
    this._mdx = 0; this._mdy = 0;
    this.state = { steer: 0, throttle: 0, brake: 0, handbrake: 0, shiftUp: false, shiftDown: false, boost: false, boostHit: false, interact: false, lookX: 0, lookY: 0 };
    this.actions = { camera: false, respawn: false, skip: false, netStats: false };      // edge events from keyboard or gamepad
    this.pad = { up: false, down: false, left: false, right: false, accept: false, back: false, pause: false,     // gamepad-only menu navigation
      turn: 0, tilt: 0, zoom: 0 };    // (and the garage's view: right stick, triggers)
    const drive = new Set(['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space', 'KeyW', 'KeyA', 'KeyS', 'KeyD']);
    target.addEventListener('keydown', (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.repeat) { if (drive.has(e.code)) e.preventDefault(); return; }
      if (e.defaultPrevented) return;            // the UI took it (Enter skipping the intro is not a formation skip)
      if (e.target && /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
      this.keys.add(e.code); this.pressed.add(e.code);
      if (drive.has(e.code)) e.preventDefault();
    });
    target.addEventListener('keyup', (e) => { this.keys.delete(e.code); });
    target.addEventListener('mousemove', (e) => {
      const locked = typeof document !== 'undefined' && !!document.pointerLockElement;
      if (!locked && !this.mouseCapture) return;
      const dx = e.movementX || 0, dy = e.movementY || 0;
      if (Math.abs(dx) < 350 && Math.abs(dy) < 350) { this._mdx += dx; this._mdy += dy; }
    });
    target.addEventListener('blur', () => { this.keys.clear(); this.pressed.clear(); this._mdx = 0; this._mdy = 0; });
  }

  _pad() {
    const pads = navigator.getGamepads ? navigator.getGamepads() : [];
    for (const p of pads) if (p && p.connected && p.buttons.length >= 10) return p;
    return null;
  }

  // dt seconds, speed m/s (keyboard steering slows down at speed). Returns the driving state; actions are edge events.
  poll(dt, speed = 0) {
    const k = this.keys, pr = this.pressed, s = this.state, a = this.actions;
    const down = (...codes) => codes.some((c) => k.has(c));
    const hit = (...codes) => codes.some((c) => pr.has(c));
    // ---- keyboard (shaped by KeyShaper)
    const kk = this._kk;
    kk.left = down('ArrowLeft', 'KeyA'); kk.right = down('ArrowRight', 'KeyD');
    kk.up = down('ArrowUp', 'KeyW'); kk.down = down('ArrowDown', 'KeyS', 'Space');      // Space is a brake pedal, not the handbrake
    const ks = this.shaper.step(dt, speed, kk);
    const want = (kk.right ? 1 : 0) - (kk.left ? 1 : 0), kt = kk.up ? 1 : 0, kb = kk.down ? 1 : 0;
    let steer = ks.steer, throttle = ks.throttle, brake = ks.brake;
    let handbrake = down('KeyH') ? 1 : 0, boost = down('ShiftLeft', 'ShiftRight'), boostHit = hit('ShiftLeft', 'ShiftRight');
    let up = hit('KeyE', 'KeyX'), dn = hit('KeyQ', 'KeyZ');
    let interact = hit('KeyE', 'KeyF');                      // Le Mans start: open door / enter car
    let lookBack = down('KeyB');                             // held: the rear-facing onboard camera
    let rewind = down('KeyF');                               // held: flashback (hotlap sessions)
    a.door = hit('KeyU'); a.passengerDoor = hit('KeyI'); a.wipe = hit('KeyK'); a.lamps = hit('KeyL');
    a.camera = hit('KeyC'); a.respawn = hit('KeyR'); a.skip = hit('Enter'); a.netStats = hit('F8');
    const pd = this.pad;
    pd.up = pd.down = pd.left = pd.right = pd.accept = pd.back = pd.pause = false; pd.turn = pd.tilt = pd.zoom = 0;
    // ---- gamepad
    const p = this.device = this._pad();
    if (p) {
      const b = (i) => (p.buttons[i] ? p.buttons[i].value : 0);
      const edge = (i, v = b(i) > 0.5) => { const was = this.padPrev[i]; this.padPrev[i] = v; return v && !was; };
      let x = p.axes[0] || 0;
      const dz = 0.07;
      x = Math.abs(x) < dz ? 0 : (x - Math.sign(x) * dz) / (1 - dz);
      const sx = Math.sign(x) * Math.pow(Math.abs(x), 1.6);
      // (a worn trigger rests a few hundredths in: that must not drag the brakes)
      const pedal = (v) => Math.max(0, v - 0.04) / 0.96, gt = pedal(b(7)), gb = pedal(b(6));
      if (Math.abs(sx) > 0.02 || gt > 0.02 || gb > 0.02 || b(0) > 0.5) this.usingPad = true;
      else if (want !== 0 || kt || kb) this.usingPad = false;
      if (this.usingPad) { steer = sx; throttle = gt; brake = gb; this.shaper.sync(sx, gt, gb); }
      boost = boost || b(0) > 0.5;
      boostHit = edge(26, b(0) > 0.5) || boostHit;     // a press (latched between polls): toggles F1 Overtake
      interact = interact || boostHit;
      lookBack = lookBack || b(10) > 0.5;                    // left stick click
      rewind = rewind || b(11) > 0.5;                        // right stick click
      const stick = (v = 0) => (Math.abs(v) < 0.14 ? 0 : (v - Math.sign(v) * 0.14) / 0.86);
      pd.turn = stick(p.axes[2]); pd.tilt = stick(p.axes[3]); pd.zoom = gb - gt;
      const e1 = edge(1), e5 = edge(5), e2 = edge(2), e4 = edge(4);
      up = e1 || e5 || up; dn = e2 || e4 || dn;
      a.camera = edge(3) || a.camera; a.respawn = edge(8) || a.respawn; pd.pause = edge(9);
      const ay = p.axes[1] || 0;
      pd.up = edge(20, b(12) > 0.5 || ay < -0.6); pd.down = edge(21, b(13) > 0.5 || ay > 0.6);
      pd.left = edge(22, b(14) > 0.5 || x < -0.6); pd.right = edge(23, b(15) > 0.5 || x > 0.6);
      pd.accept = edge(24, b(0) > 0.5); pd.back = edge(25, b(1) > 0.5);
    }
    // ---- touch
    const t = this.touch;
    const tLive = !!(t && t.active && (Math.abs(t.steer) > 1e-3 || t.throttle > 1e-3 || t.brake > 1e-3 || t.boost));
    const tBoostHit = !!(tLive && t.boost && !this._touchBoost);
    if (tLive) { steer = t.steer; throttle = t.throttle; brake = t.brake; boost = boost || !!t.boost; boostHit = boostHit || tBoostHit; interact = interact || tBoostHit; }
    this._touchBoost = !!(tLive && t.boost);
    pr.clear();
    s.keyboardSteer = !(p && this.usingPad) && !tLive && !(t && t.active && want === 0 && !kt && !kb);
    s.steer = clamp(steer, -1, 1); s.throttle = clamp(throttle, 0, 1); s.brake = clamp(brake, 0, 1);
    s.handbrake = handbrake; s.boost = boost; s.boostHit = boostHit; s.shiftUp = up; s.shiftDown = dn; s.interact = interact; s.lookBack = lookBack; s.rewind = rewind;
    s.lookX = this._mdx; s.lookY = this._mdy;
    this._mdx = 0; this._mdy = 0;
    return s;
  }
}

export { Input };
