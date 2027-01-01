// Player input: keyboard, gamepad and touch as one pair of hands and feet, plus edge-triggered actions.
//   Keyboard  arrows / WASD steer, throttle, brake · Space also brakes · H handbrake · Shift hybrid boost · E / X shift up · Q / Z shift down
//             C camera · R respawn · Esc / P pause · Enter skip · F8 connection read-out (network races)
//   Gamepad   left stick steer · RT throttle · LT brake · A boost · B / RB shift up · X / LB shift down · Y camera
//             Back respawn · Start pause
import { clamp, lerp, spring, track } from '../core/math.js';

// Off, Medium, Full. Steering rate is locks/s below 60 and above 250 km/h.
// Start at the soft fraction and ramp over softT seconds. Countersteer
// uses reverse through centre. Assisted lock follows available grip.
// Release and pedals use critical springs (95% travel in 4.7 time constants).
const HANDS = [
  { rate: [3.2, 2], soft: 0.7, softT: 0.2, reverse: 6, centre: [0.05, 0.085], gas: 0.075, stop: 0.055 },
  { rate: [5, 3.4], soft: 0.57, softT: 0.15, reverse: 10, centre: [0.04, 0.05], gas: 0.065, stop: 0.032 },
  { rate: [8.5, 7], soft: 0.17, softT: 0.2, reverse: 9, centre: [0.1, 0.115], gas: 0.06, stop: 0.03 },
];
const LEFT = 1, RIGHT = 2, GAS = 4, STOP = 8;
const DASH = 16;  // keep the physical D-pad up edge separate from menu navigation by stick
const DRIVE = { ArrowLeft: LEFT, KeyA: LEFT, ArrowRight: RIGHT, KeyD: RIGHT, ArrowUp: GAS, KeyW: GAS, ArrowDown: STOP, KeyS: STOP, Space: STOP };

function settle(s, target, tau, dt) {
  s.T = target;
  track(s, target, 0, 1 / tau, dt);
}
// Integrated fraction of full steering rate after holding for t seconds.
function travel(t, { soft, softT }) {
  const q = Math.min(t, softT);
  return soft * q + (1 - soft) * q ** 3 / (3 * softT ** 2) + t - q;
}

class KeyShaper {
  constructor() { this.level = 2; this.steer = spring(); this.gas = spring(); this.stop = spring(); this.want = 0; this.held = 0; this.path = []; }
  clone() {
    const { steer, gas, stop, path } = this;
    return Object.assign(Object.create(KeyShaper.prototype), this, { steer: { ...steer }, gas: { ...gas }, stop: { ...stop }, path: path.slice() });
  }
  // Break the frame at the original key event times. Each pair stores
  // the end of one interval and the controls held *until* that event.
  begin(dt, now, changes, keys) {
    this.at = this.i = this.path.length = 0;
    for (let i = 0; i < changes.length; i += 2) {
      this.path.push(dt - clamp((now - changes[i]) * 0.001 || 0, 0, dt), changes[i + 1]);
    }
    this.path.push(dt, keys);
  }
  sample(t, speed, out) {
    const path = this.path;
    while (this.i < path.length && this.at < t) {
      const end = path[this.i];
      const dt = Math.min(t, end) - this.at;
      if (dt > 0) { this.step(dt, speed, path[this.i + 1]); this.at += dt; }
      if (end <= t) this.i += 2;
    }
    if (out) { if (out.keyboardSteer) out.steer = this.steer.x; out.throttle = this.gas.x; out.brake = this.stop.x; }
  }
  // Integrate a constant set of held controls. Speed in m/s.
  step(dt, speed, keys) {
    const H = HANDS[this.level], fast = clamp((speed * 3.6 - 60) / 190, 0, 1), s = this.steer, want = !!(keys & RIGHT) - !!(keys & LEFT);
    if (want !== this.want) { this.want = want; this.held = 0; }
    if (want) {
      const back = Math.min(dt, Math.max(0, -want * s.x) / H.reverse), from = this.held + back;
      this.held += dt; s.v = 0;
      s.x = clamp(s.x + want * (H.reverse * back + lerp(H.rate[0], H.rate[1], fast) * (travel(this.held, H) - travel(from, H))), -1, 1);
    } else settle(s, 0, lerp(H.centre[0], H.centre[1], fast), dt);
    settle(this.gas, +!!(keys & GAS), H.gas, dt); settle(this.stop, +!!(keys & STOP), H.stop, dt);
  }
}

// Keep ownership while playing. An idle controller in a lower slot
// should not hide a second one in use, or steal it through stick drift.
function activePad(last) {
  let pad = null, score = -1;
  try {
    for (const p of navigator.getGamepads?.() ?? []) {
      if (!p?.connected || p.buttons.length < 10) continue;
      const active = p.buttons.some(b => b.pressed || b.value > 0.1) || p.axes.some(x => Math.abs(x) > 0.18);
      const rank = 2 * active + (p.index === last?.index);
      if (rank > score) { pad = p; score = rank; }
    }
  } catch { /* A frame can deny gamepad access. */ }
  return pad;
}

class Input {
  constructor(target = window, touch = {}) {
    this.keys = new Set();
    this.pressed = new Set();          // key codes that went down since the last poll
    this.shaper = new KeyShaper();
    this.source = 'keys';              // who drove last: 'keys', 'pad' or 'touch'
    this.device = null;                // the connected gamepad, as of the last poll
    this._padWas = 0;                 // what was down on it
    this.touch = touch;                 // { active, steer, throttle, brake, boost } from the UI
    this.touchChanged = false;
    this.mouseCapture = false;         // true on foot at a Le Mans start: the mouse turns the camera
    this._mdx = 0; this._mdy = 0;
    this.state = {};                   // the driving state of the last poll
    this.actions = {};                 // edge events from keyboard or gamepad
    // gamepad-only menu navigation, and the garage's view (right stick, triggers)
    this.pad = { up: false, down: false, left: false, right: false, accept: false, back: false, pause: false, turn: 0, tilt: 0, zoom: 0 };
    this.changes = []; this.drive = 0;
    const change = e => {
      // Releasing W can leave ArrowUp or a finger on the same pedal.
      let mask = (touch.throttle ? GAS : 0) | (touch.brake ? STOP : 0);
      for (const k of this.keys) mask |= DRIVE[k] || 0;
      if (mask !== this.drive) { this.changes.push(e?.timeStamp ?? performance.now(), this.drive); this.drive = mask; }
    };
    touch.change = (e, boost) => {
      if (boost) this.pressed.add('TouchBoost');
      this.touchChanged = true; change(e);
    };
    target.addEventListener('keydown', e => {
      if (e.ctrlKey || e.metaKey || e.altKey || e.defaultPrevented) return;
      if (e.target?.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(e.target?.tagName)) return;
      if (DRIVE[e.code]) e.preventDefault();
      if (e.repeat) return;
      this.keys.add(e.code); this.pressed.add(e.code); if (DRIVE[e.code]) change(e);
    });
    target.addEventListener('keyup', e => { if (this.keys.delete(e.code) && DRIVE[e.code]) change(e); });
    target.addEventListener('mousemove', (e) => {
      if (!document.pointerLockElement && !this.mouseCapture) return;
      if (Math.abs(e.movementX) < 350 && Math.abs(e.movementY) < 350) { this._mdx += e.movementX; this._mdy += e.movementY; }
    });
    target.addEventListener('blur', () => { this.keys.clear(); this.pressed.clear(); this.drive = this.changes.length = 0; this._mdx = 0; this._mdy = 0; });
  }
  get usingPad() { return this.source === 'pad'; }

  // dt seconds, speed m/s (the keys' steering slows down at speed). Returns the driving state; actions are edge events.
  poll(dt, speed, now = performance.now(), clock) {
    const down = (...codes) => codes.some((c) => this.keys.has(c)), hit = (...codes) => codes.some((c) => this.pressed.has(c));
    const S = this.shaper, t = this.touch;
    // (a touch pedal is on or off, like a key; Space is a brake pedal, not the handbrake)
    const keys = this.drive, changes = this.changes;
    const touched = this.touchChanged || t.active && (t.steer || t.throttle || t.brake || t.boost);
    this.touchChanged = false;

    // ---- gamepad
    const p = activePad(this.device);
    const was = p?.index === this.device?.index ? this._padWas : 0;
    this.device = p;
    const axis = (i, rest) => { const x = p?.axes[i] ?? 0; return Math.sign(x) * Math.max(0, Math.abs(x) - rest) / (1 - rest); };      // (rest: a stick's play about its centre)
    const trigger = (i) => Math.max(0, (p?.buttons[i]?.value ?? 0) - 0.04) / 0.96;       // (a worn one rests a few hundredths in: that must not drag the brakes)
    const x = axis(0, 0.07), gas = trigger(7), stop = trigger(6), steer = Math.sign(x) * Math.abs(x) ** 1.6;
    let held = 0;
    if (p) {
      for (let i = 0; i < Math.min(p.buttons.length, 16); i++) if (p.buttons[i].value > 0.5) held |= 1 << i;
      if (held & (1 << 12)) held |= 1 << DASH;
      // A tilted stick must come back towards centre before the next menu step.
      const tilt = (k, v) => { if (v > (was & (1 << k) ? 0.4 : 0.6)) held |= 1 << k; };
      tilt(12, -p.axes[1]); tilt(13, p.axes[1]); tilt(14, -x); tilt(15, x);
    }
    this._padWas = held;
    const on = k => !!(held & (1 << k)), press = k => !!(held & ~was & (1 << k));
    if (Math.abs(steer) > 0.02 || gas > 0.02 || stop > 0.02 || on(0)) this.source = 'pad';
    else if (keys || changes.length || !p && this.source === 'pad') this.source = 'keys';
    if (touched) this.source = 'touch';
    // Give the grid and the runner the first tick. Race.step advances
    // through the rest, using the car's actual speed at each tick.
    const keyPath = clock && !this.usingPad ? S : null;
    S.begin(dt, now, changes, keys);
    S.sample(keyPath ? Math.min(dt, clock.h - clock.acc) : dt, speed);
    changes.length = 0;
    // A stick, a trigger or a finger on the steering pad is where it is: the keys take over from there.
    const put = (s, v) => { s.x = v; s.v = 0; };
    if (this.source === 'pad') { put(S.steer, steer); put(S.gas, gas); put(S.stop, stop); }
    if (this.source === 'touch') put(S.steer, t.steer || 0);

    const tapped = hit('TouchBoost'), boostHit = hit('ShiftLeft', 'ShiftRight') || press(0) || tapped;               // toggles F1 Overtake
    this.pad = { up: press(12), down: press(13), left: press(14), right: press(15), accept: press(0), back: press(1), pause: press(9),
      turn: axis(2, 0.14), tilt: axis(3, 0.14), zoom: stop - gas };
    this.actions = { camera: hit('KeyC') || press(3), respawn: hit('KeyR') || press(8), skip: hit('Enter'), netStats: hit('F8'),
      dashboard: hit('KeyM') || press(DASH), door: hit('KeyU'), passengerDoor: hit('KeyI'), wipe: hit('KeyK'), lamps: hit('KeyL') };
    this.state = {
      keyPath, steer: S.steer.x, throttle: S.gas.x, brake: S.stop.x, handbrake: +down('KeyH'), keyboardSteer: this.source === 'keys',
      boost: down('ShiftLeft', 'ShiftRight') || on(0) || !!t.boost, boostHit,
      shiftUp: hit('KeyE', 'KeyX') || press(1) || press(5), shiftDown: hit('KeyQ', 'KeyZ') || press(2) || press(4),
      interact: hit('KeyE', 'KeyF') || press(0) || tapped,          // Le Mans start: open the door, get in
      lookBack: down('KeyB') || on(10),                           // held: the rear-facing onboard camera (left stick click)
      rewind: down('KeyF') || on(11),                             // held: flashback, in hotlap sessions (right stick click)
      lookX: this._mdx, lookY: this._mdy,
    };
    this.pressed.clear(); this._mdx = 0; this._mdy = 0;
    return this.state;
  }
}

export { Input };
