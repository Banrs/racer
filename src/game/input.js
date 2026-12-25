// Player input: keyboard, gamepad and touch as one pair of hands and feet, plus edge-triggered actions.
//   Keyboard  arrows / WASD steer, throttle, brake · Space also brakes · H handbrake · Shift hybrid boost · E / X shift up · Q / Z shift down
//             C camera · R respawn · Esc / P pause · Enter skip · F8 connection read-out (network races)
//   Gamepad   left stick steer · RT throttle · LT brake · A boost · B / RB shift up · X / LB shift down · Y camera
//             Back respawn · Start pause
import { clamp, lerp, spring, track } from '../core/math.js';

// A key is on or off; the hands and feet behind it are not. Per steering help (Off, Medium, Full):
//   rate      how fast a held key winds the wheel on, in full locks a second [below 60 km/h, from 250 km/h]. A press starts
//             at `soft` of it and reaches all of it `softT` s later: a tap is a small nudge, a held key a decisive turn-in.
//             With Medium and Full the lock is what the grip allows (src/sim/aids.js), so there the wheel moves faster.
//   reverse   the opposite key: the wheel comes back to the centre at this rate and goes on through it.
//   centre    let go: the wheel eases back as a critically damped spring of this time constant (s). It hardly moves for the
//             first tenth of a second, so tapping holds an arc.
//   gas, stop the pedals: springs too, 95 per cent down after 4.7 time constants (0.14 s for an emergency stop).
const HANDS = [
  { rate: [3.2, 2], soft: 0.7, softT: 0.2, reverse: 6, centre: [0.05, 0.085], gas: 0.075, stop: 0.055 },
  { rate: [5, 3.4], soft: 0.57, softT: 0.15, reverse: 10, centre: [0.04, 0.05], gas: 0.065, stop: 0.032 },
  { rate: [8.5, 7], soft: 0.17, softT: 0.2, reverse: 9, centre: [0.1, 0.115], gas: 0.06, stop: 0.03 },
];
class KeyShaper {
  constructor() { this.level = 2; this.steer = spring(); this.gas = spring(); this.stop = spring(); this.want = 0; this.held = 0; }
  // keys: { left, right, up, down } booleans; speed in m/s. The same whatever the frame rate.
  step(dt, speed, keys) {
    const H = HANDS[this.level], fast = clamp((speed * 3.6 - 60) / 190, 0, 1), s = this.steer, want = keys.right - keys.left;
    const to = (spr, target, tau) => { spr.T = target; track(spr, target, 0, 1 / tau, dt); };
    if (want !== this.want) { this.want = want; this.held = 0; }
    if (want) {
      // the travel a press has built, at a rate of 1, once held for h seconds
      const travel = (h) => { const q = Math.min(h, H.softT); return H.soft * q + (1 - H.soft) * q ** 3 / (3 * H.softT ** 2) + h - q; };
      const back = Math.min(dt, Math.max(0, -want * s.x) / H.reverse), from = this.held + back;
      this.held += dt; s.v = 0;
      s.x = clamp(s.x + want * (H.reverse * back + lerp(...H.rate, fast) * (travel(this.held) - travel(from))), -1, 1);
    } else to(s, 0, lerp(...H.centre, fast));
    to(this.gas, +keys.up, H.gas); to(this.stop, +keys.down, H.stop);
  }
}

class Input {
  constructor(target = window) {
    this.keys = new Set();
    this.pressed = new Set();          // key codes that went down since the last poll
    this.shaper = new KeyShaper();
    this.source = 'keys';              // who drove last: 'keys', 'pad' or 'touch'
    this.device = null;                // the connected gamepad, as of the last poll
    this._padWas = {};                 // what was down on it
    this.touch = null;                 // { active, steer, throttle, brake, boost } from the UI
    this._boostWas = false;
    this.mouseCapture = false;         // true on foot at a Le Mans start: the mouse turns the camera
    this._mdx = 0; this._mdy = 0;
    this.state = {};                   // the driving state of the last poll
    this.actions = {};                 // edge events from keyboard or gamepad
    // gamepad-only menu navigation, and the garage's view (right stick, triggers)
    this.pad = { up: false, down: false, left: false, right: false, accept: false, back: false, pause: false, turn: 0, tilt: 0, zoom: 0 };
    const drive = new Set(['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space', 'KeyW', 'KeyA', 'KeyS', 'KeyD']);
    target.addEventListener('keydown', (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.repeat) { if (drive.has(e.code)) e.preventDefault(); return; }
      if (e.defaultPrevented) return;            // the UI took it (Enter skipping the intro is not a formation skip)
      if (/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
      this.keys.add(e.code); this.pressed.add(e.code);
      if (drive.has(e.code)) e.preventDefault();
    });
    target.addEventListener('keyup', (e) => { this.keys.delete(e.code); });
    target.addEventListener('mousemove', (e) => {
      if (!document.pointerLockElement && !this.mouseCapture) return;
      if (Math.abs(e.movementX) < 350 && Math.abs(e.movementY) < 350) { this._mdx += e.movementX; this._mdy += e.movementY; }
    });
    target.addEventListener('blur', () => { this.keys.clear(); this.pressed.clear(); this._mdx = 0; this._mdy = 0; });
  }
  get usingPad() { return this.source === 'pad'; }

  // dt seconds, speed m/s (the keys' steering slows down at speed). Returns the driving state; actions are edge events.
  poll(dt, speed) {
    const down = (...codes) => codes.some((c) => this.keys.has(c)), hit = (...codes) => codes.some((c) => this.pressed.has(c));
    const S = this.shaper, t = this.touch ?? {};
    // (a touch pedal is on or off, like a key; Space is a brake pedal, not the handbrake)
    const keys = { left: down('ArrowLeft', 'KeyA'), right: down('ArrowRight', 'KeyD'), up: down('ArrowUp', 'KeyW'), down: down('ArrowDown', 'KeyS', 'Space') };
    const touched = t.active && (t.steer !== 0 || t.throttle > 0 || t.brake > 0 || t.boost), tapped = !!t.boost && !this._boostWas;
    this._boostWas = !!t.boost;

    // ---- gamepad
    const p = this.device = [...navigator.getGamepads()].find((g) => g?.connected && g.buttons.length >= 10) ?? null;
    const axis = (i, rest) => { const x = p?.axes[i] ?? 0; return Math.sign(x) * Math.max(0, Math.abs(x) - rest) / (1 - rest); };      // (rest: a stick's play about its centre)
    const trigger = (i) => Math.max(0, (p?.buttons[i]?.value ?? 0) - 0.04) / 0.96;       // (a worn one rests a few hundredths in: that must not drag the brakes)
    const x = axis(0, 0.07), gas = trigger(7), stop = trigger(6), steer = Math.sign(x) * Math.abs(x) ** 1.6;
    const on = !p ? {} : { ...p.buttons.map((b) => b.value > 0.5) }, was = this._padWas, press = (k) => !!on[k] && !was[k];
    if (p) { const y = p.axes[1]; on.up = on[12] || y < -0.6; on.down = on[13] || y > 0.6; on.left = on[14] || x < -0.6; on.right = on[15] || x > 0.6; }
    this._padWas = on;

    if (Math.abs(steer) > 0.02 || gas > 0.02 || stop > 0.02 || on[0]) this.source = 'pad';
    else if (keys.left !== keys.right || keys.up || keys.down) this.source = 'keys';
    if (touched) this.source = 'touch';
    if (this.source === 'touch') { keys.up ||= t.throttle > 0; keys.down ||= t.brake > 0; }
    S.step(dt, speed, keys);
    // A stick, a trigger or a finger on the steering pad is where it is: the keys take over from there.
    const put = (s, v) => { s.x = v; s.v = 0; };
    if (this.source === 'pad') { put(S.steer, steer); put(S.gas, gas); put(S.stop, stop); }
    if (this.source === 'touch') put(S.steer, t.steer);

    const boostHit = hit('ShiftLeft', 'ShiftRight') || press(0) || tapped;               // toggles F1 Overtake
    this.pad = { up: press('up'), down: press('down'), left: press('left'), right: press('right'), accept: press(0), back: press(1), pause: press(9),
      turn: axis(2, 0.14), tilt: axis(3, 0.14), zoom: stop - gas };
    this.actions = { camera: hit('KeyC') || press(3), respawn: hit('KeyR') || press(8), skip: hit('Enter'), netStats: hit('F8'),
      door: hit('KeyU'), passengerDoor: hit('KeyI'), wipe: hit('KeyK'), lamps: hit('KeyL') };
    this.state = {
      steer: S.steer.x, throttle: S.gas.x, brake: S.stop.x, handbrake: +down('KeyH'), keyboardSteer: this.source === 'keys',
      boost: down('ShiftLeft', 'ShiftRight') || !!on[0] || !!t.boost, boostHit,
      shiftUp: hit('KeyE', 'KeyX') || press(1) || press(5), shiftDown: hit('KeyQ', 'KeyZ') || press(2) || press(4),
      interact: hit('KeyE', 'KeyF') || press(0) || tapped,          // Le Mans start: open the door, get in
      lookBack: down('KeyB') || !!on[10],                           // held: the rear-facing onboard camera (left stick click)
      rewind: down('KeyF') || !!on[11],                             // held: flashback, in hotlap sessions (right stick click)
      lookX: this._mdx, lookY: this._mdy,
    };
    this.pressed.clear(); this._mdx = 0; this._mdy = 0;
    return this.state;
  }
}

export { Input };
