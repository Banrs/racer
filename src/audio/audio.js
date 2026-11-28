// Alpenglow procedural audio. Nothing is sampled: one AudioWorklet synthesises the car (naturally aspirated 15,000 rpm
// V10, airbox, hybrid motor, gearbox), tyres, wind, rivals, impacts, valley ambience and interface tones.
//
// ---------------------------------------------------------------------------------------- API
// const audio = new GameAudio();
// await audio.init();                 // call from a user gesture. Never throws: audio.ok says whether sound is running
// audio.update(dt, snap);             // once per rendered frame (see the snap contract below)
// audio.setVolume({ master, engine, effects, ambience });   // 0..1 each, any subset, smoothed
// audio.setPaused(bool);              // fades out and suspends the context / resumes and fades in
// audio.ui(kind);                     // 'hover' | 'select' | 'back' | 'count' | 'go' | 'lap' | 'best' | 'final' | 'finish' | 'warn'
// audio.impact(strength, kind, pan);  // kind 'wall' | 'car' | 'bottom'; strength 0..1; pan -1..1 (optional)
// audio.scrape(strength, pan);        // sliding along a barrier (call at the sim's rate-limited cadence)
// audio.shift(up);                    // gearbox clunk (optional: the kernel also derives it from player.shifting)
// audio.backfire(strength);           // exhaust pop, strength 0..1 (default 0.6)
// audio.event(ev, isPlayer);          // forwards a race.events entry: shift, backfire, bottom, wallHit, wallScrape,
//                                     // collision, green, lap, finish (only call it for events that involve the human car,
//                                     // or pass isPlayer = false to keep just the physical sounds at reduced level)
//
// ---------------------------------------------------------------------------------------- snap contract (plain data)
// snap.listener = { pos: [x,y,z], vel: [x,y,z], fwd: [x,y,z], right: [x,y,z], interior: 0..1, nose: 0..1 }
//      camera position / velocity / basis; interior 1 = bonnet or cockpit view (more gearbox, induction, wind; less exhaust)
//      nose 1 (with interior 1) = nose camera: exhaust far behind, more road and wind
// snap.player = null (no engine: menus) or {
//   rpm, rpmIdle, rpmMax,             // car.rpm, params.idleRpm, params.limiterRpm
//   carClass?, cylinders?, turboSpool?, // optional when wheels reference a live car
//   throttle, brake,                  // 0..1 as applied (car.throttle, car.brake)
//   gear,                             // car.gear (-1 R, 1..8; 0 = neutral)
//   shifting,                         // car.shiftTimer > 0 (ignition cut)
//   speed,                            // car.speed, m/s
//   boost,                            // delivered motor power / rated motor power, 0..1
//   regen,                            // delivered regen power / rated regen power, 0..1 (optional; falls back to brake/speed)
//   tc, limiter,                      // car.tcActive, car.rpm >= params.redline with throttle applied
//   kerb, draft,                      // car.kerbRumble, car.draft (0..1)
//   wheels: [FL, FR, RL, RR] of { slip, slipRatio, slipAngle, load, surface, onGround }   // straight from car.wheels[i]
//   airBrake, aeroMove                // car.aero.airBrake 0..1; wing actuator speed 0..1 (optional)
// }
// snap.rivals = [{ pos, vel, fwd?, rpm, throttle, speed, shifting?, s?, id? }]   // every other car; identity = id or
//      array index (keep it stable); s = metres along the lap (with env.s / env.trackLen it gives cheap occlusion)
// snap.env = { evening: 0..1, crowd: 0..1, forest: 0..1, open: 0..1, speedWind: m/s (optional, defaults to player speed),
//      wallL, wallR: m from the car to the barrier each side · reflL, reflR: 0..1 barrier reflectivity · postsL, postsR:
//      armco on posts · stand: signed m to a grandstand facade (+ right) · s, trackLen: listener's car along the lap }
import { clamp, saturate, smoothstep } from '../core/math.js';
import { paramLayout, createKernel } from './kernel.js';

const L = paramLayout();
const UI_KINDS = { hover: 0, select: 1, back: 2, count: 3, go: 4, lap: 5, best: 6, final: 7, finish: 8, warn: 9 };
const IMPACT_KINDS = { wall: 0, car: 1, bottom: 2 };
const SOUND_SPEED = 340, HEAR_RANGE = 280;
const ZERO3 = [0, 0, 0], FWD = [0, 0, -1], RIGHT = [1, 0, 0];
const NO_LISTENER = { pos: ZERO3, vel: ZERO3, fwd: FWD, right: RIGHT, interior: 0 };
const NO_ENV = { evening: 0, crowd: 0, forest: 0, open: 1 };

// Mutable state for packParams: the parameter vector, user volumes and the rival-voice allocation.
function createAudioState() {
  const slots = Array.from({ length: L.RIVAL_COUNT }, () => ({ id: -1, gain: 0, hit: null }));
  return { params: new Float32Array(L.COUNT), vol: { master: 0.8, engine: 1, effects: 1, ambience: 1 }, live: 1, slots, near: [] };
}

// Turns a frame snapshot into the kernel's parameter vector (st.params). Pure apart from st.
function packParams(st, snap, dt) {
  const p = st.params, pl = snap.player || null, lis = snap.listener || NO_LISTENER, env = snap.env || NO_ENV;
  p[L.VOL_MASTER] = st.vol.master; p[L.VOL_ENGINE] = st.vol.engine; p[L.VOL_EFFECTS] = st.vol.effects; p[L.VOL_AMBIENCE] = st.vol.ambience;
  p[L.LIVE] = st.live;
  p[L.INTERIOR] = saturate(lis.interior || 0);
  p[L.EVENING] = saturate(env.evening || 0); p[L.CROWD] = saturate(env.crowd || 0);
  p[L.FOREST] = saturate(env.forest || 0); p[L.OPEN] = saturate(env.open == null ? 1 : env.open);
  p.fill(0, L.ROLL, L.PAN_R + 1);
  p[L.SQPITCH_F] = p[L.SQPITCH_R] = 1;
  let speed = 0;
  if (pl) {
    speed = Math.abs(pl.speed || 0);
    p[L.RUN] = 1;
    p[L.CYLINDERS] = pl.cylinders ?? (pl.carClass === 'f1' ? 8 : 10);
    p[L.TURBO_SPOOL] = pl.turboSpool ?? 0;
    p[L.RPM] = pl.rpm || 0; p[L.RPM_IDLE] = pl.rpmIdle || 3000; p[L.RPM_MAX] = pl.rpmMax || 15000;
    const thr = saturate(pl.throttle || 0), brk = saturate(pl.brake || 0);
    p[L.THROTTLE] = thr; p[L.BRAKE] = brk; p[L.GEAR] = pl.gear | 0;
    p[L.SHIFTING] = pl.shifting ? 1 : 0; p[L.TC] = pl.tc ? 1 : 0; p[L.LIMITER] = pl.limiter ? 1 : 0;
    p[L.SPEED] = speed;
    p[L.BOOST] = saturate(pl.boost || 0);
    p[L.REGEN] = pl.regen != null ? saturate(pl.regen) : brk * smoothstep(8, 22, speed) * (1 - thr);
    p[L.KERB] = saturate(pl.kerb || 0); p[L.DRAFT] = saturate(pl.draft || 0);
    const wh = pl.wheels;
    if (wh) {
      const moving = smoothstep(2, 10, speed);
      for (let axle = 0; axle < 2; axle++) {
        let scrub = 0, squeal = 0, left = 0, right = 0, ang = 0;
        for (let side = 0; side < 2; side++) {
          const w = wh[axle * 2 + side];
          if (!w || !w.onGround) continue;
          const lw = clamp((w.load || 0) / 4000, 0, 1.6), sf = clamp(w.surface | 0, 0, 4);
          p[L.ROLL + sf] += Math.min(1, lw) * 0.25;
          if (sf === 2 || sf === 3) continue;                  // loose surfaces have their own voices
          const slip = Math.abs(w.slip || 0);
          const sc = smoothstep(0.55, 1.0, slip) * (1 - 0.55 * smoothstep(1.15, 2.2, slip)) * Math.min(1.2, lw) * moving;
          const sq = smoothstep(1.0, 1.7, slip) * Math.min(1.3, lw) * moving;
          p[L.SKID] = Math.max(p[L.SKID], smoothstep(0.18, 0.6, Math.abs(w.slipRatio || 0)) * Math.min(1.3, lw) * smoothstep(3, 12, speed));
          scrub = Math.max(scrub, sc); squeal = Math.max(squeal, sq);
          if (side === 0) left = sc + sq; else right = sc + sq;
          ang = Math.max(ang, Math.abs(w.slipAngle || 0));
        }
        p[L.SCRUB_F + axle] = scrub;
        p[L.SQUEAL_F + axle] = squeal;
        p[L.SQPITCH_F + axle] = 0.84 + 0.28 * saturate(speed / 70) + 0.12 * saturate(ang / 0.25);
        p[L.PAN_F + axle] = 0.55 * (right - left) / (right + left + 1e-3);
      }
    }
  } else {
    p[L.RUN] = p[L.SPEED] = p[L.THROTTLE] = p[L.BRAKE] = p[L.BOOST] = p[L.REGEN] = 0;
    p[L.KERB] = p[L.DRAFT] = p[L.SHIFTING] = p[L.TC] = p[L.LIMITER] = 0;
  }
  p[L.WIND] = env.speedWind == null ? speed : Math.abs(env.speedWind);
  p[L.NOSE] = saturate(lis.nose || 0);
  p[L.AIRBRAKE] = pl ? saturate(pl.airBrake || 0) : 0; p[L.AERO_MOVE] = pl ? saturate(pl.aeroMove || 0) : 0;
  // space around the car: barrier distance and reflectivity per side, armco posts, a grandstand facade
  p[L.WALL_L] = env.wallL == null ? 60 : clamp(env.wallL, 0.5, 60); p[L.WALL_R] = env.wallR == null ? 60 : clamp(env.wallR, 0.5, 60);
  p[L.REFL_L] = saturate(env.reflL || 0); p[L.REFL_R] = saturate(env.reflR || 0);
  p[L.POSTS_L] = env.postsL ? 1 : 0; p[L.POSTS_R] = env.postsR ? 1 : 0;
  p[L.STAND] = clamp(env.stand || 0, -80, 80);

  // ---- rivals: the loudest few at the listener get a voice; voices fade out before they are handed to another car
  const rv = snap.rivals || [], near = st.near, slots = st.slots, NV = slots.length;
  const lenT = env.trackLen || 0, sL = env.s;
  near.length = 0;
  for (let i = 0; i < rv.length; i++) {
    const r = rv[i];
    let dx = r.pos[0] - lis.pos[0], dy = r.pos[1] - lis.pos[1], dz = r.pos[2] - lis.pos[2];
    let d = Math.sqrt(dx * dx + dy * dy + dz * dz);
    if (d > HEAR_RANGE) continue;
    // retarded position: where the car was when the sound now arriving left it (exact Doppler, direction, distance)
    for (let it = 0; it < 2; it++) {
      const lag = d / SOUND_SPEED;
      dx = r.pos[0] - r.vel[0] * lag - lis.pos[0]; dy = r.pos[1] - r.vel[1] * lag - lis.pos[1]; dz = r.pos[2] - r.vel[2] * lag - lis.pos[2];
      d = Math.sqrt(dx * dx + dy * dy + dz * dz);
    }
    // occlusion: a car much further away along the track than in a straight line is round a bend (trees, banks, stands)
    let occl = 0;
    if (lenT > 0 && r.s != null && sL != null && d > 25) {
      let ds = Math.abs(r.s - sL) % lenT; if (ds > lenT / 2) ds = lenT - ds;
      occl = saturate((ds / d - 1.35) / 1.6);
    }
    const score = (0.4 + 0.6 * saturate(r.throttle || 0)) * (1 - 0.6 * occl) / (d + 2);
    let k = near.length;
    if (k < NV) near.push(null); else if (score <= near[NV - 1].score) continue; else k = NV - 1;
    while (k > 0 && near[k - 1].score < score) { near[k] = near[k - 1]; k--; }
    near[k] = { r, d, id: r.id == null ? i : r.id, dx, dy, dz, occl, score, used: false };
  }
  const kg = 1 - Math.exp(-Math.max(dt, 1e-3) / 0.08);
  for (let s = 0; s < NV; s++) {
    const slot = slots[s];
    let hit = null;
    if (slot.id >= 0) for (let k = 0; k < near.length; k++) if (near[k].id === slot.id) { hit = near[k]; hit.used = true; break; }
    slot.hit = hit;
  }
  for (let k = 0; k < near.length; k++) {
    if (near[k].used) continue;
    for (let s = 0; s < NV; s++) if (slots[s].id < 0) { slots[s].id = near[k].id; slots[s].hit = near[k]; slots[s].gain = 0; break; }
  }
  const space = 0.4 + 0.6 * saturate(p[L.FOREST] + p[L.CROWD]);
  for (let s = 0; s < NV; s++) {
    const slot = slots[s], o = L.RIVALS + s * L.RIVAL_STRIDE, h = slot.hit;
    let target = 0;
    if (h) {
      const r = h.r, d = Math.max(h.d, 0.5), nx = h.dx / d, ny = h.dy / d, nz = h.dz / d;         // listener -> source
      const vsn = r.vel[0] * nx + r.vel[1] * ny + r.vel[2] * nz, vln = lis.vel[0] * nx + lis.vel[1] * ny + lis.vel[2] * nz;
      const side = (h.dx * lis.right[0] + h.dy * lis.right[1] + h.dz * lis.right[2]) / d;
      const front = (h.dx * lis.fwd[0] + h.dy * lis.fwd[1] + h.dz * lis.fwd[2]) / d;
      // the rival's nose direction (or its velocity): behind it, its outlets face the listener
      let fx = 0, fy = 0, fz = 0;
      if (r.fwd) { fx = r.fwd[0]; fy = r.fwd[1]; fz = r.fwd[2]; } else { const vv = Math.hypot(r.vel[0], r.vel[1], r.vel[2]) || 1; fx = r.vel[0] / vv; fy = r.vel[1] / vv; fz = r.vel[2] / vv; }
      const facing = -(fx * nx + fy * ny + fz * nz);                // +1: the listener is ahead of the car
      target = Math.min(1, 7 / (d + 1)) * smoothstep(HEAR_RANGE, HEAR_RANGE * 0.72, d) * (1 - 0.55 * h.occl);
      p[o + L.R_RPM] = r.rpm || 0; p[o + L.R_THROTTLE] = saturate(r.throttle || 0);
      p[o + L.R_CYLINDERS] = r.cylinders ?? (r.carClass === 'f1' ? 8 : 10);
      p[o + L.R_PAN] = clamp(side * 0.9, -1, 1);
      p[o + L.R_DIST] = d;
      p[o + L.R_DDOT] = clamp((vsn - vln) / (1 + vsn / SOUND_SPEED), -200, 200);
      // air absorption (about 0.08 dB/m at 8 kHz) as a one-pole corner, plus occlusion and the back of the head
      const ab = Math.pow(10, 0.008 * d) - 1;
      p[o + L.R_LOWPASS] = clamp(8000 / Math.sqrt(Math.max(ab, 1e-4)), 1400, 18000) * (1 - 0.7 * h.occl) * (front < 0 ? 0.8 : 1);
      p[o + L.R_SEND] = clamp(0.1 + d / 250 + 0.3 * h.occl, 0, 0.7) * space;
      p[o + L.R_WHOOSH] = clamp(Math.abs(r.speed || 0) / 80, 0, 1.2);
      p[o + L.R_REAR] = saturate(0.5 - 0.5 * facing);
      p[o + L.R_CUT] = r.shifting ? 1 : 0;
    } else {
      p[o + L.R_DDOT] = 0;
    }
    slot.gain += (target - slot.gain) * kg;
    if (!h && slot.gain < 0.004) { slot.id = -1; slot.gain = 0; }
    p[o + L.R_GAIN] = target;
    p[o + L.R_ID] = slot.id < 0 ? -1 : slot.id;          // the car's identity also seeds its voice in the kernel
  }
  return p;
}

// Source text of the AudioWorklet module: the kernel plus a thin processor around it.
function workletSource() {
  return `'use strict';
const paramLayout = ${paramLayout.toString()};
const createKernel = ${createKernel.toString()};
class AlpenglowAudio extends AudioWorkletProcessor {
  constructor() {
    super();
    this.kernel = createKernel(sampleRate);
    this.port.onmessage = (e) => {
      const m = e.data;
      if (ArrayBuffer.isView(m)) this.kernel.setParams(m);
      else if (m && m.e) this.kernel.event(m.e, m.a, m.b, m.c);
    };
  }
  process(inputs, outputs) {
    const out = outputs[0];
    if (out && out[0]) this.kernel.process(out[0], out[1] || out[0], out[0].length);
    return true;
  }
}
registerProcessor('alpenglow-audio', AlpenglowAudio);
`;
}

class GameAudio {
  constructor() {
    this.ok = false; this.error = null; this.ctx = null; this.node = null;
    this._kernel = null; this._initPromise = null;
    this.paused = false;
    this.state = createAudioState();
    this._tick = 0; this._suspendTimer = 0; this._wakeBound = false; this._wake = () => this._resume();
  }

  // Must run inside a user gesture (click / key press). Resolves to true when audio is running.
  // Uses AudioWorklet when available (secure contexts), and falls back seamlessly to ScriptProcessorNode
  // running the same DSP kernel when opened directly from disk (file://) or when AudioWorklet is blocked.
  async init() {
    if (this.ok) return true;
    if (this._initPromise) return this._initPromise;
    this._initPromise = this._doInit();
    try { return await this._initPromise; }
    finally { this._initPromise = null; }
  }

  async _doInit() {
    let ctx = null;
    try {
      const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
      if (!AC) throw new Error('Web Audio is unavailable');
      // iOS: a game plays through the silent switch (Web Audio defaults to the 'ambient' session)
      try { if (navigator.audioSession) navigator.audioSession.type = 'playback'; } catch (e) { /* older Safari */ }
      ctx = new AC({ latencyHint: 'interactive' });
      // Unlock synchronously within the user gesture before any await
      try { const pr = ctx.resume(); if (pr && pr.catch) pr.catch(() => {}); } catch (e) { /* ignore */ }

      let node = null, kernel = null;
      if (ctx.audioWorklet && typeof AudioWorkletNode === 'function') {
        const src = workletSource();
        let loaded = false;
        try {
          const url = URL.createObjectURL(new Blob([src], { type: 'application/javascript' }));
          try { await ctx.audioWorklet.addModule(url); loaded = true; } finally { URL.revokeObjectURL(url); }
        } catch (e) {
          // Some origins block blob: worklets; try a data: module URL before falling back
          try {
            const dataUrl = 'data:application/javascript;charset=utf-8,' + encodeURIComponent(src);
            await ctx.audioWorklet.addModule(dataUrl);
            loaded = true;
          } catch (e2) { loaded = false; }
        }
        if (loaded) {
          node = new AudioWorkletNode(ctx, 'alpenglow-audio', { numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [2] });
          node.onprocessorerror = () => { this.dispose(); };
          node.connect(ctx.destination);
        }
      }

      // Fallback for file:// (non-secure context where audioWorklet is undefined) or restricted origins
      if (!node && typeof ctx.createScriptProcessor === 'function') {
        kernel = createKernel(ctx.sampleRate);
        const sp = ctx.createScriptProcessor(1024, 0, 2);
        sp.onaudioprocess = (ev) => {
          const out = ev.outputBuffer;
          const Lch = out.getChannelData(0);
          const Rch = out.numberOfChannels > 1 ? out.getChannelData(1) : Lch;
          kernel.process(Lch, Rch, Lch.length);
        };
        sp.connect(ctx.destination);
        node = sp;
      }

      if (!node) throw new Error('No Web Audio synthesis node is available');
      this.ctx = ctx; this.node = node; this._kernel = kernel; this.ok = true; this.error = null;
      this.state.params[L.LIVE] = this.paused ? 0 : 1;
      this._post();
      if (this.paused) {
        try { const pr = ctx.suspend(); if (pr && pr.catch) pr.catch(() => {}); } catch (e) { /* ignore */ }
      } else this._resume();
      if (typeof document !== 'undefined') {
        document.addEventListener('visibilitychange', this._wake);
        // a context created before the browser accepted the gesture stays suspended: retry on the next inputs
        if (ctx.state !== 'running') {
          this._wakeBound = true;
          for (const t of ['pointerdown', 'click', 'keydown', 'touchend']) window.addEventListener(t, this._wake, { passive: true });
        }
      }
    } catch (err) {
      this.ok = false; this.error = err;
      try { if (ctx) ctx.close(); } catch (e) { /* ignore */ }
    }
    return this.ok;
  }

  _unwakeGesture() {
    if (!this._wakeBound || typeof window === 'undefined') return;
    this._wakeBound = false;
    for (const t of ['pointerdown', 'click', 'keydown', 'touchend']) window.removeEventListener(t, this._wake);
  }
  _resume() {
    if (!this.ok || this.paused) return;
    if (typeof document !== 'undefined' && document.visibilityState === 'hidden') return;
    if (this.ctx.state === 'running') { this._unwakeGesture(); return; }
    const pr = this.ctx.resume();
    if (pr && pr.then) pr.then(() => { if (this.ctx && this.ctx.state === 'running') this._unwakeGesture(); }).catch(() => {});
  }
  _post() {
    if (!this.ok) return;
    try {
      if (this._kernel) this._kernel.setParams(this.state.params);
      else this.node.port.postMessage(this.state.params);
    } catch (e) { this.dispose(); }
  }
  _send(e, a, b, c) {
    if (!this.ok) return;
    try {
      if (this._kernel) this._kernel.event(e, a, b, c);
      else this.node.port.postMessage({ e, a, b, c });
    } catch (err) { this.dispose(); }
  }

  setVolume(v) {
    const vol = this.state.vol;
    for (const k of ['master', 'engine', 'effects', 'ambience']) if (v && v[k] != null) vol[k] = clamp(+v[k] || 0, 0, 1);
    const p = this.state.params;
    p[L.VOL_MASTER] = vol.master; p[L.VOL_ENGINE] = vol.engine; p[L.VOL_EFFECTS] = vol.effects; p[L.VOL_AMBIENCE] = vol.ambience;
    this._post();
  }

  setPaused(paused) {
    paused = !!paused;
    if (paused === this.paused) return;
    this.paused = paused;
    this.state.live = paused ? 0 : 1;
    this.state.params[L.LIVE] = this.state.live;
    if (!this.ok) return;
    clearTimeout(this._suspendTimer);
    if (paused) {
      this._post();                                            // the kernel fades out over ~0.15 s, then the context sleeps
      this._suspendTimer = setTimeout(() => { if (this.paused && this.ok) { const pr = this.ctx.suspend(); if (pr && pr.catch) pr.catch(() => {}); } }, 220);
    } else { this._resume(); this._post(); }
  }

  update(dt, snap) {
    if (!this.ok) return;
    packParams(this.state, snap, dt);
    this._post();
    if ((++this._tick & 31) === 0) this._resume();
  }

  ui(kind) { if (this.paused) return; const k = UI_KINDS[kind]; if (k != null) { this._resume(); this._send(L.EV_UI, k, 0, 0); } }
  impact(strength, kind, pan) { this._send(L.EV_IMPACT, clamp(+strength || 0, 0, 1), IMPACT_KINDS[kind] == null ? 0 : IMPACT_KINDS[kind], clamp(+pan || 0, -1, 1)); }
  scrape(strength, pan) { this._send(L.EV_SCRAPE, clamp(+strength || 0, 0, 1), 0, clamp(+pan || 0, -1, 1)); }
  shift(up) { this._send(L.EV_SHIFT, up ? 1 : 0, 0, 0); }
  backfire(strength) { this._send(L.EV_BACKFIRE, strength == null ? 0.6 : clamp(+strength, 0, 1), 0, 0); }

  // Forwards one entry of race.events. isPlayer: the event concerns the human car (default true).
  event(ev, isPlayer) {
    if (!ev || !this.ok) return;
    const mine = isPlayer !== false, k = mine ? 1 : 0.35;
    const pan = ev.side == null ? 0 : (ev.side === 0 ? -0.5 : 0.5);     // sim sides: 0 = left wall (d >= 0), 1 = right wall
    switch (ev.type) {
      case 'shift': if (mine) this.shift(!!ev.up); break;
      case 'backfire': if (mine) this.backfire(0.6); break;
      case 'bottom': this.impact(k * clamp((ev.load || 6000) / 14000, 0.25, 1), 'bottom', 0); break;
      case 'wallHit': this.impact(k * clamp((ev.speed || 0) / 10, 0.12, 1), 'wall', pan); break;
      case 'wallScrape': this.scrape(k * clamp((ev.speed || 0) / 55, 0.15, 1), pan); break;
      case 'collision': this.impact(k * clamp((ev.impulse || 0) / 5000, 0.12, 1), 'car', 0); break;
      case 'green': this.ui('go'); break;
      case 'lap': if (mine) this.ui(ev.best ? 'best' : 'lap'); break;
      case 'finish': if (mine) this.ui('finish'); break;
      default: break;
    }
  }

  dispose() {
    if (typeof document !== 'undefined') document.removeEventListener('visibilitychange', this._wake);
    this._unwakeGesture();
    clearTimeout(this._suspendTimer);
    try {
      if (this.node) { if (this._kernel) this.node.onaudioprocess = null; this.node.disconnect(); }
      if (this.ctx) this.ctx.close();
    } catch (e) { /* ignore */ }
    this._kernel = null; this.node = null; this.ctx = null;
    this.ok = false;
  }
}

export { GameAudio };
