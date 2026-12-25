// Procedural Web Audio (AudioWorklet with ScriptProcessorNode fallback): synthesises the engines (V10, turbo V8 and turbo V6),
// airbox, hybrid motor, gearbox, tyres, wind, rivals, impacts, valley ambience, and UI tones.
// API: init(), update(dt, frame), setVolume({ master, engine, effects, ambience }), setPaused(bool), ui(kind),
// impact(strength, kind, pan), scrape(strength, pan), shift(up), backfire(strength), event(ev, isPlayer), dispose().
// frame: { listener: { pos, vel, fwd, right, interior, nose, roof }, player: the Car driven or null, cars: every Car of the race,
//   revs: { rpm, speed } heard in place of the player's own (game/openingshot.js), or null,
//   env: { evening, crowd, forest, wind, wallL, wallR, reflL, reflR, postsL, postsR, faceL, faceR, faceGL, faceGR, treesL, treesR, over, hall, s, trackLen,
//   rain (share of 10 mm/h), wet (water on the track 0..1) } }
import { clamp, lerp, saturate, smoothstep } from '../core/math.js';
import { engineTorque } from '../sim/params.js';
import { paramLayout, defaultParams, createKernel } from './kernel.js';

const L = paramLayout();
const UI_KINDS = { select: 1, count: 3, go: 4, lap: 5, best: 6, final: 7, finish: 8 };
const VOLUMES = { master: L.VOL_MASTER, engine: L.VOL_ENGINE, effects: L.VOL_EFFECTS, ambience: L.VOL_AMBIENCE };
const IMPACT_KINDS = { wall: 0, car: 1, bottom: 2 };
const SOUND_SPEED = 340, HEAR_RANGE = 280;

// What packParams keeps from frame to frame: the parameter vector (volumes and LIVE are GameAudio's to write), who has a
// rival voice, and the wings' last position.
function createAudioState() {
  return { params: defaultParams(), slots: Array.from({ length: L.RIVAL_COUNT }, () => ({ id: -1, gain: 0, hit: null })), near: [], wing: -1 };
}

// Le Mans start: the engine is silent until its driver is seated and fires it
const lit = (c) => !c.runner || c.runner.state === 'away' || (c.runner.state === 'fire' && c.runner.fireT > 0.8);

// The kernel's voice for a car's engine: its cylinders, but 80 for a V8 without turbos (the other V8 sounds through its turbine) and
// 60 for the V6 of the hybrid prototype, which is the GT3 car's without its power cap.
const voiceOf = (p) => (p.cylinders === 8 && !p.turbo ? 80 : p.cylinders === 6 && p.boostPower > 0 ? 60 : p.cylinders);
// What a cylinder burns at full throttle at these revs and this boost, as a share of the engine's best
const chargeOf = (p, rpm, spool) => engineTorque(p, rpm) / Math.max(...p.torqueCurve.map(([, T]) => T)) * (p.turbo ? lerp(p.turbo.minTorqueFraction, 1, saturate(spool)) : 1);

// Turns a frame into the kernel's parameter vector (st.params). Pure apart from st.
function packParams(st, { listener: lis, player: pl, cars, env, revs }, dt) {
  const p = st.params;
  p[L.INTERIOR] = lis.interior; p[L.NOSE] = lis.nose; p[L.ROOF] = lis.roof ? 1 : 0;
  p[L.EVENING] = saturate(env.evening); p[L.CROWD] = saturate(env.crowd); p[L.FOREST] = saturate(env.forest);
  p.fill(0, L.ROLL, L.PAN_R + 1);
  p[L.SQPITCH_F] = p[L.SQPITCH_R] = 1;
  if (pl) {
    const c = pl.p, speed = revs?.speed ?? pl.speed, ae = pl.aero, wing = 2 * (1 - ae.trim) + ae.lowDrag;
    p[L.RUN] = lit(pl) ? 1 : 0;
    p[L.CYLINDERS] = voiceOf(c); p[L.TURBO_SPOOL] = pl.turboSpool;
    p[L.RPM] = revs?.rpm ?? pl.rpm; p[L.CHARGE] = chargeOf(c, p[L.RPM], pl.turboSpool); p[L.RPM_IDLE] = c.idleRpm; p[L.RPM_MAX] = c.limiterRpm;
    p[L.THROTTLE] = saturate(pl.throttle); p[L.BRAKE] = saturate(pl.brake); p[L.GEAR] = pl.gear; p[L.RATIO] = c.gears[pl.gear - 1] ?? 0;
    p[L.SHIFTING] = pl.shiftTimer > 0 ? 1 : 0; p[L.LIMITER] = pl.rpm >= c.redline && pl.throttle > 0.5 ? 1 : 0;
    // the share of the drive that traction and stability control hold back
    const cut = pl.throttle > 0.05 ? 1 - saturate((pl.tcF ?? 1) * (pl.scCut ?? 1)) : 0;
    p[L.TC] = cut > 0.04 ? cut : 0;
    p[L.SPEED] = speed;
    p[L.BOOST] = c.boostPower > 0 ? saturate(pl.motorPower / c.boostPower) : 0; p[L.REGEN] = c.regenPower > 0 ? saturate(pl.regenPower / c.regenPower) : 0;
    p[L.FLOOR] = clamp(Math.sqrt((pl.floorPower || 0) / 350e3), 0, 1.3);      // (what is heard of rubbing goes with the power it takes: 1 at 350 kW, 14 kN at 300 km/h)
    p[L.DRAFT] = saturate(pl.draft);
    p[L.AIRBRAKE] = saturate(ae.airBrake);
    p[L.AERO_MOVE] = st.wing < 0 ? 0 : clamp(Math.abs(wing - st.wing) / Math.max(dt, 1e-3) * 0.5, 0, 1);
    st.wing = wing;
    const moving = smoothstep(2, 10, speed);
    // Water keeps the tread from sticking and letting go, which is what squeals; scrub and a locked tyre go dull.
    // (0.55 is a damp track with a dry line, where they still squeal a little; 0.85 is wet through)
    const wet = saturate(env.wet), dryGrip = 1 - 0.92 * smoothstep(0.15, 0.85, wet);
    let onKerb = 0;                                          // the largest load on a kerb, 1 at 4 kN
    for (let axle = 0; axle < 2; axle++) {
      let scrub = 0, squeal = 0, left = 0, right = 0, ang = 0;
      for (let side = 0; side < 2; side++) {
        const w = pl.wheels[axle * 2 + side];
        if (!w.onGround) continue;
        const lw = clamp(w.load / 4000, 0, 1.6), sf = clamp(w.surface | 0, 0, 4);
        // rolling noise: 3 dB per doubling of the load (about 2.7 kN a wheel at rest, 8 to 12 kN with full downforce)
        const roll = Math.min(1.4, Math.sqrt(Math.max(0, w.load) / 6000)) * 0.25;
        if (sf === 1) onKerb = Math.max(onKerb, Math.min(1.2, lw));
        if ((sf === 2 || sf === 3) && w.gravelFraction >= 0) {
          p[L.ROLL + 2] += roll * (1 - w.gravelFraction);
          p[L.ROLL + 3] += roll * w.gravelFraction;
        } else p[L.ROLL + sf] += roll;
        if (sf === 2 || sf === 3) continue;                  // loose surfaces have their own voices
        const slip = Math.abs(w.slip);
        // scrub's sound power follows the friction power: level with the root of the sliding speed (4 m/s: 6 degrees at 140 km/h)
        const rub = clamp(Math.sqrt(speed * Math.hypot(w.slipRatio, w.slipAngle) / 4), 0.5, 1.35);
        const sc = smoothstep(0.55, 1.0, slip) * (1 - 0.55 * smoothstep(1.15, 2.2, slip)) * Math.min(1.2, lw) * moving * rub * (1 - 0.5 * wet);
        const sq = smoothstep(1.0, 1.7, slip) * Math.min(1.3, lw) * moving * dryGrip;
        p[L.SKID] = Math.max(p[L.SKID], smoothstep(0.18, 0.6, Math.abs(w.slipRatio)) * Math.min(1.3, lw) * smoothstep(3, 12, speed) * (1 - 0.6 * wet));
        scrub = Math.max(scrub, sc); squeal = Math.max(squeal, sq);
        if (side === 0) left = sc + sq; else right = sc + sq;
        ang = Math.max(ang, Math.abs(w.slipAngle));
      }
      p[L.SCRUB_F + axle] = scrub;
      p[L.SQUEAL_F + axle] = squeal;
      p[L.SQPITCH_F + axle] = 0.84 + 0.28 * saturate(speed / 70) + 0.12 * saturate(ang / 0.25);
      p[L.PAN_F + axle] = 0.55 * (right - left) / (right + left + 1e-3);
    }
    // only a wheel on a kerb rattles (grass, gravel and paint rumble the car too);
    // a loaded outside wheel on an exit kerb pounds; the light inside one on an apex kerb only patters
    p[L.KERB] = onKerb > 0 ? saturate(pl.kerbRumble * (0.4 + 0.6 * onKerb)) : 0;
  } else {
    p[L.RUN] = p[L.SPEED] = p[L.THROTTLE] = p[L.BRAKE] = p[L.BOOST] = p[L.REGEN] = 0;
    p[L.KERB] = p[L.DRAFT] = p[L.SHIFTING] = p[L.TC] = p[L.LIMITER] = p[L.AIRBRAKE] = p[L.AERO_MOVE] = 0;
    st.wing = -1;
  }
  p[L.WIND] = env.wind;
  p[L.RAIN] = clamp(env.rain, 0, 4); p[L.WET] = saturate(env.wet);
  // space around the car: barrier distance and reflectivity per side, armco posts, the stands and buildings behind (surroundings.js),
  // the trees, a bridge overhead, or the closed hall it stands in
  p[L.WALL_L] = clamp(env.wallL, 0.5, 60); p[L.WALL_R] = clamp(env.wallR, 0.5, 60);
  p[L.REFL_L] = env.reflL; p[L.REFL_R] = env.reflR;
  p[L.FACE_L] = clamp(env.faceL ?? 60, 2, 60); p[L.FACE_R] = clamp(env.faceR ?? 60, 2, 60); p[L.FACEG_L] = env.faceGL || 0; p[L.FACEG_R] = env.faceGR || 0;
  p[L.TREES_L] = env.treesL || 0; p[L.TREES_R] = env.treesR || 0; p[L.OVER] = env.over || 0; p[L.HALL] = env.hall || 0;
  p[L.POSTS_L] = env.postsL ? 1 : 0; p[L.POSTS_R] = env.postsR ? 1 : 0;

  // ---- rivals: the loudest few at the listener get a voice; voices fade out before they are handed to another car
  const near = st.near, slots = st.slots, NV = slots.length;
  near.length = 0;
  for (const r of cars) {
    if (r === pl || !lit(r)) continue;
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
    if (d > 25) {
      let ds = Math.abs(r.s - env.s) % env.trackLen; if (ds > env.trackLen / 2) ds = env.trackLen - ds;
      occl = saturate((ds / d - 1.35) / 1.6);
    }
    const score = (0.4 + 0.6 * saturate(r.throttle)) * (1 - 0.6 * occl) / (d + 2);
    let k = near.length;
    if (k < NV) near.push(null); else if (score <= near[NV - 1].score) continue; else k = NV - 1;
    while (k > 0 && near[k - 1].score < score) { near[k] = near[k - 1]; k--; }
    near[k] = { r, d, id: r.index, dx, dy, dz, occl, score, used: false };
  }
  const kg = 1 - Math.exp(-clamp(dt, 1e-3, 0.05) / 0.08);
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
      const facing = -(r.fwd[0] * nx + r.fwd[1] * ny + r.fwd[2] * nz);   // -1: the listener is behind the car, where its outlets face
      target = Math.min(1, 7 / (d + 1)) * smoothstep(HEAR_RANGE, HEAR_RANGE * 0.72, d) * (1 - 0.55 * h.occl);
      p[o + L.R_RPM] = r.rpm; p[o + L.R_THROTTLE] = saturate(r.throttle); p[o + L.R_CYLINDERS] = voiceOf(r.p);
      p[o + L.R_PAN] = clamp(side * 0.9, -1, 1);
      p[o + L.R_DIST] = d;
      p[o + L.R_DDOT] = clamp((vsn - vln) / (1 + vsn / SOUND_SPEED), -200, 200);
      // air absorption (about 0.08 dB/m at 8 kHz) as a one-pole corner, plus occlusion and the back of the head
      const ab = Math.pow(10, 0.008 * d) - 1;
      p[o + L.R_LOWPASS] = clamp(8000 / Math.sqrt(Math.max(ab, 1e-4)), 1400, 18000) * (1 - 0.7 * h.occl) * (front < 0 ? 0.8 : 1);
      p[o + L.R_SEND] = clamp(0.1 + d / 250 + 0.3 * h.occl, 0, 0.7) * space;
      p[o + L.R_WHOOSH] = Math.pow(clamp(r.speed / 80, 0, 1.2), 1.8);      // (tyres 32 dB for ten times the speed, wind more)
      p[o + L.R_REAR] = saturate(0.5 - 0.5 * facing);
      p[o + L.R_CUT] = r.shiftTimer > 0 ? 1 : 0;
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
const defaultParams = ${defaultParams.toString()};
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
    this._kernel = null; this._initPromise = null; this._gen = 0;
    this.state = createAudioState();
    this._tick = 0; this._suspendTimer = 0; this._wakeBound = false; this._wake = () => this._resume();
  }

  // Must run inside a user gesture (click / key press). Resolves to true when audio is running.
  // Where a content policy refuses the worklet's module, the same kernel runs on the main thread in a ScriptProcessorNode.
  async init() {
    if (this.ok) return true;
    if (this._initPromise) return this._initPromise;
    this._initPromise = this._doInit();
    try { return await this._initPromise; }
    finally { this._initPromise = null; }
  }

  async _doInit() {
    const gen = this._gen;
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
        if (gen !== this._gen) { try { ctx.close(); } catch (e) { /* ignore */ } return false; }
        if (loaded) {
          node = new AudioWorkletNode(ctx, 'alpenglow-audio', { numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [2] });
          node.onprocessorerror = () => { this.dispose(); };
          node.connect(ctx.destination);
        }
      }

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

      if (gen !== this._gen) { try { node?.disconnect(); ctx.close(); } catch (e) { /* ignore */ } return false; }
      if (!node) throw new Error('No Web Audio synthesis node is available');
      this.ctx = ctx; this.node = node; this._kernel = kernel; this.ok = true; this.error = null;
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
    for (const k in VOLUMES) if (v[k] != null) this.state.params[VOLUMES[k]] = clamp(+v[k] || 0, 0, 1);
    this._post();
  }

  get paused() { return !this.state.params[L.LIVE]; }
  setPaused(paused) {
    paused = !!paused;
    if (paused === this.paused) return;
    this.state.params[L.LIVE] = paused ? 0 : 1;
    if (!this.ok) return;
    clearTimeout(this._suspendTimer);
    if (paused) {
      this._post();                                            // the kernel fades out over ~0.15 s, then the context sleeps
      this._suspendTimer = setTimeout(() => { if (this.paused && this.ok) { const pr = this.ctx.suspend(); if (pr && pr.catch) pr.catch(() => {}); } }, 220);
    } else { this._resume(); this._post(); }
  }

  update(dt, frame) {
    if (!this.ok) return;
    packParams(this.state, frame, dt);
    this._post();
    if ((++this._tick & 31) === 0) this._resume();
  }

  ui(kind) { if (this.paused) return; const k = UI_KINDS[kind]; if (k != null) { this._resume(); this._send(L.EV_UI, k, 0, 0); } }
  impact(strength, kind, pan) { this._send(L.EV_IMPACT, clamp(+strength || 0, 0, 1), IMPACT_KINDS[kind] == null ? 0 : IMPACT_KINDS[kind], clamp(+pan || 0, -1, 1)); }
  scrape(strength, pan) { this._send(L.EV_SCRAPE, clamp(+strength || 0, 0, 1), 0, clamp(+pan || 0, -1, 1)); }
  shift(up) { this._send(L.EV_SHIFT, up ? 1 : 0, 0, 0); }
  backfire(strength) { this._send(L.EV_BACKFIRE, strength == null ? 0.6 : clamp(+strength, 0, 1), 0, 0); }
  // a lightning strike dist metres off at bearing az (rad, from +x toward +z), heard from a camera (world matrix w):
  // the kernel holds it for the sound's time of flight
  thunder(dist, az, w, ground) {
    const dx = Math.cos(az), dz = Math.sin(az), pan = clamp(dx * w[0] + dz * w[2], -1, 1);
    this._send(L.EV_THUNDER, Math.max(+dist || 0, 0), pan, ground ? 1 : 0);
  }

  // Forwards one entry of race.events. isPlayer: the event concerns the human car (default true).
  event(ev, isPlayer) {
    if (!ev || !this.ok) return;
    const mine = isPlayer !== false, k = mine ? 1 : 0.35;
    const pan = ev.side == null ? 0 : (ev.side === 0 ? -0.5 : 0.5);     // sim sides: 0 = left wall (d >= 0), 1 = right wall
    switch (ev.type) {
      case 'shift': if (mine) this.shift(!!ev.up); break;
      case 'backfire': if (mine) this.backfire(0.6); break;
      // (the floor coming down on the road: one knock, as loud as it is fast. While it stays there it scrapes, L.FLOOR)
      case 'bottom': if (ev.hit > 0) this.impact(k * clamp(ev.hit / 0.35, 0, 1), 'bottom', 0); break;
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
    this._gen++;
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

export { GameAudio, createAudioState, packParams };
