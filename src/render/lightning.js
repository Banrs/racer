// Lightning: what a strike (sim/weather.js) does to the picture.
//
// A flash is a train of return strokes, typically three to five some 40-100 ms apart, the first the strongest, each
// a current pulse of tens of microseconds whose channel and the cloud around it glow for some tens of milliseconds
// (Rakov & Uman 2003, "Lightning: physics and effects"), with a faint stepped leader before the first. The lamp the
// scene sees is the cloud deck lit from within: a bright dome toward the strike. Its illuminance at the ground and
// its bearing go to the View (prevDt.z, prevDt.w), and lighting.js adds that dome over every surface, as the sky's own
// light is added (occluded as it is), over the sky and over the rain-laden air.
//
// A strike to ground also shows its channel: a tortuous, branching path from the cloud base down to the ground,
// drawn here as camera-facing ribbons over the lit scene with its real depth tested (a hill or a tree in front hides
// it), a white-hot core a pixel or two wide and a halo of the rain scattering its light, both dimmed by the air
// between. The channel keeps a dull glow between strokes (continuing current) and goes out with the last.
import { gpu, renderPipeline, shader, uniformBuffer, buffer, bindGroup } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, transparentTargets, DEPTH_READ } from './common.js';
import { mulberry32 } from '../core/math.js';

// A sub-frame stroke can exceed a dark-adapted road by four orders of
// magnitude. Give the flash its own highlight shoulder in exposed units,
// before it can saturate the scene, the bloom pyramid and the iris meter.
// The narrow channel gets substantially more headroom than the whole sky.
function flashRadiance(light, exposure, limit) {
  return light / (1 + light * exposure / limit);
}

const SEGS = 320;                  // channel segments the buffer holds (a main channel of ~90 and its branches)
const CORE_NITS = 2.5e5;           // the core's radiance at the peak of the first stroke (it saturates and blooms)

const WGSL = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
struct BoltU { glow: vec4f, tint: vec4f }   // glow: x = stroke envelope, y = visibility (m), z = halo share, w = core nits
struct Seg { a: vec4f, b: vec4f }            // a.xyz, a.w = width (m); b.xyz, b.w = brightness (0..1)
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> bu: BoltU;
@group(0) @binding(2) var<storage, read> segs: array<Seg>;

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) x: f32,
  @location(1) @interpolate(flat) k: vec2f,   // x = brightness after the air, y = share of the quad the core takes
}
struct FOut { @location(0) color: vec4f, @location(1) vel: vec4f, @location(2) mask: vec4f }

// Each segment is a quad expanded on the screen (a segment pointing at the eye stays a dot, not a card turned edge on).
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  var o: VOut;
  let id = vi % 6u;
  let c = vec2f(select(-1.0, 1.0, id == 1u || id == 2u || id == 4u), select(0.0, 1.0, id == 2u || id == 4u || id == 5u));
  let s = segs[ii];
  let ca = view.viewProj * vec4f(s.a.xyz, 1.0); let cb = view.viewProj * vec4f(s.b.xyz, 1.0);
  if (s.b.w <= 0.0 || ca.w < 1.0 || cb.w < 1.0) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); return o; }
  let hs = view.size.xy * 0.5;
  let sa = ca.xy / ca.w * hs; let sb = cb.xy / cb.w * hs;   // pixels from the centre
  let ln = length(sb - sa);
  let d = select(vec2f(0.0, 1.0), (sb - sa) / ln, ln > 1e-3);
  let n = vec2f(-d.y, d.x);
  let dist = length(0.5 * (s.a.xyz + s.b.xyz) - view.camPos.xyz);
  let px = dist * view.misc.y * 2.0 / view.size.y;          // a pixel's width there (m)
  let core = max(s.a.w / px, 1.1);                           // the core's half width (px)
  let half = core * 7.0 + 1.0;                                // the halo reaches well past the core
  let q = mix(ca, cb, c.y);
  let sp = mix(sa - d * core, sb + d * core, c.y) + n * (c.x * half);
  o.pos = vec4f(sp / hs * q.w, q.z, q.w);
  o.x = c.x;
  o.k = vec2f(s.b.w * exp(-dist / bu.glow.y), core / half);
  return o;
}

@fragment fn fs(in: VOut) -> FOut {
  var o: FOut;
  let x = abs(in.x) / in.k.y;                                 // in core widths from the channel's axis
  let core = exp(-x * x * 2.0);
  let halo = exp(-x * 0.55) * bu.glow.z;
  let L = bu.tint.rgb * (bu.glow.w * bu.glow.x * in.k.x) * (core + halo);
  o.color = vec4f(hdr3(L * view.preExp.x), 0.0);
  o.vel = vec4f(0.0);
  o.mask = vec4f(sat(core * in.k.x * bu.glow.x), 0.0, 0.0, 0.0);
  return o;
}`;

// a stroke's light over time: a fast rise, then the channel's and the cloud's afterglow
const pulse = (x, tau) => (x < 0 ? 0 : (1 - Math.exp(-x / 0.0015)) * Math.exp(-x / tau));

class Lightning {
  constructor() {
    this.flashes = [];
    this.clock = 0;
    this.u = new Float32Array(8);
    this.segs = new Float32Array(SEGS * 8);
    this.nSegs = 0;
    this.bolt = null;            // the flash whose channel is drawn
    this.boltGlow = 0;
  }

  async init() {
    const module = shader('lightning', WGSL);
    const targets = transparentTargets();
    targets[0] = { ...targets[0], blend: { color: { srcFactor: 'one', dstFactor: 'one' }, alpha: { srcFactor: 'zero', dstFactor: 'one' } } };
    targets[1] = { ...targets[1], writeMask: 0 };
    this.pipeline = await renderPipeline({
      label: 'lightning', layout: 'auto',
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets },
      primitive: { topology: 'triangle-list' },
      depthStencil: DEPTH_READ,
    });
    this.ubo = uniformBuffer('lightning-u', this.u.byteLength);
    this.buf = buffer('lightning-segs', this.segs.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
  }

  clear() { this.flashes.length = 0; this.bolt = null; this.boltGlow = 0; }

  // A strike seen from cam (world position): its strokes, the illuminance its lit cloud puts on the ground (lux at
  // the peak of the first stroke), and for a strike to ground, the channel from the cloud base (world y) down.
  strike(s, cam, cloudBase) {
    const rnd = mulberry32(s.seed), strokes = [];
    let t = 0.04 + 0.05 * rnd();                                // (the leader's descent before the first)
    for (let k = 0; k < s.strokes; k++) {
      strokes.push([t, k === 0 ? 1 : 0.35 + 0.45 * rnd()]);
      t += 0.04 + 0.07 * rnd();
    }
    const near = 3000 / Math.max(s.dist, 400);
    const E0 = s.ground ? Math.min(2600 * Math.pow(near, 1.5), 45000) : Math.min(1100 * Math.pow(near, 1.3), 14000);
    const f = { t0: this.clock, strokes, E0, az: s.az, end: t + 0.35, ground: s.ground };
    this.flashes.push(f);
    if (s.ground && (!this.bolt || E0 >= this.bolt.E0 * 0.5)) { this.bolt = f; this._channel(s, cam, cloudBase, rnd); }
  }

  // The channel: a walk from the cloud base toward the ground point, each step turned up to ~35 degrees off the
  // line to its target (lightning's tortuosity), with branches that fork off downward and die out in the air.
  _channel(s, cam, cloudBase, rnd) {
    const S = this.segs;
    let n = 0;
    const gx = cam[0] + Math.cos(s.az) * s.dist, gz = cam[2] + Math.sin(s.az) * s.dist, gy = cam[1] - 60;
    const top = cam[1] + Math.min(Math.max(cloudBase - cam[1], 600), 2200);
    const push = (a, b, w, br) => {
      if (n >= SEGS) return false;
      const o = n++ * 8;
      S[o] = a[0]; S[o + 1] = a[1]; S[o + 2] = a[2]; S[o + 3] = w; S[o + 4] = b[0]; S[o + 5] = b[1]; S[o + 6] = b[2]; S[o + 7] = br;
      return true;
    };
    const walk = (p, target, steps, w, br, depth) => {
      for (let i = 0; i < steps; i++) {
        const left = steps - i, dx = target[0] - p[0], dy = target[1] - p[1], dz = target[2] - p[2];
        const d = Math.hypot(dx, dy, dz) || 1, len = d / left * (0.6 + 0.8 * rnd());
        let ux = dx / d + (rnd() * 2 - 1) * 0.55, uy = dy / d + (rnd() * 2 - 1) * 0.15, uz = dz / d + (rnd() * 2 - 1) * 0.55;
        const ul = Math.hypot(ux, uy, uz);
        const q = [p[0] + ux / ul * len, p[1] + uy / ul * len, p[2] + uz / ul * len];
        if (!push(p, q, w, br)) return;
        if (depth < 2 && rnd() < (depth ? 0.06 : 0.11)) {
          // a branch: off down and outward, a share of the way to the ground, fainter and thinner as it goes
          const reach = (q[1] - gy) * (0.25 + 0.4 * rnd()), a = rnd() * 6.2832;
          const bt = [q[0] + Math.cos(a) * reach * 0.8, q[1] - reach, q[2] + Math.sin(a) * reach * 0.8];
          walk(q, bt, 6 + Math.floor(rnd() * (depth ? 8 : 16)), w * 0.5, br * (0.3 + 0.2 * rnd()), depth + 1);
        }
        p = q;
      }
    };
    walk([gx + (rnd() * 2 - 1) * 300, top, gz + (rnd() * 2 - 1) * 300], [gx, gy, gz], 70 + Math.floor(rnd() * 30), 0.9, 1, 0);
    this.nSegs = n;
    this._dirty = true;
  }

  // dt: wall-clock seconds; r: the renderer (r.flash: [illuminance, bearing] for the View); rate: rain (mm/h)
  update(dt, r, rate = 0) {
    this.clock += Math.max(dt, 0);
    let E = 0, best = -1, az = r.flash[1], glow = 0;
    for (let i = this.flashes.length - 1; i >= 0; i--) {
      const f = this.flashes[i], x = this.clock - f.t0;
      if (x > f.end) { this.flashes.splice(i, 1); if (f === this.bolt) this.bolt = null; continue; }
      let env = 0.04 * Math.min(1, x / f.strokes[0][0]) * (x < f.strokes[0][0] ? 1 : 0);      // the leader
      let ch = 0;
      for (const [ts, pk] of f.strokes) { env += pk * pulse(x - ts, 0.03); ch += pk * pulse(x - ts, 0.05); }
      // (between strokes the channel keeps a dull glow, a continuing current, that dies with the last)
      if (x > f.strokes[0][0]) ch = Math.max(ch, 0.012 * Math.exp(-Math.max(0, x - f.strokes[f.strokes.length - 1][0]) / 0.06));
      const e = f.E0 * env;
      E += e;
      if (e > best) { best = e; az = f.az; }
      if (f === this.bolt) glow = ch;
    }
    r.flash[0] = E; r.flash[1] = az;
    this.boltGlow = glow;
    // the air between: a few kilometres of visibility in rain, less in a downpour
    this.vis = 9000 / Math.sqrt(1 + Math.max(rate, 0) / 6);
  }

  get hasWork() { return !!this.bolt && this.boltGlow > 0.003; }

  draw(pass, r) {
    if (!this.hasWork || !this.pipeline) return;
    const u = this.u, q = gpu.device.queue;
    // (the rain scatters the channel's light into a halo: more of it the harder it rains)
    u[0] = this.boltGlow; u[1] = this.vis; u[2] = 0.035 + 0.1 * (1 - Math.exp(-r.rain * 2)); u[3] = flashRadiance(CORE_NITS, r.preExp * 8, 44);
    u[4] = 0.88; u[5] = 0.92; u[6] = 1.0; u[7] = 0;
    q.writeBuffer(this.ubo, 0, u);
    if (this._dirty) { q.writeBuffer(this.buf, 0, this.segs, 0, this.nSegs * 8); this._dirty = false; }
    if (this._groupUbo !== r.main.ubo) { this._groupUbo = r.main.ubo; this.group = bindGroup(this.pipeline, 0, [r.main.ubo, this.ubo, { buffer: this.buf }], 'lightning'); }
    pass.setPipeline(this.pipeline); pass.setBindGroup(0, this.group);
    pass.draw(6, this.nSegs);
  }
}

export { Lightning, flashRadiance };
