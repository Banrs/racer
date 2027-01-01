// Analytic multi-car airflow & wake field + compact toroidal ground-height map.
// Replaces the 17-pass 3D Navier-Stokes fluid grid with an exact analytic multi-car wake model:
//  - Ambient wind vector
//  - Per-car near & far wake velocity deficit (drag momentum deficit behind the rear wing)
//  - Counter-rotating Lamb-Oseen rear-wing tip vortices (upwash mushroom between vortices, rising downstream)
//  - Underfloor diffuser upwash ramp behind the rear axle
//  - Smooth ground-plane reflection so vortices spread laterally along the asphalt rather than piercing the road
// Infinite spatial resolution, 0 3D textures, 0 GPU compute passes, and batched low-churn ground height updates.
import { gpu, texture, uniformBuffer } from '../gpu/device.js';
import { WGSL_CAR_PROFILE } from './carProfile.js';
import { SURF } from '../world/track/track.js';

const GN = 128;                   // ground map cells per side
const GH = 2;                     // ground map cell size (m) -> 256 x 256 m coverage around camera
const GUST_STEP = 5;              // a second 128² grid covers the entire meadow range
const MAX_CARS = 20;              // matches race grid size
const CAR_F = 28;                 // floats per AirCar in uniform buffer

const WGSL_AIR_U = /* wgsl */`
// A car's frame at the rear axle on the road and its aero parameters:
// p: rear-axle midpoint on the road, w = speed (m/s)
// f: forward unit axis, w = half width (m)
// u: up unit axis, w = body height (m)
// r: right unit axis, w = rear overhang behind axle (m)
// v: car world velocity (m/s), w = length ahead of axle (m)
// k: x = wake deficit fraction, y = rear-wing tip-vortex circulation (m^2/s), z = half wing span (m), w = wing height (m)
// b: x = body half width (m), y = squared radius about the rear axle (m^2)
struct AirCar { p: vec4f, f: vec4f, u: vec4f, r: vec4f, v: vec4f, k: vec4f, b: vec4f }
struct AirU {
  wind: vec4f,     // ambient air velocity (m/s), w = active car count
  prm: vec4f,      // x = diffuser sin(angle), y = wake decay length (m), z = moving car bits
  gorg: vec4f,     // ground map's first cell (global xz, GH m cells), z = 1 when populated
  cars: array<AirCar, ${MAX_CARS}>,
}
`;

const WGSL_AIR = /* wgsl */`
const GN = ${GN};
const GMASK = ${GN - 1};
const GH = ${GH}.0;
${WGSL_AIR_U}
fn lambOseen2D(d: vec2f, gam: f32, rc2: f32) -> vec2f {
  let r2 = max(dot(d, d), 1e-4);
  return vec2f(-d.y, d.x) * (gam / (6.2831853 * r2) * (1.0 - exp(-r2 / rc2)));
}

// Analytic air velocity at world point p (m/s): ambient wind + wakes/vortices of nearby cars.
fn airAt(p: vec3f) -> vec3f {
  return airFrom(p, u32(airU.prm.z));
}

// Preserve car order: the moving-body term mixes with the flow accumulated so far.
fn airFrom(p: vec3f, mask: u32) -> vec3f {
  var u = airU.wind.xyz;
  for (var candidates = mask; candidates != 0u; candidates &= candidates - 1u) {
    let k = countTrailingZeros(candidates);
    let c = airU.cars[k];
    let sp = c.p.w;
    let d = p - c.p.xyz;
    let lz = -dot(d, c.f.xyz);                 // distance behind the rear axle
    if (lz < -c.v.w - 0.5 || lz > 55.0) { continue; }
    let lx = dot(d, c.r.xyz);
    let ly = dot(d, c.u.xyz);
    let hw = c.f.w; let ht = c.u.w; let rear = c.r.w;
    let s = max(lz - rear, 0.0);
    // Lateral & vertical bounding reject (wake widens gently downstream)
    let spread = 1.0 + s * 0.045;
    if (abs(lx) > hw * spread + 3.5 || ly < -0.5 || ly > ht * spread + 5.5) { continue; }

    // Inside / immediately around the moving body: air pushed along with car
    if (lz <= rear + 0.25) {
      let inBody = smoothstep(0.3, 0.0, max(max(abs(lx) - c.b.x, max(-c.v.w - lz, lz - rear)), max(ly - ht, -ly)));
      u = mix(u, c.v.xyz, inBody * 0.7);
      continue;
    }

    // Downstream decay & self-induced vortex rise (mushroom plume)
    let decay = exp(-s / max(airU.prm.y, 10.0));
    let ramp = smoothstep(0.0, 0.8, s);
    let rise = min(s * 0.065, 2.4);
    let wy = c.k.w + rise * 0.6;
    let halfSpan = c.k.z * (1.0 + s * 0.015);
    let coreR = 0.28 + s * 0.032;
    let rc2 = coreR * coreR;

    // 1. Velocity deficit (drag wake moving with the car, widening and lifting downstream)
    let wx = max(hw * (0.85 + s * 0.035), 0.5);
    let wh = max(ht * (0.7 + s * 0.03), 0.45);
    let gDef = exp(-sq(lx / wx) - sq((ly - (0.45 * ht + rise)) / wh));
    u += (c.v.xyz - airU.wind.xyz) * (c.k.x * gDef * decay * ramp);

    // 2. Counter-rotating rear-wing tip vortices + ground image vortices (prevents downwash piercing road)
    let gam = c.k.y * decay * ramp;
    let vL = lambOseen2D(vec2f(lx + halfSpan, ly - wy), gam, rc2);
    let vR = lambOseen2D(vec2f(lx - halfSpan, ly - wy), -gam, rc2);
    let vLg = lambOseen2D(vec2f(lx + halfSpan, ly + wy), -gam * 0.7, rc2 + 0.12);
    let vRg = lambOseen2D(vec2f(lx - halfSpan, ly + wy), gam * 0.7, rc2 + 0.12);
    let crossV = clamp(vL + vR + vLg + vRg, vec2f(-22.0), vec2f(22.0));
    // (the pair draws air in along the road toward the centre line, and with its mirror image under the road that
    // inwash is at its strongest on the surface itself. Part of it is spent in the ground's boundary layer and the
    // slow wakes of the tyres, but the rest gathers what the rear tyres throw up in behind the diffuser, where the
    // upwash between the vortices lifts it: the plume behind a car in the wet is fullest on its centre line, a
    // column rising behind the wing, not two trails with clear road between them)
    u += c.r.xyz * (crossV.x * mix(0.5, 1.0, smoothstep(0.0, 0.6 * wy, ly))) + c.u.xyz * crossV.y;

    // 3. Diffuser upwash jet behind the rear floor
    if (s < 14.0) {
      let gDiff = exp(-sq(lx / (0.75 * hw * spread)) - sq((ly - 0.15 - s * 0.12) / (0.45 + s * 0.08))) * exp(-s * 0.22);
      u += c.u.xyz * (sp * (1.0 - c.k.x) * airU.prm.x * gDiff * ramp);
    }
  }
  return u;
}

// Road surface under xz: (height, surfaceType: 0 asphalt, 1 kerb, 2 grass, 3 gravel, 4 run-off), bilinear height.
// Returns (-1e9, 0) outside the map.
fn groundAt(xz: vec2f) -> vec2f {
  let c = xz / GH - airU.gorg.xy - 0.5;
  if (airU.gorg.z < 0.5 || any(c < vec2f(0.0)) || any(c > vec2f(f32(GN) - 1.0))) { return vec2f(-1e9, 0.0); }
  let i = vec2i(floor(c)); let f = c - vec2f(i);
  let g0 = vec2i(airU.gorg.xy) + i;
  let x0 = g0.x & i32(GMASK); let z0 = g0.y & i32(GMASK);
  let x1 = (x0 + 1) & i32(GMASK); let z1 = (z0 + 1) & i32(GMASK);
  let a = textureLoad(groundTex, vec2i(x0, z0), 0).xy;
  let b = textureLoad(groundTex, vec2i(x1, z0), 0).xy;
  let cc = textureLoad(groundTex, vec2i(x0, z1), 0).xy;
  let d = textureLoad(groundTex, vec2i(x1, z1), 0).xy;
  let h = mix(mix(a.x, b.x, f.x), mix(cc.x, d.x, f.x), f.y);
  let ty = select(select(a.y, b.y, f.x > 0.5), select(cc.y, d.y, f.x > 0.5), f.y > 0.5);
  return vec2f(h, ty);
}

${WGSL_CAR_PROFILE}
// AirCar uses the rear axle as origin. The shared profile uses the centre of the footprint.
fn rainHitsCar(c: AirCar, l: vec3f, v: vec3f, end: f32) -> bool {
  let p = l - vec3f(0.0, 0.0, 0.5 * (c.r.w - c.v.w));
  return carProfile(p, v, end, vec3f(c.b.x, c.u.w, 0.5 * (c.r.w + c.v.w))).x <= 1.0;
}
// Return the impact point in the car's local frame (x right, y up, z behind rear axle).
fn carHit(p: vec3f, q: ptr<function, vec3f>) -> i32 {
  let n = i32(airU.wind.w);
  for (var k = 0; k < n; k++) {
    let c = airU.cars[k];
    let d = p - c.p.xyz;
    if (dot(d, d) > c.b.y) { continue; }
    let l = vec3f(dot(d, c.r.xyz), dot(d, c.u.xyz), -dot(d, c.f.xyz));
    if (abs(l.x) < c.b.x && l.y > 0.05 && l.y < c.u.w && l.z > -c.v.w && l.z < c.r.w && rainHitsCar(c, l, vec3f(0.0), 0.0)) {
      *q = l; return k;
    }
  }
  return -1;
}`;

// What a car's passing does to the grass beside its path: the nose shoulders the air aside, then the car drags it along,
// a gust that shakes and dies away within a second (Baker 2001, 'Flow and dispersion in ground vehicle wakes'). A
// bend, as a share of the blade's height, on ground point p, `ago` seconds back.
const WGSL_CAR_GUST = /* wgsl */`
@group(1) @binding(2) var gustGrid: texture_2d<u32>;
fn gustMask(p: vec3f) -> u32 {
  if (airU.prm.z == 0.0) { return 0u; }
  let cell = vec2i(floor((p.xz - view.camPos.xz) / ${GUST_STEP}.0)) + vec2i(${GN / 2});
  if (any(vec2u(cell) >= vec2u(${GN}))) { return u32(airU.prm.z); }
  return textureLoad(gustGrid, cell, 0).r;
}
fn carGust(c: AirCar, p: vec3f, ago: f32, t: f32) -> vec3f {
  let d = p - (c.p.xyz - c.v.xyz * ago);
  let x = dot(d, c.r.xyz); let s = dot(d, c.f.xyz);
  let past = (c.v.w - s) / c.p.w;                              // seconds since the nose went by
  let side = max(abs(x) - c.b.x, 0.0);
  if (past < -0.05 || past > 1.6 || side > 8.0 || abs(d.y) > 4.0) { return vec3f(0.0); }
  let force = min(c.p.w / 60.0, 1.2) * exp(-side / 2.2);
  let drag = smoothstep(0.03, 0.12, past) * exp(-past / 0.42);
  let shake = sin(31.0 * t + 1.9 * s + 2.7 * x) * 0.6 + sin(19.0 * t - 1.1 * s + 4.1 * x) * 0.4;
  return force * (c.f.xyz * (drag * (1.1 + 0.4 * shake))
     + c.r.xyz * (sign(x) * (0.8 * exp(-sq((past - 0.01) / 0.03)) - drag * 0.35 * (1.0 - shake))));
}
struct Gust { now: vec3f, prev: vec3f }
fn wake(p: vec3f) -> Gust {
  var g: Gust;
  for (var mask = gustMask(p); mask != 0u; mask &= mask - 1u) {
    let c = airU.cars[countTrailingZeros(mask)];
    g.now += carGust(c, p, 0.0, view.camPos.w);
    g.prev += carGust(c, p, view.camFwd.w, view.camPos.w - view.camFwd.w);
  }
  return g;
}`;

// Shared closed-cabin clip helpers for particles.js (u = 'pu') and rain.js (u = 'ru').
const WGSL_CABIN = (u) => /* wgsl */`
fn toCar(p: vec3f) -> vec3f {
  return vec3f(dot(${u}.cab[0].xyz, p) + ${u}.cab[0].w, dot(${u}.cab[1].xyz, p) + ${u}.cab[1].w, dot(${u}.cab[2].xyz, p) + ${u}.cab[2].w);
}
fn outsideCabin(a: vec3f, b: vec3f) -> vec2f {
  if (${u}.cabLo.w < 0.5) { return vec2f(0.0, 1.0); }
  let la = toCar(a); let lb = toCar(b);
  var s0 = 0.0; var s1 = 1.0;
  for (var k = 0; k < 7; k++) {
    var f0: f32; var f1: f32;
    if (k < 3) { f0 = ${u}.cabLo[k] - la[k]; f1 = ${u}.cabLo[k] - lb[k]; }
    else if (k < 6) { f0 = la[k - 3] - ${u}.cabHi[k - 3]; f1 = lb[k - 3] - ${u}.cabHi[k - 3]; }
    else { f0 = dot(${u}.cabCut.xyz, la) + ${u}.cabCut.w; f1 = dot(${u}.cabCut.xyz, lb) + ${u}.cabCut.w; }
    if (f0 > 0.0 && f1 > 0.0) { return vec2f(0.0, 1.0); }
    if (f0 > 0.0) { s0 = max(s0, f0 / (f0 - f1)); } else if (f1 > 0.0) { s1 = min(s1, f0 / (f0 - f1)); }
  }
  if (s0 >= s1) { return vec2f(0.0, 1.0); }
  return select(vec2f(s1, 1.0), vec2f(0.0, s0), s0 > 1.0 - s1);
}`;

class AirFlow {
  constructor() {
    this.data = new Float32Array(12 + MAX_CARS * CAR_F);
    this.clear();
    this._scratch = new Float32Array(GN * GN * 2);
    this.gustBits = new Uint32Array(GN * GN);
  }

  clear() {
    this.carCount = this.moving = 0;
    this.gorg = this._track = null;
    this.hint = -1; this._q = {};
  }

  async init() {
    const U = GPUTextureUsage;
    this.ground = texture('air-ground', 'rg32float', GN, GN, { usage: U.TEXTURE_BINDING | U.COPY_DST });
    this.groundView = this.ground.createView();
    this.gustGrid = texture('gust-grid', 'r32uint', GN, GN, { usage: U.TEXTURE_BINDING | U.COPY_DST });
    this.gustView = this.gustGrid.createView();
    this.ubo = uniformBuffer('air-u', this.data.byteLength);
  }

  // Update toroidal ground-height map (only newly exposed strips, batched with zero per-frame allocations).
  // Another circuit invalidates the whole map.
  _ground(track, cx, cz) {
    if (track !== this._track) { this._track = track; this.gorg = null; this.hint = -1; }
    const gx = Math.floor(cx / GH) - (GN >> 1), gz = Math.floor(cz / GH) - (GN >> 1);
    const old = this.gorg;
    if (old && gx === old[0] && gz === old[1]) return;
    const dev = gpu.device, q = this._q, scr = this._scratch;
    const writeRect = (x0, z0, w, h) => {
      if (w <= 0 || h <= 0) return;
      for (let j = 0; j < h; j++) {
        const wz = (z0 + j + 0.5) * GH;
        const row = j * w * 2;
        for (let i = 0; i < w; i++) {
          const wx = (x0 + i + 0.5) * GH;
          let y, type;
          if (track.surveyRoad) {                                 // as Track.surface has it, without the place on the lap
            const g = track.surveyedGround(wx, wz);
            y = g.y; type = g.material < 0 ? SURF.GRASS : g.material;
          } else {
            track.surface(wx, wz, this.hint, q);
            this.hint = q.i; y = q.y; type = q.type;
          }
          scr[row + i * 2] = y;
          scr[row + i * 2 + 1] = type;
        }
      }
      // Split across toroidal X and Z wrap boundaries (at most 4 batched writeTexture calls!)
      const tx0 = ((x0 % GN) + GN) % GN, tz0 = ((z0 % GN) + GN) % GN;
      const w1 = Math.min(w, GN - tx0), w2 = w - w1;
      const h1 = Math.min(h, GN - tz0), h2 = h - h1;
      const bpr = w * 8;
      if (w1 > 0 && h1 > 0) dev.queue.writeTexture({ texture: this.ground, origin: [tx0, tz0] }, scr, { offset: 0, bytesPerRow: bpr }, [w1, h1]);
      if (w2 > 0 && h1 > 0) dev.queue.writeTexture({ texture: this.ground, origin: [0, tz0] }, scr, { offset: w1 * 8, bytesPerRow: bpr }, [w2, h1]);
      if (w1 > 0 && h2 > 0) dev.queue.writeTexture({ texture: this.ground, origin: [tx0, 0] }, scr, { offset: h1 * bpr, bytesPerRow: bpr }, [w1, h2]);
      if (w2 > 0 && h2 > 0) dev.queue.writeTexture({ texture: this.ground, origin: [0, 0] }, scr, { offset: h1 * bpr + w1 * 8, bytesPerRow: bpr }, [w2, h2]);
    };
    if (!old || Math.abs(gx - old[0]) >= GN || Math.abs(gz - old[1]) >= GN) {
      this.hint = -1;
      writeRect(gx, gz, GN, GN);
    } else {
      const dx = gx - old[0], dz = gz - old[1];
      if (dx > 0) writeRect(old[0] + GN, gz, dx, GN);
      else if (dx < 0) writeRect(gx, gz, -dx, GN);
      const rx0 = dx > 0 ? gx : gx - dx, rw = GN - Math.abs(dx);
      if (rw > 0) {
        if (dz > 0) writeRect(rx0, old[1] + GN, rw, dz);
        else if (dz < 0) writeRect(rx0, gz, rw, -dz);
      }
    }
    if (!this.gorg) this.gorg = [gx, gz];
    else { this.gorg[0] = gx; this.gorg[1] = gz; }
  }

  // Scan the two horizontal slabs from carGust once per car. Enlarge by
  // the cell, the possible height on a bank and the motion since the last
  // frame. The vertex shader still evaluates both wakes at the blade itself.
  _gusts(cam, dt) {
    const a = this.data, step = GUST_STEP, bits = this.gustBits;
    bits.fill(0);
    for (let i = 0; i < this.carCount; i++) {
      if (!(this.moving & (1 << i))) continue;
      const o = 12 + i * CAR_F, speed = a[o + 3];
      const fx = a[o + 4], fz = a[o + 6], rx = a[o + 12], rz = a[o + 14];
      const dx = a[o + 16] * dt / 2, dz = a[o + 18] * dt / 2;
      const cx = (a[o] - cam[0] - dx) / step + (GN - 1) / 2, cz = (a[o + 2] - cam[2] - dz) / step + (GN - 1) / 2;
      const forward = (a[o + 19] - 0.775 * speed) / step;
      const extent = (0.825 * speed + 4 * Math.abs(a[o + 5]) + Math.abs(dx * fx + dz * fz) + 0.05) / step + 0.5 * (Math.abs(fx) + Math.abs(fz));
      const width = (8.05 + a[o + 24] + 4 * Math.abs(a[o + 13]) + Math.abs(dx * rx + dz * rz)) / step + 0.5 * (Math.abs(rx) + Math.abs(rz));
      // A parallel slab covers the whole row or none of it.
      const f = 1 / (fx || 1e-12), r = 1 / (rx || 1e-12), fw = Math.abs(f) * extent, rw = Math.abs(r) * width;
      for (let z = 0; z < GN; z++) {
        const u = cx + (forward - fz * (z - cz)) * f, v = cx - rz * (z - cz) * r;
        const lo = Math.ceil(Math.max(0, u - fw, v - rw)), hi = Math.min(GN - 1, u + fw, v + rw);
        for (let x = lo; x <= hi; x++) bits[z * GN + x] |= 1 << i;
      }
    }
    return bits;
  }

  update(cam, wind, track, dt = 1 / 60) {
    // (the ground under every car whose spray is simulated, from 90 m behind the camera to 170 m ahead: off the map
    // the drops never splash and the puffs have no road to skim)
    const cx = cam[0] + cam[3] * 40, cz = cam[2] + cam[4] * 40;
    if (track) this._ground(track, cx, cz);
    if (this.moving && this.gustGrid) gpu.device.queue.writeTexture({ texture: this.gustGrid },
      this._gusts(cam, Math.max(dt, 1e-4)), { bytesPerRow: GN * 4 }, [GN, GN]);
    const u = this.data;
    u[0] = wind[0]; u[1] = wind[1]; u[2] = wind[2]; u[3] = this.carCount;
    u[4] = Math.sin(17 * Math.PI / 180); u[5] = 28.0; u[6] = this.moving; u[7] = 0;
    u[8] = this.gorg ? this.gorg[0] : 0; u[9] = this.gorg ? this.gorg[1] : 0; u[10] = track ? 1 : 0; u[11] = 0;
    gpu.device.queue.writeBuffer(this.ubo, 0, u, 0, 12 + this.carCount * CAR_F);
  }

  setCars(list) {
    const c = this.data;
    let n = 0, moving = 0;
    for (let i = 0; i < list.length && n < MAX_CARS; i++) {
      const e = list[i];
      const o = 12 + n * CAR_F, sp = Math.hypot(e.v[0], e.v[1], e.v[2]);
      const hw = e.width * 0.5, ht = e.height, span = e.span, rho = 1.2;
      const deficit = Math.min(0.6, e.cd / (2 * e.width * Math.max(ht, 0.8)) * 1.7);
      const gam = sp > 3 ? (e.df / 3) / (rho * sp * span) : 0;
      c[o] = e.a[0]; c[o + 1] = e.a[1]; c[o + 2] = e.a[2]; c[o + 3] = sp;
      c[o + 4] = e.f[0]; c[o + 5] = e.f[1]; c[o + 6] = e.f[2]; c[o + 7] = hw;
      c[o + 8] = e.u[0]; c[o + 9] = e.u[1]; c[o + 10] = e.u[2]; c[o + 11] = ht;
      c[o + 12] = e.r[0]; c[o + 13] = e.r[1]; c[o + 14] = e.r[2]; c[o + 15] = e.rear;
      c[o + 16] = e.v[0]; c[o + 17] = e.v[1]; c[o + 18] = e.v[2]; c[o + 19] = e.front;
      c[o + 20] = deficit; c[o + 21] = gam; c[o + 22] = span * 0.5; c[o + 23] = e.wingH;
      c[o + 24] = e.body ?? hw;
      // Conservative sphere around the same slab tested in rain.js. Pad for
      // basis rounding and the tiny non-zero substitute for parallel rays.
      c[o + 25] = (Math.hypot(c[o + 24], ht, Math.max(e.front, e.rear)) + 0.025) ** 2;
      if (c[o + 3] >= 2) moving |= 1 << n;   // all 20 bits are exact in f32
      n++;
    }
    this.carCount = n; this.moving = moving;
  }
}

export { AirFlow, WGSL_AIR, WGSL_AIR_U, WGSL_CAR_GUST, WGSL_CABIN, GN as GROUND_CELLS, GUST_STEP };
