// Local lights for dusk: static floodlights binned into a ground grid, plus a short list of moving lights
// (headlamps). The deferred lighting pass shadows them (lighting.js lampShadow); the haze, rain, spray, reflections
// and DDGI take them unshadowed.
import { gpu, uniformBuffer, storageBuffer } from '../gpu/device.js';
import { DEG } from '../core/math.js';
import { TERRAIN } from '../world/terrain/terraingen.js';

const MAX_DYNAMIC = 32;
const LIGHTS_PER_CELL = 32;    // static lights a cell of the ground grid can hold (the stadium straight needs ~25)
const CELL = 16, PER_CELL = LIGHTS_PER_CELL;      // (PER_CELL: a multiple of 8; a cell is PER_CELL / 8 vec4u of 16-bit indices)

// Needs PI and sat (WGSL_COMMON). The including shader declares lightU (LightU), staticLights (storage array<Light>)
// and lightCells (storage array<vec4u>: PER_CELL 16-bit indices per cell, eight to a vec4u).
const WGSL_LIGHTS_CORE = /* wgsl */`
struct Light {
  pos: vec4f,     // xyz position, w range (m)
  color: vec4f,   // rgb axial luminous intensity (cd), w kind: 0 point, 1 spot, 2 headlamp beam
  dir: vec4f,     // xyz axis, w cos(outer cone)
  prm: vec4f,     // x 1 / (cos inner - cos outer); y, z headlamp spread (tan) horizontal / vertical; w source radius (m)
}
struct LightU { head: vec4f, head2: vec4f, dyn: array<Light, ${MAX_DYNAMIC}> }   // head: grid origin xz, cell size, cells per side; head2: dynamic count, static level,
                                                                                    // 1 when some static lamps burn all day
// The light grid (Lights.build): a cell lists the lamps that reach it as 16-bit ids, two to a u32 (low half first),
// the lamps that burn all day first, then the strongest first, and 0xffff after the last. Walk it as
//   let cb = lampCell(p); if (cb >= 0) { for (var k = 0u; k < n; k++) { let id = cellLamp(cb, k);
//     if (id == 0xffffu) { break; } let lv = staticLampLevel(id); if (lv <= 0.0) { break; } ... } }
// (with the floodlights off, the rest of a list after its all-day lamps is dark).
// The first vec4u of p's cell, or -1 outside the grid or while no static lamp burns.
fn lampCell(p: vec3f) -> i32 {
  if (lightU.head2.y <= 0.0 && lightU.head2.z <= 0.5) { return -1; }
  let dim = i32(lightU.head.w);
  let c = vec2i(floor((p.xz - lightU.head.xy) / lightU.head.z));
  if (any(c < vec2i(0)) || any(c >= vec2i(dim))) { return -1; }
  return (c.y * dim + c.x) * ${PER_CELL / 8};
}
fn cellLamp(cb: i32, k: u32) -> u32 { return (lightCells[u32(cb) + (k >> 3u)][(k >> 1u) & 3u] >> ((k & 1u) * 16u)) & 0xffffu; }
// The lamp's level: the floodlights' dimmer, or 1 for a lamp that burns all day (a garage's work lights: a negative range marks them).
fn staticLampLevel(id: u32) -> f32 { return select(lightU.head2.y, 1.0, staticLights[id].pos.w < 0.0); }
fn lightIrradianceDir(l: Light, Ld: vec3f, d2: f32, r2: f32, minD2: f32) -> vec3f {
  var I = 1.0;
  if (l.color.w > 0.5) {
    let cd = dot(-Ld, l.dir.xyz);
    if (l.color.w < 1.5) {
      if (cd <= l.dir.w) { return vec3f(0.0); }
      I = sat((cd - l.dir.w) * l.prm.x); I = I * I * (3.0 - 2.0 * I);
    } else {
      if (cd <= 0.04) { return vec3f(0.0); }
      // wide flat beam with a hot centre, measured in the lamp's frame
      let up0 = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(l.dir.y) > 0.99);
      let right = normalize(cross(l.dir.xyz, up0));
      let up = cross(right, l.dir.xyz);
      let invCd = 1.0 / cd;
      let x = dot(-Ld, right) * invCd; let y = dot(-Ld, up) * invCd;
      let sx2 = l.prm.y * l.prm.y; let sy2 = l.prm.z * l.prm.z;
      let e0 = -(x * x) / sx2 - (y * y) / sy2;
      I = exp(e0) + 0.14 * exp(-(x * x) / (sx2 * 9.0) - (y * y) / (sy2 * 14.0));
      I *= 0.2 + 0.8 * smoothstep(0.1, -0.03, y);                    // cut-off above the beam axis
    }
    if (I <= 0.0005) { return vec3f(0.0); }
  }
  let win = sat(1.0 - (d2 * d2) / (r2 * r2));
  return l.color.rgb * (I * win * win / max(d2, minD2));
}
fn lightIrradiance(l: Light, d3: vec3f, d2: f32, minD2: f32) -> vec3f {
  let r2 = l.pos.w * l.pos.w;
  if (d2 >= r2 || d2 < 1e-8) { return vec3f(0.0); }
  return lightIrradianceDir(l, d3 * inverseSqrt(d2), d2, r2, minD2);
}
// Fast diffuse-only evaluation for off-screen secondary bounces (ssr.js shadeHit, ddgi.js shade): skips GGX BRDF.
fn evalLightDiffuse(l: Light, p: vec3f, N: vec3f, diffC: vec3f) -> vec3f {
  let d3 = l.pos.xyz - p;
  let d2 = dot(d3, d3);
  let r2 = l.pos.w * l.pos.w;
  if (d2 >= r2 || d2 < 1e-8) { return vec3f(0.0); }
  let invD = inverseSqrt(d2);
  let Ld = d3 * invD;
  let nl = dot(N, Ld);
  if (nl <= 0.0) { return vec3f(0.0); }
  let E = lightIrradianceDir(l, Ld, d2, r2, 0.3);
  return diffC * (nl / PI) * E;
}`;
// The lighting pass's lamps: the GGX BRDF, shadowed (lampShadow) where a lamp adds anything visible. Needs
// D_GGX / V_Smith / F_Schlick (WGSL_BRDF), view and lampShadow besides WGSL_LIGHTS_CORE.
const shadowedLamp = (l, s) =>
  `let e = evalLight(${l}, p, N, Vv, diffC, f0, rough, nv, wrap)${s}; if (max(e.r, max(e.g, e.b)) * view.preExp.x > 0.0004) { sum += e * lampShadow(${l}, p); } else { sum += e; }`;
const WGSL_LIGHTS_SHADOWED = /* wgsl */`
fn evalLight(l: Light, p: vec3f, N: vec3f, Vv: vec3f, diffC: vec3f, f0: vec3f, rough: f32, nv: f32, wrap: f32) -> vec3f {
  let d3 = l.pos.xyz - p;
  let d2 = dot(d3, d3);
  let r2 = l.pos.w * l.pos.w;
  if (d2 >= r2 || d2 < 1e-8) { return vec3f(0.0); }
  let invD = inverseSqrt(d2);
  let Ld = d3 * invD;
  let nl = dot(N, Ld);
  // Early backface reject BEFORE spot-cone / dual-exp headlamp / GGX BRDF (lossless: both diff and spec are 0).
  let wr = max(wrap, select(0.0, 0.2, l.color.w > 1.5));
  if (nl <= -wr) { return vec3f(0.0); }
  let E = lightIrradianceDir(l, Ld, d2, r2, 0.3);
  if (all(E <= vec3f(0.0))) { return vec3f(0.0); }
  let diff = sat((nl + wr) / (1.0 + wr));
  var spec = vec3f(0.0);
  if (nl > 0.0) {
    let hv = Ld + Vv;
    let H = hv * inverseSqrt(max(dot(hv, hv), 1e-8));
    let nh = sat(dot(N, H)); let vh = sat(dot(Vv, H));
    // widen the lobe by the source's angular size so small bright lamps do not sparkle
    let a0 = rough * rough;
    let a = sat(a0 + l.prm.w * (0.5 * invD) + 0.02);
    let norm = (a0 + 0.02) / a;
    spec = F_Schlick(f0, vh) * (D_GGX(nh, a) * V_Smith(nv, max(nl, 1e-3), a) * norm * norm * nl);
  }
  return (diffC / PI * diff + spec) * E;
}
fn localLightsShadowed(p: vec3f, N: vec3f, Vv: vec3f, diffC: vec3f, f0: vec3f, rough: f32, nv: f32, wrap: f32) -> vec3f {
  var sum = vec3f(0.0);
  let cb = lampCell(p);
  if (cb >= 0) {
    for (var k = 0u; k < ${PER_CELL}u; k++) {
      let id = cellLamp(cb, k);
      if (id == 0xffffu) { break; }
      let lv = staticLampLevel(id);
      if (lv <= 0.0) { break; }
      ${shadowedLamp('staticLights[id]', ' * lv')}
    }
  }
  let n = i32(lightU.head2.x);
  for (var i = 0; i < n; i++) {
    ${shadowedLamp('lightU.dyn[i]', '')}
  }
  return sum;
}`;
// Diffuse only, unshadowed. staticLightsDiffuse: the static lamps that burn now (ddgi.js takes these alone: the
// headlamps move faster than its probes follow).
const WGSL_LIGHTS_DIFFUSE = `${WGSL_LIGHTS_CORE}
fn staticLightsDiffuse(p: vec3f, N: vec3f, diffC: vec3f) -> vec3f {
  var sum = vec3f(0.0);
  let cb = lampCell(p);
  if (cb >= 0) {
    for (var k = 0u; k < ${PER_CELL}u; k++) {
      let id = cellLamp(cb, k);
      if (id == 0xffffu) { break; }
      let lv = staticLampLevel(id);
      if (lv <= 0.0) { break; }
      sum += evalLightDiffuse(staticLights[id], p, N, diffC) * lv;
    }
  }
  return sum;
}
fn localLightsDiffuse(p: vec3f, N: vec3f, diffC: vec3f) -> vec3f {
  var sum = staticLightsDiffuse(p, N, diffC);
  let n = i32(lightU.head2.x);
  for (var i = 0; i < n; i++) {
    sum += evalLightDiffuse(lightU.dyn[i], p, N, diffC);
  }
  return sum;
}`;

const cosd = (deg) => Math.cos(deg * DEG);

// A lamp's defaults (addStatic's form), read the same way by the shaders' packing, the CPU estimates and the clouds.
const OUTER_DEFAULT = 60;
const isSpot = (L) => (L.kind ?? 1) > 0;
const lampOuter = (L) => L.outer ?? OUTER_DEFAULT;
const lampInner = (L) => L.inner ?? lampOuter(L) * 0.55;
const lampAxis = (L) => L.dir || (L.at ? [L.at[0] - L.pos[0], L.at[1] - L.pos[1], L.at[2] - L.pos[2]] : [0, -1, 0]);   // (not unit)
const lampAim = (L) => L.at || [L.pos[0], L.pos[1] - 10, L.pos[2]];     // where the light lands: the aim point, or the ground below

// Scalar illuminance (lux) a list of lamps (addStatic's form) puts at p, unoccluded: the same falloff, cone and
// range window the shaders use.
function illuminance(lamps, p) {
  let e = 0;
  for (const L of lamps) {
    const dx = p[0] - L.pos[0], dy = p[1] - L.pos[1], dz = p[2] - L.pos[2], d2 = dx * dx + dy * dy + dz * dz, r2 = L.range * L.range;
    if (d2 > r2) continue;
    let I = 1;
    if (isSpot(L)) {
      const d = lampAxis(L);
      const c = (dx * d[0] + dy * d[1] + dz * d[2]) / ((Math.hypot(d[0], d[1], d[2]) || 1) * (Math.sqrt(d2) || 1));
      const co = cosd(lampOuter(L)), ci = cosd(lampInner(L));
      I = Math.min(1, Math.max(0, (c - co) / Math.max(ci - co, 1e-3))); I = I * I * (3 - 2 * I);
    }
    const win = Math.max(0, 1 - (d2 * d2) / (r2 * r2));
    e += L.cd * I * win * win / Math.max(d2, 1);
  }
  return e;
}

class Lights {
  constructor() {
    this.statics = [];
    this.data = new Float32Array(8 + MAX_DYNAMIC * 16);
    this.dynCount = 0;
    this.rainCars = new Set();
    this.level = 0;               // master dimmer of the static lights (0 by day)
    this.ubo = uniformBuffer('lights', this.data.byteLength);
    this.staticBuf = storageBuffer('static-lights', 64 * 4);
    this.cellBuf = null;
    this._allocCells();
    this.version = 0;
  }

  _allocCells() {
    this.dim = Math.ceil(TERRAIN.nearSize / CELL);
    if (this.cellBuf) this.cellBuf.destroy();
    this.cellBuf = storageBuffer('light-cells', this.dim * this.dim * PER_CELL * 2);
    gpu.device.queue.writeBuffer(this.cellBuf, 0, new Uint32Array(this.dim * this.dim * PER_CELL / 2).fill(0xffffffff));
  }

  // Drops the static lights and re-sizes the light grid for the current world (TERRAIN); call before a new world's addStatic().
  reset() {
    this.statics = [];
    if (this.staticBuf) this.staticBuf.destroy();
    this.staticBuf = storageBuffer('static-lights', 64 * 4);
    this._allocCells();
    this.version++;
  }

  // L: { pos, at (aim point) or dir, color [r,g,b] (tint), cd (axial candela), range, outer (cone half-angle, deg), inner, radius,
  // always (true: lit by day as well, not dimmed with the floodlights) }
  addStatic(L) { this.statics.push(L); }

  static pack(out, o, L) {
    const d = lampAxis(L), dl = Math.hypot(d[0], d[1], d[2]) || 1;
    const kind = L.kind ?? 1, outer = lampOuter(L), inner = lampInner(L);
    out[o] = L.pos[0]; out[o + 1] = L.pos[1]; out[o + 2] = L.pos[2]; out[o + 3] = L.always ? -L.range : L.range;
    out[o + 4] = L.color[0] * L.cd; out[o + 5] = L.color[1] * L.cd; out[o + 6] = L.color[2] * L.cd; out[o + 7] = kind;
    out[o + 8] = d[0] / dl; out[o + 9] = d[1] / dl; out[o + 10] = d[2] / dl; out[o + 11] = cosd(outer);
    out[o + 12] = 1 / Math.max(cosd(inner) - cosd(outer), 1e-3); out[o + 13] = L.spreadH ?? 0.5; out[o + 14] = L.spreadV ?? 0.12; out[o + 15] = L.radius ?? 0.3;
  }

  // Scalar illuminance (lux) the static lamps put at p, unoccluded and at full level: the incident-light reading the
  // exposure estimate needs under floodlights (the sun and sky terms alone know nothing of them).
  illuminanceAt(p) { return illuminance(this.statics, p); }

  // Uploads the static lights and bins them. Call after all addStatic().
  build() {
    const n = this.statics.length, dim = this.dim, T = TERRAIN;
    const arr = new Float32Array(Math.max(n, 1) * 16);
    // the lamps of each cell a lamp reaches (bins[binOf[cell]]), [id, score] in slot order (score: cd / d^2 at the cell,
    // kept as float32); a full cell gives the weakest slot below the newcomer's score to it
    const binOf = new Int32Array(dim * dim).fill(-1), bins = [], binCell = [];
    for (let i = 0; i < n; i++) {
      const L = this.statics[i];
      Lights.pack(arr, i * 16, L);
      const dx = arr[i * 16 + 8], dy = arr[i * 16 + 9], dz = arr[i * 16 + 10], co = cosd(Math.min(180, lampOuter(L) + 12));
      const gy = lampAim(L)[1], spot = isSpot(L);
      const c0x = Math.max(0, Math.floor((L.pos[0] - L.range - T.nearOrigin[0]) / CELL)), c1x = Math.min(dim - 1, Math.floor((L.pos[0] + L.range - T.nearOrigin[0]) / CELL));
      const c0z = Math.max(0, Math.floor((L.pos[2] - L.range - T.nearOrigin[1]) / CELL)), c1z = Math.min(dim - 1, Math.floor((L.pos[2] + L.range - T.nearOrigin[1]) / CELL));
      for (let cz = c0z; cz <= c1z; cz++) for (let cx = c0x; cx <= c1x; cx++) {
        const px = T.nearOrigin[0] + (cx + 0.5) * CELL - L.pos[0], pz = T.nearOrigin[1] + (cz + 0.5) * CELL - L.pos[2], py = gy - L.pos[1];
        const d2 = px * px + py * py + pz * pz, dist = Math.sqrt(d2);
        if (dist > L.range + CELL * 0.72) continue;
        if (spot && dist > CELL * 1.5 && (px * dx + py * dy + pz * dz) / dist < co) continue;
        const sc = L.cd / Math.max(d2, 1), c = cz * dim + cx;
        if (binOf[c] < 0) { binOf[c] = bins.length; bins.push([]); binCell.push(c); }
        const list = bins[binOf[c]];
        if (list.length < PER_CELL) { list.push([i, Math.fround(sc)]); continue; }
        let slot = -1, low = sc;
        for (let k = 0; k < PER_CELL; k++) if (list[k][1] < low) { low = list[k][1]; slot = k; }
        if (slot >= 0) list[slot] = [i, Math.fround(sc)];
      }
    }
    const W = PER_CELL / 2, cells = new Uint32Array(dim * dim * W).fill(0xffffffff);
    for (let b = 0; b < bins.length; b++) {
      const c = binCell[b], list = bins[b];
      // lamps that burn all day first, then strongest first (the fog reads only the first eight); empty slots last:
      // the shaders stop at the first one
      const always = (e) => (this.statics[e[0]].always ? 1 : 0);
      list.sort((a, b) => always(b) - always(a) || b[1] - a[1]);
      for (let k = 0; k < W; k++) cells[c * W + k] = (list[2 * k]?.[0] ?? 0xffff) | (list[2 * k + 1]?.[0] ?? 0xffff) << 16;
    }
    this.anyAlways = this.statics.some((L) => L.always);
    this.staticBuf.destroy();
    this.staticBuf = storageBuffer('static-lights', arr);
    gpu.device.queue.writeBuffer(this.cellBuf, 0, cells);
    this.version++;
  }

  // (rainCars: the cars whose rain light is among them, so the particles' own rear lamps do not count it twice)
  clearDynamic() { this.dynCount = 0; this.rainCars.clear(); }
  dynFree() { return MAX_DYNAMIC - this.dynCount; }
  addDynamic(L) {
    if (this.dynCount >= MAX_DYNAMIC) return;
    Lights.pack(this.data, 8 + this.dynCount * 16, L);
    this.dynCount++;
    if (L.rainCar !== undefined) this.rainCars.add(L.rainCar);
  }

  upload() {
    const u = this.data, T = TERRAIN;
    u[0] = T.nearOrigin[0]; u[1] = T.nearOrigin[1]; u[2] = CELL; u[3] = this.dim;
    u[4] = this.dynCount; u[5] = this.level; u[6] = this.anyAlways ? 1 : 0;
    gpu.device.queue.writeBuffer(this.ubo, 0, u, 0, 8 + Math.max(this.dynCount, 1) * 16);
  }
}

export { LIGHTS_PER_CELL, WGSL_LIGHTS_CORE, WGSL_LIGHTS_SHADOWED, WGSL_LIGHTS_DIFFUSE, Lights, illuminance, isSpot, lampOuter, lampAim };
