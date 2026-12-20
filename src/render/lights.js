// Static floodlights use a ground grid. The first dynamic entries are the followed car's projectors,
// then one combined beam per rival, rain lamps and sparks. All passes share the same angular response.
import { gpu, uniformBuffer, storageBuffer } from '../gpu/device.js';
import { staticSectors, indexStaticShadows } from './carProfile.js';
import { DEG } from '../core/math.js';
import { TERRAIN } from '../world/terrain/terraingen.js';

const MAX_DYNAMIC = 32;
// A light occupies an interval on each axis. Intersect five 32-bit masks
// at the shading point. The outer bins extend to infinity, so a reflection,
// mirror or distant fog sample can always look outside the local grid.
const SLICES = 128, STEP = 2;
const ORIGIN = 8 + MAX_DYNAMIC * 16;
const D = Math.SQRT1_2;
const AXES = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [D, 0, D], [D, 0, -D]];
const FRAME_BASE = ORIGIN + 4 + AXES.length * SLICES;

// The packed direction and the bank of each moving beam are constant
// across all views, air cells, rain samples and surface pixels this frame.
// Pack the same right/up pair used by setProjectorView, scaled to the
// width and height of the cone. The last two lanes hold its bounds.
function projectBeam(u, o, dst) {
  const x = u[o + 8], y = u[o + 9], z = u[o + 10];
  const vertical = Math.abs(y) > Math.fround(0.99);
  const a = vertical ? y : -z, b = vertical ? -x : 0, c = vertical ? 0 : x;
  const inv = 1 / (Math.hypot(a, b, c) || 1);
  const sn = u[o + 11] * inv, cs = u[o + 12] * inv;
  const rx = a * cs + (b * z - c * y) * sn;
  const ry = b * cs + (c * x - a * z) * sn;
  const rz = c * cs + (a * y - b * x) * sn;
  const h = u[o + 13], v = u[o + 14];
  u[dst] = rx / h; u[dst + 1] = ry / h; u[dst + 2] = rz / h;
  u[dst + 3] = 1 / (u[o + 3] * u[o + 3]);
  u[dst + 4] = (ry * z - rz * y) / v;
  u[dst + 5] = (rz * x - rx * z) / v;
  u[dst + 6] = (rx * y - ry * x) / v;
  u[dst + 7] = 1 / Math.hypot(1, h);
}
const sliceOf = x => Math.max(0, Math.min(SLICES - 1, Math.floor(x / STEP + SLICES / 2)));

// Support of a unit spherical sector along a direction whose dot with
// the cone axis is v. Include the apex and the curved end of the cone.
function extent(v, cosine, sine) {
  return v >= cosine ? 1 : Math.max(0, v * cosine + Math.sqrt(Math.max(0, 1 - v * v)) * sine);
}

function lightSlices(u, masks, centre) {
  masks.fill(0);
  u[ORIGIN] = centre[0]; u[ORIGIN + 1] = centre[1]; u[ORIGIN + 2] = centre[2];
  for (let i = 0; i < u[4]; i++) {
    const o = 8 + 16 * i, range = Math.abs(u[o + 3]), kind = u[o + 7];
    const x = u[o] - u[ORIGIN], y = u[o + 1] - u[ORIGIN + 1], z = u[o + 2] - u[ORIGIN + 2];
    const cosine = kind < 0.5 ? -1 : kind < 1.5 ? u[o + 11] : 1 / Math.hypot(1, u[o + 13]);
    const sine = Math.sqrt(Math.max(0, 1 - cosine * cosine));
    if (kind === 2) projectBeam(u, o, FRAME_BASE + i * 8);
    for (let j = 0; j < AXES.length; j++) {
      const a = AXES[j], p = x * a[0] + y * a[1] + z * a[2];
      const v = a[0] * u[o + 8] + a[1] * u[o + 9] + a[2] * u[o + 10];
      // Expand for rounding of the packed direction and world position.
      const lo = sliceOf(p - range * extent(-v, cosine, sine) - 0.05);
      const hi = sliceOf(p + range * extent(v, cosine, sine) + 0.05);
      for (let k = lo; k <= hi; k++) masks[j * SLICES + k] |= 1 << i;
    }
  }
}
const LIGHTS_PER_CELL = 32;    // static lights a cell of the ground grid can hold (the stadium straight needs ~25)
const CELL = 16, PER_CELL = LIGHTS_PER_CELL;      // (PER_CELL: a multiple of 8; a cell is PER_CELL / 8 vec4u of 16-bit indices)

// Each occupied cell keeps the original 32 strongest slots, plus a bit
// per slot over 4x4x4 cubes around road height. Outside this height band
// take all slots. Empty cells have just the header.
const ID_WORDS = PER_CELL / 2, RECORD = ID_WORDS + 64;
function fillCell(cells, dst, list, lamps, x0, y0, z0) {
  const step = CELL / 4, radius = 0.5 * Math.sqrt(3) * step + 0.05;
  cells.fill(0xffffffff, dst, dst + ID_WORDS);
  for (let k = 0; k < list.length; k++) {
    const id = list[k][0], o = 16 * id, word = dst + (k >> 1);
    cells[word] = k & 1 ? (cells[word] & 0xffff) | id << 16 : (cells[word] & 0xffff0000) | id;
    const range = Math.abs(lamps[o + 3]), kind = lamps[o + 7];
    const cos = kind === 1 ? lamps[o + 11] : kind === 2 ? 1 / Math.hypot(1, lamps[o + 13]) : -1;
    const sin = Math.sqrt(Math.max(0, 1 - cos * cos));
    for (let i = 0; i < 64; i++) {
      const x = x0 + ((i & 3) + 0.5) * step - lamps[o];
      const z = z0 + (((i >> 2) & 3) + 0.5) * step - lamps[o + 2];
      const y = y0 + ((i >> 4) + 0.5) * step - lamps[o + 1];
      const d2 = x * x + y * y + z * z;
      if (d2 > (range + radius) ** 2) continue;
      // Expand the cone by the angular radius of the cube's enclosing
      // sphere. Keep points, wide floods and spheres enclosing the lamp.
      if (cos >= 0 && d2 > radius * radius) {
        const along = x * lamps[o + 8] + y * lamps[o + 9] + z * lamps[o + 10];
        if (along < cos * Math.sqrt(d2 - radius * radius) - sin * radius - 0.01) continue;
      }
      cells[dst + ID_WORDS + i] |= 1 << k;
    }
  }
}

// Needs PI and sat (WGSL_COMMON). The including shader declares lightU (LightU), staticLights (storage array<Light>)
// and lightCells (storage array<vec4u>: PER_CELL 16-bit indices per cell, eight to a vec4u).
const WGSL_LIGHT_TYPES = /* wgsl */`
struct Light {
  pos: vec4f,     // xyz position, w range (m)
  color: vec4f,   // rgb axial luminous intensity (cd), w kind: 0 point, 1 spot, 2 headlamp beam
  dir: vec4f,     // xyz axis, w cos(outer cone) or sin(roll) for a projector
  prm: vec4f,     // x spot slope or cos(roll), yz projector half-angles (tan), w emitter radius (m)
}
struct LightU {
  head: vec4f, head2: vec4f, dyn: array<Light, ${MAX_DYNAMIC}>,
  centre: vec4f, slices: array<vec4u, ${AXES.length * SLICES / 4}>,
  frames: array<vec4f, ${MAX_DYNAMIC * 2}>,
}
// head = grid origin xz, cell size, cell count. head2 = dynamic count, static level, all-day flag, projector count.
fn lampFrame(l: Light) -> mat3x3f {
  let axis = l.dir.xyz;
  let poleAxis = select(vec3f(0, 1, 0), vec3f(0, 0, 1), abs(axis.y) > 0.99);
  let x = normalize(cross(axis, poleAxis));
  let right = x * l.prm.x + cross(x, axis) * l.dir.w;
  return mat3x3f(right, cross(right, axis), axis);
}
fn beamCoords(l: Light, delta: vec3f) -> vec3f {
  let p = delta * lampFrame(l);
  return vec3f(p.xy / (max(p.z, 0.001) * l.prm.yz), p.z);
}
// A projector with a collimated centre, reflector spill and a soft upper shutter. The faint cool rim
// belongs to the light itself, including on coloured paint and in the air. q spans -1..1 at the lens edge.
fn beamProfile(q: vec2f) -> vec3f {
  // The sharp central lobe reaches down the road. Below it the reflector tapers with
  // vertical angle to counter the inverse-square and incidence gains on the near asphalt.
  let xx = q.x * q.x; let yy = q.y * q.y;
  let r2 = xx + yy;
  if (r2 >= 1.0) { return vec3f(0.0); }
  // With the axis dipped by 1.9%, the cutoff is just below horizontal. The remaining
  // high beam picks out verge posts without bleaching the livery of the next car.
  let shutter = 1.0 - 0.90 * smoothstep(-0.02, 0.071, q.y) - 0.07 * smoothstep(0.085, 0.36, q.y);
  let core = exp2(-15.0 * xx - 112.0 * yy);
  let taper = inverseSqrt(1.0 + 22.0 * yy);
  let field = 0.33 * exp2(-3.7 * xx) * taper * taper * taper;
  let rim = 0.009 * (1.0 - smoothstep(0.0, 0.09, abs(r2 - 0.46))) * exp2(-48.0 * yy);
  return (core + field + rim) * (shutter * (1.0 - smoothstep(0.34, 1.0, r2)) / 1.33)
    * mix(vec3f(1.0), vec3f(0.83, 0.94, 1.03), smoothstep(0.04, 0.58, r2));
}`;

const WGSL_LIGHTS_CORE = /* wgsl */`
${WGSL_LIGHT_TYPES}
fn beamUV(i: i32, ray: vec3f, depth: f32) -> vec2f {
  return vec2f(dot(ray, lightU.frames[2 * i].xyz), dot(ray, lightU.frames[2 * i + 1].xyz)) / max(depth, 0.001);
}
fn lightSlice(axis: u32, d: f32) -> u32 {
  let k = u32(clamp(d * ${1 / STEP} + ${SLICES / 2}.0, 0.0, ${SLICES - 1}.0));
  return lightU.slices[axis * ${SLICES / 4}u + (k >> 2u)][k & 3u];
}
fn dynamicMask(p: vec3f) -> u32 {
  if (lightU.head2.x == 0.0) { return 0u; }
  let d = p - lightU.centre.xyz;
  return lightSlice(0u, d.x) & lightSlice(1u, d.y) & lightSlice(2u, d.z)
       & lightSlice(3u, (d.x + d.z) * 0.70710678) & lightSlice(4u, (d.x - d.z) * 0.70710678);
}
// x: first vec4u of packed lamp ids, y: active slots, in the original order.
fn lampCell(p: vec3f) -> vec2u {
  if (lightU.head2.y <= 0.0 && lightU.head2.z <= 0.5) { return vec2u(0u); }
  let dim = i32(lightU.head.w);
  let g = (p.xz - lightU.head.xy) / lightU.head.z;
  let c = vec2i(floor(g));
  if (any(c < vec2i(0)) || any(c >= vec2i(dim))) { return vec2u(0u); }
  let h = lightCells[c.y * dim + c.x];
  var mask = select(h.z, h.y, lightU.head2.y > 0.0);
  let y = (p.y - bitcast<f32>(h.w)) * ${4 / CELL};
  if (mask != 0u && y >= 0.0 && y < 4.0) {
    let b = vec2u(fract(g) * 4.0);
    mask &= lightCells[h.x + ${ID_WORDS / 4}u + 4u * u32(y) + b.y][b.x];
  }
  return vec2u(h.x, mask);
}
fn cellLamp(cb: u32, k: u32) -> u32 { return (lightCells[cb + (k >> 3u)][(k >> 1u) & 3u] >> ((k & 1u) * 16u)) & 0xffffu; }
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
      if (cd < inverseSqrt(1.0 + l.prm.y * l.prm.y)) { return vec3f(0.0); }
      let uv = beamCoords(l, -Ld).xy;
      let falloff = sat(1.0 - sq(d2 / r2));
      return l.color.rgb * beamProfile(uv) * (falloff * falloff / max(0.67 + d2, minD2));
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
fn movingIrradiance(i: i32, l: Light, delta: vec3f, d2: f32, minD2: f32) -> vec3f {
  if (l.color.w < 1.5) { return lightIrradiance(l, delta, d2, minD2); }
  let depth = dot(-delta, l.dir.xyz);
  let rr = d2 * lightU.frames[2 * i].w;
  if (rr >= 1.0 || d2 < 1e-8 || depth < lightU.frames[2 * i + 1].w * sqrt(d2)) { return vec3f(0.0); }
  let win = 1.0 - rr * rr;
  return l.color.rgb * beamProfile(beamUV(i, -delta, depth)) * (win * win / max(0.67 + d2, minD2));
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
const shadowedLamp = (l, scale, visibility) => `
      let e = evalLight(${l}, p, N, Vv, diffC, f0, rough, nv, wrap, layer)${scale};
      if (max(e.r, max(e.g, e.b)) * view.preExp.x > 0.0004) { sum += e * ${visibility}; }
      else { sum += e; }`;
const WGSL_LIGHTS_SHADOWED = /* wgsl */`
fn evalLight(l: Light, p: vec3f, N: vec3f, Vv: vec3f, diffC: vec3f, f0: vec3f, rough: f32, nv: f32, wrap: f32, layer: vec2f) -> vec3f {
  let delta = l.pos.xyz - p;
  let d2 = dot(delta, delta);
  let r2 = l.pos.w * l.pos.w;
  if (d2 >= r2 || d2 < 1e-8) { return vec3f(0.0); }
  let invD = inverseSqrt(d2);
  let Ld = delta * invD;
  let nl = dot(N, Ld);
  // Integrate a finite source at the terminator. A constant wrap on a grazing headlight
  // lights the back of the asphalt and erases the range and grade of the road.
  let radius = min(0.5, l.prm.w * invD);
  if (nl <= -max(wrap, radius)) { return vec3f(0.0); }
  let E = lightIrradianceDir(l, Ld, d2, r2, 0.3);
  if (all(E <= vec3f(0.0))) { return vec3f(0.0); }
  let cosine = max(0.0, nl) + 0.25 * sq(max(radius - abs(nl), 0.0)) / max(radius, 0.0001);
  let diff = max(cosine, sat((nl + wrap) / (1.0 + wrap)));
  if (cosine <= 0.0) { return diffC * (diff / PI) * E; }
  let hv = Ld + Vv;
  let H = hv * inverseSqrt(max(dot(hv, hv), 1e-8));
  let nh = sat(dot(N, H)); let vh = sat(dot(Vv, H));
  let F = F_Schlick(f0, vh);
  let a = min(1.0, max(0.094 * 0.094, rough * rough) + 0.5 * radius);
  let diffuseReturn = select(1.0, aggregateDiffuse(dot(Vv, Ld), nv, cosine, rough), layer.y >= 0.16);
  var brdf = diffC * (vec3f(1.0) - F) * (diff * diffuseReturn / PI)
           + F * (D_GGX(nh, a) * V_Smith(nv, cosine, a) * cosine);
  if (layer.x > 0.0) {
    let ac = min(1.0, layer.y + 0.5 * radius);
    let Fc = layer.x * F_Schlick1(0.04, vh);
    brdf = brdf * (1.0 - Fc) + vec3f(Fc * D_GGX(nh, ac) * V_Smith(nv, cosine, ac) * cosine);
  }
  return brdf * E;
}
fn localLightsShadowed(p: vec3f, N: vec3f, Vv: vec3f, diffC: vec3f, f0: vec3f, rough: f32, nv: f32, wrap: f32, layer: vec2f, under: f32) -> vec3f {
  var sum = vec3f(0.0);
  let cb = lampCell(p);
  var slots = cb.y;
  while (slots != 0u) {
    let k = countTrailingZeros(slots);
    slots &= slots - 1u;
    let id = cellLamp(cb.x, k);
    let lv = staticLampLevel(id);
    ${shadowedLamp('staticLights[id]', ' * lv * under', 'lampShadow(id, staticLights[id], p)')}
  }
  var candidates = dynamicMask(p);
  while (candidates != 0u) {
    let i = i32(countTrailingZeros(candidates));
    candidates &= candidates - 1u;
    ${shadowedLamp('lightU.dyn[i]', ' * select(under, 1.0, i < i32(lightU.head2.w))', 'dynamicVisibility(i, p, N)')}
  }
  return sum;
}`;
// Diffuse only, unshadowed. staticLightsDiffuse: the static lamps that burn now (ddgi.js takes these alone: the
// headlamps move faster than its probes follow).
const WGSL_LIGHTS_DIFFUSE = `${WGSL_LIGHTS_CORE}
fn staticLightsDiffuse(p: vec3f, N: vec3f, diffC: vec3f) -> vec3f {
  var sum = vec3f(0.0);
  let cb = lampCell(p);
  var slots = cb.y;
  while (slots != 0u) {
    let k = countTrailingZeros(slots);
    slots &= slots - 1u;
    let id = cellLamp(cb.x, k);
    let lv = staticLampLevel(id);
    sum += evalLightDiffuse(staticLights[id], p, N, diffC) * lv;
  }
  return sum;
}
fn localLightsDiffuse(p: vec3f, N: vec3f, diffC: vec3f) -> vec3f {
  var sum = staticLightsDiffuse(p, N, diffC);
  var candidates = dynamicMask(p);
  while (candidates != 0u) {
    let i = i32(countTrailingZeros(candidates));
    candidates &= candidates - 1u;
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
    this.data = new Float32Array(FRAME_BASE + MAX_DYNAMIC * 8);
    this.masks = new Uint32Array(this.data.buffer, (ORIGIN + 4) * 4, AXES.length * SLICES);
    this.dynCount = 0;
    this.projectorCount = 0;
    this.owner = -1;
    this.rainCars = new Set();
    this.tailCars = new Set();
    this.level = 0;               // master dimmer of the static lights (0 by day)
    this.ubo = uniformBuffer('lights', this.data.byteLength);
    this.sectors = staticSectors();
    this.shadowUbo = uniformBuffer('lamp-shadows', this.sectors.byteLength);
    this.staticBuf = storageBuffer('static-lights', 64 * 4);
    this.cellBuf = null;
    this._allocCells();
    this.version = 0;
  }

  _allocCells() {
    this.dim = Math.ceil(TERRAIN.nearSize / CELL);
    if (this.cellBuf) this.cellBuf.destroy();
    this.cellBuf = storageBuffer('light-cells', this.dim * this.dim * 16);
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
    if (kind === 2) {
      // The unused cone fields hold the orientation of the lens around its axis. Same reference as lampFrame.
      const x = out[o + 8], y = out[o + 9], z = out[o + 10];
      const vertical = Math.abs(y) > Math.fround(0.99);
      const a = vertical ? y : -z, b = vertical ? -x : 0, c = vertical ? 0 : x;
      const inv = 1 / (Math.hypot(a, b, c) || 1), r = L.right;
      out[o + 11] = r ? ((b * z - c * y) * r[0] + (c * x - a * z) * r[1] + (a * y - b * x) * r[2]) * inv : 0;
      out[o + 12] = r ? (a * r[0] + b * r[1] + c * r[2]) * inv : 1;
    }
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
    const header = dim * dim * 4, cells = new Uint32Array(header + bins.length * RECORD);
    const floats = new Float32Array(cells.buffer);
    for (let b = 0; b < bins.length; b++) {
      const c = binCell[b], list = bins[b];
      // lamps that burn all day first, then strongest first (the fog reads only the first eight); empty slots last:
      // the shaders stop at the first one
      const always = (e) => (this.statics[e[0]].always ? 1 : 0);
      list.sort((a, b) => always(b) - always(a) || b[1] - a[1]);
      const dst = header + b * RECORD, base = c * 4;
      const y0 = lampAim(this.statics[list[0][0]])[1] - 6;
      cells[base] = dst / 4;
      cells[base + 1] = 2 ** list.length - 1;
      cells[base + 2] = 2 ** list.filter(always).length - 1;
      floats[base + 3] = y0;
      fillCell(cells, dst, list, arr, T.nearOrigin[0] + (c % dim) * CELL, y0, T.nearOrigin[1] + Math.floor(c / dim) * CELL);
    }
    this.anyAlways = this.statics.some((L) => L.always);
    this.staticBuf.destroy();
    this.staticBuf = storageBuffer('static-lights', arr);
    this.packed = arr;
    this.cellBuf.destroy();
    this.cellBuf = storageBuffer('light-cells', cells.byteLength);
    gpu.device.queue.writeBuffer(this.cellBuf, 0, cells);
    this.version++;
  }

  // (rainCars: the cars whose rain light is among them, so the particles' own rear lamps do not count it twice)
  clearDynamic() { this.dynCount = this.projectorCount = 0; this.owner = -1; this.rainCars.clear(); this.tailCars.clear(); }
  dynFree() { return MAX_DYNAMIC - this.dynCount; }
  addDynamic(L) {
    if (this.dynCount >= MAX_DYNAMIC) return;
    Lights.pack(this.data, 8 + this.dynCount * 16, L);
    if (L.kind === 2 && L.owner >= 0 && this.dynCount === this.projectorCount && this.projectorCount < 2) {
      this.owner = L.owner;
      this.projectorCount++;
    }
    this.dynCount++;
    if (L.rainCar !== undefined) this.rainCars.add(L.rainCar);
    if (L.tailCar !== undefined) this.tailCars.add(L.tailCar);
  }

  indexShadows(cars) {
    if (this.level <= 0 && !this.anyAlways) return;
    const words = indexStaticShadows(cars, this.packed, this.statics.length, this.sectors);
    if (words) gpu.device.queue.writeBuffer(this.shadowUbo, 0, this.sectors, 0, words);
  }

  upload(centre = [0, 0, 0]) {
    const u = this.data, T = TERRAIN;
    u[0] = T.nearOrigin[0]; u[1] = T.nearOrigin[1]; u[2] = CELL; u[3] = this.dim;
    u[4] = this.dynCount; u[5] = this.level; u[6] = this.anyAlways ? 1 : 0; u[7] = this.projectorCount;
    if (this.dynCount) lightSlices(u, this.masks, centre);
    gpu.device.queue.writeBuffer(this.ubo, 0, u, 0, this.dynCount ? u.length : 24);
  }
}

export { LIGHTS_PER_CELL, WGSL_LIGHT_TYPES, WGSL_LIGHTS_CORE, WGSL_LIGHTS_SHADOWED, WGSL_LIGHTS_DIFFUSE, Lights, illuminance, isSpot, lampOuter, lampAim };
