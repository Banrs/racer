// One build-time solve over the far terrain. Droplets transport sediment
// with inertia (Beyer 2015) using fixed-point atomics. Hard strata resist
// erosion and hold steeper faces in the subsequent thermal relaxation.
// RGBA16F stores masked height change (m), log drainage, deposited scree
// and the erosion mask. The road and valley floor stay fixed.
import { bindings, tex2d, out16, read, readWrite } from '../../render/bindings.js';
import { gpu, texture, computePassPipeline, storageBuffer, uniformBuffer, bindGroup, dispatch2D } from '../../gpu/device.js';

// Tunables per land kind. Heights inside the solver are in cell units (1 = one texel spacing).
const EROSION = {
  alpine: { res: 1024, batches: 24, drops: 40960, life: 80, inertia: 0.08, capacity: 0.6, minCap: 0.004, erode: 0.25, deposit: 0.2,
    evap: 0.018, gravity: 6, radius: 2.6, thermal: 40, talus: [0.85, 1.6], thermalRate: 0.18, strata: 69, step: 0.32 },
  country: { res: 1024, batches: 6, drops: 65536, life: 64, inertia: 0.12, capacity: 0.9, minCap: 0.002, erode: 0.2, deposit: 0.25,
    evap: 0.02, gravity: 6, radius: 2.2, thermal: 8, talus: [0.5, 0.8], thermalRate: 0.2, strata: 18, step: 0.18 },
};
const SCALE = 65536;       // fixed point per cell unit

const WGSL_EU = /* wgsl */`
struct EU {
  res: u32, batch: u32, drops: u32, life: u32,
  inertia: f32, capacity: f32, minCap: f32, erode: f32,
  deposit: f32, evap: f32, gravity: f32, radius: f32,
  cell: f32, strata: f32, talusLo: f32, talusHi: f32,
  rate: f32, step: f32, pad1: f32, pad2: f32,
}
@group(0) @binding(0) var<uniform> eu: EU;
fn pcg(v: u32) -> u32 { let s = v * 747796405u + 2891336453u; let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
fn ihash2(p: vec2i, k: u32) -> f32 { return f32(pcg((u32(p.x) * 73856093u) ^ pcg(u32(p.y) + k))) * (1.0 / 4294967296.0); }
fn vn(p: vec2f, k: u32) -> f32 {
  let i = vec2i(floor(p)); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(ihash2(i, k), ihash2(i + vec2i(1, 0), k), u.x), mix(ihash2(i + vec2i(0, 1), k), ihash2(i + vec2i(1, 1), k), u.x), u.y);
}
// Rock hardness at a cell (x, y) and height h (m): dipping beds of alternating hard and soft rock, broken up by
// large-scale variation. 0 soft .. 1 hard.
fn hardness(c: vec2f, hm: f32) -> f32 {
  let w = vn(c / 37.0, 3u) - 0.5;
  // Fault blocks offset the beds. With perfectly even spacing a 24 m
  // grid aliases the layers into parallel furrows on the steep faces.
  let fault = vn(c / 5.2 + w, 17u) - 0.5;
  let bed = hm + eu.cell * (c.x * 0.05 - c.y * 0.03) + (w * 1.4 + fault * 0.72) * eu.strata;
  let layer = fract(bed / eu.strata);
  let thick = vn(vec2f(floor(bed / eu.strata), 0.5), 7u);
  let hardBed = smoothstep(0.25 + 0.3 * thick, 0.46 + 0.3 * thick, layer) * smoothstep(1.0, 0.83, layer);
  let region = vn(c / 140.0, 11u);
  return clamp(0.25 + 0.55 * hardBed + 0.35 * (region - 0.5), 0.0, 1.0);
}`;

// Height in cell units. Fresh WebGPU flow, sediment and scree buffers start at zero.
const INIT_CS = /* wgsl */`
${WGSL_EU}
@group(0) @binding(1) var<storage, read_write> bed: array<f32>;
@group(0) @binding(2) var baseTex: texture_2d<f32>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= eu.res || g.y >= eu.res) { return; }
  bed[g.y * eu.res + g.x] = textureLoad(baseTex, vec2i(g.xy), 0).r / eu.cell;
}`;

const DROP_CS = /* wgsl */`
${WGSL_EU}
@group(0) @binding(1) var<storage, read_write> hb: array<atomic<i32>>;
@group(0) @binding(2) var<storage, read_write> flow: array<atomic<u32>>;
// All drops in a batch see the same bed. Fixed-point additions commute,
// so the result no longer depends on which wave finished first.
@group(0) @binding(3) var<storage, read> bed: array<f32>;
fn Hc(x: i32, y: i32) -> f32 {
  let r = i32(eu.res) - 1;
  return bed[u32(clamp(y, 0, r)) * eu.res + u32(clamp(x, 0, r))];
}
// bilinear height and gradient (cell units)
fn hg(p: vec2f) -> vec3f {
  let i = vec2i(floor(p)); let f = p - floor(p);
  let a = Hc(i.x, i.y); let b = Hc(i.x + 1, i.y); let c = Hc(i.x, i.y + 1); let d = Hc(i.x + 1, i.y + 1);
  return vec3f(mix(mix(a, b, f.x), mix(c, d, f.x), f.y), mix(b - a, d - c, f.y), mix(c - a, d - b, f.x));
}
fn addH(x: i32, y: i32, v: f32) {
  let r = i32(eu.res) - 1;
  if (x < 0 || y < 0 || x > r || y > r) { return; }
  atomicAdd(&hb[u32(y) * eu.res + u32(x)], i32(round(v * ${SCALE}.0)));
}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= eu.drops) { return; }
  var seed = pcg(g.x * 9781u + eu.batch * 6271u + 17u);
  let res = f32(eu.res);
  seed = pcg(seed); let rx = f32(seed) / 4294967296.0;
  seed = pcg(seed); let ry = f32(seed) / 4294967296.0;
  var pos = vec2f(2.0 + rx * (res - 5.0), 2.0 + ry * (res - 5.0));
  var dir = vec2f(0.0); var speed = 1.0; var water = 1.0; var sed = 0.0;
  var h0 = hg(pos);
  let R = eu.radius; let ri = i32(ceil(R));
  for (var it = 0u; it < eu.life; it++) {
    let c0 = vec2i(floor(pos));
    dir = dir * eu.inertia - h0.yz * (1.0 - eu.inertia);
    let dl = length(dir);
    if (dl < 1e-7) { seed = pcg(seed); let a = f32(seed) / 4294967296.0 * 6.2831853; dir = vec2f(cos(a), sin(a)); } else { dir /= dl; }
    let np = pos + dir;
    if (np.x < 1.0 || np.y < 1.0 || np.x > res - 2.0 || np.y > res - 2.0) { break; }
    atomicAdd(&flow[u32(c0.y) * eu.res + u32(c0.x)], u32(water * 64.0 + 0.5));
    let hn = hg(np);
    let dh = hn.x - h0.x;
    let cap = max(-dh, eu.minCap) * speed * water * eu.capacity;
    let f = pos - vec2f(c0);
    if (sed > cap || dh > 0.0) {
      // deposit: fill the pit we climb out of, or drop the excess, spread over the four corners
      let amt = select((sed - cap) * eu.deposit, min(dh, sed), dh > 0.0);
      sed -= amt;
      addH(c0.x, c0.y, amt * (1.0 - f.x) * (1.0 - f.y)); addH(c0.x + 1, c0.y, amt * f.x * (1.0 - f.y));
      addH(c0.x, c0.y + 1, amt * (1.0 - f.x) * f.y); addH(c0.x + 1, c0.y + 1, amt * f.x * f.y);
    } else {
      // erode: never dig deeper than the drop to the next point, softer beds give way faster
      let hard = hardness(pos, h0.x * eu.cell);
      let amt = min((cap - sed) * eu.erode * (1.15 - hard), -dh);
      var wsum = 0.0;
      for (var y = -ri; y <= ri; y++) { for (var x = -ri; x <= ri; x++) {
        wsum += max(0.0, R - length(vec2f(c0 + vec2i(x, y)) - pos));
      } }
      for (var y = -ri; y <= ri; y++) { for (var x = -ri; x <= ri; x++) {
        let w = max(0.0, R - length(vec2f(c0 + vec2i(x, y)) - pos)) / max(wsum, 1e-6);
        if (w > 0.0) { addH(c0.x + x, c0.y + y, -amt * w); }
      } }
      sed += amt;
    }
    speed = sqrt(max(speed * speed - dh * eu.gravity, 0.0));
    water *= 1.0 - eu.evap;
    pos = np; h0 = hn;
  }
}`;

// Many drops converge on the same hollow in one batch. Limit net change
// to a fraction of a cell per step, with unit slope for small changes.
const SETTLE_CS = /* wgsl */`
${WGSL_EU}
@group(0) @binding(1) var<storage, read_write> hb: array<i32>;
@group(0) @binding(2) var<storage, read_write> bed: array<f32>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= eu.res || g.y >= eu.res) { return; }
  let i = g.y * eu.res + g.x;
  let dh = f32(hb[i]) * (1.0 / ${SCALE}.0);
  let slope = dh / eu.step;
  bed[i] += dh * inverseSqrt(1.0 + slope * slope);
  hb[i] = 0;
}`;

// One thermal step (gather form, so it is symmetric and conserves material): each neighbour steeper than the
// pair's angle of repose exchanges a share of the excess.
const THERMAL_CS = /* wgsl */`
${WGSL_EU}
${bindings({ hin: read('array<f32>'), hout: readWrite('array<f32>'), scree: readWrite('array<f32>') }, 1)}
// Share the stratified hardness with all eight neighbours in the tile.
var<workgroup> tile: array<vec2f, 100>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_id) l: vec3u) {
  let origin = vec2i(g.xy - l.xy) - 1;
  for (var k = l.y * 8u + l.x; k < 100u; k += 64u) {
    let p = origin + vec2i(i32(k % 10u), i32(k / 10u));
    let q = vec2u(clamp(p, vec2i(0), vec2i(i32(eu.res) - 1)));
    let h = hin[q.y * eu.res + q.x];
    let talus = mix(eu.talusLo, eu.talusHi, hardness(vec2f(p), h * eu.cell));
    tile[k] = vec2f(h, talus);
  }
  workgroupBarrier();
  if (g.x >= eu.res || g.y >= eu.res) { return; }
  let i = g.y * eu.res + g.x;
  let centre = i32(l.y * 10u + l.x + 11u);
  let h = tile[centre].x; let t0 = tile[centre].y;
  var dh = 0.0;
  let offs = array<i32, 8>(1, -1, 10, -10, 11, -11, -9, 9);
  for (var k = 0; k < 8; k++) {
    let hn = tile[centre + offs[k]];
    let T = (t0 + hn.y) * select(0.5, 0.707105, k >= 4);
    let d = hn.x - h;
    if (d > T) { dh += (d - T) * eu.rate / 8.0; }
    else if (-d > T) { dh -= (-d - T) * eu.rate / 8.0; }
  }
  hout[i] = h + dh;
  scree[i] = max(scree[i] + dh, 0.0);      // what still lies here: material that only passed through is no scree
}`;

// eroded heights (m) and the published maps
const FINAL_CS = /* wgsl */`
${WGSL_EU}
${bindings({
  ha: read('array<f32>'), flow: readWrite('array<atomic<u32>>'), scree: read('array<f32>'),
  baseTex: tex2d, mapOut: out16,
}, 1)}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= eu.res || g.y >= eu.res) { return; }
  let p = vec2i(g.xy); let i = g.y * eu.res + g.x;
  let r = i32(eu.res) - 1;
  let b = textureLoad(baseTex, p, 0);
  // a light 3x3 filter removes the droplets' single-cell pits
  var hs = 0.0; var bs = 0.0; var fs = 0.0; var ss = 0.0; var ws = 0.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let q = clamp(p + vec2i(x, y), vec2i(0), vec2i(r));
    let w = select(1.0, 2.0, x == 0 && y == 0) * select(1.0, 0.5, x != 0 && y != 0);
    let j = u32(q.y) * eu.res + u32(q.x);
    hs += ha[j] * w; bs += textureLoad(baseTex, q, 0).r * w; ws += w;
    fs += f32(atomicLoad(&flow[j])) * w; ss += scree[j] * w;
  } }
  let fl = f32(atomicLoad(&flow[i])) / 64.0;
  let drain = clamp(log2(1.0 + fl) / 11.0, 0.0, 1.0);
  let sc = clamp(scree[i] * eu.cell / 25.0, 0.0, 1.0);
  // The filter also rounds the land model's own crests and crags (a crest at 35 degrees loses some 8 m). They get that
  // relief back where neither water nor scree has worked the rock over; not on the ground around a circuit (mask low).
  // (water and scree averaged like the heights, so that single cells do not stand out)
  let wet = log2(1.0 + fs / ws / 64.0) / 11.0;
  let bare = (1.0 - smoothstep(0.25, 0.5, wet)) * (1.0 - smoothstep(0.02, 0.15, ss / ws * eu.cell / 25.0)) * smoothstep(0.3, 0.8, b.g);
  let delta = (hs / ws * eu.cell - b.r + (b.r - bs / ws) * bare) * b.g;
  textureStore(mapOut, p, vec4f(delta, drain, sc, b.g));
}`;

// base: rg32float texture at the erosion resolution (r = land height in m, g = how much erosion may change it 0..1)
// over the far extent `size` (m). Returns the map texture (rgba16float, see above). Temporaries are released.
async function erode(base, size, kind) {
  const d = gpu.device, P = EROSION[kind === 'country' ? 'country' : 'alpine'], res = P.res;
  const stage = (name, code) => computePassPipeline('ero-' + name, code, 'main');
  const [init, drop, settle, thermal, finish] = await Promise.all([
    stage('init', INIT_CS), stage('drops', DROP_CS), stage('settle', SETTLE_CS), stage('thermal', THERMAL_CS), stage('final', FINAL_CS),
  ]);
  // Only drops use the batch number. Put their uniforms at aligned
  // offsets so the entire simulation can run in one submission.
  const data = new Uint32Array(64 * P.batches), f = new Float32Array(data.buffer);
  const params = [P.inertia, P.capacity, P.minCap, P.erode, P.deposit, P.evap, P.gravity, P.radius, size / res, P.strata, ...P.talus, P.thermalRate, P.step];
  for (let b = 0; b < P.batches; b++) {
    data.set([res, b, P.drops, P.life], b * 64);
    f.set(params, b * 64 + 4);
  }
  const ubo = uniformBuffer('erosion', data);
  const [hb, flow, ha, hc, scree] = ['fixed', 'flow', 'a', 'b', 'scree'].map(name => storageBuffer('ero-' + name, res * res * 4));
  const map = texture('erosion-map', 'rgba16float', res, res, { usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
  const enc = d.createCommandEncoder(), pass = enc.beginComputePass();
  const cells = (pipe, ...buffers) => bindGroup(pipe, 0, [ubo, ...buffers]);
  const settled = cells(settle, hb, ha), ab = cells(thermal, ha, hc, scree), ba = cells(thermal, hc, ha, scree);
  dispatch2D(pass, init, cells(init, ha, base), res, res);
  for (let b = 0; b < P.batches; b++) {
    const group = bindGroup(drop, 0, [{ buffer: ubo, offset: b * 256, size: 80 }, hb, flow, ha]);
    dispatch2D(pass, drop, group, P.drops, 1, 64);
    dispatch2D(pass, settle, settled, res, res);
  }
  // Always end on ha, even for an odd requested step count.
  for (let k = 0; k < P.thermal; k += 2) {
    dispatch2D(pass, thermal, ab, res, res);
    dispatch2D(pass, thermal, ba, res, res);
  }
  dispatch2D(pass, finish, cells(finish, ha, flow, scree, base, map), res, res);
  pass.end();
  d.queue.submit([enc.finish()]);
  for (const b of [ubo, hb, flow, ha, hc, scree]) b.destroy();
  return map;
}

// WGSL for the passes that build the final height maps: the eroded land at any point (bicubic over the map).
// The includer declares `eroMap: texture_2d<f32>` and the Gen uniform (farOrigin, farSize) and landHeight().
const WGSL_ERODED = /* wgsl */`
fn cubicW(t: f32) -> vec4f {
  let t2 = t * t; let t3 = t2 * t;
  return vec4f(-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2);
}
// Catmull-Rom over the erosion map (texel loads): rgba at world xz
fn eroAt(p: vec2f) -> vec4f {
  let res = vec2f(textureDimensions(eroMap));
  let x = (p - gen.farOrigin) / gen.farSize * res - 0.5;
  let i = vec2i(floor(x)); let f = x - floor(x);
  let wx = cubicW(f.x); let wy = cubicW(f.y);
  let m = vec2i(res) - 1;
  var s = vec4f(0.0);
  for (var y = 0; y < 4; y++) {
    var row = vec4f(0.0);
    for (var xx = 0; xx < 4; xx++) { row += textureLoad(eroMap, clamp(i + vec2i(xx - 1, y - 1), vec2i(0), m), 0) * wx[xx]; }
    s += row * wy[y];
  }
  return s;
}
fn landEroded(p: vec2f) -> f32 { return landHeight(p) + eroAt(p).r; }`;

export { EROSION, erode, WGSL_ERODED };
