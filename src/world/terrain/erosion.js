// GPU erosion of the far height map, run once while a world is built.
//
// The land model (terraingen.js) is rendered at the erosion resolution, then shaped by
//   1. hydraulic erosion: water droplets run downhill with inertia, picking up sediment where they speed up and
//      dropping it where they slow (Beyer 2015, run as hundreds of thousands of GPU threads writing heights with
//      fixed-point atomics). Layered rock of alternating hardness makes the flanks erode in steps.
//   2. thermal erosion: material steeper than its angle of repose slides to the cells below (talus and scree),
//      with harder rock holding steeper faces so cliffs survive.
// The result is published as a map over the far extent (rgba16float, linear filtered):
//   r = height change (m, already masked to the mountains/hills: the valley floor and the circuit stay as modelled)
//   g = drainage (log of the water that ran through the cell, 0..1)
//   b = talus / scree deposited by the thermal pass (0..1)
//   a = the land model's erosion mask 0..1 (alpine: the mountains; countryside: distance from the circuit)
import { gpu, texture, computePassPipeline, storageBuffer, uniformBuffer, bindGroup, dispatch2D } from '../../gpu/device.js';

// Tunables per land kind. Heights inside the solver are in cell units (1 = one texel spacing).
const EROSION = {
  alpine: { res: 1024, batches: 10, drops: 98304, life: 80, inertia: 0.08, capacity: 0.6, minCap: 0.004, erode: 0.25, deposit: 0.2,
    evap: 0.018, gravity: 6, radius: 2.6, thermal: 40, talus: [0.85, 1.6], thermalRate: 0.18, strata: 52 },
  country: { res: 1024, batches: 6, drops: 65536, life: 64, inertia: 0.12, capacity: 0.9, minCap: 0.002, erode: 0.2, deposit: 0.25,
    evap: 0.02, gravity: 6, radius: 2.2, thermal: 8, talus: [0.5, 0.8], thermalRate: 0.2, strata: 18 },
};
const SCALE = 65536;       // fixed point per cell unit

const WGSL_EU = /* wgsl */`
struct EU {
  res: u32, batch: u32, drops: u32, life: u32,
  inertia: f32, capacity: f32, minCap: f32, erode: f32,
  deposit: f32, evap: f32, gravity: f32, radius: f32,
  cell: f32, strata: f32, talusLo: f32, talusHi: f32,
  rate: f32, pad0: f32, pad1: f32, pad2: f32,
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
  let bed = hm + c.x * eu.cell * 0.05 - c.y * eu.cell * 0.03 + w * eu.strata * 1.4;     // beds dip gently to the south-east
  let layer = fract(bed / eu.strata);
  let thick = vn(vec2f(floor(bed / eu.strata), 0.5), 7u);
  let hardBed = smoothstep(0.25 + 0.3 * thick, 0.35 + 0.3 * thick, layer) * smoothstep(1.0, 0.92, layer);
  let region = vn(c / 140.0, 11u);
  return clamp(0.25 + 0.55 * hardBed + 0.35 * (region - 0.5), 0.0, 1.0);
}`;

// base (rg32float texture: r = metres, g = erosion mask) -> fixed-point heights; also clears drainage counters
const INIT_CS = /* wgsl */`
${WGSL_EU}
@group(0) @binding(1) var<storage, read_write> hb: array<atomic<i32>>;
@group(0) @binding(2) var<storage, read_write> flow: array<atomic<u32>>;
@group(0) @binding(3) var baseTex: texture_2d<f32>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= eu.res || g.y >= eu.res) { return; }
  let i = g.y * eu.res + g.x;
  let h = textureLoad(baseTex, vec2i(g.xy), 0).r;
  atomicStore(&hb[i], i32(round(h / eu.cell * ${SCALE}.0)));
  atomicStore(&flow[i], 0u);
}`;

const DROP_CS = /* wgsl */`
${WGSL_EU}
@group(0) @binding(1) var<storage, read_write> hb: array<atomic<i32>>;
@group(0) @binding(2) var<storage, read_write> flow: array<atomic<u32>>;
fn Hc(x: i32, y: i32) -> f32 {
  let r = i32(eu.res) - 1;
  return f32(atomicLoad(&hb[u32(clamp(y, 0, r)) * eu.res + u32(clamp(x, 0, r))])) * (1.0 / ${SCALE}.0);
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
  let R = eu.radius; let ri = i32(ceil(R));
  for (var it = 0u; it < eu.life; it++) {
    let c0 = vec2i(floor(pos));
    let h0 = hg(pos);
    dir = dir * eu.inertia - h0.yz * (1.0 - eu.inertia);
    let dl = length(dir);
    if (dl < 1e-7) { seed = pcg(seed); let a = f32(seed) / 4294967296.0 * 6.2831853; dir = vec2f(cos(a), sin(a)); } else { dir /= dl; }
    let np = pos + dir;
    if (np.x < 1.0 || np.y < 1.0 || np.x > res - 2.0 || np.y > res - 2.0) { break; }
    atomicAdd(&flow[u32(c0.y) * eu.res + u32(c0.x)], u32(water * 64.0 + 0.5));
    let dh = hg(np).x - h0.x;
    let hm = h0.x * eu.cell;
    let hard = hardness(pos, hm);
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
    pos = np;
  }
}`;

// fixed point -> float ping buffer
const TOF_CS = /* wgsl */`
${WGSL_EU}
@group(0) @binding(1) var<storage, read_write> hb: array<atomic<i32>>;
@group(0) @binding(2) var<storage, read_write> ha: array<f32>;
@group(0) @binding(3) var<storage, read_write> scree: array<f32>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= eu.res || g.y >= eu.res) { return; }
  let i = g.y * eu.res + g.x;
  ha[i] = f32(atomicLoad(&hb[i])) * (1.0 / ${SCALE}.0);
  scree[i] = 0.0;
}`;

// One thermal step (gather form, so it is symmetric and conserves material): each neighbour steeper than the
// pair's angle of repose exchanges a share of the excess.
const THERMAL_CS = /* wgsl */`
${WGSL_EU}
@group(0) @binding(1) var<storage, read> hin: array<f32>;
@group(0) @binding(2) var<storage, read_write> hout: array<f32>;
@group(0) @binding(3) var<storage, read_write> scree: array<f32>;
fn at(x: i32, y: i32) -> f32 { let r = i32(eu.res) - 1; return hin[u32(clamp(y, 0, r)) * eu.res + u32(clamp(x, 0, r))]; }
fn talus(c: vec2f, h: f32) -> f32 { return mix(eu.talusLo, eu.talusHi, hardness(c, h * eu.cell)); }
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= eu.res || g.y >= eu.res) { return; }
  let p = vec2i(g.xy); let i = g.y * eu.res + g.x;
  let h = hin[i];
  let t0 = talus(vec2f(p), h);
  var dh = 0.0;
  var offs = array<vec2i, 8>(vec2i(1, 0), vec2i(-1, 0), vec2i(0, 1), vec2i(0, -1), vec2i(1, 1), vec2i(-1, -1), vec2i(1, -1), vec2i(-1, 1));
  for (var k = 0; k < 8; k++) {
    let o = offs[k];
    let dist = select(1.0, 1.41421, k >= 4);
    let q = p + o;
    let hn = at(q.x, q.y);
    let T = (t0 + talus(vec2f(q), hn)) * 0.5 * dist;
    let d = hn - h;
    if (d > T) { dh += (d - T) * eu.rate / 8.0; }
    else if (-d > T) { dh -= (-d - T) * eu.rate / 8.0; }
  }
  hout[i] = h + dh;
  scree[i] = max(scree[i] + dh, 0.0);      // what still lies here: material that only passed through is no scree
}`;

// eroded heights (m) and the published maps
const FINAL_CS = /* wgsl */`
${WGSL_EU}
@group(0) @binding(1) var<storage, read> ha: array<f32>;
@group(0) @binding(2) var<storage, read_write> flow: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read> scree: array<f32>;
@group(0) @binding(4) var baseTex: texture_2d<f32>;
@group(0) @binding(5) var mapOut: texture_storage_2d<rgba16float, write>;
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

let pipes = null;
async function pipelines() {
  if (pipes) return pipes;
  const mk = (label, code) => computePassPipeline(label, code, 'main');
  const [init, drop, tof, thermal, fin] = await Promise.all([mk('ero-init', INIT_CS), mk('ero-drops', DROP_CS), mk('ero-tofloat', TOF_CS), mk('ero-thermal', THERMAL_CS), mk('ero-final', FINAL_CS)]);
  pipes = { init, drop, tof, thermal, fin };
  return pipes;
}

// base: rg32float texture at the erosion resolution (r = land height in m, g = how much erosion may change it 0..1)
// over the far extent `size` (m). Returns the map texture (rgba16float, see above). Temporaries are released.
async function erode(base, size, kind) {
  const d = gpu.device, P = EROSION[kind === 'country' ? 'country' : 'alpine'], res = P.res;
  const p = await pipelines();
  const n = res * res;
  const ubo = uniformBuffer('erosion', 80);
  const u = new ArrayBuffer(80), uu = new Uint32Array(u), uf = new Float32Array(u);
  const write = (batch) => {
    uu.set([res, batch, P.drops, P.life]);
    uf.set([P.inertia, P.capacity, P.minCap, P.erode, P.deposit, P.evap, P.gravity, P.radius, size / res, P.strata, P.talus[0], P.talus[1], P.thermalRate, 0, 0, 0], 4);
    d.queue.writeBuffer(ubo, 0, u);
  };
  const hb = storageBuffer('ero-fixed', n * 4), flow = storageBuffer('ero-flow', n * 4);
  const ha = storageBuffer('ero-a', n * 4), hc = storageBuffer('ero-b', n * 4), scree = storageBuffer('ero-scree', n * 4);
  const map = texture('erosion-map', 'rgba16float', res, res, { usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
  const submit = (fn) => { const enc = d.createCommandEncoder(), pass = enc.beginComputePass(); fn(pass); pass.end(); d.queue.submit([enc.finish()]); };
  const gDrop = bindGroup(p.drop, 0, [ubo, hb, flow]);
  const gAB = bindGroup(p.thermal, 0, [ubo, ha, hc, scree]), gBA = bindGroup(p.thermal, 0, [ubo, hc, ha, scree]);
  for (let b = 0; b < P.batches; b++) {
    write(b);
    submit((pass) => {
      if (b === 0) dispatch2D(pass, p.init, bindGroup(p.init, 0, [ubo, hb, flow, base]), res, res);
      dispatch2D(pass, p.drop, gDrop, P.drops, 1, 64);
    });
  }
  const steps = P.thermal + (P.thermal & 1);
  submit((pass) => {
    dispatch2D(pass, p.tof, bindGroup(p.tof, 0, [ubo, hb, ha, scree]), res, res);
    for (let k = 0; k < steps; k++) dispatch2D(pass, p.thermal, k & 1 ? gBA : gAB, res, res);
    dispatch2D(pass, p.fin, bindGroup(p.fin, 0, [ubo, ha, flow, scree, base, map]), res, res);
  });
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
