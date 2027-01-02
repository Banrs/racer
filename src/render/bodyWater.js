// Water on the outside of a car. The followed car carries a simulation: drops in the car's own frame that land where the
// rain can reach, hold on by their contact line, run when the air or gravity pulls harder than it holds, sweep up the film in
// their path, merge, and leave over the trailing edges. Every other car is shaded from the same balance of forces, without
// the drops' histories. Nothing larger than the air leaves in place is ever drawn standing still.
import { gpu, shader, buffer, storageBuffer, uniformBuffer, texture, sampler, computePipeline, renderPipeline, entryBindGroup } from '../gpu/device.js';
import { VERTEX_LAYOUT } from './common.js';
import { WGSL_RANDOM, CAP_VOLUME, mpSlope } from './rainPhysics.js';

// The bodywork unfolds into four orthographic charts in one atlas: top, right, left and front (car axes: x right, y up,
// z rearward). Film texels are about 5 mm. The shape is stored at half that resolution.
const CW = 1120, CX = 432, CY = 256, ATLAS_H = CX + 3 * CY;
const TEXEL = 0.005, DROPS = 32768, BUCKETS = 65536, BUCKET = 8, CELL = 0.02;
const PREFILL = 48;
const PIN = 2.06e-5, AIR = 3.3e-5;       // the contact line's hold and the air's drag on a cap (windscreen.js)

const WGSL_CHARTS = /* wgsl */`
struct BodyWaterU {
  lo: vec4f,     // chart origin in the car's frame (m), film texel (m)
  air: vec4f,    // air past the car in its own axes (m/s), time step
  force: vec4f,  // gravity less the car's acceleration, in its own axes (m/s^2), time
  rain: vec4f,   // the rain's velocity relative to the car (m/s), its water content (volume fraction)
  ctl: vec4f,    // arrivals this step, the car simulated or -1, 1 on a fresh start, seed
  drop: vec4f,   // smallest resolved raindrop (m), slope of the size spectrum (1/m), share of arrivals that is rain, spray water content
}
const BW_PIN = ${PIN};
const BW_AIR = ${AIR};
const BW_CELL = ${CELL};
fn bwAxis(c: i32) -> vec3f {
  switch c { case 0: { return vec3f(0.0, 1.0, 0.0); } case 1: { return vec3f(1.0, 0.0, 0.0); } case 2: { return vec3f(-1.0, 0.0, 0.0); } default: { return vec3f(0.0, 0.0, -1.0); } }
}
// A point's place in chart c (film texels within the atlas)
fn bwTexel(c: i32, p: vec3f) -> vec2f {
  let q = (p - bw.lo.xyz) / bw.lo.w;
  switch c { case 0: { return vec2f(q.z, q.x); } case 1: { return vec2f(q.z, q.y + ${CX}.0); } case 2: { return vec2f(q.z, q.y + ${CX + CY}.0); } default: { return vec2f(q.x, q.y + ${CX + 2 * CY}.0); } }
}
fn bwLo(c: i32) -> vec2f { return vec2f(0.0, array<f32, 4>(0.0, ${CX}.0, ${CX + CY}.0, ${CX + 2 * CY}.0)[c]); }
fn bwSize(c: i32) -> vec2f { return array<vec2f, 4>(vec2f(${CW}.0, ${CX}.0), vec2f(${CW}.0, ${CY}.0), vec2f(${CW}.0, ${CY}.0), vec2f(${CX}.0, ${CY}.0))[c]; }
fn bwInside(c: i32, t: vec2f) -> bool { let q = t - bwLo(c); return all(q >= vec2f(2.0)) && all(q < bwSize(c) - 2.0); }
// The point of chart c at texel t and height h along its axis
fn bwPoint(c: i32, t: vec2f, h: f32) -> vec3f {
  let q = (t - bwLo(c)) * bw.lo.w;
  switch c {
    case 0: { return vec3f(q.y + bw.lo.x, h, q.x + bw.lo.z); }
    case 1: { return vec3f(h, q.y + bw.lo.y, q.x + bw.lo.z); }
    case 2: { return vec3f(-h, q.y + bw.lo.y, q.x + bw.lo.z); }
    default: { return vec3f(q.x + bw.lo.x, q.y + bw.lo.y, -h); }
  }
}
fn bwOct(e: vec2f) -> vec3f {
  var n = vec3f(e, 1.0 - abs(e.x) - abs(e.y));
  let t = max(-n.z, 0.0);
  n.x += select(t, -t, n.x >= 0.0); n.y += select(t, -t, n.y >= 0.0);
  return normalize(n);
}
fn bwHash(c: vec3i) -> u32 {
  var h = (bitcast<u32>(c.x) * 73856093u) ^ (bitcast<u32>(c.y) * 19349663u) ^ (bitcast<u32>(c.z) * 83492791u);
  h ^= h >> 15u; h *= 2246822519u; h ^= h >> 13u;
  return h & ${BUCKETS - 1}u;
}
// The air a bead stands in: along the panel, slowed by the boundary layer, and little more than an eddy behind whatever
// stands upstream (tan: how steeply it rises over the point) or on a face that looks rearward.
fn bwAirAt(air: vec3f, n: vec3f, tan: f32) -> vec3f {
  let speed = length(air);
  if (speed < 0.1) { return vec3f(0.0); }
  let along = air - n * dot(air, n);
  let lee = max(smoothstep(0.1, 0.55, tan), smoothstep(0.12, 0.5, dot(air, n) / speed));
  return along * (0.58 * mix(1.0, 0.24, lee));
}
// The largest cap that stands still: drag and the pull along the panel against the hold of its rim
fn bwStanding(u: f32, pull: f32) -> f32 {
  let a = BW_AIR * u * u;
  return 2.0 * BW_PIN / max(a + sqrt(a * a + 4.0 * pull * BW_PIN), 1e-6);
}
`;

// ---- Shape ---------------------------------------------------------------------------------------------------------
const SHAPE_WGSL = /* wgsl */`
@group(0) @binding(0) var<uniform> bw: BodyWaterU;
${WGSL_CHARTS}
struct V { @builtin(position) pos: vec4f, @location(0) n: vec3f, @location(1) h: f32, @location(2) @interpolate(flat) c: u32 }
@vertex fn vs(@location(0) p: vec3f, @location(1) n: vec4f, @builtin(instance_index) c: u32) -> V {
  let ci = i32(c); let a = bwAxis(ci);
  let t = bwTexel(ci, p) / vec2f(${CW}.0, ${ATLAS_H}.0);
  let h = dot(p, a);
  return V(vec4f(t.x * 2.0 - 1.0, 1.0 - t.y * 2.0, clamp(0.5 + h * 0.1, 0.0, 1.0), 1.0), n.xyz, h, c);
}
@fragment fn fs(v: V) -> @location(0) vec4f {
  let t = v.pos.xy * 2.0;
  let lo = bwLo(i32(v.c));
  if (any(t < lo) || any(t >= lo + bwSize(i32(v.c)))) { discard; }
  var n = normalize(v.n);
  n *= select(1.0, -1.0, dot(n, bwAxis(i32(v.c))) < 0.0);
  let s = n / (abs(n.x) + abs(n.y) + abs(n.z));
  let e = select(s.xy, (1.0 - abs(s.yx)) * select(vec2f(-1.0), vec2f(1.0), s.xy >= vec2f(0.0)), s.z < 0.0);
  return vec4f(e, v.h, 1.0);
}`;
// What stands upstream of each point and above it, from the top chart's heights.
const SHELTER_WGSL = /* wgsl */`
@group(0) @binding(0) var<uniform> bw: BodyWaterU;
@group(0) @binding(1) var shape: texture_2d<f32>;
@group(0) @binding(2) var result: texture_storage_2d<rgba16float, write>;
${WGSL_CHARTS}
fn roof(p: vec3f) -> f32 {
  let t = bwTexel(0, p);
  if (!bwInside(0, t)) { return -9.0; }
  let s = textureLoad(shape, vec2i(t * 0.5), 0);
  return select(-9.0, s.z, s.w > 0.5);
}
@compute @workgroup_size(8, 8) fn shelter(@builtin(global_invocation_id) id: vec3u) {
  let dim = textureDimensions(shape);
  if (any(id.xy >= dim)) { return; }
  let t = (vec2f(id.xy) + 0.5) * 2.0;
  let s = textureLoad(shape, id.xy, 0);
  if (s.w < 0.5) { textureStore(result, id.xy, vec4f(0.0, 0.0, -99.0, 0.0)); return; }
  let c = select(select(select(3, 2, t.y < ${CX + 2 * CY}.0), 1, t.y < ${CX + CY}.0), 0, t.y < ${CX}.0);
  let n = bwOct(s.xy);
  let p = bwPoint(c, t, s.z) + n * 0.008;
  var tan = 0.0;
  for (var k = 1; k <= 48; k++) {
    let d = 0.02 * f32(k) + 0.0007 * f32(k * k);
    tan = max(tan, (roof(p - vec3f(0.0, 0.0, d)) - p.y - 0.006) / d);
  }
  // (rain from overhead: a hand's breadth out from the panel)
  let covered = roof(p + vec3f(n.x, 0.0, n.z) * 0.06) > p.y + 0.05 && n.y < 0.97;
  textureStore(result, id.xy, vec4f(s.xy, s.z, select(1.0, -1.0, covered) * (min(tan, 3.0) + 0.01)));
}`;

// ---- Simulation ----------------------------------------------------------------------------------------------------
const SIM_WGSL = /* wgsl */`
struct Load { taken: atomic<u32>, gain: atomic<u32> }
@group(0) @binding(0) var<uniform> bw: BodyWaterU;
@group(0) @binding(1) var<storage, read_write> drops: array<vec4f>;    // head and radius, tail and chart
@group(0) @binding(2) var<storage, read_write> state: array<vec4f>;    // velocity and seed
@group(0) @binding(3) var<storage, read_write> cells: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> loads: array<Load>;
@group(0) @binding(5) var<storage, read_write> film: array<atomic<u32>>;   // deposited water << 12 | passes this step
@group(0) @binding(6) var<storage, read_write> tickets: atomic<u32>;
@group(0) @binding(7) var surf: texture_2d<f32>;
@group(0) @binding(8) var filmIn: texture_2d<f32>;
@group(0) @binding(9) var filmOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(10) var lin: sampler;
${WGSL_CHARTS}
${WGSL_RANDOM}
const CAP = ${CAP_VOLUME};
struct Shape { h: f32, n: vec3f, tan: f32, covered: bool, ok: bool }
// The panel under texel t of chart c: bilinear over the texels that belong to the same panel as the nearest one
fn shapeAt(c: i32, t: vec2f) -> Shape {
  var o: Shape;
  if (!bwInside(c, t)) { return o; }
  let q = t * 0.5 - 0.5; let b = vec2i(floor(q)); let f = fract(q);
  let near = textureLoad(surf, vec2i(t * 0.5), 0);
  if (near.z < -9.0) { return o; }
  var sum = 0.0; var h = 0.0; var n = vec3f(0.0); var tan = 0.0;
  for (var k = 0; k < 4; k++) {
    let off = vec2i(k & 1, k >> 1);
    let s = textureLoad(surf, b + off, 0);
    if (abs(s.z - near.z) > 0.025) { continue; }
    let w = select(1.0 - f.x, f.x, off.x == 1) * select(1.0 - f.y, f.y, off.y == 1) + 1e-4;
    sum += w; h += w * s.z; n += w * bwOct(s.xy); tan += w * abs(s.w);
  }
  return Shape(h / sum, normalize(n), tan / sum, near.w < 0.0, true);
}
fn owner(n: vec3f) -> i32 {
  let a = abs(n);
  if (n.y > 0.0 && a.y >= max(a.x, a.z)) { return 0; }
  if (a.x >= a.z || n.z > 0.0) { return select(2, 1, n.x > 0.0); }
  return 3;
}
// How much of the rain reaches a panel: its tilt into the rain, and nothing behind what stands in the way
fn rainOn(s: Shape) -> f32 {
  let w = bw.rain.xyz;
  let facing = max(0.0, -dot(s.n, w));
  let slope = -w.y / max(length(w.xz), 0.1);
  let clear = smoothstep(-0.05, 0.05, slope - s.tan);
  return facing * select(clear, clear * smoothstep(0.3, 1.2, length(w.xz) / max(-w.y, 0.1)), s.covered);
}

// Smaller drops that touch a larger one give it their water.
@compute @workgroup_size(64) fn merge(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= ${DROPS}u) { return; }
  let a = drops[2u * i];
  if (a.w <= 0.0) { return; }
  let b = bwHash(vec3i(floor(a.xyz / BW_CELL))) * ${BUCKET}u;
  let n = min(atomicLoad(&cells[b]), ${BUCKET - 1}u);
  for (var k = 1u; k <= n; k++) {
    let j = atomicLoad(&cells[b + k]);
    if (j == i) { continue; }
    let o = drops[2u * j];
    if (o.w < a.w || (o.w == a.w && j > i)) { continue; }
    let tail = drops[2u * j + 1u].xyz;
    let ab = o.xyz - tail; let ap = a.xyz - tail;
    let d = ap - ab * clamp(dot(ap, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0);
    if (dot(d, d) < pow(0.86 * (o.w + a.w), 2.0)) {
      atomicAdd(&loads[j].gain, u32(a.w * a.w * a.w * 1e14));
      atomicStore(&loads[i].taken, 1u);
      return;
    }
  }
}

fn clearDrop(i: u32) { drops[2u * i] = vec4f(0.0); drops[2u * i + 1u] = vec4f(0.0); state[i] = vec4f(0.0); }

fn arrive(i: u32) {
  clearDrop(i);
  let ticket = atomicAdd(&tickets, 1u);
  if (f32(ticket) >= bw.ctl.x) { return; }
  let e = u32(bw.ctl.w) * 8191u + ticket * 11u;
  // A chart in proportion to its area, then a place on it
  let pick = rf(e) * f32(${CW * (CX + 2 * CY) + CX * CY});
  let c = select(select(select(3, 2, pick < ${CW * (CX + 2 * CY)}.0), 1, pick < ${CW * (CX + CY)}.0), 0, pick < ${CW * CX}.0);
  let t = bwLo(c) + vec2f(rf(e + 1u), rf(e + 2u)) * bwSize(c);
  let s = shapeAt(c, t);
  if (!s.ok || owner(s.n) != c) { return; }
  let stretch = 0.577 / max(dot(s.n, bwAxis(c)), 0.577);
  var r = 0.0;
  if (rf(e + 3u) < bw.drop.z) {
    let hit = rainOn(s);
    if (rf(e + 4u) * length(bw.rain.xyz) > hit * stretch) { return; }
    // Diameters beyond the smallest resolved one follow the rain's spectrum. A hard hit splashes: what stays
    // behind is the less the faster it came.
    let d = bw.drop.x - log(max(rf(e + 5u), 1e-6)) / bw.drop.y;
    let we = 1000.0 * min(d, 0.006) * hit * hit / 0.072;
    r = min(d, 0.006) * pow(0.5236 / CAP / (1.0 + sqrt(we / 1800.0)), 0.33333);
  } else {
    // The film breaks up: a patch of it draws together into a drop
    let h = textureLoad(filmIn, vec2i(t), 0).x;
    if (rf(e + 4u) * 26.0 > h * stretch) { return; }
    r = pow(h * 1e-6 * mix(0.8e-4, 2.6e-4, rf(e + 5u)) / CAP, 0.33333);
  }
  if (r < 0.0003) { return; }
  let p = bwPoint(c, t, s.h);
  drops[2u * i] = vec4f(p, r); drops[2u * i + 1u] = vec4f(p, f32(c));
  state[i] = vec4f(0.0, 0.0, 0.0, rf(e + 6u));
}

@compute @workgroup_size(64) fn advance(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= ${DROPS}u) { return; }
  let taken = atomicExchange(&loads[i].taken, 0u);
  let gained = f32(atomicExchange(&loads[i].gain, 0u)) * 1e-14;
  if (bw.ctl.z > 0.5) { clearDrop(i); return; }
  let a = drops[2u * i];
  var r = a.w;
  if (r <= 0.0 || taken > 0u) { arrive(i); return; }
  let dt = bw.air.w;
  if (dt <= 0.0) { return; }
  r = pow(r * r * r + gained, 0.33333);
  var c = i32(drops[2u * i + 1u].w);
  var p = a.xyz;
  var s = shapeAt(c, bwTexel(c, p));
  if (!s.ok) { clearDrop(i); return; }
  // Past the shoulder of a panel the next chart sees it better.
  let best = owner(s.n);
  if (best != c && dot(s.n, bwAxis(best)) > dot(s.n, bwAxis(c)) + 0.08) {
    let o = shapeAt(best, bwTexel(best, p));
    if (o.ok && abs(o.h - dot(p, bwAxis(best))) < 0.018) { s = o; c = best; }
  }
  let seed = state[i].w;
  var v = state[i].xyz; v -= s.n * dot(v, s.n);
  let air = bwAirAt(bw.air.xyz, s.n, s.tan);
  // Gusts shake the drag on the time and length scales of the boundary layer's large eddies.
  let gust = 1.0 + 0.22 * sin(bw.force.w * (19.0 + 17.0 * seed) + p.z * 9.0 + seed * 40.0);
  let pull = bw.force.xyz - s.n * dot(bw.force.xyz, s.n);
  let f = pull + air * (length(air) * gust * BW_AIR / r);
  let fm = length(f);
  let speed0 = length(v);
  // A moving rim holds less, and less again over glass or lacquer that is already wet.
  let wetness = textureLoad(filmIn, vec2i(bwTexel(c, p)), 0).x;
  let hold = BW_PIN / (r * r) * (0.78 + 0.44 * seed) * (1.0 - 0.37 * smoothstep(0.008, 0.07, speed0)) * (1.0 - 0.45 * smoothstep(1.0, 9.0, wetness));
  var goal = vec3f(0.0);
  if (fm > hold) {
    let dir = f / fm;
    let side = cross(s.n, dir);
    let wander = sin(p.z * 61.0 + p.x * 37.0 + seed * 91.0) + 0.6 * sin(dot(p, vec3f(143.0, 117.0, 129.0)) + seed * 17.0);
    goal = normalize(dir + side * 0.11 * wander) * min((fm - hold) * 17400.0 * r * r, 5.6);
  }
  let tau = clamp(17400.0 * r * r, 0.012, 0.09);
  let fade = exp(-dt / tau);
  let step = goal * dt + (v - goal) * (tau * (1.0 - fade));
  v = goal + (v - goal) * fade;
  let q = p + step;
  let t0 = bwTexel(c, p); let t1 = bwTexel(c, q);
  let to = shapeAt(c, t1);
  let far = length(step);
  // Over an edge the air takes it. (A seam it can cross is no edge.)
  if (!to.ok || abs(to.h - dot(q, bwAxis(c))) > 0.012 + 0.6 * far) { clearDrop(i); return; }
  let now = bwPoint(c, t1, to.h);
  // The path takes up the film it crosses and leaves a thinner one.
  let n = clamp(i32(ceil(length(t1 - t0))), 1, 16);
  var vol = r * r * r * CAP;
  let moved = far > 2e-5;
  if (moved) {
    var found = 0.0;
    for (var k = 1; k <= n; k++) { found += textureLoad(filmIn, vec2i(mix(t0, t1, f32(k) / f32(n))), 0).x; }
    let ca = 0.0139 * length(v);
    let left = 1.25 * r * pow(ca, 0.66667) * 0.34;                   // (Landau and Levich: what a moving drop leaves behind)
    let leave = min(left * 1.1 * r * far, 0.3 * vol);
    vol += min(0.8 * found / f32(n) * 1e-6 * 1.7 * r * far, 0.5 * vol) - leave;
    let each = u32(clamp(leave / f32(n) / (bw.lo.w * bw.lo.w) * 1e6 * 64.0, 0.0, 60000.0));
    for (var k = 1; k <= n; k++) {
      let t = vec2i(mix(t0, t1, f32(k) / f32(n)));
      atomicAdd(&film[u32(t.y) * ${CW}u + u32(t.x)], (each << 12u) + 1u);
    }
  }
  r = pow(vol / CAP, 0.33333);
  // No cap much wider than the capillary length holds together, in fast air far less.
  r = min(r, mix(0.0030, 0.0016, smoothstep(20.0, 60.0, length(air))));
  r -= 0.000002 * dt;
  if (r < 0.00022) { clearDrop(i); return; }
  let run = length(v);
  let back = v * (0.011 + r * 3.0 / max(run, 0.05) * smoothstep(0.02, 0.5, run));
  drops[2u * i] = vec4f(now, r);
  drops[2u * i + 1u] = vec4f(now - back, f32(c));
  state[i] = vec4f(v, seed);
}

@compute @workgroup_size(64) fn bin(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= ${DROPS}u) { return; }
  let a = drops[2u * i];
  if (a.w <= 0.0) { return; }
  let tail = drops[2u * i + 1u].xyz;
  let pad = a.w * 1.1 + 0.0006;
  let lo = vec3i(floor((min(a.xyz, tail) - pad) / BW_CELL)); let hi = min(vec3i(floor((max(a.xyz, tail) + pad) / BW_CELL)), lo + 4);
  let ab = a.xyz - tail; let l2 = max(dot(ab, ab), 1e-12);
  for (var z = lo.z; z <= hi.z; z++) { for (var y = lo.y; y <= hi.y; y++) { for (var x = lo.x; x <= hi.x; x++) {
    let m = (vec3f(f32(x), f32(y), f32(z)) + 0.5) * BW_CELL;
    let d = m - tail - ab * clamp(dot(m - tail, ab) / l2, 0.0, 1.0);
    if (any(abs(d) > vec3f(BW_CELL * 0.5 + pad))) { continue; }
    let b = bwHash(vec3i(x, y, z)) * ${BUCKET}u;
    let k = atomicAdd(&cells[b], 1u) + 1u;
    if (k < ${BUCKET}u) { atomicStore(&cells[b + k], i); }
  } } }
}

// The film: rain that did not stay as drops, what runs off the drops, its drift under the air's shear and its loss.
@compute @workgroup_size(8, 8) fn flow(@builtin(global_invocation_id) id: vec3u) {
  let dim = textureDimensions(filmIn);
  if (any(id.xy >= dim)) { return; }
  let t = vec2f(id.xy) + 0.5;
  let c = select(select(select(3, 2, t.y < ${CX + 2 * CY}.0), 1, t.y < ${CX + CY}.0), 0, t.y < ${CX}.0);
  let got = atomicExchange(&film[id.y * dim.x + id.x], 0u);
  let s = textureLoad(surf, vec2i(t * 0.5), 0);
  if (bw.ctl.z > 0.5 || s.z < -9.0 || !bwInside(c, t)) { textureStore(filmOut, id.xy, vec4f(0.0)); return; }
  let dt = bw.air.w;
  let n = bwOct(s.xy);
  let here = Shape(s.z, n, abs(s.w), s.w < 0.0, true);
  let old = textureLoad(filmIn, id.xy, 0).x;
  let air = bwAirAt(bw.air.xyz, n, here.tan) * 1.7;
  // Mean speed of a film under shear: stress times thickness over twice the viscosity
  let drift = air * (length(air) * 0.0024 * old * 1e-6 / 0.002);
  let g = bw.force.xyz - n * dot(bw.force.xyz, n);
  let drain = g * (1e6 * old * 1e-6 * old * 1e-6 / 3.0);
  let v = drift + drain;
  let p = bwPoint(c, t, s.z);
  let back = bwTexel(c, p - v * (min(length(v), 1.2) / max(length(v), 1e-5)) * dt);
  var h = old;
  if (bwInside(c, back)) { h = textureSampleLevel(filmIn, lin, back / vec2f(dim), 0.0).x; }
  let passes = got & 4095u;
  if (passes > 0u) { h *= 0.35; }
  h += f32(got >> 12u) / 64.0;
  let hit = rainOn(here);
  let we = 1.9 * hit * hit;
  h += bw.rain.w * hit * dt * 1e6 / (1.0 + sqrt(we / 180.0) * 1.6);
  h += bw.drop.w * length(bw.air.xyz) * 0.05 * dt * 1e6;
  // Lacquer sheds water: a thin film gathers into beads too fine to follow, and the air dries it.
  h *= exp(-dt * (0.35 + 0.012 * length(air)));
  textureStore(filmOut, id.xy, vec4f(min(h, 400.0), 0.0, 0.0, 0.0));
}`;

// ---- Shading -------------------------------------------------------------------------------------------------------
// Needs bw (BodyWaterU), bwSurf, bwFilm, bwCells and bwDrops bound, and hash22 and sat of WGSL_COMMON.
const WGSL_BODY_WATER = /* wgsl */`
${WGSL_CHARTS}
struct BodyWet { tilt: vec3f, cap: f32, fine: f32, film: f32, open: f32 }
// Where a point of the shell stands: 1 on the outermost panel of any chart that faces it, and how sheltered (tan).
fn bwPlace(p: vec3f, n: vec3f) -> vec3f {
  var open = 0.0; var tan = 0.0; var sum = 0.0;
  for (var k = 0; k < 3; k++) {
    let c = select(select(3, select(2, 1, n.x > 0.0), k == 1), 0, k == 0);
    let facing = dot(n, bwAxis(c));
    if (facing < 0.25) { continue; }
    let t = bwTexel(c, p);
    if (!bwInside(c, t)) { continue; }
    let s = textureLoad(bwSurf, vec2i(t * 0.5), 0);
    if (s.w == 0.0) { continue; }
    let off = abs(s.z - dot(p, bwAxis(c)));
    let match_ = 1.0 - smoothstep(0.016, 0.03, off - 0.01 * sqrt(1.0 - facing * facing) / facing);
    let w = facing * facing * match_;
    open = max(open, match_); tan += w * abs(s.w); sum += w;
  }
  return vec3f(open, tan / max(sum, 1e-4), sum);
}
// Beads under the size that is followed. Each place grows one after another as rain finds it, up to the size the air and
// the slope let stand, until a runner takes it. slope, cover, and the share too fine for the pixel
fn bwBeads(p: vec2f, cell: f32, most: f32, wet: f32, seed: f32, fw: f32, time: f32) -> vec4f {
  let top = min(most, 0.3 * cell);
  let k = smoothstep(0.35, 1.4, top / max(fw, 1e-6));
  let fine = wet * 0.24 * smoothstep(0.0, 0.3 * cell, top);
  if (k <= 0.001 || wet <= 0.0) { return vec4f(0.0, 0.0, 0.0, fine); }
  let q = p / cell; let b = floor(q);
  var best = vec4f(0.0);
  for (var j = -1; j <= 1; j++) { for (var i = -1; i <= 1; i++) {
    let c = b + vec2f(f32(i), f32(j));
    let h = hash22(c + seed);
    let life = time * (0.04 + 0.05 * h.x) + h.y * 7.0;
    let g = hash22(c + seed + floor(life) * 3.17);
    if (g.x > 0.72 * wet) { continue; }
    let age = fract(life);
    let r = top * pow(age, 0.3333) * (0.45 + 0.55 * g.y) * (1.0 - smoothstep(0.97, 1.0, age));
    let d = p - (c + 0.5 + (vec2f(g.y, fract(g.x * 37.3)) - 0.5) * 0.5) * cell;
    let l = length(d);
    let cover = sat((r - l) / max(fw, 1e-6) + 0.5) * min(1.0, r / (0.5 * fw));
    if (cover > best.z) { let x = l / max(r, l); best = vec4f(d / max(l, 1e-6) * (x / sqrt(1.25 - x * x)), cover, 0.0); }
  } }
  return vec4f(best.xy * best.z * k, best.z * k, fine * (1.0 - k));
}
// Runners on a car whose drops are not followed: lanes along the flow, every streak at a speed of its own
fn bwStreaks(p: vec2f, dir: vec2f, travel: f32, amount: f32, fw: f32) -> vec3f {
  let k = smoothstep(0.35, 1.3, 0.0011 / max(fw, 1e-6)) * amount;
  if (k <= 0.001) { return vec3f(0.0); }
  let side = vec2f(-dir.y, dir.x);
  let lane = floor(dot(p, side) / 0.011);
  let h = hash22(vec2f(lane, 7.3));
  let run = (dot(p, dir) - travel * (0.55 + 0.9 * h.x)) / (0.16 + 0.17 * h.y) + h.y * 31.0;
  let g = hash22(vec2f(lane, floor(run)));
  if (g.x > 0.62 * amount) { return vec3f(0.0); }
  let s = (fract(run) - 0.72) / 0.28;
  if (s <= 0.0) { return vec3f(0.0); }
  let wob = 0.0022 * sin(dot(p, dir) * 47.0 + g.y * 40.0);
  let off = dot(p, side) - (lane + 0.5) * 0.011 - wob - (g.y - 0.5) * 0.0035;
  let r = mix(0.0003, 0.0007 + 0.0008 * g.y, sqrt(s)) * (1.0 - smoothstep(0.985, 1.0, s));
  let cover = sat((r - abs(off)) / max(fw, 1e-6) + 0.5) * min(1.0, r / (0.5 * fw));
  let x = clamp(off / max(r, 1e-6), -1.0, 1.0);
  return vec3f(side * (x / sqrt(1.25 - x * x)) * cover, cover) * k;
}
// Smooth noise about zero
fn bwWave(q: vec2f) -> f32 {
  let b = floor(q); let f = q - b; let w = f * f * (3.0 - 2.0 * f);
  return 2.0 * mix(mix(hash22(b).x, hash22(b + vec2f(1.0, 0.0)).x, w.x), mix(hash22(b + vec2f(0.0, 1.0)).x, hash22(b + 1.0).x, w.x), w.y) - 1.0;
}
// The water on a panel at p (car's frame, rest pose) with normal n. fw: the pixel's footprint (m). speed: the car's, m/s.
// travel: how far a runner has come. wet: the water the weather brings (0..1).
fn bodyWater(p: vec3f, n: vec3f, fw: f32, car: i32, speed: f32, travel: f32, wet: f32, time: f32) -> BodyWet {
  var o: BodyWet;
  let place = bwPlace(p, n);
  // (the rear faces are in no chart: they stand in the wake, misted by the car's own spray)
  let rear = smoothstep(0.35, 0.7, n.z);
  o.open = max(place.x, rear);
  if (wet <= 0.0 || o.open <= 0.0) { return o; }
  let followed = car == i32(bw.ctl.y);
  let air = bwAirAt(select(vec3f(0.0, 0.0, speed), bw.air.xyz, followed), n, mix(place.y, 1.0, rear * (1.0 - place.x)));
  let u = length(air);
  let down = vec3f(0.0, -1.0, 0.0) - n * -n.y;
  let most = bwStanding(u, 9.81 * length(down));
  let lit = wet * o.open * smoothstep(-0.25, 0.1, n.y);
  let a = abs(n);
  var w = pow(a, vec3f(6.0)); w /= w.x + w.y + w.z;
  let pull = BW_AIR * air * u / 0.001 + 9.81 * down;
  let run = smoothstep(0.55, 1.0, 0.0011 / max(most, 1e-5)) * step(0.001, u) * smoothstep(8.0, 24.0, speed);
  for (var k = 0; k < 3; k++) {
    if (w[k] < 0.06) { continue; }
    var q = p.zy; var U = vec3f(0.0, 0.0, 1.0); var V = vec3f(0.0, 1.0, 0.0);
    if (k == 1) { q = p.xz; U = vec3f(1.0, 0.0, 0.0); V = vec3f(0.0, 0.0, 1.0); }
    if (k == 2) { q = p.xy; U = vec3f(1.0, 0.0, 0.0); }
    let s = f32(k) * 19.3;
    let x = bwBeads(q, 0.0068, most, lit, s, fw, time);
    let y = bwBeads(q + 0.37, 0.0033, most, lit, s + 5.1, fw, time);
    let b = select(y, x, x.z >= y.z);
    var g = b.xyz;
    if (!followed && run > 0.0) {
      let d = vec2f(dot(pull, U), dot(pull, V));
      if (dot(d, d) > 1e-4) { let r = bwStreaks(q, normalize(d), travel, lit * run, fw); if (r.z > g.z) { g = r; } }
    }
    o.tilt += (U * g.x + V * g.y) * w[k];
    o.cap += g.z * w[k]; o.fine += min(1.0, x.w + y.w) * w[k];
  }
  // The rain that splashes off wets all it strikes: in fast air a sheet of a few hundredths of a millimetre, sheared into
  // ripples that run back with it.
  let sheet = lit * mix(0.3, 0.75, smoothstep(8.0, 45.0, speed));
  let rough = sheet * 0.03 * smoothstep(7.0, 26.0, u) * smoothstep(0.012, 0.004, fw);
  if (rough > 0.0005) {
    let along = air / u; let over = cross(n, along);
    let q = vec2f(dot(p, over) * 62.0, (dot(p, along) - travel * 0.7) * 95.0);
    o.tilt += (along * bwWave(q) + over * (0.6 * bwWave(q.yx * vec2f(0.53, 1.31) + 9.7))) * (rough * (1.0 - o.cap));
  }
  if (!followed) { o.film = sheet; return o; }
  // The drops themselves, where a pixel can tell them apart, else their share of its area
  let near = smoothstep(0.35, 1.0, 0.0011 / max(fw, 1e-6));
  let cell = bwHash(vec3i(floor(p / BW_CELL))) * ${BUCKET}u;
  let count = min(bwCells[cell], ${BUCKET - 1}u);
  var best = vec4f(0.0);
  for (var k = 1u; k <= count; k++) {
    let j = bwCells[cell + k];
    let head = bwDrops[2u * j];
    let tail = bwDrops[2u * j + 1u];
    let ab = head.xyz - tail.xyz;
    var ap = p - tail.xyz;
    let s = clamp(dot(ap, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0);
    var d = ap - ab * s;
    let lift = dot(d, n);
    if (abs(lift) > 0.009) { continue; }
    d -= n * lift;
    let long = length(ab) / head.w;
    let r = head.w * mix(1.0, mix(0.3, 1.0, sqrt(s)), smoothstep(0.5, 3.0, long));
    let l = length(d);
    let cover = sat((r - l) / max(fw, 1e-6) + 0.5) * min(1.0, r / (0.5 * fw));
    if (cover > best.w) { let x = l / max(r, l); best = vec4f(d / max(l, 1e-6) * (x / sqrt(1.25 - x * x)) * cover, cover); }
  }
  if (best.w * near > o.cap) { o.tilt = best.xyz * near; o.cap = best.w * near; }
  o.fine = min(1.0, o.fine + best.w * (1.0 - near));
  // The film's own relief: rivulets stand a tenth of a millimetre proud along their paths.
  var h = 0.0; var hs = 0.0; var fall = vec3f(0.0);
  let e = vec2f(1.0 / ${CW}.0, 1.0 / ${ATLAS_H}.0);
  for (var k = 0; k < 3; k++) {
    let c = select(select(3, select(2, 1, n.x > 0.0), k == 1), 0, k == 0);
    let f = max(0.0, dot(n, bwAxis(c)) - 0.2);
    if (f <= 0.0) { continue; }
    let t = bwTexel(c, p) * e;
    let at = textureSampleLevel(bwFilm, bwSampler, t, 0.0).x;
    h += f * at; hs += f;
    if (at > 0.5 || sheet > 0.0) {
      let a0 = textureSampleLevel(bwFilm, bwSampler, t + vec2f(e.x, 0.0), 0.0).x - textureSampleLevel(bwFilm, bwSampler, t - vec2f(e.x, 0.0), 0.0).x;
      let a1 = textureSampleLevel(bwFilm, bwSampler, t + vec2f(0.0, e.y), 0.0).x - textureSampleLevel(bwFilm, bwSampler, t - vec2f(0.0, e.y), 0.0).x;
      fall -= (bwPoint(c, bwLo(c) + vec2f(a0, a1), 0.0) - bwPoint(c, bwLo(c), 0.0)) / bw.lo.w * (f * 1e-6 / (2.0 * bw.lo.w));
    }
  }
  fall -= n * dot(fall, n);
  o.tilt += fall * ((1.0 - o.cap) * o.open / max(hs, 1e-4));
  o.film = max(sheet, smoothstep(0.6, 9.0, h / max(hs, 1e-4)) * o.open);
  return o;
}`;

class BodyWater {
  constructor() {
    this.u = new Float32Array(24);
    this.key = ''; this.car = -1; this.time = 0; this.seed = 1; this.fresh = true; this.enabled = true;
    this.last = null; this.force = [0, -9.81, 0];
    this.u[21] = this.u[17] = -1;
  }

  async init() {
    const U = GPUTextureUsage;
    this.ubo = uniformBuffer('body-water-u', this.u.byteLength);
    this.drops = storageBuffer('body-water-drops', DROPS * 32);
    this.state = storageBuffer('body-water-state', DROPS * 16);
    this.cells = storageBuffer('body-water-cells', BUCKETS * BUCKET * 4);
    this.loads = storageBuffer('body-water-loads', DROPS * 8);
    this.deposit = storageBuffer('body-water-deposit', CW * ATLAS_H * 4);
    this.tickets = storageBuffer('body-water-tickets', 4);
    this.film = [0, 1].map((i) => texture('body-water-film-' + i, 'rgba16float', CW, ATLAS_H, { usage: U.STORAGE_BINDING | U.TEXTURE_BINDING }));
    this.filmViews = this.film.map((t) => t.createView());
    this.flip = 0;
    this.noShape = texture('body-shape-none', 'rgba16float', 1, 1, { usage: U.TEXTURE_BINDING }).createView();
    const shape = shader('body-water-shape', SHAPE_WGSL), sim = shader('body-water-sim', SIM_WGSL);
    const kernel = (name) => computePipeline({ label: 'body-water-' + name, layout: 'auto', compute: { module: sim, entryPoint: name } });
    [this.pShape, this.pShelter, this.pMerge, this.pMove, this.pBin, this.pFlow] = await Promise.all([
      renderPipeline({
        label: 'body-water-shape', layout: 'auto', vertex: { module: shape, entryPoint: 'vs', buffers: [VERTEX_LAYOUT] },
        fragment: { module: shape, entryPoint: 'fs', targets: [{ format: 'rgba16float' }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
      }),
      computePipeline({ label: 'body-water-shelter', layout: 'auto', compute: { module: shader('body-water-shelter', SHELTER_WGSL), entryPoint: 'shelter' } }),
      kernel('merge'), kernel('advance'), kernel('bin'), kernel('flow'),
    ]);
  }

  // Unfold a model's bodywork: meshes [{ vb, ib, indexFormat, indexCount }], once.
  unfold(meshes, min, max, label) {
    const U = GPUTextureUsage, w = CW / 2, h = ATLAS_H / 2;
    const texel = Math.max(TEXEL, (max[2] - min[2] + 0.06) / CW, (max[0] - min[0] + 0.06) / CX, (max[1] - min[1] + 0.06) / CY);
    const lo = [0, 1, 2].map((k) => (min[k] + max[k]) / 2 - texel * [CX, CY, CW][k] / 2);
    const surf = texture('body-shape-' + label, 'rgba16float', w, h, { usage: U.STORAGE_BINDING | U.TEXTURE_BINDING });
    const raw = texture('body-shape-raw', 'rgba16float', w, h, { usage: U.RENDER_ATTACHMENT | U.TEXTURE_BINDING });
    const depth = texture('body-shape-depth', 'depth32float', w, h, { usage: U.RENDER_ATTACHMENT });
    const data = new Float32Array(24); data.set([...lo, texel]);
    const ubo = buffer('body-shape-u', data, GPUBufferUsage.UNIFORM), view = surf.createView();
    const enc = gpu.device.createCommandEncoder({ label: 'body-shape' });
    const pass = enc.beginRenderPass({
      label: 'body-shape', colorAttachments: [{ view: raw.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }],
      depthStencilAttachment: { view: depth.createView(), depthLoadOp: 'clear', depthStoreOp: 'discard', depthClearValue: 0 },
    });
    pass.setPipeline(this.pShape);
    pass.setBindGroup(0, entryBindGroup(this.pShape, [ubo], 'body-shape'));
    for (const m of meshes) {
      pass.setVertexBuffer(0, m.vb); pass.setIndexBuffer(m.ib, m.indexFormat);
      pass.drawIndexed(m.indexCount, 4);
    }
    pass.end();
    const c = enc.beginComputePass({ label: 'body-shelter' });
    c.setPipeline(this.pShelter);
    c.setBindGroup(0, entryBindGroup(this.pShelter, [ubo, raw.createView(), view], 'body-shelter'));
    c.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
    c.end();
    gpu.device.queue.submit([enc.finish()]);
    gpu.device.queue.onSubmittedWorkDone().then(() => { raw.destroy(); depth.destroy(); ubo.destroy(); });
    return { view, lo, texel };
  }

  stop() { this.car = -1; this.key = ''; this.last = null; this.active = false; }

  // One frame for car `car` drawn from `shape`. rows: its world rows (12 floats). velocity, wind: world m/s. rate: mm/h.
  // spray: water per volume of air thrown up by cars ahead.
  set({ car, key, shape, rows, velocity, wind, rate, spray = 0, dt }) {
    dt = Math.min(Math.max(dt || 0, 0), 0.05);
    const u = this.u, local = (x, y, z) => [0, 1, 2].map((k) => x * rows[k] + y * rows[k + 4] + z * rows[k + 8]);
    if (key !== this.key) { this.key = key; this.fresh = true; this.last = null; }
    this.shape = shape; this.car = car; this.active = true; this.dt = dt;
    this.time = (this.time + dt) % 4096;
    const air = local(wind[0] - velocity[0], wind[1] - velocity[1], wind[2] - velocity[2]);
    // Fall speed of the drop that carries the median of the water
    const fall = 9.65 - 10.3 * Math.exp(-0.6 * 3.67 / Math.max(1, mpSlope(rate) * 1));
    const rain = local(wind[0] - velocity[0], wind[1] - velocity[1] - fall, wind[2] - velocity[2]);
    const pull = [0, -9.81, 0];
    if (this.last && dt > 0) for (let k = 0; k < 3; k++) pull[k] -= Math.max(-40, Math.min(40, (velocity[k] - this.last[k]) / dt));
    const g = local(...pull), blend = this.last ? 1 - Math.exp(-dt / 0.16) : 1;
    if (dt > 0 || !this.last) { for (let k = 0; k < 3; k++) this.force[k] += (g[k] - this.force[k]) * blend; this.last = [...velocity]; }
    // Resolve the rain's largest drops, as many as the pool replaces in a step. The rest feeds the film.
    const speed = Math.hypot(...rain), slope = mpSlope(rate) * 1000;
    const area = (CW * (CX + 2 * CY) + CX * CY) * shape.texel ** 2 * 1.7321, step = this.fresh ? 1 / 30 : dt;
    const all = rate > 0.05 ? 8e6 / (slope / 1000) * speed * area * step / 1000 : 0;
    const most = 5200, least = Math.max(0.0007, Math.log(Math.max(1, all / most)) / slope);
    const drops = all * Math.exp(-slope * least), breakup = (rate > 0.05 || spray > 1e-8) ? 1500 * step * 60 : 0;
    const carry = (this.carry || 0) + drops + breakup, arrivals = Math.floor(carry);
    this.carry = Math.min(1, carry - arrivals);
    u.set([...shape.lo, shape.texel, ...air, step, ...this.force, this.time, ...rain, rate / 3.6e6 / fall]);
    u.set([arrivals, car, 0, this.seed, least, slope, drops / Math.max(1e-6, drops + breakup), spray], 16);
  }

  _groups() {
    if (this._surf === this.shape.view) return;
    this._surf = this.shape.view;
    const make = (pipe, label) => [0, 1].map((f) => entryBindGroup(pipe, [{ buffer: this.ubo, size: this.u.byteLength }, this.drops, this.state, this.cells, this.loads, this.deposit,
      this.tickets, this.shape.view, this.filmViews[f], this.filmViews[1 - f], sampler('linear')], label));
    this.groups = { merge: make(this.pMerge, 'body-merge'), move: make(this.pMove, 'body-move'), bin: make(this.pBin, 'body-bin'), flow: make(this.pFlow, 'body-flow') };
  }

  _step(enc) {
    this.seed = (this.seed + 1) % 65521;
    const f = this.flip, g = this.groups, n = DROPS / 64;
    enc.clearBuffer(this.tickets);
    const run = (pass, pipe, group, x, y = 1) => { pass.setPipeline(pipe); pass.setBindGroup(0, group[f]); pass.dispatchWorkgroups(x, y); };
    const a = enc.beginComputePass({ label: 'body-water' });
    run(a, this.pMerge, g.merge, n); run(a, this.pMove, g.move, n); run(a, this.pFlow, g.flow, CW / 8, ATLAS_H / 8);
    a.end();
    enc.clearBuffer(this.cells);
    const b = enc.beginComputePass({ label: 'body-water-bin' });
    run(b, this.pBin, g.bin, n);
    b.end();
    this.flip = 1 - f;
  }

  run(enc) {
    const q = gpu.device.queue, u = this.u;
    if (!this.active) { u[17] = -1; q.writeBuffer(this.ubo, 0, u); return; }
    this._groups();
    if (this.fresh) {
      // A car joins already wet: play the last seconds of rain in coarse steps of their own before this frame.
      this.fresh = false;
      for (let i = 0; i < PREFILL; i++) {
        u[18] = i ? 0 : 1; u[19] = this.seed; u[11] = this.time - (PREFILL - i) / 30;
        q.writeBuffer(this.ubo, 0, u);
        const e = gpu.device.createCommandEncoder({ label: 'body-water-start' });
        this._step(e);
        q.submit([e.finish()]);
      }
      u[18] = 0; u[19] = this.seed; u[11] = this.time;
      q.writeBuffer(this.ubo, 0, u);
      return;
    }
    u[19] = this.seed;
    q.writeBuffer(this.ubo, 0, u);
    if (this.dt > 0) this._step(enc);
  }
}

export { BodyWater, WGSL_BODY_WATER, PIN, AIR };
