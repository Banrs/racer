// Grass: instanced tufts of blades on the verges inside the circuit corridor and on a band of meadow behind the
// barriers. Tufts are scattered in track coordinates, so none ever stands on asphalt, a kerb or a gravel bed. Each
// 16 m stretch of each side is generated the first time the camera comes near it and stored in random order, so
// drawing a prefix thins it evenly with distance; blades shrink into the turf before they are dropped.
import { gpu, unscoped, shader, buffer, indexBuffer, computePassPipeline, bindLayout, pipelineLayout } from '../../gpu/device.js';
import { aabbInFrustum, mulberry32, clamp, lerp, saturate } from '../../core/math.js';
import { WGSL_WET, WGSL_LAYERS, frameBindGroupLayout, gbufferPipeline, MODEL, WGSL_GEOMETRY } from '../../render/common.js';
import { MAT, MAT_M, MAT_LOD_SHIFT } from '../../render/textures.js';
import { SURF, KERB_W, GRAVEL_INSET, GRAVEL_OUTSET, SHELF, BARRIER } from '../track/track.js';
import { TERRAIN, blocked } from '../terrain/terraingen.js';
import { packRootNormal, WGSL_ROOT, WGSL_TUFTS, TuftBatch, MAX_CLOSE } from './tufts.js';
import { WGSL_AIR_U, WGSL_CAR_GUST } from '../../render/airflow.js';

const CHUNK = 16;            // metres of track per chunk
const DENS_VERGE = 24;       // tufts per m^2 on the mown verge
const DENS_BAND = 7;         // on the meadow behind the barrier
const BAND0 = 0.4, BAND = 11;      // the meadow band starts this far behind the barrier line and is this wide (m)
const MESH_OUTER = 3.0;      // the corridor mesh reaches this far behind the barrier; terrain takes over beyond
// blades per tuft by quality: drawing fewer of a tuft's blades thins it evenly (each blade is placed by its own hash)
const BLADES = { low: 10, medium: 12, high: 20, ultra: 26 };
// Close to the eye a tuft fills up with more: their number rises from its own at far metres to most at near, each of
// them growing out of the turf in its turn. Each distance band draws only the blades that have started growing.
const CLOSE = { low: { near: 2.5, far: 8, verge: 28, meadow: 48 }, medium: { near: 3, far: 11, verge: 48, meadow: 90 }, high: { near: 4, far: 15, verge: 96, meadow: 210 }, ultra: { near: 5, far: 25, verge: 130, meadow: 260 } };
const MAX_BLADES = Math.max(...Object.values(CLOSE).map((c) => Math.max(c.verge, c.meadow)));

const CULL = /* wgsl */`
${WGSL_TUFTS}
@group(0) @binding(4) var<storage, read> roots: array<vec4u>;

@compute @workgroup_size(64) fn cs_main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= cu.counts.z) { return; }
  let root = roots[id.x]; let word = root.w;
  let p = bitcast<vec3f>(root.xyz);
  let delta = p - cu.cam.xyz;
  let d2 = dot(delta, delta);
  let dist = sqrt(d2);
  let fade = pow(saturate((cu.lod.y - dist) / (cu.lod.y - cu.lod.x)), 1.5) * cu.lod.z;
  let rank = f32(word & 255u) / 255.0;
  let n = tuftNormal(word);
  let px = dist / cu.cam.w;
  let mown = f32((word >> 20u) & 1u);
  let detail = tuftDetail(delta, dist, n, px, mown);
  let keep = max(mix(0.6, 0.18, mown), 16.0 / max(1.0, detail));
  let grow = round(255.0 * smoothstep(rank, rank + 0.1, min(fade, keep) * 1.1));
  if (grow <= 0.0) { return; }
  let h = tuftHeight(word);
  let height = h * (grow / 255.0) * mix(1.65, 1.15, mown);
  if (hidden(p, height, n.y, mix(0.34, 0.27, mown), max(0.006, px * 0.57))) { return; }

  let threshold = h * cu.cam.w * (0.285 + f32((word >> 14u) & 63u) * 0.0012);
  let along = dot(delta, cu.travel.xyz);
  let motion = 0.096 * cu.cam.w * cu.cam.w * max(0.0, cu.travel.w - along * along / max(d2, 1.0));
  let far = d2 > 100.0 && d2 * 1.5 + min(6.0 * d2, motion) > threshold * threshold;
  let packed = (word & ~255u) | u32(grow);
  emit(vec4u(root.xyz, packed), detail, far);
}`;

const CODE = /* wgsl */`
${WGSL_GEOMETRY}
${WGSL_ROOT}
${WGSL_LAYERS}
${WGSL_WET}
// lod: x = full-density distance, y = far limit, z = density scale, w = blades per tuft; close: x = near, y = far, z = most, w = its own
struct GU { lod: vec4f, close: vec4f, cam: vec4f, travel: vec4f, vp: mat4x4f, counts: vec4u }
@group(1) @binding(0) var<uniform> gu: GU;
${WGSL_AIR_U}
@group(1) @binding(1) var<uniform> airU: AirU;
${WGSL_CAR_GUST}

struct VIn { @builtin(vertex_index) vi: u32, @location(0) pos: vec3f, @location(1) prm: u32 }
struct VOut {
  @builtin(position) clip: vec4f,
  @location(0) prev: vec3f,
  @location(1) @interpolate(flat) ground: vec4f,   // xz, or the shared colour and dryness
  @location(6) @interpolate(flat) mown: f32,
  @location(2) @interpolate(flat) turf: vec4f,     // surface normal and close shading weight
  @location(3) @interpolate(flat) blade: vec4f,    // seed, width direction xz
  @location(4) tb: vec2f,                         // height along the blade 0..1, side -1..1
  @location(5) face: vec3f,                       // normal, curled across its width
}

// The gusts that cross the woods (gustAt in shaders.js: the same fronts at the same 5 m/s) run on over the grass, with
// waves some 14 m long riding on them; on top each blade shakes at a rate of its own. At most 1.25 (see prepare).
fn windGust(xz: vec2f, t: f32, phase: f32, rate: f32) -> f32 {
  let q = windAxes(xz, view.wind, view.camPos.w - t);
  let x = q.x; let y = q.y;
  let g = 0.7 + 0.3 * windFront(q);
  return g * (0.7 + 0.3 * sin(x * 0.46 + 1.4 * sin(y * 0.19 + x * 0.06)) + 0.25 * sin(rate * t + phase)) * view.wind.z;
}
// A blade bends, it does not stretch: how much its line shrinks (or, blown upright, grows) under the wind's bend.
fn bladeKeep(lean: vec3f, bend: vec3f, bh: f32) -> f32 {
  let b = lean + bend;
  return sqrt((dot(lean, lean) + bh * bh) / max(dot(b, b) + bh * bh, 1e-10));
}

struct Blade {
  root: vec3f, bh: f32, lean: vec3f, bend: vec3f, bendP: vec3f, wdir: vec3f,
  width: f32, turf: vec4f, field: vec3f, data: vec4f
}

fn shape(pos: vec3f, prm: u32, blade: u32, simple: bool, meadow: bool) -> Blade {
  let dist = distance(pos, view.camPos.xyz);
  let grow = f32(prm & 255u) / 255.0;
  let mown = select(f32((prm >> 20u) & 1u), 0.0, meadow);
  var seed = f32((prm >> 14u) & 63u);
  var spread = mix(0.34, 0.27, mown);
  var wide = 1.0;
  if (meadow) {
    let ring = seed / 8.0;
    spread = 0.3 * exp2(ring); wide = pow(1.45, ring); seed = 7.0;
  }
  let hgt = tuftHeight(prm);
  let gn = tuftNormal(prm);
  let px = dist * 2.0 * view.misc.y * view.size.w;
  let detail = tuftDetail(pos - view.camPos.xyz, dist, gn, px, mown);
  // The outer edge of a ring can have far fewer blades than its draw call.
  // A zero-height blade has zero width too. Reject before any wind or texture work.
  let fb = f32(blade);
  let many = mix(gu.close.w, gu.close.z, sat((gu.close.y - detail) / (gu.close.y - gu.close.x)));
  if (fb >= many || grow <= 0.0) { return Blade(); }
  let h1 = hash22(pos.xz * 17.3 + vec2f(fb * 7.1 + seed, fb * 3.3));
  let h2 = hash22(pos.xz * 31.7 + vec2f(fb * 1.9, seed * 0.37 + fb));
  let ang = h1.x * TAU;
  let off = vec2f(cos(ang), sin(ang)) * sqrt(h1.y) * spread;
  // Rotate the disc onto the tangent plane without stretching downhill
  // (Duff et al. 2017, positive hemisphere, y up).
  let rise = -dot(gn.xz, off);
  let xz = off + gn.xz * (rise / (1.0 + gn.y));
  let root = pos + vec3f(xz.x, rise, xz.y);
  // wheels press the grass flat where they have run (the track map); it stands up again within a minute or two
  let turf = wheelTracks(root.xz);
  let stalk = step(0.93, fract(h1.x * 13.7)) * (1.0 - mown);         // a flowering stem here and there, over the leaves
  // (the blades that only stand close by are the lower, younger ones)
  let extra = fb >= gu.close.w; let out = select(1.0, sat((many - fb) * 0.16) * (0.62 + 0.3 * h2.y), extra);
  let bh = hgt * (0.55 + 0.6 * h2.x + 0.5 * stalk) * grow * out * (1.0 - 0.9 * max(turf.g, turf.a));
  // a blade never turns edge-on: its width leans toward lying across the line of sight
  let toCam = normalize(view.camPos.xyz - root);
  let across = normalize(cross(vec3f(0.0, 1.0, 0.0), toCam) + vec3f(1e-5, 0.0, 0.0));
  let fa = (hash22(pos.xz * 3.1).x + (h2.y - 0.5) * 0.7) * TAU;      // (a tuft's blades lean much the same way)
  let rdir = vec3f(cos(fa), 0.0, sin(fa));
  let wdir = normalize(mix(rdir, across * select(-1.0, 1.0, dot(rdir, across) >= 0.0), 0.62));
  // a real blade (3-7 mm across), but never narrower than about two thirds of a pixel: the field keeps its cover at a
  // distance without fat ribbons up close, and the finer the image, the finer the grass
  let width = max((0.0015 + 0.0019 * h1.x) * mix(1.3, 1.0, mown) * (1.0 - 0.4 * stalk), px * 0.36 * (12.0 / gu.lod.w)) * wide * min(1.0, bh * 30.0)
    * select(1.0, 1.3, simple);  // (slim at the foot, widest halfway up; the single triangle has the same area)
  // droop, plus wind in travelling gusts
  let lean = (rdir * 0.267499 + vec3f(-rdir.z, 0.0, rdir.x) * 0.963558) * ((0.35 + 0.85 * h2.x) * bh);
  let rate = 5.0 + 3.0 * h2.x;
  let push = vec3f(view.wind.x, 0.0, view.wind.y) * (bh * 0.45);
  let sway = windGust(root.xz, view.camPos.w, fa, rate);
  let pair = wake(root); let gust = pair.now;
  let bend = push * sway + vec3f(gust.x, 0.0, gust.z) * bh;
  let bendP = push * windGust(root.xz, view.camPos.w - view.camFwd.w, fa, rate)
    + pair.prev * vec3f(bh, 0.0, bh);
  let tilt = vec3f(view.wind.x, 0.0, view.wind.y) * ((0.49 * view.wind.z - sway) * 0.16) - gust * 0.12;
  let turfN = vec4f(normalize(gn + tilt), 1.0 - smoothstep(4.0, 22.0, dist));
  return Blade(root, bh, lean, bend, bendP, wdir, width, turfN, vec3f(pos.xz, mown), vec4f(max(h1.x, stalk), h2.x, wdir.xz));
}

fn side(v: u32) -> f32 { return select(select(-1.0, 1.0, (v & 1u) != 0u), 0.0, v == 4u); }
fn spine(b: Blade, t: f32, bend: vec3f, simple: bool) -> vec3f {
  // Offset the single triangle's chord by half the midpoint error.
  let curve = t * t - select(0.0, 0.125, simple);
  return (vec3f(0.0, b.bh * t, 0.0) + (b.lean + bend) * curve) * bladeKeep(b.lean, bend, b.bh);
}
fn position(b: Blade, s: vec3f, t: f32, sd: f32, simple: bool) -> vec3f {
  return b.root + s + b.wdir * (sd * b.width * select(0.6 + 0.8 * t, 1.0, simple));
}
fn point(b: Blade, v: u32, simple: bool) -> vec4f {
  let t = f32(v >> 1u) * 0.5;
  return worldClip(position(b, spine(b, t, b.bend, simple), t, side(v), simple));
}

fn tintWords() -> u32 {
  return (gu.counts.x + gu.counts.y + ((gu.counts.w >> 1u) - 2u) * ${MAX_CLOSE}u) * 4u;
}
fn emptyBlade() -> VOut { var o: VOut; o.clip = vec4f(2.0, 0.0, 0.0, 1.0); return o; }
fn vertex(b: Blade, v: u32, simple: bool) -> VOut {
  if (b.bh <= 0.0) { return emptyBlade(); }
  let t = f32(v >> 1u) * 0.5;
  let sd = side(v);
  let s = spine(b, t, b.bend, simple);
  let p = position(b, s, t, sd, simple);
  let prev = p + (spine(b, t, b.bendP, simple) - s);
  let along = normalize(vec3f(0.0, b.bh, 0.0) + (b.lean + b.bend) * (2.0 * t) + vec3f(0.0, 1e-4, 0.0));
  let face = normalize(cross(b.wdir, along)) + b.wdir * (sd * 0.45);
  return VOut(worldClip(p), lastClip(prev), vec4f(b.field.xy, 0, 0), b.field.z, b.turf, b.data, vec2f(t, sd), face);
}

@vertex fn vs(in: VIn) -> VOut {
  let simple = in.vi >= ${5 * MAX_BLADES}u;
  let b = shape(in.pos, in.prm, (in.vi / 5u) % ${MAX_BLADES}u, simple, (gu.counts.w & 1u) != 0u);
  return vertex(b, in.vi % 5u, simple);
}

// The ground uses the same sward and patch rotation. All blades of a tuft
// share this colour. Age, shade, wear, and transmission still vary per blade.
fn groundColour(xz: vec2f, mown: f32) -> vec4f {
  let tile = xz / ${MAT_M.GRASS};
  let patchId = patchOf(textureSampleLevel(noiseTex, sampAniso, patchNoise(tile), 0.0).r);
  let tex = textureSampleLevel(matAlbedo, sampAniso, patchUV(tile, patchId.id + round(patchId.t)).xy, ${MAT.GRASS}, ${(3.5 + MAT_LOD_SHIFT).toFixed(1)}).rgb;
  let m60 = textureSampleLevel(noiseTex, sampAniso, xz / 233.0 + vec2f(0.37, 0.11), 0.0);
  let m9 = textureSampleLevel(noiseTex, sampAniso, xz / 31.0 + vec2f(0.71, 0.53), 0.0);
  let n2 = textureSampleLevel(noiseTex, sampAniso, xz / 9.1 + vec2f(0.13, 0.87), 0.0);
  let sw = swardAt(m60, m9, n2, 0.0, mown);
  var c = sw.c * mix(vec3f(1.0), tex / GRASS_MEAN, 0.7) * 1.08;
  // and every tuft too: where single blades are finer than the pixels this is what still reads as grass
  let tuft = hash22(xz * 5.3);
  c *= mix(0.74, 1.3, tuft.x) * mix(vec3f(0.94, 1.0, 0.92), vec3f(1.08, 1.0, 0.96), tuft.y);
  return vec4f(c, sw.dry);
}

@fragment fn fs(in: VOut, @builtin(front_facing) front: bool) -> GOut {
  return shade(in, front, groundColour(in.ground.xy, in.mown));
}
@fragment fn fs_visible(in: VOut, @builtin(front_facing) front: bool) -> GOut {
  return shade(in, front, in.ground);
}
fn shade(in: VOut, front: bool, colour: vec4f) -> GOut {
  var c = colour.rgb;
  let t = in.tb.x;
  let hv = in.blade.y - 0.5;
  c *= vec3f(1.0 + hv * 0.28, 1.0 + hv * 0.08, 1.0 - hv * 0.3) * (0.86 + 0.28 * fract(in.blade.x * 7.31));
  let dry = max(smoothstep(0.9, 1.0, in.blade.x), colour.a * step(0.45, fract(in.blade.y * 5.3)) * 0.8);
  let tips = smoothstep(0.72, 1.0, t) * (1.0 - 0.72 * in.mown);
  // (close by the foot stands in the dark of the tuft, and what one sees of the field is mostly its upper half)
  c *= mix(mix(mix(0.5, 0.72, in.mown), 1.2, t), 0.24 + 0.92 * t, in.turf.w);
  c *= 1.0 + in.turf.w * 0.7 * (fract(in.blade.x * 23.7) - 0.5);
  c += vec3f(0.12, 0.096, 0.044) * dry * tips;
  c = mix(c, vec3f(luma(c)) * vec3f(1.34, 1.2, 0.72), dry * 0.45 + t * 0.06);
  var s = surfaceDefault();
  s.albedo = c;
  // near the camera each blade shades as itself (the side facing the eye), farther out as the turf beneath it, where
  // blades are smaller than the pixels and only their average orientation is seen
  let face = normalize(in.face) * select(-1.0, 1.0, front);
  // (blades stand mostly upright, but a field of them takes the sun about as the turf does: the blade normal leans
  // well toward the ground's, or the verge goes darker than the soil showing between its blades)
  let k = in.turf.w * 0.40;
  s.N = normalize(mix(normalize(in.turf.xyz + vec3f(in.blade.z, 0.0, in.blade.w) * (in.tb.y * 0.14)), normalize(face + in.turf.xyz * 1.25), k));
  // (between the blades close by there is hardly any sky: the foot of a tuft is its darkest part)
  // matt turf at a distance, softly waxy only close up so mid-range blades do not sparkle white against the sun
  s.roughness = mix(0.78, 0.58, in.turf.w); s.ao = mix(mix(0.82, 0.3, in.turf.w), 1.0, sqrt(t));
  // The sun through a blade: the thin tip passes it on, the foot is thick, folded in its sheath and stands behind the
  // rest of the tuft, which no shadow map holds.
  s.model = ${MODEL.GRASS}.0; s.param = mix(0.25, 0.72, t);
  return packG(wetten(s, vec3f(0.0), false), pixelVelocity(in.clip, in.prev));
}`;

// The draw always fits one id per candidate. Use the space left between
// the two lists to reuse shape() across the three or five vertices. Store
// only the non-zero axes. The field's xz have already been shaded.
const SAVED = [
  'root.x root.y root.z', 'bh', 'lean.x 0 lean.z', 'bend.x 0 bend.z', 'bendP.x 0 bendP.z', 'wdir.x 0 wdir.z',
  'width', 'turf.x turf.y turf.z turf.w', 'index 0 field.z', 'data.x data.y wdir.x wdir.z',
];
const words = [...new Set(SAVED.join(' ').split(' '))].filter(x => x !== '0');
const storeShape = words.map((x, i) =>
  `blades.ids[k + ${i}u] = ${x === 'index' ? 'index' : `bitcast<u32>(b.${x})`};`).join('\n    ');
const loadShape = SAVED.map(group => {
  const values = group.split(' ').map(x => {
    const i = words.indexOf(x);
    if (i < 0) return '0.0';
    return `${x === 'index' ? 'f32' : 'bitcast<f32>'}(visible[k + ${i}u])`;
  });
  return values.length === 1 ? values[0] : `vec${values.length}f(${values.join(', ')})`;
}).join(',\n      ');

// Reject blades between sample centres and behind opaque depth before rasterization.
// See Laine & Karras, High-Performance Software Rasterization. Expand each edge by
// one 1/16-pixel raster step plus arithmetic slack. Larger boxes go to the hardware.
const CLIP = /* wgsl */`
@group(2) @binding(0) var<storage, read> roots: array<vec4u>;
@group(2) @binding(4) var<storage, read> draws: array<u32>;
@group(2) @binding(2) var ground: texture_depth_2d;
struct Blades { header: array<atomic<u32>, 12>, ids: array<u32> }
@group(2) @binding(3) var<storage, read_write> blades: Blades;

fn hidden(a: vec4f, b: vec4f, c: vec4f) -> bool {
  let near = min(a.w, min(b.w, c.w));
  if (near < 0.1) { return false; }
  let scale = view.size.xy * vec2f(0.5, -0.5);
  let offset = view.size.xy * 0.5 - 0.5;
  let p = a.xy / a.w * scale + offset;
  let q = b.xy / b.w * scale + offset;
  let r = c.xy / c.w * scale + offset;
  let lo = vec2i(max(ceil(min(p, min(q, r)) - 0.07), vec2f(0.0)));
  let hi = vec2i(min(floor(max(p, max(q, r)) + 0.07), view.size.xy - 1.0));
  if (any(hi < lo)) { return true; }
  if ((hi.x - lo.x + 1) * (hi.y - lo.y + 1) > 24) { return false; }
  let X = vec3f(p.x, q.x, r.x); let Y = vec3f(p.y, q.y, r.y);
  let dx = X.yzx - X; let dy = Y.yzx - Y;
  let signA = select(-1.0, 1.0, dx.x * dy.y >= dy.x * dx.y);
  let tolerance = -0.07 * (abs(dx) + abs(dy) + 0.15);
  for (var y = lo.y; y <= hi.y; y++) {
    for (var x = lo.x; x <= hi.x; x++) {
      let e = dx * (f32(y) - Y) - dy * (f32(x) - X);
      if (all(e * signA >= tolerance) && textureLoad(ground, vec2i(x,y), 0) <= a.z / near + 1e-8) { return false; }
    }
  }
  return true;
}

fn bladeVisible(b: Blade, simple: bool) -> bool {
  if (simple) { return !hidden(point(b, 0u, true), point(b, 1u, true), point(b, 4u, true)); }
  let l = point(b, 2u, false); let r = point(b, 3u, false);
  if (!hidden(l, r, point(b, 4u, false))) { return true; }
  let a = point(b, 0u, false); let c = point(b, 1u, false);
  return !hidden(a, c, l) || !hidden(c, r, l);
}

@compute @workgroup_size(128)
fn cs_blades(@builtin(global_invocation_id) id: vec3u) {
  // A single launch handles every band that fits. Thread i shades root i
  // and tests blade i. Both resolve their own offset in the same short scan.
  var index = 0u; var blade = 0u; var simple = false;
  var offset = 0u; var root = id.x; var n = 0u;
  let ms = draws[6] * (draws[5] / 3u);
  for (var slot = 0u; slot < (gu.counts.w >> 1u); slot++) {
    let count = draws[5u * slot + 1u];
    let per = draws[5u * slot] / select(9u, 3u, slot == 1u);
    let k = id.x - n;
    if (k < count * per) {
      index = offset + k / per;
      blade = k % per;
      simple = slot == 1u;
    }
    if (root < count) {
      let p = roots[offset + root];
      let mown = select(f32((p.w >> 20u) & 1u), 0.0, (gu.counts.w & 1u) != 0u);
      let c = groundColour(bitcast<vec2f>(p.xz), mown);
      for (var j = 0u; j < 4u; j++) { blades.ids[(offset + root) * 4u + j] = bitcast<u32>(c[j]); }
    }
    root -= count;
    n += count * per;
    offset += select(gu.counts[slot & 1u], ${MAX_CLOSE}u, slot > 1u);
  }
  if (id.x >= n) { return; }
  let r = roots[index];
  let b = shape(bitcast<vec3f>(r.xyz), r.w, blade, simple, (gu.counts.w & 1u) != 0u);
  if (b.bh <= 0.0 || !bladeVisible(b, simple)) { return; }
  // Curved blades grow from the front, single triangles from the back.
  let i = atomicAdd(&blades.header[select(10u, 11u, simple)], 1u);
  if (i % ${MAX_BLADES}u == 0u) {
    atomicMax(&blades.header[select(1u, 6u, simple)], i / ${MAX_BLADES}u + 1u);
  }
  let size = arrayLength(&blades.ids);
  let limit = (size - tintWords() - n) / ${words.length}u;
  let boundary = min(n - ms, max(limit / 2u, limit - min(ms, limit)));
  var code = (index << 9u) | blade;
  if (i < select(boundary, limit - boundary, simple)) {
    let k = tintWords() + n - ms + select(i, limit - 1u - i, simple) * ${words.length}u;
    ${storeShape}
    code = k | 0x80000000u;
  }
  blades.ids[select(tintWords() + i, size - 1u - i, simple)] = code;
}
`;

const COMPACT = /* wgsl */`
@group(2) @binding(1) var<storage, read> visible: array<u32>;

@vertex fn vs_visible(@builtin(instance_index) inst: u32, @builtin(vertex_index) vi: u32) -> VOut {
  let simple = vi >= ${5 * MAX_BLADES}u;
  let j = inst * ${MAX_BLADES}u + (vi / 5u) % ${MAX_BLADES}u;
  if (j >= visible[select(10u, 11u, simple)]) { return emptyBlade(); }
  let id = visible[select(12u + tintWords() + j, arrayLength(&visible) - 1u - j, simple)];
  var b: Blade;
  var index = id >> 9u;
  if ((id & 0x80000000u) != 0u) {
    let k = (id & 0x7fffffffu) + 12u;
    b = Blade(${loadShape});
    index = u32(b.field.x);
  } else {
    let r = roots[index];
    b = shape(bitcast<vec3f>(r.xyz), r.w, id & 511u, simple, (gu.counts.w & 1u) != 0u);
  }
  var out = vertex(b, vi % 5u, simple);
  for (var a = 0u; a < 4u; a++) { out.ground[a] = bitcast<f32>(visible[12u + 4u * index + a]); }
  return out;
}
`;

class Grass {
  // track: Track; sampler: TerrainSampler; air: the cars and wake grid (airflow.js)
  constructor(track, sampler, air) {
    this.track = track; this.sampler = sampler; this.air = air;
    this.meshOuter = track.def.env.meshOuter ?? MESH_OUTER;
    this.meshSkirt = track.def.env.meshSkirt ?? 0;
    this.setQuality('high');
    this.skipMirror = true;
    const n = track.n, ds = track.ds;
    this.per = Math.max(1, Math.round(CHUNK / ds));            // centreline samples per chunk
    this.chunks = Math.ceil(n / this.per);
    const C2 = this.chunks * 2;
    this.roots = new Array(C2); this.count = new Uint32Array(C2); this.ready = new Uint8Array(C2);
    this.box = new Float32Array(C2 * 6);                       // min xyz, max xyz
    // A single set of sample intervals and weights serves every streamed chunk.
    this.strips = Array.from({ length: this.per }, () => new Float64Array(6));
    this.cum = new Float32Array(this.per * 2);
    const st = this.strips[0];
    for (let c = 0; c < this.chunks; c++) for (let side = 0; side < 2; side++) {
      const c2 = c * 2 + side, i0 = c * this.per, i1 = Math.min(n, i0 + this.per);
      let area = 0, band = 0;
      for (let i = i0; i < i1; i++) { this._strips(i, side, st); area += (st[1] - st[0] + st[3] - st[2]) * ds; band += (st[5] - st[4]) * ds; }
      this.count[c2] = Math.round(area * DENS_VERGE + band * DENS_BAND);
      // provisional bounds from the centreline, replaced by exact ones when the chunk is generated
      const im = (i0 + i1) >> 1, sg = side === 0 ? 1 : -1, off = track.hw[im] + sg * track.edgeShift[im] + track.runW[side][im] * 0.5 + 3;
      const mx = track.px[im] + track.lx[im] * off * sg, mz = track.pz[im] + track.lz[im] * off * sg, my = track.py[im];
      const rr = CHUNK * 0.5 + track.runW[side][im] * 0.5 + BAND;
      this.box.set([mx - rr, my - 6, mz - rr, mx + rr, my + 6, mz + rr], c2 * 6);
    }
    // Discarded roots used to leave gaps in every resident chunk. Reuse the
    // largest candidate block and retain only the packed prefix of survivors.
    this.staging = new Uint32Array(Math.max(0, ...this.count) * 4);
    this.positions = new Float32Array(this.staging.buffer);
    this.candidates = 0;
  }

  // Lateral strips of grass at centreline sample i on a side, as distances beyond the track edge:
  // out = [a0, b0, a1, b1 (verge), a2, b2 (meadow band behind the barrier)]. Empty strips have b <= a.
  _strips(i, side, out) {
    // (a guardrail stands on posts: the grass grows on under it)
    const tr = this.track, w = tr.runW[side][i], rail = tr.barType?.[side][i] === BARRIER.ARMCO, hi = w - (rail ? 0.05 : 0.3);
    const e0 = tr.surveyRoad ? tr.surveyRoad.kerbReach[2 * i + side] + 0.35 : tr.kerb[side][i] ? KERB_W + 0.24 : 0.35;
    out.fill(0, 0, 4);
    out[4] = w + (rail ? 0.05 : BAND0); out[5] = w + BAND0 + BAND;
    if (tr.surveyRoad) {
      if (hi <= e0) return out;
      // Keep the two widest runs. An empty slot has width zero.
      const steps = clamp(Math.ceil((hi - e0) / 1.5), 4, 24), de = (hi - e0) / steps;
      let start = -1;
      for (let k = 0; k <= steps; k++) {
        const e = e0 + k * de;
        if (k < steps && tr.zoneAt(i, side, e + de * 0.5, 0.5) === SURF.GRASS) {
          if (start < 0) start = e;
        } else if (start >= 0) {
          const s = out[1] - out[0] <= out[3] - out[2] ? 0 : 2;
          if (e - start > out[s + 1] - out[s]) { out[s] = start; out[s + 1] = e; }
          start = -1;
        }
      }
    } else if (tr.runType[side][i] === SURF.GRASS) { out[0] = e0; out[1] = Math.max(e0, hi); }
    else if (tr.runType[side][i] === SURF.GRAVEL) { out[0] = e0; out[1] = Math.max(e0, GRAVEL_INSET - 0.2); out[2] = w - GRAVEL_OUTSET + 0.2; out[3] = Math.max(out[2], hi); }
    return out;
  }

  async init(depth) {
    this.layout = bindLayout({ label: 'grass', entries: [
      ...[0, 1].map((binding) => ({ binding, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } })),
      { binding: 2, visibility: GPUShaderStage.VERTEX, texture: { sampleType: 'uint' } },
    ] });
    const code = CODE + CLIP + COMPACT, module = shader('grass', code);
    const buffers = [{ arrayStride: 16, stepMode: 'instance', attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'uint32' },
    ] }];
    const layout = pipelineLayout(frameBindGroupLayout(), this.layout);
    const survivorLayout = bindLayout({ label: 'blades', entries: [0, 1].map(binding => ({
      binding, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' },
    })) });
    const list = pipelineLayout(frameBindGroupLayout(), this.layout, survivorLayout);
    const [direct, cull, visible, screen] = await Promise.all([
      gbufferPipeline('grass', layout, module, { vs: 'vs', buffers, fs: 'fs' }),
      computePassPipeline('verge', CULL, 'cs_main'),
      gbufferPipeline('visible-blades', list, module, { vs: 'vs_visible', buffers: [], fs: 'fs_visible' }),
      computePassPipeline('blade-cull', code, 'cs_blades'),
    ]);
    this.meadowPipeline = direct;
    this.screen = screen; this.visible = visible;
    // Share the four base corners across the blade's three triangles.
    // This tiny index buffer works for every density and every tuft.
    const pattern = [0, 1, 2, 1, 3, 2, 2, 3, 4];
    const indices = new Uint16Array(MAX_BLADES * 12);
    for (let i = 0; i < MAX_BLADES; i++) {
      for (let j = 0; j < 9; j++) indices[9 * i + j] = 5 * i + pattern[j];
      const base = 5 * (MAX_BLADES + i);
      indices.set([base, base + 1, base + 4], MAX_BLADES * 9 + 3 * i);
    }
    this.index = indexBuffer('grass-blades', indices);
    this.batch = new TuftBatch(this, cull, direct, depth);
    // The stream can grow long after the world is built. Retire its
    // current pair on track change, including replacements from mid-race.
    gpu.scope?.push(this);
    unscoped(() => this._reserve(16384));
  }

  get simpleIndex() { return MAX_BLADES * 9; }

  destroy() {
    this.buf?.destroy();
    this.batch.roots?.destroy();
  }

  _reserve(count) {
    if (this.stream && this.stream.length >= 4 * count) return;
    const capacity = 2 ** Math.ceil(Math.log2(count)), words = new Uint32Array(4 * capacity);
    if (this.stream) words.set(this.stream.subarray(0, this.candidates * 4));
    this.stream = words;
    this.buf?.destroy();
    this.buf = buffer('grass', words.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this.batch.reserve(capacity, capacity, [this.buf]);
  }

  _generate(c2) {
    const tr = this.track, sm = this.sampler, n = tr.n;
    const c = c2 >> 1, side = c2 & 1, sg = side === 0 ? 1 : -1;
    const i0 = c * this.per, i1 = Math.min(n, i0 + this.per), m = i1 - i0, N = this.count[c2];
    this.ready[c2] = 1;
    if (!N) return;
    const rnd = mulberry32(0x9e3779b1 ^ (c2 * 7919));
    // each sample's strips, and the cumulative weights: per sample, verge then band
    const { cum, strips } = this;
    let acc = 0;
    for (let k = 0; k < m; k++) {
      const st = this._strips(i0 + k, side, strips[k]);
      acc += (st[1] - st[0] + st[3] - st[2]) * DENS_VERGE; cum[k * 2] = acc;
      acc += (st[5] - st[4]) * DENS_BAND; cum[k * 2 + 1] = acc;
    }
    const fl = this.positions, u32 = this.staging;
    const info = {}, nrm = [0, 1, 0], meshOuter = this.meshOuter, meshSkirt = this.meshSkirt;
    let minX = Infinity, minY = Infinity, minZ = Infinity, maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    let valid = 0;
    for (let q = 0; q < N; q++) {
      // Sample each square metre at its requested density. Resampling blocked roots
      // concentrated up to three times as much grass in small openings.
      // pick a sample and a strip by area
      const pick = rnd() * acc;
      let j = 0;
      while (j < m * 2 - 1 && cum[j] <= pick) j++;
      const k = j >> 1, isBand = (j & 1) === 1, a = i0 + k, b = a + 1 === n ? 0 : a + 1, u = rnd();
      const st = strips[k];
      let e;
      if (isBand) e = st[4] + rnd() * (st[5] - st[4]);
      else { const w0 = st[1] - st[0], w1 = st[3] - st[2]; e = rnd() * (w0 + w1) < w0 ? st[0] + rnd() * w0 : st[2] + rnd() * w1; }
      const hw = lerp(tr.hw[a], tr.hw[b], u);
      const d = lerp(tr.edgeShift[a], tr.edgeShift[b], u) + sg * (hw + e);
      let lx = lerp(tr.lx[a], tr.lx[b], u), lz = lerp(tr.lz[a], tr.lz[b], u);
      const ll = Math.hypot(lx, lz) || 1; lx /= ll; lz /= ll;
      const x = Math.fround(lerp(tr.px[a], tr.px[b], u) + lx * d);
      const z = Math.fround(lerp(tr.pz[a], tr.pz[b], u) + lz * d);
      const w = tr.runW[side][a], beyond = e - w;
      const far = beyond >= meshOuter;
      if (beyond >= 0) {
        if (blocked(x, z, 1.0) || sm.paved(x, z) > 0.42) continue;
        const inf = far || tr.surveyRoad ? sm.info(x, z, info) : null;
        if (inf?.hard > 1.5 || (far && (!inf || inf.beyond < 1.5))) continue;
      }
      // The surveyed mesh extends behind the barriers. Read its material
      // even where the meadow is tall enough to reach through it.
      const ground = tr.surveyRoad && tr.surveyedGround(x, z);
      if (ground && (ground.gravelFraction >= 0 ? rnd() < ground.gravelFraction :
          ground.material >= 0 && ground.material !== SURF.GRASS)) continue;
      let y = far ? sm.height(x, z) : 0, nx, ny, nz;
      if (ground && (!far || (ground.material >= 0 && ground.y > y))) {
        const inv = 1 / Math.hypot(ground.dx, 1, ground.dz);
        y = ground.y; nx = -ground.dx * inv; ny = inv; nz = -ground.dz * inv;
      } else if (far) {
        if (sm.forest(x, z) > 0.3 + rnd() * 0.4) continue;
        sm.normal(x, z, nrm);
        nx = nrm[0]; ny = nrm[1]; nz = nrm[2];
      } else {
        const yc = lerp(tr.py[a], tr.py[b], u), slope = lerp(tr.slope[a], tr.slope[b], u), grade = lerp(tr.grade[a], tr.grade[b], u);
        const lim = hw + SHELF, skirt = beyond > 1.5 ? meshSkirt / Math.max(1e-3, meshOuter - 1.5) : 0;
        y = yc + slope * clamp(d, -lim, lim) - skirt * (beyond - 1.5);
        const ls = skirt ? -sg * skirt : (Math.abs(d) > lim ? 0 : slope);
        nx = -ls * lx + grade * lz; nz = -ls * lz - grade * lx;
        const inv = 1 / Math.hypot(nx, 1, nz); nx *= inv; ny = inv; nz *= inv;
      }
      if (ny < 0.5 || (far && y < TERRAIN.lakeLevel + 0.6)) continue;
      const patch = 0.5 + 0.5 * Math.sin(x * 0.37 + z * 0.21) * Math.sin(z * 0.29 - x * 0.17);
      let h, mown = 1;
      if (beyond < 0) {
        // A thinner strip beside the asphalt, longer where the mower misses the barrier.
        if (e < 0.5 && rnd() > 0.75 + 0.5 * e) continue;
        h = (0.06 + 0.06 * rnd()) * (0.75 + 0.5 * patch) * (e < 1.2 ? 0.72 + 0.23 * e : 1) * (w - e < 0.8 ? 1.7 : 1);
      } else if (!far) h = 0.12 + 0.16 * rnd() + 0.1 * patch;
      else {
        const blend = Math.min(1, (beyond - meshOuter) / 5);
        h = 0.13 + (0.14 + 0.2 * blend) * rnd() + (0.1 + 0.14 * blend) * patch;
        mown = beyond < 6.5 ? 1 : 0;
      }
      const o = valid * 4;
      fl[o] = x; fl[o + 1] = y - 0.012; fl[o + 2] = z;
      const hc = clamp(Math.round((h - 0.02) / 0.5 * 63), 1, 63);
      u32[o + 3] = (hc << 8) | (Math.floor(rnd() * 64) << 14) | (mown << 20) | packRootNormal(nx, ny, nz);
      if (x < minX) minX = x; if (x > maxX) maxX = x; if (y < minY) minY = y; if (y > maxY) maxY = y; if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
      valid++;
    }
    this.count[c2] = valid;
    if (!valid) return;
    for (let q = 0; q < valid; q++) u32[q * 4 + 3] = (u32[q * 4 + 3] | Math.floor(q * 256 / valid)) >>> 0;
    this.box.set([minX - 2, minY - 0.7, minZ - 2, maxX + 2, maxY + 2, maxZ + 2], c2 * 6);
    this.roots[c2] = u32.slice(0, valid * 4);
  }

  // quality tier: density and blades per tuft
  setQuality(q) {
    this.density = q === 'low' || q === 'medium' ? 0.6 : 1;
    this.blades = BLADES[q] || BLADES.high; this.close = CLOSE[q] || CLOSE.high;
    [this.near, this.far] = q === 'ultra' ? [38, 160] : q === 'low' ? [10, 45] : [26, 120];
  }

  prepare(renderer, view) {
    this.candidates = 0;
    if (this.density <= 0) return;
    const k = clamp(renderer.lodScale || 1, 0.7, 1.35), P = view.pos, near = this.near * k, far = this.far * k;
    const box = this.box, end = this.count.length, pl = view.planes;
    let near0 = Infinity, near1 = Infinity, first = -1, second = -1;
    // Visit completed chunks, then the best one or two new ones. Use
    // their exact bounds immediately, including the frame of a camera cut.
    for (let i = 0; i < end + 2; i++) {
      const c = i < end ? i : i === end ? first : second;
      if (c < 0) break;
      if (i >= end) {
        if (i > end && this.count[c] > 3000) break;
        if (this.count[c] > 3000) second = -1;
        this._generate(c);
      }
      if (!this.count[c]) continue;
      const o = c * 6;
      const dx = Math.max(box[o] - P[0], 0, P[0] - box[o + 3]), dy = Math.max(box[o + 1] - P[1], 0, P[1] - box[o + 4]), dz = Math.max(box[o + 2] - P[2], 0, P[2] - box[o + 5]);
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 >= far * far) continue;
      const visible = aabbInFrustum(pl, view.planeCount, box[o], box[o + 1], box[o + 2], box[o + 3], box[o + 4], box[o + 5]);
      if (!this.ready[c]) {
        // Several provisional boxes can contain the camera. Rank their
        // centres and look one chunk ahead. Keep the reverse view warm.
        const x = (box[o] + box[o + 3]) * 0.5 - P[0], z = (box[o + 2] + box[o + 5]) * 0.5 - P[2];
        const forward = view.planeCount === 5 ? x * pl[16] + z * pl[18] : 0;
        const score = x * x + z * z + dy * dy - 1.4 * CHUNK * forward + (visible ? 0 : 4 * CHUNK * CHUNK);
        if (score < near0) { near1 = near0; second = first; near0 = score; first = c; }
        else if (score < near1) { near1 = score; second = c; }
        continue;
      }
      if (!visible) continue;
      // The closest point bounds the largest rank that could survive the per-root fade.
      const f = Math.pow(saturate((far - Math.sqrt(d2)) / (far - near)), 1.5) * this.density;
      const cnt = Math.min(this.count[c], Math.ceil(this.count[c] * (f * 1.1 + 0.02)));
      this._reserve(this.candidates + cnt);
      const roots = this.roots[c];
      this.stream.set(roots.length === cnt * 4 ? roots : roots.subarray(0, cnt * 4), this.candidates * 4);
      this.candidates += cnt;
    }
    if (!this.candidates) return;
    gpu.device.queue.writeBuffer(this.buf, 0, this.stream, 0, this.candidates * 4);
    this.batch.prepare(view, this, this.candidates, this.close.verge, this.blades, this.blades, renderer.shutterTravel, k);
  }

  cullGround(pass, renderer, queue) { if (this.candidates) this.batch.cull(pass, renderer, queue); }
  draw(pass, kind) { if (kind === 'tufts' && this.candidates) this.batch.draw(pass); }
}

export { Grass };
