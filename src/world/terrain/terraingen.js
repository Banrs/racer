// Terrain synthesis: bakes the valley or countryside, lake basin, hills and the earthworks around the circuit on the GPU.
//
// Two height maps share one quadtree: FAR  (mountains or hills, lake, valley) over the whole world and NEAR (the
// circuit surroundings, conformed to the track). Extents come from the circuit's env.terrain, e.g. for the alpine
// circuit FAR 2048^2 over 24.576 km (12 m texels) and NEAR 2048^2 over 3.072 km (1.5 m texels).
// World axes: X east, Z south, Y up; the lake surface (where there is one) is y = 0.
import { gpu, texture, dataTexture, shader, renderPipeline, fullscreenPipeline, drawFullscreen, sampler, uniformBuffer, storageBuffer, bindGroup, readTexture, fromHalf, mipCount, FULLSCREEN_VS, WGSL_DOWN_COLOR, downsampleMips } from '../../gpu/device.js';
import { clamp, lerp, saturate, smoothstep } from '../../core/math.js';
import { WGSL_COMMON } from '../../render/common.js';
import { surveyHeights } from '../track/surveyedroad.js';
import { prepareFootprint, outlineWorld, bankFootprint } from '../trackside/footprints.js';
import { planGrandstands, gsOutline, gsWorld } from '../trackside/grandstands.js';
import { ARVENNE } from '../circuits/arvenne.js';
import { erode, WGSL_ERODED, EROSION } from './erosion.js';

// Building sites (level platforms cut into terrain) and keep-out discs where trees must not grow.
const SITES = [];
const keepOut = [];
function setSites(sites) { SITES.length = 0; SITES.push(...sites); keepOut.length = 0; }
function addKeepOut(x, z, r) { keepOut.push(x, z, r); }
function siteLocal(s, x, z) {
  const dx = x - s.x, dz = z - s.z;
  return s.cos === undefined ? [dx, dz] : [dx * s.cos + dz * s.sin, -dx * s.sin + dz * s.cos];
}
function polyDistance(poly, x, z) {
  let d = Infinity, inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [ax, az] = poly[i], [bx, bz] = poly[j];
    const ex = bx - ax, ez = bz - az, wx = x - ax, wz = z - az;
    const t = saturate((wx * ex + wz * ez) / (ex * ex + ez * ez || 1));
    d = Math.min(d, Math.hypot(wx - ex * t, wz - ez * t));
    if ((az > z) !== (bz > z) && x < ax + (z - az) / (bz - az) * ex) inside = !inside;
  }
  return inside ? -d : d;
}
function blocked(x, z, margin = 6) {
  for (const s of SITES) {
    if (s.poly) {
      if (x < s.box[0] - margin || x > s.box[2] + margin || z < s.box[1] - margin || z > s.box[3] + margin) continue;
      if (polyDistance(s.poly, x, z) < margin) return true;
      continue;
    }
    const q = siteLocal(s, x, z); if (Math.abs(q[0]) < s.hx + margin && Math.abs(q[1]) < s.hz + margin) return true;
  }
  for (let i = 0; i < keepOut.length; i += 3) {
    const dx = x - keepOut[i], dz = z - keepOut[i + 1], r = keepOut[i + 2];
    if (dx * dx + dz * dz < r * r) return true;
  }
  return false;
}

// Extents of the current world. Mutated in place by configureTerrain() before a world is built (the bundle has no
// live bindings), read by the terrain, trees, lights and far-field code.
const TERRAIN = {};
function configureTerrain(env) {
  const t = env.terrain;
  Object.assign(TERRAIN, {
    center: t.center.slice(), farSize: t.farSize, farRes: t.farRes, nearSize: t.nearSize, nearRes: t.nearRes,
    forestRes: t.forestRes || 1024, leafSize: t.leafSize, levels: t.levels,
    lakeLevel: env.lake ? env.lake.level : -1000,
    infoClamp: env.kind === 'country' ? 1000 : 250,
  });
  TERRAIN.farOrigin = [TERRAIN.center[0] - TERRAIN.farSize / 2, TERRAIN.center[1] - TERRAIN.farSize / 2];
  TERRAIN.nearOrigin = [TERRAIN.center[0] - TERRAIN.nearSize / 2, TERRAIN.center[1] - TERRAIN.nearSize / 2];
  return TERRAIN;
}
configureTerrain(ARVENNE.env);

// Lake outline (world x, z) from the circuit's env.lake: fixed points, then a shore that follows part of the
// circuit (the fill around the road then forms the actual bank, so the water always ends a natural distance from
// the barriers), then more fixed points. No lake: one point far away. The third value of each point is how free
// the outline is to wander there (lakeSdf): 1 on the fixed points, 0 along the circuit's shore.
function lakePolygon(track, lake) {
  if (!lake) return [[1e6, 1e6, 0]];
  const pts = lake.before.map((p) => [p[0], p[1], 1]);
  const sh = lake.shore, s0 = track.sOf(sh.from), s1 = track.sOf(sh.to);
  const f = {};
  for (let s = s0; s <= s1; s += sh.step) { track.frame(s, f); pts.push([f.x + f.lx * sh.offset, f.z + f.lz * sh.offset, 0]); }
  pts.push(...lake.after.map((p) => [p[0], p[1], 1]));
  return pts;
}

// Building sites in world space. Sites given in the start/finish frame ({ track: true, a0, a1, l0, l1 }) become
// rotated boxes that follow the straight's grade; others are used as written.
function resolveSites(track, env) {
  const f = track.frame(0, {});
  const bbox = (poly) => { const xs = poly.map((p) => p[0]), zs = poly.map((p) => p[1]); return [Math.min(...xs), Math.min(...zs), Math.max(...xs), Math.max(...zs)]; };
  const viewPoly = (name, i0, i1, pairAt) => {
    const near = [], far = [];
    for (let k = i0; k <= i1; k++) { const [a, b] = pairAt(k); near.push([a[0], a[2]]); far.push([b[0], b[2]]); }
    const poly = [...near, ...far.reverse()];
    return { name: name + ' (view)', poly, box: bbox(poly), view: true };
  };
  return env.sites.flatMap((t) => {
    // grandstands (grandstands.js): the ground under each follows the track's grade, as graded platforms every four
    // bays from just in front of the building to the back of its deck, plus a tree-free view area from the barrier
    if (t.grandstands) {
      const out = [];
      for (const B of planGrandstands(track, t.grandstands).buildings) {
        for (let k0 = 0; k0 < B.nb; k0 += 4) {
          const k1 = Math.min(B.nb, k0 + 4), poly = gsOutline(B, k0, k1, -3, B.K.depth + 3);
          const a = B.st[k0], b = B.st[k1], dx = b.x - a.x, dz = b.z - a.z, q = (b.g - a.g) / (dx * dx + dz * dz);
          out.push({ name: B.name, poly, box: bbox(poly), y: a.g - 0.04, grade: [dx * q, dz * q, a.x, a.z], raise: 0, blend: t.blend });
        }
        out.push(viewPoly(B.name, -1, B.nb + 1, (k) => {
          const s = B.s0 + (B.s1 - B.s0) * k / B.nb, i = Math.round(track.wrapS(s) / track.ds) % track.n;
          return [track.toWorld(track.wrapS(s), B.sg * (track.wall[B.side][i] + 1)), gsWorld(B, clamp(k, 0, B.nb), 0)];
        }));
      }
      return out;
    }
    // surveyed footprint (see footprints.js): a level platform shaped like the footprint, or a mound raised by `raise`.
    if (t.footprint || t.bank) {
      const F = prepareFootprint(track, t.footprint || bankFootprint(track, t.bank));
      if (!F) return [];
      const poly = outlineWorld(F, 6);
      return [{ name: t.name, poly, box: bbox(poly), y: F.y - 0.04, raise: t.raise || 0, blend: t.blend }];
    }
    if (!t.track) return { ...t };
    const am = (t.a0 + t.a1) / 2, lm = (t.l0 + t.l1) / 2;
    const ya = track.frame(t.a0, {}).y, yb = track.frame(t.a1, {}).y;
    // box z axis along the travel direction, x axis to the right of it
    return {
      name: t.name, x: f.x + f.tx * am + f.lx * lm, z: f.z + f.tz * am + f.lz * lm, hx: (t.l1 - t.l0) / 2, hz: (t.a1 - t.a0) / 2,
      // local z runs against the travel direction, so the grade per metre of local z is negated
      y: (ya + yb) / 2 - 0.04, gy: -(yb - ya) / (t.a1 - t.a0), blend: t.blend, cos: -f.lx, sin: -f.lz,
    };
  });
}

const WGSL_GEN_STRUCT = /* wgsl */`
struct Gen {
  nearOrigin: vec2f, nearSize: f32, farSize: f32,
  farOrigin: vec2f, lakeCount: f32, idwCount: f32,
  center: vec2f, trackLen: f32, sampleCount: f32,
  env: array<vec4f, 8>,
  extra: vec4f,                // country: idw stride for the trend, field size, hedge strength, -
}`;

// Fields and hedgerows for the countryside: a warped, staggered grid of plots. Shared by the forest bake (hedges)
// and the terrain material (crops). Returns (plot hash, distance to the plot edge in m, edge hash, -).
const WGSL_FIELDS = /* wgsl */`
fn fieldHash(p: vec2f) -> f32 { return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453); }
fn fieldNoise(p: vec2f) -> f32 {
  let i = floor(p); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(fieldHash(i), fieldHash(i + vec2f(1.0, 0.0)), u.x), mix(fieldHash(i + vec2f(0.0, 1.0)), fieldHash(i + vec2f(1.0, 1.0)), u.x), u.y);
}
// Position in the fields' own frame (the warp and rotation fieldCell uses): crop rows, tramlines and mowing
// stripes run along its axes, so they bend with the field edges.
fn fieldCoord(p: vec2f) -> vec2f {
  let w = vec2f(fieldNoise(p / 520.0 + vec2f(3.7, 1.3)), fieldNoise(p / 520.0 + vec2f(8.1, 6.2))) - 0.5;
  return mat2x2f(0.94, 0.342, -0.342, 0.94) * (p + w * 70.0);
}
fn fieldCell(p: vec2f, size: f32) -> vec4f {
  var q = fieldCoord(p);
  let cs = vec2f(size * 1.45, size);
  let row = floor(q.y / cs.y);
  q.x += fieldHash(vec2f(row, 7.0)) * cs.x;
  let cell = vec2f(floor(q.x / cs.x), row);
  let f = q - cell * cs;
  let dx = min(f.x, cs.x - f.x); let dy = min(f.y, cs.y - f.y);
  let edgeId = select(vec2f(cell.x + select(0.0, 1.0, f.x > cs.x * 0.5), row + 0.5), vec2f(cell.x + 0.5, row + select(0.0, 1.0, f.y > cs.y * 0.5)), dy < dx);
  return vec4f(fieldHash(cell), min(dx, dy), fieldHash(edgeId + vec2f(13.0, 29.0)), 0.0);
}
// Box-filtered coverage of a periodic line (width metres of every period) seen through a footprint of fw metres.
fn fieldBandInt(x: f32, d: f32) -> f32 { return floor(x) * d + min(fract(x), d); }
fn fieldBand(x: f32, period: f32, width: f32, fw: f32) -> f32 {
  let u = x / period; let d = width / period; let w = max(fw / period, 1e-4);
  return (fieldBandInt(u + w * 0.5, d) - fieldBandInt(u - w * 0.5, d)) / w;
}`;

const WGSL_TEX_BIL = /* wgsl */`
fn texBil(t: texture_2d<f32>, px: vec2f) -> vec4f {
  let m = vec2i(textureDimensions(t)) - 1;
  let y = px - 0.5; let i = vec2i(floor(y)); let f = y - floor(y);
  let a = textureLoad(t, clamp(i, vec2i(0), m), 0);
  let b = textureLoad(t, clamp(i + vec2i(1, 0), vec2i(0), m), 0);
  let c = textureLoad(t, clamp(i + vec2i(0, 1), vec2i(0), m), 0);
  let d = textureLoad(t, clamp(i + vec2i(1, 1), vec2i(0), m), 0);
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}`;

const LAKE_WARP = [500, 900, 1100, 1200];   // the outline's largest octave: amplitude and scale (m); its bend: amplitude, scale
const WGSL_GEN = /* wgsl */`
${WGSL_COMMON}
${WGSL_GEN_STRUCT}
${WGSL_TEX_BIL}
@group(0) @binding(0) var<uniform> gen: Gen;
@group(0) @binding(1) var<storage, read> lakePts: array<vec4f>;
@group(0) @binding(2) var<storage, read> idwPts: array<vec4f>;

// Integer lattice hash: exact at any distance from the origin (float hashes band at 10 km).
fn ihash(p: vec2i) -> f32 {
  var h = (u32(p.x) * 0x27d4eb2du) ^ (u32(p.y) * 0x165667b1u + 0x9e3779b9u);
  h ^= h >> 15u; h *= 0x2c1b3c6du; h ^= h >> 12u; h *= 0x297a2d39u; h ^= h >> 15u;
  return f32(h) * (1.0 / 4294967296.0);
}
// value noise with analytic derivatives: x = value 0..1, yz = d/dx, d/dy
fn noised(p: vec2f) -> vec3f {
  let fl = floor(p); let i = vec2i(fl); let f = p - fl;
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
  let a = ihash(i); let b = ihash(i + vec2i(1, 0)); let c = ihash(i + vec2i(0, 1)); let d = ihash(i + vec2i(1, 1));
  return vec3f(a + (b - a) * u.x + (c - a) * u.y + (a - b - c + d) * u.x * u.y,
               du * (vec2f(b - a, c - a) + (a - b - c + d) * u.yx));
}
fn nz(p: vec2f) -> f32 { return noised(p).x; }
// fbm whose octaves fade where the accumulated slope is high: reads as water-eroded relief (after I. Quilez)
fn erodedFbm(p0: vec2f, oct: i32) -> f32 {
  var a = 0.0; var b = 1.0; var d = vec2f(0.0); var p = p0;
  for (var i = 0; i < oct; i++) {
    let n = noised(p);
    d += n.yz;
    a += b * n.x / (1.0 + dot(d, d));
    b *= 0.5;
    p = mat2x2f(0.8, -0.6, 0.6, 0.8) * p * 2.0;
  }
  return a;
}
fn ridged(p0: vec2f, oct: i32) -> f32 {
  var s = 0.0; var a = 0.5; var n = 0.0; var w = 1.0; var p = p0;
  for (var i = 0; i < oct; i++) {
    var r = 1.0 - abs(noised(p).x * 2.0 - 1.0);
    r = r * r * w; w = sat(r * 1.7);
    s += r * a; n += a; a *= 0.5;
    p = mat2x2f(0.8, -0.6, 0.6, 0.8) * p * 2.07;
  }
  return s / n;
}
fn envelope(theta: f32) -> vec3f {
  let t = fract(theta / TAU + 1.0) * 8.0;
  let i = i32(floor(t)) % 8; let j = (i + 1) % 8;
  let f = fract(t); let u = f * f * (3.0 - 2.0 * f);
  return mix(gen.env[i].xyz, gen.env[j].xyz, u);
}
// signed distance to the lake's polygon (x, negative inside the water) and how free the outline is to wander at the
// nearest point of it (y: 0 along the circuit's shore .. 1)
fn lakePoly(p: vec2f) -> vec2f {
  let n = i32(gen.lakeCount);
  var d = dot(p - lakePts[0].xy, p - lakePts[0].xy);
  var fw = lakePts[0].z;
  var s = 1.0;
  var j = n - 1;
  for (var i = 0; i < n; i++) {
    let vi = lakePts[i].xy; let vj = lakePts[j].xy;
    let e = vj - vi; let w = p - vi;
    let t = clamp(dot(w, e) / max(dot(e, e), 1e-6), 0.0, 1.0);
    let b = w - e * t;
    let db = dot(b, b);
    if (db < d) { d = db; fw = mix(lakePts[i].z, lakePts[j].z, t); }
    let c1 = p.y >= vi.y; let c2 = p.y < vj.y; let c3 = e.x * w.y > e.y * w.x;
    if ((c1 && c2 && c3) || (!c1 && !c2 && !c3)) { s = -s; }
    j = i;
  }
  return vec2f(s * sqrt(d), fw);
}
fn fbmC(p: vec2f) -> f32 { return ((nz(p) - 0.5) + 0.5 * (nz(p * 2.03 + vec2f(7.3, 1.9)) - 0.5) + 0.25 * (nz(p * 4.1 + vec2f(3.7, 8.2)) - 0.5)) * 1.6; }
// Signed distance to the lake outline: negative inside the water. A glacial lake's shore is no ellipse: bays and
// headlands at every scale, from the spurs of the valley sides (hundreds of metres) to the coves between rock ribs
// and the bars of a beach (tens). The polygon is warped by three octaves of noise at those scales, a shoreline whose
// roughness grows with the scale as a fractal coast does (Mandelbrot 1967; lake shorelines have a development and
// fractal dimension of about 1.1 to 1.3, Hakanson 1981 "A Manual of Lake Morphometry"); not along the circuit's shore,
// where the road and its fill are the bank. Its overall measure is the shoreline development D_L = L / (2 sqrt(pi A))
// (Hutchinson 1957, A Treatise on Limnology; 1 for a circle): glacial and moraine-dammed lakes of the Alps measure
// about 1.5 to 3, so the largest octave (LAKE_WARP) sets bays and headlands of half a kilometre to a kilometre and a
// half, which brings the lake from about 1.07 to about 2 (measured on the baked heights).
fn lakeSdf(p: vec2f) -> f32 { return lakeSdfFrom(p, lakePoly(p)); }
fn lakeSdfFrom(p: vec2f, r: vec2f) -> f32 {
  if (r.y <= 0.0 || abs(r.x) > ${LAKE_WARP[0] + LAKE_WARP[2] + 200}.0) { return r.x; }
  // (the outline is first drawn through a plane bent at the kilometre scale, which turns the even curve of the
  // polygon into arms and lobes without tearing it, then offset by the octaves below)
  let q = p + vec2f(fbmC(p / ${LAKE_WARP[3]}.0 + vec2f(2.8, 7.1)), fbmC(p / ${LAKE_WARP[3]}.0 + vec2f(6.4, 1.5))) * ${LAKE_WARP[2]}.0 * r.y;
  let rq = lakePoly(q).x;
  let warp = fbmC(p / ${LAKE_WARP[1]}.0 + vec2f(9.2, 0.4)) * ${LAKE_WARP[0]}.0 + fbmC(p / 600.0 + vec2f(4.1, 2.7)) * 60.0 + fbmC(p / 150.0 + vec2f(1.3, 9.1)) * 18.0 + fbmC(p / 40.0 + vec2f(6.6, 3.2)) * 4.0;
  return rq + warp * r.y;
}
// Bed of the lake at signed distance sd (<= 0) from the shore. The side slope of a lake basin is not one gradient:
// gentle where a valley floor or a delta runs out into the water, steep where a rock wall plunges in; in Alpine lakes
// the marginal slopes run from about 2 to 9 degrees (Hakanson 1981), here 0.03 to 0.15, varying along the shore. The
// basin's flat floor lies at 46 m.
fn lakeGrad(p: vec2f) -> f32 {
  return mix(0.03, 0.15, smoothstep(0.3, 0.72, nz(p / 1300.0 + vec2f(2.2, 5.4)) * 0.7 + nz(p / 380.0 + vec2f(8.8, 0.6)) * 0.3));
}
fn lakeBed(sd: f32, p: vec2f) -> f32 { return -min(1.3 + lakeGrad(p) * (-sd), 46.0); }
`;

// Alpine valley: mountains by compass direction around the lake.
const LAND_ALPINE = /* wgsl */`
fn alpineFrame(p: vec2f) -> vec4f {
  let rel = p - gen.center;
  let warp = vec2f(nz(p / 1900.0 + vec2f(3.1, 7.7)), nz(p / 1900.0 + vec2f(41.3, 17.9))) - 0.5;
  let r = length(rel) + warp.x * 950.0;
  let env = envelope(atan2(rel.y, rel.x) + warp.y * 0.5);
  return vec4f(warp, (r - env.y) / (env.z - env.y), env.x);
}
// Mountains, foothills and valley floor, without the lake.
fn landHeight(p: vec2f) -> f32 {
  let af = alpineFrame(p);
  let t = sat(af.z);
  let rise = pow(t * t * (3.0 - 2.0 * t), 1.15);
  // Bend the ridge axes over several catchments. An irregular cross
  // range interrupts long parallel flanks without moving the valley.
  let skew = mat2x2f(0.933, 0.36, -0.36, 0.933) * p;
  let spur = vec2f(nz(skew / 610.0 + 5.7), nz(skew.yx / 438.0 + 11.0)) - 0.5;
  let q = p + af.xy * 1400.0 + spur * 158.0;
  let peaks = ridged(q / 3100.0 + vec2f(11.0, 5.0), 7);
  let ero = erodedFbm(q / 1150.0, 10);
  let floorH = 11.0 + 9.0 * nz(p / 800.0) + 5.0 * nz(p / 210.0) + max(length(p - gen.center) - 900.0, 0.0) * 0.006;
  let mountain = af.w * rise * (0.24 + 0.92 * peaks) + sqrt(rise) * (ero - 0.55) * 210.0;
  // secondary spurs and gullies on the flanks
  let gullies = erodedFbm((skew + spur * 140.0) / 285.0 + vec2f(9.0, 2.0), 5) - 0.6;
  let crags = ridged((skew + af.xy * 380.0) / 420.0, 4) - 0.37;
  let detail = (gullies * 61.0 + crags * 105.0) * smoothstep(0.02, 0.48, rise);
  return floorH + max(mountain, -6.0 * rise) + detail;
}
// how far erosion may reshape the land: the mountains and their fans, not the valley floor the circuit sits on
fn landMask(p: vec2f) -> f32 { return smoothstep(-0.03, 0.16, alpineFrame(p).z); }
fn farLand(p: vec2f, land: f32) -> f32 {
  let sd = lakeSdf(p);
  // (the valley floor meets the water in a bank some hundred metres wide, the wave-cut slope and the beach of a lake
  // whose level moves by a metre or two through the year, about 1 in 8, not a 20 m wall that the far map's 12 m
  // texels draw as a staircase)
  let k = smoothstep(95.0, -25.0, sd);
  return mix(land, lakeBed(min(sd, 0.0), p), k);
}`;

// Countryside: the land follows the circuit's own heights (a smooth inverse-distance trend of every few track
// samples), rolls gently beside it and rises into low hills toward the horizon. No lake.
const LAND_COUNTRY = /* wgsl */`
fn trend(p: vec2f) -> vec2f {
  var sw = 0.0; var sh = 0.0; var dmin = 1.0e12;
  let n = i32(gen.idwCount); let st = max(i32(gen.extra.x), 1);
  for (var i = 0; i < n; i += st) {
    let q = idwPts[i];
    let d2 = dot(p - q.xy, p - q.xy);
    let r = d2 + 90000.0;
    let w = 1.0 / (r * r);
    sw += w; sh += w * q.z; dmin = min(dmin, d2);
  }
  return vec2f(sh / sw, sqrt(dmin));
}
fn landHeight(p: vec2f) -> f32 {
  let tr = trend(p);
  let warp = vec2f(nz(p / 2300.0 + vec2f(3.1, 7.7)), nz(p / 2300.0 + vec2f(41.3, 17.9))) - 0.5;
  let q = p + warp * 900.0;
  let dc = tr.y;
  // fields and copses roll gently near the road, broader swells further out, low wooded hills on the horizon
  let roll = (erodedFbm(q / 950.0 + vec2f(5.0, 3.0), 6) - 0.55) * (5.0 + 30.0 * smoothstep(150.0, 2200.0, dc));
  let hills = (ridged(q / 4200.0 + vec2f(11.0, 5.0), 5) * 0.8 + nz(q / 2600.0) * 0.4 - 0.25) * 230.0 * smoothstep(2200.0, 9500.0, dc);
  let small = (nz(p / 170.0) - 0.5) * 3.0 + (nz(p / 47.0) - 0.5) * 0.8;
  return tr.x + roll + max(hills, -20.0) + small;
}
// erosion shapes the swells and hills, and leaves the ground the circuit and its fields lie on as modelled
fn landMask(p: vec2f) -> f32 { return 0.25 + 0.75 * smoothstep(500.0, 2600.0, trend(p).y); }
fn farLand(p: vec2f, land: f32) -> f32 { return land; }`;

// Survey rasters use east/north coordinates, with row zero at the south edge.
// Fade the last four cells into procedural terrain outside the mapped extent.
function surveyCode(h, datum) {
  const defaultForest = 'fn surveyForest(p: vec2f, base: f32) -> f32 { return base; }';
  if (!h) return defaultForest + 'fn surveyMask(p: vec2f) -> f32 { return 0.0; } fn surveyLand(p: vec2f, base: f32) -> f32 { return base; }';
  const [ox, oy] = h.offset;
  const uv = `(vec2f(p.x, -p.y) + vec2f(${(ox-h.x0).toFixed(3)}, ${(oy-h.y0).toFixed(3)})) / ${h.spacing.toFixed(3)}`;
  const hasForest = !!h.forestBytes;
  return `@group(0) @binding(3) var<storage, read> heights: array<f32>;
${hasForest ? `fn surveyForest(p: vec2f, base: f32) -> f32 {
  let q = vec2i(round(${uv}));
  if (any(q < vec2i(0)) || any(q >= vec2i(${h.nx},${h.ny}))) { return base; }
  return heights[${h.nx*h.ny}u + u32(q.y) * ${h.nx}u + u32(q.x)];
}` : defaultForest}
fn surveyMask(p: vec2f) -> f32 {
  let uv = ${uv};
  let edge = min(uv, vec2f(${h.nx-1}.0, ${h.ny-1}.0) - uv);
  return smoothstep(0.0, 4.0, min(edge.x, edge.y));
}
fn surveyLand(p: vec2f, base: f32) -> f32 {
  let uv = ${uv};
  let last = vec2f(${h.nx-1}.0, ${h.ny-1}.0);
  let edge = min(uv, last - uv);
  let q = clamp(uv, vec2f(0.0), last - 0.001);
  let ij = vec2u(q); let f = fract(q); let i = ij.y * ${h.nx}u + ij.x;
  let a = mix(heights[i], heights[i+1u], f.x);
  let b = mix(heights[i+${h.nx}u], heights[i+${h.nx+1}u], f.x);
  return mix(base, mix(a,b,f.y) - ${datum.toFixed(2)}, smoothstep(0.0, 4.0, min(edge.x,edge.y)));
}`;
}
const genCode = (env, datum) => WGSL_GEN + (env.kind === 'country' ? LAND_COUNTRY : LAND_ALPINE) + surveyCode(env.heightfield, datum);

// land model at the erosion resolution: r = height, g = how much erosion may change it (0 inside LiDAR surveys)
const BASE_FS = (G) => /* wgsl */`
${G}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let p = gen.farOrigin + in.uv * gen.farSize;
  return vec4f(surveyLand(p, landHeight(p)), landMask(p) * (1.0 - surveyMask(p)), 0.0, 1.0);
}`;

// Fan deltas where the streams reach the lake (needs eroMap). A stream entering still water drops its load at the
// mouth and builds a fan out into the lake: a nearly level delta plain at the water's edge (gradient about 1 %),
// ending in a steep front of the coarse foresets at 15 to 25 degrees down to the bed (the Gilbert-type delta of
// mountain lakes: Gilbert 1885; Nemec 1990, "Aspects of sediment movement on steep delta slopes"). Its size grows with
// the catchment that feeds it (fan area with drainage area, Bull 1964), here with the erosion's drainage at the mouth.
// Mouths are the erosion map's texels (fixed in the world, so the fan is a smooth envelope of cones) that lie on the
// shore and carry a strong flow; the result is the fan surface where it stands above the land, else -1e9.
const DELTA_DRAIN = [0.62, 0.85];      // erosion drainage (0..1) from which a stream builds a delta, and fully
const WGSL_LAKE_DELTA = /* wgsl */`
fn lakeDelta(p: vec2f) -> f32 {
  let r = lakePoly(p);
  if (r.y <= 0.02) { return -1.0e9; }
  let sd = lakeSdfFrom(p, r);
  if (sd > 260.0 || sd < -640.0) { return -1.0e9; }
  let g = vec2f(lakeSdf(p + vec2f(8.0, 0.0)) - sd, lakeSdf(p + vec2f(0.0, 8.0)) - sd) / 8.0;
  let res = vec2i(textureDimensions(eroMap));
  let texel = gen.farSize / f32(res.x);
  let c = (p - gen.farOrigin) / texel - 0.5;
  let ci = vec2i(round(c));
  let K = 13;
  var best = -1.0e9;
  for (var y = -K; y <= K; y++) {
    for (var x = -K; x <= K; x++) {
      let ij = ci + vec2i(x, y);
      let q = gen.farOrigin + (vec2f(ij) + 0.5) * texel;
      let dq = q - p;
      let d = length(dq);
      if (d > f32(K) * texel) { continue; }
      let sq = sd + dot(g, dq);                                   // the shore distance there, to first order
      if (sq < -12.0 || sq > 90.0) { continue; }
      let dr = textureLoad(eroMap, clamp(ij, vec2i(0), res - 1), 0).g;
      var m = smoothstep(${DELTA_DRAIN[0].toFixed(2)}, ${DELTA_DRAIN[1].toFixed(2)}, dr);
      if (m <= 0.0) { continue; }
      // a stream, not the sheet wash of a flat floor: the flow must stand well above that of the ground around it
      var around = 0.0;
      for (var k = 0; k < 4; k++) {
        let o = select(vec2i(0, 1 - 2 * (k & 1)), vec2i(1 - 2 * (k & 1), 0), k < 2) * 3;
        around += textureLoad(eroMap, clamp(ij + o, vec2i(0), res - 1), 0).g;
      }
      m *= smoothstep(0.03, 0.1, dr - around * 0.25);
      if (m <= 0.0) { continue; }
      let R = (60.0 + 220.0 * m) * r.y;
      let h = select(0.9 - 0.01 * d, 0.9 - 0.01 * R - 0.36 * (d - R), d > R);
      best = max(best, h);
    }
  }
  return best;
}`;

const FAR_FS = (G, hasLake) => /* wgsl */`
${G}
@group(1) @binding(0) var eroMap: texture_2d<f32>;
${WGSL_ERODED}
${hasLake ? WGSL_LAKE_DELTA : ''}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let p = gen.farOrigin + in.uv * gen.farSize;
  let base = farLand(p, landEroded(p));
  return vec4f(surveyLand(p, ${hasLake ? 'max(base, lakeDelta(p))' : 'base'}), 0.0, 0.0, 1.0);
}`;

// Inverse-distance interpolation of the track elevation: the gentle surface the circuit is laid on.
const IDW_FS = (G) => /* wgsl */`
${G}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let p = gen.nearOrigin + in.uv * gen.nearSize;
  var sw = 0.0; var sh = 0.0;
  let n = i32(gen.idwCount);
  for (var i = 0; i < n; i++) {
    let q = idwPts[i];
    let d2 = dot(p - q.xy, p - q.xy);
    let w = 1.0 / pow(d2 + 900.0, 1.7);
    sw += w; sh += w * q.z;
  }
  return vec4f(sh / sw, 0.0, 0.0, 1.0);
}`;

// Rasterises the circuit as a distance field: one capsule per centreline segment, nearest segment wins via depth.
const FIELD_WGSL = (G, radius) => /* wgsl */`
${G}
struct Samp { a: vec4f, b: vec4f, edges: vec4f }
@group(1) @binding(0) var<storage, read> samples: array<Samp>;
const RADIUS = ${radius.toFixed(1)};
const STEP = 2u;
struct VOut { @builtin(position) pos: vec4f, @location(0) world: vec2f, @location(1) @interpolate(flat) seg: u32 }
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  let n = u32(gen.sampleCount);
  let i0 = (ii * STEP) % n; let i1 = (ii * STEP + STEP) % n;
  let a = samples[i0].a.xy; let b = samples[i1].a.xy;
  let u = normalize(b - a); let v = vec2f(-u.y, u.x);
  let corner = vec2f(f32(vi & 1u), f32((vi >> 1u) & 1u)) * 2.0 - 1.0;
  let half = length(b - a) * 0.5 + RADIUS;
  let w = (a + b) * 0.5 + u * corner.x * half + v * corner.y * RADIUS;
  let uv = (w - gen.nearOrigin) / gen.nearSize;
  var o: VOut;
  o.pos = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.5, 1.0);
  o.world = w; o.seg = ii;
  return o;
}
struct FOut { @location(0) f0: vec4f, @location(1) f1: vec4f, @builtin(frag_depth) depth: f32 }
@fragment fn fs(in: VOut) -> FOut {
  let n = u32(gen.sampleCount);
  let i0 = (in.seg * STEP) % n; let i1 = (in.seg * STEP + STEP) % n;
  let A = samples[i0]; let B = samples[i1];
  let e = B.a.xy - A.a.xy;
  let t = clamp(dot(in.world - A.a.xy, e) / dot(e, e), 0.0, 1.0);
  let c = mix(A.a.xy, B.a.xy, t);
  let rel = in.world - c;
  let dist = length(rel);
  if (dist > RADIUS) { discard; }
  let fwd = normalize(e);
  let left = vec2f(fwd.y, -fwd.x);                 // left = up x forward, in (x, z)
  let side = select(-1.0, 1.0, dot(rel, left) >= 0.0);
  let hw = mix(A.b.x, B.b.x, t) + side*mix(A.edges.x,B.edges.x,t);
  let wall = select(mix(A.b.z, B.b.z, t), mix(A.b.y, B.b.y, t), side > 0.0);
  var o: FOut;
  o.f0 = vec4f(side * dist, mix(A.a.z, B.a.z, t), mix(A.a.w, B.a.w, t), hw);
  let station = mix(A.b.w,B.b.w+select(0.0,gen.trackLen,B.b.w<A.b.w),t);
  o.f1 = vec4f(wall, 0.0, station-select(0.0,gen.trackLen,station>=gen.trackLen), 1.0);
  o.depth = dist / RADIUS;
  return o;
}`;

// Final near height: base land, lake, then cut-and-fill earthworks conformed to the circuit.
// Level building site: a box in its own frame (optionally rotated) whose height may follow a grade along its z axis.
const siteWGSL = (t) => {
  if (t.view) return '';                     // keeps trees away only (blocked())
  if (t.poly) {
    // polygon: exact signed distance to the outline (even-odd inside test), skipped outside its bounding box
    const n = t.poly.length, b = t.box, m = t.blend + 1;
    const V = t.poly.map((p) => `vec2f(${p[0].toFixed(1)}, ${p[1].toFixed(1)})`).join(', ');
    const apply = t.raise ? `base = base + ${t.raise.toFixed(2)} * (1.0 - smoothstep(-${t.blend.toFixed(1)}, ${(t.blend * 0.5).toFixed(1)}, psd));`
      : `base = mix(base, ${t.grade ? `(${t.y.toFixed(2)} + dot(p - vec2f(${t.grade[2].toFixed(1)}, ${t.grade[3].toFixed(1)}), vec2f(${t.grade[0].toFixed(6)}, ${t.grade[1].toFixed(6)})))` : t.y.toFixed(2)}, 1.0 - smoothstep(0.0, ${t.blend.toFixed(1)}, psd));`;
    return `  if (p.x > ${(b[0] - m).toFixed(1)} && p.x < ${(b[2] + m).toFixed(1)} && p.y > ${(b[1] - m).toFixed(1)} && p.y < ${(b[3] + m).toFixed(1)}) {
    var V = array<vec2f, ${n}>(${V});
    var dd = 1.0e9; var inside = false; var j = ${n - 1};
    for (var i = 0; i < ${n}; i++) {
      let e = V[j] - V[i]; let w = p - V[i];
      let bq = w - e * clamp(dot(w, e) / max(dot(e, e), 1e-6), 0.0, 1.0);
      dd = min(dd, dot(bq, bq));
      if ((V[i].y > p.y) != (V[j].y > p.y) && p.x < V[i].x + (p.y - V[i].y) / (V[j].y - V[i].y) * e.x) { inside = !inside; }
      j = i;
    }
    let psd = select(1.0, -1.0, inside) * sqrt(dd);
    ${apply}
  }
`;
  }
  const q = t.cos !== undefined ? `let r = p - vec2f(${t.x.toFixed(2)}, ${t.z.toFixed(2)}); let lq = vec2f(r.x * ${t.cos.toFixed(5)} + r.y * ${t.sin.toFixed(5)}, -r.x * ${t.sin.toFixed(5)} + r.y * ${t.cos.toFixed(5)});`
    : `let lq = p - vec2f(${t.x.toFixed(1)}, ${t.z.toFixed(1)});`;
  const y = t.gy ? `(${t.y.toFixed(2)} + ${t.gy.toFixed(5)} * clamp(lq.y, ${(-t.hz).toFixed(1)}, ${t.hz.toFixed(1)}))` : t.y.toFixed(2);
  return `  { ${q} let q = abs(lq) - vec2f(${t.hx.toFixed(1)}, ${t.hz.toFixed(1)}); let psd = length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0); base = mix(base, ${y}, 1.0 - smoothstep(0.0, ${t.blend.toFixed(1)}, psd)); }`;
};

// E: { shelf: flat metres behind the barrier, lift: [start, end] of the band where the terrain ducks under the corridor }
const NEAR_FS = (G, lake, sites, infoClamp, E) => /* wgsl */`
${G}
@group(1) @binding(0) var field0: texture_2d<f32>;
@group(1) @binding(1) var field1: texture_2d<f32>;
@group(1) @binding(2) var idwTex: texture_2d<f32>;
@group(1) @binding(3) var eroMap: texture_2d<f32>;
${E.surveyed ? '@group(1) @binding(4) var corridorHeight: texture_2d<f32>;' : ''}
${WGSL_ERODED}
${WGSL_LAKE_DELTA}
struct NOut { @location(0) height: vec4f, @location(1) info: vec4f }
@fragment fn fs_main(in: FsOut) -> NOut {
  let p = gen.nearOrigin + in.uv * gen.nearSize;
  let pix = vec2i(in.pos.xy);
  let f0 = textureLoad(field0, pix, 0); let f1 = textureLoad(field1, pix, 0);
  let has = f1.w > 0.5;
  let d = f0.x; let dist = select(1.0e4, abs(d), has);
  let hw = f0.w; let wall = f1.x;
  let beyond = dist - wall;                                   // distance outside the barrier line

  // base land: track-interpolated surface near the circuit, free terrain far from it
  let land = landEroded(p);
  let und = (nz(p / 55.0 + vec2f(7.0, 1.0)) - 0.5) * 2.2 + (nz(p / 160.0 + vec2f(2.0, 9.0)) - 0.5) * 7.0 + (nz(p / 19.0) - 0.5) * 0.5;
  let nearW = 1.0 - smoothstep(80.0, 215.0, dist);
  let idw = texBil(idwTex, in.uv * vec2f(textureDimensions(idwTex))).r;
  var base = mix(land, idw + und * smoothstep(10.0, 110.0, beyond), nearW);
  base = surveyLand(p, base);
${lake ? `  // lake: only beyond the bank, which keeps a varying distance from the barriers
  let sd = lakeSdf(p);
  let bank = 13.0 + 16.0 * nz(p / 85.0 + vec2f(13.0, 4.0));
  let lakeK = smoothstep(95.0, -25.0, sd) * select(1.0, smoothstep(bank, bank + 20.0, beyond), has);   // (the far map's bank: farLand)
  base = mix(base, lakeBed(min(sd, 0.0), p), lakeK);
  base = max(base, mix(base, lakeDelta(p), lakeK));` : ''}
  // level building sites (paddock, main grandstand)
${E.surveyed ? '' : sites.map(siteWGSL).join(' ')}

  var h = base; var lift = 0.0;
  if (has) {
    ${E.surveyed ? `let roadY = textureLoad(corridorHeight, pix, 0).r;
    if (roadY < 1e5) {
      // Preserve the measured kerb and runoff. Let the underlying land rejoin at the outer shelf.
      lift = 1.0-smoothstep(0.5,2.8,beyond);
      h = min(base,roadY-0.35);
    }` : `
    let ty = f0.y + f0.z * clamp(d, -(hw + 3.0), hw + 3.0);   // road plane continued sideways
    let t = max(beyond - ${E.shelf.toFixed(1)}, 0.0);                           // flat shelf behind the barrier
    let soft = t * t / (t + 6.0);                             // eases the slope in at the shelf edge
    h = clamp(base, ty - soft * 0.40, ty + soft * 0.52);
    // the corridor between the barriers is explicit geometry; the terrain ducks under it
    lift = 0.4 * (1.0 - smoothstep(${E.lift[0].toFixed(1)}, ${E.lift[1].toFixed(1)}, beyond));
    h -= lift;`}
  }
  var o: NOut;
  o.height = vec4f(h, 0.0, 0.0, 1.0);
  var cover = 0.0;
  ${E.pitLane ? `let pitS = f1.z-select(0.0,gen.trackLen,f1.z>gen.trackLen*.5);
  if (has && d<0.0 && pitS>=${E.pitLane[0].toFixed(1)} && pitS<=${E.pitLane[1].toFixed(1)}
      && ((beyond>=0.0 && beyond<=17.2) || (beyond>=35.2 && beyond<=72.2))) { cover=2.0; }` : ''}
  o.info = vec4f(min(dist - hw, ${infoClamp.toFixed(1)}), min(beyond, ${infoClamp.toFixed(1)}), lift, cover);
  return o;
}`;

const WGSL_HEIGHT_NC = /* wgsl */`
fn heightNC(t: texture_2d<f32>, pix: vec2i, texel: f32) -> vec4f {
  let m = vec2i(textureDimensions(t)) - 1;
  let hl = textureLoad(t, clamp(pix - vec2i(1, 0), vec2i(0), m), 0).r;
  let hr = textureLoad(t, clamp(pix + vec2i(1, 0), vec2i(0), m), 0).r;
  let hd = textureLoad(t, clamp(pix - vec2i(0, 1), vec2i(0), m), 0).r;
  let hu = textureLoad(t, clamp(pix + vec2i(0, 1), vec2i(0), m), 0).r;
  let hc = textureLoad(t, pix, 0).r;
  let n = normalize(vec3f(hl - hr, 2.0 * texel, hd - hu));
  let cav = ((hl + hr + hd + hu) * 0.25 - hc) / texel;
  return vec4f(n, cav);
}`;

const NORMAL_FS = /* wgsl */`
${WGSL_HEIGHT_NC}
struct P { texel: f32, pad0: f32, pad1: f32, pad2: f32 }
@group(0) @binding(0) var<uniform> prm: P;
@group(0) @binding(1) var heightTex: texture_2d<f32>;
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let r = heightNC(heightTex, vec2i(in.pos.xy), prm.texel);
  return vec4f(r.xz * 0.5 + 0.5, clamp(0.5 + r.w * 2.0, 0.0, 1.0), 1.0);
}`;

// Forest density over the whole world from the shape of the land: what the hillsides beyond the planted trees are
// painted with, and what the vegetation can plant from. n: unit normal, e: erosion map (see erosion.js).
const WGSL_FOREST_DENSITY = (country) => country ? /* wgsl */`
fn forestDensity(p: vec2f, h: f32, n: vec3f, e: vec4f) -> f32 {
  let slope = 1.0 - n.y;
  let woods = nz(p / 1700.0 + vec2f(2.0, 9.0)) * 0.5 + nz(p / 520.0 + vec2f(7.0, 3.0)) * 0.32 + nz(p / 150.0) * 0.18;
  // woods on the hills toward the horizon and on the steeper banks, fields in between
  var d = smoothstep(0.56, 0.63, woods + e.a * 0.13 + slope * 2.5 + e.g * 0.05);
  return d;
}` : /* wgsl */`
fn forestDensity(p: vec2f, h: f32, n: vec3f, e: vec4f) -> f32 {
  let slope = 1.0 - n.y;
  // the tree line climbs on sunny (south-facing) slopes and wavers with the terrain
  let tl = gen.extra.w + (nz(p / 1400.0 + vec2f(5.0, 1.0)) - 0.5) * 300.0 + n.z * 120.0;
  let alt = smoothstep(tl + 60.0, tl - 170.0, h);
  let steep = smoothstep(0.42, 0.24, slope);
  // (the outline of a stand is no smooth blob: windthrow, old grazing and the patchy seeding of a mountain forest
  // leave it lobed and ragged at every scale, so the patches are read through a warped plane and carry a finer
  // octave; see the near bake below for the edge's gradient)
  let wq = p + (vec2f(nz(p / 380.0 + vec2f(2.3, 6.1)), nz(p / 380.0 + vec2f(8.4, 0.7))) - 0.5) * 150.0
             + (vec2f(nz(p / 95.0 + vec2f(5.5, 3.3)), nz(p / 95.0 + vec2f(1.2, 9.9))) - 0.5) * 40.0;
  let patches = nz(wq / 430.0 + vec2f(1.0, 4.0)) * 0.55 + nz(wq / 130.0 + vec2f(9.0, 2.0)) * 0.3 + nz(wq / 41.0) * 0.15
    + (nz(p / 17.0 + vec2f(4.4, 4.4)) - 0.5) * 0.1;
  var d = smoothstep(0.3, 0.5, patches + 0.14 - e.b * 0.9) * alt * steep;
  // avalanche tracks: steep drainage lines stay clear
  d *= 1.0 - smoothstep(0.42, 0.7, e.g) * smoothstep(0.1, 0.22, slope);
  // scree fans and fresh deposits
  d *= 1.0 - smoothstep(0.08, 0.35, e.b) * 0.9;
  // open pasture on the flat valley floor
  d *= mix(1.0, smoothstep(0.035, 0.09, slope + (patches - 0.5) * 0.08), smoothstep(150.0, 60.0, h));
  d *= smoothstep(1.5, 6.0, h);
  return d;
}`;

// Far normals (xz), concavity, and the forest density in alpha.
const FAR_NORMAL_FS = (G, country) => /* wgsl */`
${G}
${WGSL_HEIGHT_NC}
@group(1) @binding(0) var heightTex: texture_2d<f32>;
@group(1) @binding(1) var eroMap: texture_2d<f32>;
${WGSL_FOREST_DENSITY(country)}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let pix = vec2i(in.pos.xy);
  let texel = gen.farSize / f32(textureDimensions(heightTex).x);
  let r = heightNC(heightTex, pix, texel);
  let hc = textureLoad(heightTex, pix, 0).r;
  let p = gen.farOrigin + in.uv * gen.farSize;
  let e = texBil(eroMap, in.uv * vec2f(textureDimensions(eroMap))) * (1.0 - surveyMask(p));
  return vec4f(r.xz * 0.5 + 0.5, clamp(0.5 + r.w * 2.0, 0.0, 1.0), surveyForest(p, forestDensity(p, hc, r.xyz, e)));
}`;

// Height pyramid over the far map (r16float, filterable): mip 0 is the far heights at half resolution. The terrain
// grid reads band-limited heights from it in the distance, and the far-field lighting marches it.
const PYR_DOWN_FS = /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>;
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let p = vec2i(in.pos.xy) * 2;
  let h = textureLoad(src, p, 0).r + textureLoad(src, p + vec2i(1, 0), 0).r + textureLoad(src, p + vec2i(0, 1), 0).r + textureLoad(src, p + vec2i(1, 1), 0).r;
  return vec4f(h * 0.25, 0.0, 0.0, 1.0);
}`;

// Far material map, what the land's cover is drawn from beyond the baked normals:
//   r = drainage (erosion: water that ran through), g = talus / scree, b = sky visibility at mountain scale
//   (terrain rising above the local tangent plane, 20 m .. 1.8 km), a = how much erosion shaped the land.
const FAR_MAT_FS = (G) => /* wgsl */`
${G}
@group(1) @binding(0) var heightTex: texture_2d<f32>;
@group(1) @binding(1) var eroMap: texture_2d<f32>;
@group(1) @binding(2) var pyr: texture_2d<f32>;
@group(1) @binding(3) var lin: sampler;
fn hLoad(q: vec2i, m: vec2i) -> f32 { return textureLoad(heightTex, clamp(q, vec2i(0), m), 0).r; }
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let m = vec2i(textureDimensions(heightTex)) - 1;
  let texel = gen.farSize / f32(m.x + 1);
  let pix = vec2i(in.pos.xy);
  let hc = hLoad(pix, m);
  let g = vec2f(hLoad(pix + vec2i(1, 0), m) - hLoad(pix - vec2i(1, 0), m), hLoad(pix + vec2i(0, 1), m) - hLoad(pix - vec2i(0, 1), m)) / (2.0 * texel);
  var occ = 0.0;
  for (var k = 0; k < 12; k++) {
    let a = (f32(k) + 0.25) / 12.0 * TAU;
    let d = vec2f(cos(a), sin(a));
    let gd = dot(g, d);
    var mt = 0.0; var t = 20.0;
    for (var s = 0; s < 9; s++) {
      var h = 0.0;
      if (t < 90.0) { h = texBil(heightTex, in.pos.xy + d * (t / texel)).r; }
      else { h = textureSampleLevel(pyr, lin, in.uv + d * (t / gen.farSize), max(log2(t / 92.0), 0.0)).r; }
      mt = max(mt, (h - hc) / t - gd);
      t *= 1.75;
    }
    occ += mt * mt / (1.0 + mt * mt);
  }
  let p = gen.farOrigin + in.uv * gen.farSize;
  let e = texBil(eroMap, in.uv * vec2f(textureDimensions(eroMap))) * (1.0 - surveyMask(p));
  return vec4f(e.g, e.b, 1.0 - occ / 12.0, e.a);
}`;

// ellipse: radius (m) around the terrain centre inside which trees are planted (env.trees.ellipse; 0: none)
const FOREST_FS = (G, nRanges, fields, lake, ellipse) => /* wgsl */`
${G}
${fields ? WGSL_FIELDS : ''}
struct Ranges { r: array<vec4f, ${nRanges}> }   // xy = s range that favours (z > 0) or clears (z < 0) forest, w = lateral reach
@group(1) @binding(0) var heightTex: texture_2d<f32>;
@group(1) @binding(1) var normalTex: texture_2d<f32>;
@group(1) @binding(2) var infoTex: texture_2d<f32>;
@group(1) @binding(3) var field1: texture_2d<f32>;
@group(1) @binding(4) var<uniform> ranges: Ranges;
${ellipse > 0 ? '@group(1) @binding(5) var farNrm: texture_2d<f32>;   // far normals, forest density in alpha' : ''}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let p = gen.nearOrigin + in.uv * gen.nearSize;
  let dims = vec2f(textureDimensions(heightTex));
  let pix = vec2i(in.uv * dims);
  let h = textureLoad(heightTex, pix, 0).r;
  let nrm = textureLoad(normalTex, pix, 0).rg * 2.0 - 1.0;
  let ny = sqrt(max(1.0 - dot(nrm, nrm), 0.0));
  let info = textureLoad(infoTex, pix, 0);
  let f1 = textureLoad(field1, pix, 0);
  // A forest edge is a band, not a line: tree density, cover and stature fall off over some 20 to 60 m into the
  // stand (the depth of edge influence on structure, Harper et al. 2005, "Edge influence on forest structure and
  // composition in fragmented landscapes", Conservation Biology 19), single trees and clumps stand out in the open
  // beyond it, and the outline itself is lobed at every scale. So the density is read through a plane warped at
  // 90 and 23 m, carries an 11 m octave, and rises over a wide band; the planting (trees.js) follows the density as a
  // probability, which scatters trees through the band and thins them toward the open.
  let wq = p + (vec2f(nz(p / 90.0 + vec2f(2.3, 6.1)), nz(p / 90.0 + vec2f(8.4, 0.7))) - 0.5) * 55.0
             + (vec2f(nz(p / 23.0 + vec2f(5.5, 3.3)), nz(p / 23.0 + vec2f(1.2, 9.9))) - 0.5) * 14.0;
  var f = nz(wq / 310.0 + vec2f(3.0, 5.0)) * 0.6 + nz(wq / 95.0 + vec2f(8.0, 1.0)) * 0.3 + nz(wq / 31.0) * 0.1
    + (nz(p / 11.0 + vec2f(6.2, 1.4)) - 0.5) * 0.07;
${ellipse > 0 ? `  // Toward the edge of the planted ellipse the planting follows the land-cover density the terrain paints beyond it
  // (pasture on the valley floor, woods on the slopes), at the same place and with the warped planting's fine
  // octaves, so the planted and the painted forest are one pattern and no circle shows where one hands over to the
  // other; nearer the circuit the stands keep their own layout.
  let fuv = (p - gen.farOrigin) / gen.farSize * vec2f(textureDimensions(farNrm));
  let fFar = 0.535 + (texBil(farNrm, fuv).a - 0.5) * 0.42 + (nz(wq / 31.0) - 0.5) * 0.1 + (nz(p / 11.0 + vec2f(6.2, 1.4)) - 0.5) * 0.07;
  f = mix(f, fFar, smoothstep(${(ellipse * 0.45).toFixed(1)}, ${(ellipse * 0.9).toFixed(1)}, distance(p, gen.center) + (nz(p / 260.0 + vec2f(3.3, 8.8)) - 0.5) * 300.0));
` : ''}  if (f1.w > 0.5) {
    let s = f1.z;
    for (var i = 0; i < ${nRanges}; i++) {
      let r = ranges.r[i];
      if (r.w <= 0.0) { continue; }
      // (a stand planted or cleared along a stretch of the circuit does not end on a line square to the track nor at
      // a fixed distance from it: both ends and the far side fade over some 100 m, through the warped plane's noise)
      let L = gen.trackLen;
      let len = r.y - r.x + select(0.0, L, r.x > r.y);
      var u = s - r.x; u -= floor(u / L) * L;
      if (u > (len + L) * 0.5) { u -= L; }
      let jS = (nz(wq / 70.0 + vec2f(1.7, 4.2)) - 0.5) * 90.0;
      let along = smoothstep(-50.0, 50.0, u + jS) * smoothstep(-50.0, 50.0, len - u - jS);
      let lat = info.y + nz(wq / 110.0 + vec2f(7.1, 0.9)) * 0.35 * r.w;
      f += r.z * along * (1.0 - smoothstep(r.w * 0.3, r.w * 0.75, lat));
    }
  }
  var dens = smoothstep(0.43, 0.64, f);
  // clearings within the stands (windthrow gaps, old pasture), with the same ragged, graded edge
  let gap = nz(wq / 75.0 + vec2f(3.1, 7.7)) + (nz(wq / 19.0 + vec2f(0.4, 2.2)) - 0.5) * 0.3;
  dens *= mix(0.06, 1.0, smoothstep(0.06, 0.32, gap));
${fields ? `  // hedgerows along the field edges, with gaps for gates and lanes
  let fc = fieldCell(p, gen.extra.y);
  let hedge = (1.0 - smoothstep(1.2, 3.4, fc.y)) * step(0.22, fc.z) * gen.extra.z;
  dens = max(dens, hedge);` : ''}
${lake ? '  dens *= smoothstep(1.8, 4.0, h);                    // not on the beach' : ''}
  dens *= smoothstep(0.62, 0.8, ny);                  // not on crags
  dens = surveyForest(p, dens);
  dens *= smoothstep(6.5, 10.0, info.y);              // clear of the barriers
  return vec4f(dens, 0.0, 0.0, 1.0);
}`;

function nearestIndexRanges(track) {
  // [s0, s1, bias, reach] from the circuit's env.forest, padded to a multiple of 8 slots
  const R = ([a, b, bias, reach]) => [track.wrapS(track.sOf(a)), track.wrapS(track.sOf(b)), bias, reach];
  const out = track.def.env.forest.map(R);
  while (out.length === 0 || out.length % 8) out.push([0, 0, 0, 0]);
  return out;
}

// Bakes the world for `track` (its definition's env picks the land model, lake, forest and building sites).
// Call configureTerrain(track.def.env) first.
async function generateTerrain(track) {
  const d = gpu.device;
  const T = TERRAIN, env = track.def.env, country = env.kind === 'country';
  const RT = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC;
  setSites(resolveSites(track, env));
  const G = genCode(env, track.datum);

  // ---- constant data
  const lake = lakePolygon(track, env.lake);
  const lakeData = new Float32Array(Math.max(lake.length, 1) * 4);
  lake.forEach((p, i) => { lakeData[i * 4] = p[0]; lakeData[i * 4 + 1] = p[1]; lakeData[i * 4 + 2] = p[2]; });
  const idw = [];
  for (let i = 0; i < track.n; i += 10) idw.push(track.px[i], track.pz[i], track.py[i], 1);
  const idwData = new Float32Array(idw);
  const genData = new Float32Array(12 + 32 + 4);
  genData.set([T.nearOrigin[0], T.nearOrigin[1], T.nearSize, T.farSize, T.farOrigin[0], T.farOrigin[1], env.lake ? lake.length : 0, idw.length / 4,
    T.center[0], T.center[1], track.length, track.n]);
  (env.envelope || []).forEach((e, i) => genData.set([e[0], e[1], e[2], 0], 12 + i * 4));
  if (country) genData.set([8, env.fields.size, env.fields.hedge, 0], 44);
  genData[47] = env.treeLine;
  const genBuf = uniformBuffer('terrain-gen', genData.byteLength);
  d.queue.writeBuffer(genBuf, 0, genData);
  const lakeBuf = storageBuffer('lake', lakeData);
  const idwBuf = storageBuffer('idw', idwData);
  let surveyBuf;
  if (env.heightfield) {
    const heights = track.surveyRoad ? track.surveyRoad.heights : surveyHeights(env.heightfield);
    const fBits = env.heightfield.forestBytes;
    if (fBits) {
      const data = new Float32Array(heights.length * 2);
      data.set(heights);
      for (let i = 0; i < heights.length; i++) data[heights.length + i] = (fBits[i >> 3] >> (i & 7)) & 1;
      surveyBuf = storageBuffer('survey-heights-and-forest', data);
    } else surveyBuf = storageBuffer('survey-heights', heights);
  }
  const samp = new Float32Array(track.n * 12);
  for (let i = 0; i < track.n; i++) {
    samp.set([track.px[i], track.pz[i], track.py[i], track.slope[i], track.hw[i], track.wall[0][i], track.wall[1][i], i * track.ds,
      track.edgeShift[i], 0, 0, 0], i * 12);
  }
  const sampBuf = storageBuffer('track-samples', samp);

  const genLayout = d.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
      ...(surveyBuf ? [{ binding: 3, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } }] : []),
    ],
  });
  const genGroup = d.createBindGroup({ layout: genLayout, entries: [{ binding: 0, resource: { buffer: genBuf } }, { binding: 1, resource: { buffer: lakeBuf } }, { binding: 2, resource: { buffer: idwBuf } },
    ...(surveyBuf ? [{ binding: 3, resource: { buffer: surveyBuf } }] : [])] });
  const unf = { sampleType: 'unfilterable-float' };
  const texLayout = (n, extra = []) => d.createBindGroupLayout({
    entries: [...Array.from({ length: n }, (_, i) => ({ binding: i, visibility: GPUShaderStage.FRAGMENT, texture: unf })), ...extra],
  });
  const fsPipe = async (label, code, targets, group1Layout) => {
    const module = shader(label, FULLSCREEN_VS + '\n' + code);
    return renderPipeline({
      label,
      layout: d.createPipelineLayout({ bindGroupLayouts: group1Layout ? [genLayout, group1Layout] : [genLayout] }),
      vertex: { module, entryPoint: 'vs_full' }, fragment: { module, entryPoint: 'fs_main', targets },
    });
  };

  // ---- textures
  const heightFar = texture('heightFar', 'r32float', T.farRes, T.farRes, { usage: RT });
  const heightNear = texture('heightNear', 'r32float', T.nearRes, T.nearRes, { usage: RT });
  const nearInfo = texture('nearInfo', 'rgba16float', T.nearRes, T.nearRes, { usage: RT });
  const idwTex = texture('idw', 'r32float', 512, 512, { usage: RT });
  const field0 = texture('field0', 'rgba32float', T.nearRes, T.nearRes, { usage: RT });
  const field1 = texture('field1', 'rgba32float', T.nearRes, T.nearRes, { usage: RT });
  const fieldDepth = texture('fieldDepth', 'depth32float', T.nearRes, T.nearRes, { usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const normalFar = texture('normalFar', 'rgba8unorm', T.farRes, T.farRes, { usage: RT, mips: mipCount(T.farRes, T.farRes) });
  const normalNear = texture('normalNear', 'rgba8unorm', T.nearRes, T.nearRes, { usage: RT, mips: mipCount(T.nearRes, T.nearRes) });
  const forest = texture('forest', 'r8unorm', T.forestRes, T.forestRes, { usage: RT });
  const farMat = texture('farMat', 'rgba8unorm', T.farRes, T.farRes, { usage: RT, mips: mipCount(T.farRes, T.farRes) });
  const pyrRes = T.farRes >> 1, pyrMips = Math.max(1, Math.floor(Math.log2(pyrRes)) - 2);
  const farPyr = texture('far-pyramid', 'r16float', pyrRes, pyrRes, { usage: RT, mips: pyrMips });
  const ranges = nearestIndexRanges(track);

  // ---- pipelines
  const fieldLayout1 = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } }] });
  const fieldRadius = Math.max(country ? 300 : 232, ...(env.forest || []).map((r) => r[3] || 0));
  const fieldModule = shader('track-field', FIELD_WGSL(G, fieldRadius));
  const nearLayout1 = texLayout(track.surveyRoad ? 5 : 4);
  const farLayout1 = texLayout(1);
  const forestLayout1 = texLayout(4, [{ binding: 4, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }, { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: unf }]);
  const farNormalLayout1 = texLayout(2);
  const farMatLayout1 = texLayout(2, [{ binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: {} }, { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: {} }]);
  const [pFarMat, pPyrDown, pBase, pFarNormal, pFar, pIdw, pField, pNear, pNormal, pForest, pMip] = await Promise.all([
    fsPipe('terrain-far-mat', FAR_MAT_FS(G), [{ format: 'rgba8unorm' }], farMatLayout1),
    fullscreenPipeline('far-down', PYR_DOWN_FS, [{ format: 'r16float' }]),
    fsPipe('terrain-base', BASE_FS(G), [{ format: 'rg32float' }]),
    fsPipe('terrain-far-normal', FAR_NORMAL_FS(G, country), [{ format: 'rgba8unorm' }], farNormalLayout1),
    fsPipe('terrain-far', FAR_FS(G, !!env.lake), [{ format: 'r32float' }], farLayout1),
    fsPipe('terrain-idw', IDW_FS(G), [{ format: 'r32float' }]),
    renderPipeline({
      label: 'track-field',
      layout: d.createPipelineLayout({ bindGroupLayouts: [genLayout, fieldLayout1] }),
      vertex: { module: fieldModule, entryPoint: 'vs' },
      fragment: { module: fieldModule, entryPoint: 'fs', targets: [{ format: 'rgba32float' }, { format: 'rgba32float' }] },
      primitive: { topology: 'triangle-strip' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    }),
    fsPipe('terrain-near', NEAR_FS(G, !!env.lake, SITES, T.infoClamp, { surveyed: !!track.surveyRoad, pitLane: track.surveyRoad && track.def.venue.pits?.lane, shelf: env.shelf ?? 5, lift: env.liftBand ?? [1.4, 3.0] }), [{ format: 'r32float' }, { format: 'rgba16float' }], nearLayout1),
    fullscreenPipeline('terrain-normal', NORMAL_FS, [{ format: 'rgba8unorm' }]),
    fsPipe('terrain-forest', FOREST_FS(G, ranges.length, !!env.fields, !!env.lake, country ? 0 : (env.trees?.ellipse || 0)), [{ format: 'r8unorm' }], forestLayout1),
    fullscreenPipeline('terrain-mip', WGSL_DOWN_COLOR, [{ format: 'rgba8unorm' }]),
  ]);

  const submit = (fn) => { const enc = d.createCommandEncoder(); fn(enc); d.queue.submit([enc.finish()]); };
  const genMips = (enc, tex) => downsampleMips(enc, tex, pMip);

  // ---- erosion over the land model at reduced resolution, then the far map from the eroded land
  const baseRes = EROSION[country ? 'country' : 'alpine'].res;
  const base = texture('ero-base', 'rg32float', baseRes, baseRes, { usage: RT });
  submit((enc) => drawFullscreen(enc, pBase, [base.createView()], [genGroup], 'land-base'));
  const eroMap = await erode(base, T.farSize, env.kind);
  base.destroy();

  // ---- bake: far, idw, track field
  submit((enc) => {
    drawFullscreen(enc, pFar, [heightFar.createView()], [genGroup, bindGroup(pFar, 1, [eroMap])], 'far');
    drawFullscreen(enc, pIdw, [idwTex.createView()], [genGroup], 'idw');
    const pass = enc.beginRenderPass({
      colorAttachments: [
        { view: field0.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [1e5, 0, 0, 0] },
        { view: field1.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] },
      ],
      depthStencilAttachment: { view: fieldDepth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' },
    });
    pass.setPipeline(pField);
    pass.setBindGroup(0, genGroup);
    pass.setBindGroup(1, bindGroup(pField, 1, [sampBuf]));
    pass.draw(4, Math.ceil(track.n / 2));
    pass.end();
  });
  // ---- near height + info
  {
    const sources = [field0, field1, idwTex, eroMap];
    if (track.surveyRoad) {
      const heights = track.surveyRoad.terrainFootprint(T.nearOrigin, T.nearSize, T.nearRes);
      sources.push(dataTexture('road-footprint', 'r32float', T.nearRes, T.nearRes, heights, 4));
    }
    submit((enc) => drawFullscreen(enc, pNear, [heightNear.createView(), nearInfo.createView()], [genGroup, bindGroup(pNear, 1, sources)], 'near'));
    if (track.surveyRoad) sources[4].destroy();
    field0.destroy(); fieldDepth.destroy(); idwTex.destroy();      // (no later pass reads them)
  }
  // ---- normals (+ mips)
  const temps = [];
  const bakeNormal = (src, dst, texel, far) => {
    const mip0 = dst.createView({ baseMipLevel: 0, mipLevelCount: 1 });
    submit((enc) => {
      if (far) {
        drawFullscreen(enc, pFarNormal, [mip0], [genGroup, bindGroup(pFarNormal, 1, [src, eroMap])], 'far-normal');
      } else {
        const ubo = uniformBuffer('nrm', 16);
        temps.push(ubo);
        d.queue.writeBuffer(ubo, 0, new Float32Array([texel, 0, 0, 0]));
        drawFullscreen(enc, pNormal, [mip0], [bindGroup(pNormal, 0, [ubo, src])], 'normal');
      }
      genMips(enc, dst);
    });
  };
  bakeNormal(heightFar, normalFar, T.farSize / T.farRes, true);
  bakeNormal(heightNear, normalNear, T.nearSize / T.nearRes);
  // ---- far height pyramid, then the far material map (drainage, scree, sky visibility)
  submit((enc) => {
    let src = heightFar.createView();
    for (let m = 0; m < pyrMips; m++) {
      const dst = farPyr.createView({ baseMipLevel: m, mipLevelCount: 1 });
      drawFullscreen(enc, pPyrDown, [dst], [bindGroup(pPyrDown, 0, [src])], 'far-down');
      src = dst;
    }
    drawFullscreen(enc, pFarMat, [farMat.createView({ baseMipLevel: 0, mipLevelCount: 1 })],
      [genGroup, bindGroup(pFarMat, 1, [heightFar, eroMap, farPyr, sampler('linear')])], 'far-mat');
    genMips(enc, farMat);
  });
  eroMap.destroy();
  // ---- forest density
  {
    const rd = new Float32Array(ranges.length * 4);
    ranges.forEach((r, i) => rd.set(r, i * 4));
    const rbuf = uniformBuffer('forest-ranges', rd.byteLength);
    d.queue.writeBuffer(rbuf, 0, rd);
    submit((enc) => drawFullscreen(enc, pForest, [forest.createView()],
      [genGroup, bindGroup(pForest, 1, [heightNear, normalNear.createView({ baseMipLevel: 0, mipLevelCount: 1 }), nearInfo, field1, rbuf, normalFar.createView({ baseMipLevel: 0, mipLevelCount: 1 })])], 'forest'));
    temps.push(rbuf);
    field1.destroy();
  }

  // ---- CPU copies for placement, culling bounds and height queries
  const [farH, nearH, infoRaw, forestRaw, farNrm] = await Promise.all([
    readTexture(heightFar, 4, Float32Array), readTexture(heightNear, 4, Float32Array),
    readTexture(nearInfo, 8, Uint16Array), readTexture(forest, 1, Uint8Array), readTexture(normalFar, 4, Uint8Array),
  ]);
  // forest density over the whole far map (alpha of the far normals), for placement beyond the near map
  const forestFar = new Uint8Array(T.farRes * T.farRes);
  for (let i = 0; i < forestFar.length; i++) forestFar[i] = farNrm[i * 4 + 3];
  for (const b of [genBuf, lakeBuf, idwBuf, sampBuf, ...temps]) b.destroy();
  surveyBuf?.destroy();
  return { heightFar, heightNear, nearInfo, normalFar, normalNear, forest, farMat, farPyr, surveyed: !!track.surveyRoad, cpu: { farH, nearH, infoRaw, forest: forestRaw, forestFar } };
}

// ---- CPU-side sampling --------------------------------------------------------------------------
class TerrainSampler {
  constructor(cpu) {
    this.cpu = cpu;
    const T = TERRAIN;
    this.nearScale = T.nearRes / T.nearSize;
    this.farScale = T.farRes / T.farSize;
  }
  _bil(arr, res, fx, fy) {
    fx = clamp(fx - 0.5, 0, res - 1.001); fy = clamp(fy - 0.5, 0, res - 1.001);
    const x = fx | 0, y = fy | 0, u = fx - x, v = fy - y, i = y * res + x;
    return lerp(lerp(arr[i], arr[i + 1], u), lerp(arr[i + res], arr[i + res + 1], u), v);
  }
  // weight of the near map at a world position (matches the terrain shader)
  nearWeight(x, z) {
    const T = TERRAIN, u = (x - T.nearOrigin[0]) / T.nearSize, v = (z - T.nearOrigin[1]) / T.nearSize;
    return smoothstep(0, 0.07, Math.min(u, v, 1 - u, 1 - v));
  }
  height(x, z) {
    const T = TERRAIN;
    const far = this._bil(this.cpu.farH, T.farRes, (x - T.farOrigin[0]) * this.farScale, (z - T.farOrigin[1]) * this.farScale);
    const w = this.nearWeight(x, z);
    if (w <= 0) return far;
    const near = this._bil(this.cpu.nearH, T.nearRes, (x - T.nearOrigin[0]) * this.nearScale, (z - T.nearOrigin[1]) * this.nearScale);
    return lerp(far, near, w);
  }
  // near-map info at a world position: { edge, beyond, lift, hard } (nearest texel), or null outside the near map
  info(x, z, o = {}) {
    const T = TERRAIN;
    const px = Math.floor((x - T.nearOrigin[0]) * this.nearScale), py = Math.floor((z - T.nearOrigin[1]) * this.nearScale);
    if (px < 0 || py < 0 || px >= T.nearRes || py >= T.nearRes) return null;
    const i = (py * T.nearRes + px) * 4, r = this.cpu.infoRaw;
    o.edge = fromHalf(r[i]); o.beyond = fromHalf(r[i + 1]); o.lift = fromHalf(r[i + 2]); o.hard = fromHalf(r[i + 3]);
    return o;
  }
  // forest density 0..1: the near forest mask (planting, hedgerows included) inside the near map, else farForest()
  forest(x, z) {
    const T = TERRAIN, R = T.forestRes;
    const px = Math.floor(((x - T.nearOrigin[0]) / T.nearSize) * R), py = Math.floor(((z - T.nearOrigin[1]) / T.nearSize) * R);
    if (px < 0 || py < 0 || px >= R || py >= R) return this.farForest(x, z);
    return this.cpu.forest[py * R + px] / 255;
  }
  // forest density anywhere on the far map (12 m texels on the alpine circuit), derived from altitude, slope, aspect,
  // drainage and scree after erosion: what the terrain shader paints as canopy where no trees are planted
  farForest(x, z) {
    const T = TERRAIN, R = T.farRes, a = this.cpu.forestFar;
    if (!a) return 0;
    const px = Math.floor((x - T.farOrigin[0]) * this.farScale), py = Math.floor((z - T.farOrigin[1]) * this.farScale);
    if (px < 0 || py < 0 || px >= R || py >= R) return 0;
    return a[py * R + px] / 255;
  }
  normal(x, z, out = [0, 1, 0]) {
    const e = 1.5;
    const hl = this.height(x - e, z), hr = this.height(x + e, z), hd = this.height(x, z - e), hu = this.height(x, z + e);
    const nx = hl - hr, ny = 2 * e, nzv = hd - hu, l = Math.hypot(nx, ny, nzv);
    out[0] = nx / l; out[1] = ny / l; out[2] = nzv / l;
    return out;
  }
}

export { TERRAIN, configureTerrain, WGSL_FIELDS, WGSL_TEX_BIL, generateTerrain, TerrainSampler, addKeepOut, blocked };
