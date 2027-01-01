// Bake far relief and near earthworks into one quadtree. env.terrain sets both extents. X east, Z south, Y up,
// with the lake surface at y=0.
import { bindings, tex2d, uniform, read } from '../../render/bindings.js';
import { gpu, texture, dataTexture, shader, renderPipeline, fullscreenPipeline, drawFullscreen, sampler, uniformBuffer, storageBuffer, bindGroup, readTexture, fromHalf, toHalf, layerView, mipCount, WGSL_DOWN_COLOR, downsampleMips, entryBindGroup } from '../../gpu/device.js';
import { clamp, lerp, saturate, smoothstep } from '../../core/math.js';
import { WGSL_COMMON } from '../../render/common.js';
import { prepareFootprint, outlineWorld, bankFootprint } from '../trackside/footprints.js';
import { planGrandstands, gsOutline, gsWorld } from '../trackside/grandstands.js';
import { layGrounds } from './grounds.js';
import { breathe, inPieces } from '../../core/pieces.js';
import { ARVENNE } from '../circuits/arvenne.js';
import { erode, WGSL_ERODED, EROSION } from './erosion.js';

// One query per candidate tree, grass patch or prop. Bin the few hundred
// building footprints and clearings once, with room for a tree crown.
const sites = new Map(), allSites = [], CLEARANCE = 6;
const cell = (x) => Math.floor(x / 32);
function reserve(x0, z0, x1, z1, contains) {
  allSites.push(contains);
  for (let j = cell(z0); j <= cell(z1); j++) for (let i = cell(x0); i <= cell(x1); i++) {
    const key = j * 65536 + i;
    if (!sites.has(key)) sites.set(key, []);
    sites.get(key).push(contains);
  }
}
function addKeepOut(x, z, r) {
  reserve(x-r, z-r, x+r, z+r, (u, v) => (u-x)**2 + (v-z)**2 < r*r);
}
function reserveSite({ poly, box, x, z, hx, hz, cos = 1, sin = 0 }) {
  if (poly) {
    const [x0, z0, x1, z1] = box;
    reserve(x0-CLEARANCE, z0-CLEARANCE, x1+CLEARANCE, z1+CLEARANCE, (u, v, m) =>
      u >= x0-m && u <= x1+m && v >= z0-m && v <= z1+m && inPolygon(poly, u, v, m));
    return;
  }
  const a = Math.abs(cos), b = Math.abs(sin), p = (a + b) * CLEARANCE;
  const dx = a*hx + b*hz + p, dz = b*hx + a*hz + p;
  reserve(x-dx, z-dz, x+dx, z+dz, (u, v, m) =>
    Math.abs((u-x)*cos + (v-z)*sin) < hx+m && Math.abs((v-z)*cos - (u-x)*sin) < hz+m);
}
function inPolygon(poly, x, z, margin) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [ax, az] = poly[i], [bx, bz] = poly[j];
    const ex = bx - ax, ez = bz - az, wx = x - ax, wz = z - az;
    const t = saturate((wx * ex + wz * ez) / (ex * ex + ez * ez || 1));
    // An edge within the margin settles the result on either side of it.
    const d2 = (wx - ex * t) ** 2 + (wz - ez * t) ** 2;
    if (margin > 0 ? d2 < margin * margin : d2 <= margin * margin) return margin > 0;
    if ((az > z) !== (bz > z) && x < ax + (z - az) / (bz - az) * ex) inside = !inside;
  }
  return inside;
}
function blocked(x, z, margin = CLEARANCE) {
  const nearby = margin > CLEARANCE ? allSites : sites.get(cell(z) * 65536 + cell(x));
  if (nearby) for (const contains of nearby) if (contains(x, z, margin)) return true;
  return false;
}

// Extents of the current world. Mutated in place by configureTerrain() before a world is built (the bundle has no
// live bindings), read by the terrain, trees, lights and far-field code.
const TERRAIN = {};
function configureTerrain(env) {
  sites.clear(); allSites.length = 0;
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
// rotated boxes; others are used as written.
function resolveSites(track, env) {
  const f = track.frame(0, {});
  const outline = (poly) => { const xs = poly.map((p) => p[0]), zs = poly.map((p) => p[1]); return { poly, box: [Math.min(...xs), Math.min(...zs), Math.max(...xs), Math.max(...zs)] }; };
  return env.sites.flatMap((t) => {
    // grandstands (grandstands.js): the ground under each, every four bays from just in front of the building to the
    // back of its deck, and its view of the track from the barrier
    if (t.grandstands) {
      const out = [];
      for (const B of planGrandstands(track, t.grandstands).buildings) {
        for (let k0 = 0; k0 < B.nb; k0 += 4) out.push(outline(gsOutline(B, k0, Math.min(B.nb, k0 + 4), -3, B.K.depth + 3)));
        const near = [], far = [];
        for (let k = -1; k <= B.nb + 1; k++) {
          const s = track.wrapS(B.s0 + (B.s1 - B.s0) * k / B.nb), i = Math.round(s / track.ds) % track.n;
          const a = track.toWorld(s, B.sg * (track.wall[B.side][i] + 1)), b = gsWorld(B, clamp(k, 0, B.nb), 0);
          near.push([a[0], a[2]]); far.push([b[0], b[2]]);
        }
        out.push(outline([...near, ...far.reverse()]));
      }
      return out;
    }
    // surveyed footprint or bank (see footprints.js)
    if (t.footprint || t.bank) {
      const F = prepareFootprint(track, t.footprint || bankFootprint(track, t.bank));
      return F ? outline(outlineWorld(F, 6)) : [];
    }
    if (!t.track) return t;
    const am = (t.a0 + t.a1) / 2, lm = (t.l0 + t.l1) / 2;
    // box z axis along the travel direction, x axis to the right of it
    return {
      x: f.x + f.tx * am + f.lx * lm, z: f.z + f.tz * am + f.lz * lm, hx: (t.l1 - t.l0) / 2, hz: (t.a1 - t.a0) / 2, cos: -f.lx, sin: -f.lz,
    };
  });
}

const WGSL_GEN_STRUCT = /* wgsl */`
struct Gen {
  nearOrigin: vec2f, nearSize: f32, farSize: f32,
  farOrigin: vec2f, lakeCount: f32, idwCount: f32,
  center: vec2f, trackLen: f32, sampleCount: f32,
  env: array<vec4f, 8>,
  extra: vec4f,                // trend stride, field size, hedge strength, tree line
  fieldRadius: f32, nearRes: f32, pit: vec2f,
  mapOffset: vec2f, mapSize: vec2f,
  spacing: f32, fade: f32, datum: f32,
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

// The terrain and everything planted on it need the same height, including
// on steep slopes. Gather the four texels together but keep full-precision
// weights. Aim at their intersection to avoid rounding onto another quad.
function heightSampling(samplerName) {
  return gpu.features.has('float32-filterable') ? /* wgsl */`
fn loadH(t: texture_2d<f32>, uv: vec2f, res: f32) -> f32 {
  let q = uv * res - 0.5; let f = fract(q);
  let v = textureGather(0, t, ${samplerName}, (floor(q) + 1.0) / res);
  return mix(mix(v.w, v.z, f.x), mix(v.x, v.y, f.x), f.y);
}` : /* wgsl */`
${WGSL_TEX_BIL}
fn loadH(t: texture_2d<f32>, uv: vec2f, res: f32) -> f32 { return texBil(t, uv * res).r; }`;
}

const LAKE_WARP = [500, 900, 1100, 1200];   // the outline's largest octave: amplitude and scale (m); its bend: amplitude, scale
const WGSL_GEN = /* wgsl */`
${WGSL_COMMON}
${WGSL_GEN_STRUCT}
${WGSL_TEX_BIL}
${bindings({ gen: uniform('Gen'), lakePts: read('array<vec4f>'), idwPts: read('array<vec4f>') })}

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
// Signed distance is negative in water. Warp the shore at three scales except along the road (Mandelbrot 1967,
// Håkanson 1981). The 0.5–1.5 km bays raise measured shoreline development L/(2√(πA)) from 1.07 to about 2,
// typical of dammed Alpine lakes (Hutchinson 1957).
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
// Vary the underwater slope from 0.03 to 0.15 (Håkanson 1981) until the basin reaches 46 m depth.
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
// Blend the hills across the unused perimeter, clear of the complete drivable
// mesh on each survey. Separate axis weights avoid a crease at the corners.
const SURVEY_FADE = 420;   // m
function surveyCode(h) {
  const defaultForest = 'fn surveyForest(p: vec2f, base: f32) -> f32 { return base; }';
  if (!h) return defaultForest + 'fn surveyMask(p: vec2f) -> f32 { return 0.0; } fn surveyLand(p: vec2f, base: f32) -> f32 { return base; }';
  // heights: metres as f32 bits, then the woodland mask, one bit a cell
  return /* wgsl */`
@group(0) @binding(3) var<storage, read> heights: array<u32>;
fn surveyUv(p: vec2f) -> vec2f { return (vec2f(p.x, -p.y) + gen.mapOffset) / gen.spacing; }
${h.forestBytes ? `fn canopy(q: vec2u) -> f32 {
  let i = q.y * u32(gen.mapSize.x) + q.x;
  return f32((heights[u32(gen.mapSize.x * gen.mapSize.y) + (i >> 5u)] >> (i & 31u)) & 1u);
}
fn surveyForest(p: vec2f, base: f32) -> f32 {
  let uv = surveyUv(p);
  let last = gen.mapSize - 1.0;
  if (any(uv < vec2f(-0.5)) || any(uv >= last + 0.5)) { return base; }
  // Warp inside a fraction of one survey cell and interpolate occupancy.
  // No blending with the generated forest outside the survey.
  let drift = vec2f(nz(p / 9.0), nz(p / 9.0 + vec2f(26.1, 3.7))) - 0.5;
  let q = clamp(uv + drift * 0.5, vec2f(0.0), last - 0.001);
  let i = vec2u(q); let f = fract(q);
  return mix(mix(canopy(i), canopy(i + vec2u(1, 0)), f.x),
             mix(canopy(i + vec2u(0, 1)), canopy(i + vec2u(1, 1)), f.x), f.y);
}` : defaultForest}
fn surveyMask(p: vec2f) -> f32 {
  let uv = surveyUv(p);
  let edge = min(uv, gen.mapSize - 1.0 - uv);
  let t = clamp(edge / gen.fade, vec2f(0.0), vec2f(1.0));
  let weight = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
  return weight.x * weight.y;
}
fn surveyLand(p: vec2f, base: f32) -> f32 {
  let uv = surveyUv(p);
  let last = gen.mapSize - 1.0;
  let q = clamp(uv, vec2f(0.0), last - 0.001);
  let ij = vec2u(q); let f = fract(q); let width = u32(gen.mapSize.x); let i = ij.y * width + ij.x;
  let a = mix(bitcast<f32>(heights[i]), bitcast<f32>(heights[i+1u]), f.x);
  let b = mix(bitcast<f32>(heights[i + width]), bitcast<f32>(heights[i + width + 1u]), f.x);
  return mix(base, mix(a,b,f.y) - gen.datum, surveyMask(p));
}`;
}
const genCode = env => WGSL_GEN + (env.kind === 'country' ? LAND_COUNTRY : LAND_ALPINE) + surveyCode(env.heightfield);

// land model at the erosion resolution: r = height, g = how much erosion may change it (0 inside LiDAR surveys)
const BASE_FS = (G) => /* wgsl */`
${G}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let p = gen.farOrigin + in.uv * gen.farSize;
  return vec4f(surveyLand(p, landHeight(p)), landMask(p) * (1.0 - surveyMask(p)), 0.0, 1.0);
}`;

// High-flow erosion cells at the shore seed overlapping fans. Drainage sets area (Bull 1964). Each surface has
// a 1% plain and a 15–25° front (Gilbert 1885, Nemec 1990). Return -1e9 where buried.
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

// A sparse track field. The winner stores the sample index and its exact segment
// parameter. Resolve the wall, bank, height and varying widths once per terrain
// texel instead of writing two RGBA32 targets for every overlapping segment.
const WGSL_TRACK = /* wgsl */`
struct Samp { a: vec4f, b: vec4f }   // x,z,height,slope; half-width, walls, centre shift
@group(1) @binding(0) var<storage, read> samples: array<Samp>;
fn nextSample(i: u32, n: u32) -> u32 { return select(i + 2u, 0u, i + 2u >= n); }`;

const WGSL_STATION = /* wgsl */`
fn station(f: vec2f) -> f32 {
  let s = f.x + f.y * min(2.0, gen.sampleCount - f.x);
  return select(s * (gen.trackLen / gen.sampleCount), 0.0, s >= gen.sampleCount);
}`;

const FIELD_WGSL = G => /* wgsl */`
${G}
${WGSL_TRACK}
struct VOut { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) seg: u32 }
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  let n = u32(gen.sampleCount);
  let i = ii * 2u; let j = nextSample(i, n);
  let a = samples[i].a.xy; let b = samples[j].a.xy;
  let u = normalize(b - a); let v = vec2f(u.y, -u.x);
  // Beyond either end a neighbour is closer except in the joint's wedge.
  // Its projection is at most R sin(turn), or R at a right angle and beyond.
  let end = (vi & 1u) != 0u;
  let prev = select(i - 2u, (n - 1u) & ~1u, i == 0u);
  let k = select(prev, nextSample(j, n), end);
  let vertex = select(a, b, end);
  let dir = select(-1.0, 1.0, end);
  let next = normalize(samples[k].a.xy - vertex) * dir;
  let pad = 0.05 + gen.fieldRadius * select(1.0, abs(dot(v, next)), dot(u, next) > 0.0);
  let w = vertex + u * dir * pad + v * select(-gen.fieldRadius, gen.fieldRadius, vi >= 2u);
  let uv = (w - gen.nearOrigin) / gen.nearSize;
  return VOut(vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.5, 1.0), i);
}
struct FOut { @location(0) field: vec2f, @builtin(frag_depth) depth: f32 }
@fragment fn fs(in: VOut) -> FOut {
  // Identical world point for every candidate, including at a shared endpoint.
  let p = gen.nearOrigin + in.pos.xy * (gen.nearSize / gen.nearRes);
  let a = samples[in.seg].a.xy; let b = samples[nextSample(in.seg, u32(gen.sampleCount))].a.xy;
  let e = b - a;
  let t = clamp(dot(p - a, e) / max(dot(e, e), 1e-8), 0.0, 1.0);
  let rel = p - mix(a, b, t);
  return FOut(vec2f(f32(in.seg), t), dot(rel, rel) / (gen.fieldRadius * gen.fieldRadius));
}`;

// Final near height: base land, lake, then cut-and-fill earthworks conformed to the circuit.
// Level building site: an axis-aligned box.

// E: { shelf: flat metres behind the barrier, lift: [start, end] of the band where the terrain ducks under the corridor }
const NEAR_FS = (G, lake, infoClamp, E) => /* wgsl */`
${G}
${WGSL_TRACK}
${WGSL_STATION}
@group(1) @binding(1) var field: texture_2d<f32>;
@group(1) @binding(2) var idwTex: texture_2d<f32>;
@group(1) @binding(3) var eroMap: texture_2d<f32>;
@group(1) @binding(4) var pads: texture_2d<f32>;            // height, metres outside (grounds.js)
${E.surveyed ? '@group(1) @binding(5) var corridorHeight: texture_2d<f32>;' : ''}
${WGSL_ERODED}
${WGSL_LAKE_DELTA}
struct NOut { @location(0) height: vec4f, @location(1) info: vec4f }
@fragment fn fs_main(in: FsOut) -> NOut {
  let p = gen.nearOrigin + in.uv * gen.nearSize;
  let pix = vec2i(in.pos.xy);
  let f = textureLoad(field, pix, 0).xy;
  let has = f.x >= 0.0;
  var d = 1e4; var hw = 0.0; var wall = 0.0; var plane = vec2f(0.0);
  if (has) {
    let i = u32(f.x); let a = samples[i]; let b = samples[nextSample(i, u32(gen.sampleCount))];
    let point = mix(a.a, b.a, f.y); let widths = mix(a.b, b.b, f.y);
    let e = b.a.xy - a.a.xy;
    let rel = gen.nearOrigin + in.pos.xy * (gen.nearSize / f32(textureDimensions(field).x)) - point.xy;
    let left = dot(rel, vec2f(e.y, -e.x)) >= 0.0;
    d = select(-length(rel), length(rel), left);
    hw = widths.x + select(-widths.w, widths.w, left);
    wall = select(widths.z, widths.y, left);
    plane = point.zw;
  }
  let dist = abs(d);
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
  // the ground under the stands and paddocks at their level, graded into the slope around it at one in two or so; the
  // land at another road's barriers stays as it is
  let pad = textureLoad(pads, pix, 0).rg;
  if (pad.y < 50.0) {
    base = mix(base, pad.x, (1.0 - smoothstep(0.0, clamp(2.6 * abs(pad.x - base), 6.0, 48.0), pad.y)) * select(1.0, smoothstep(0.4, 5.0, beyond), has));
  }

  var h = base; var lift = 0.0;
  if (has) {
    ${E.surveyed ? `let roadY = textureLoad(corridorHeight, pix, 0).r;
    if (roadY < 1e5) {
      // Preserve the measured kerb and runoff. Let the underlying land rejoin at the outer shelf.
      lift = 1.0-smoothstep(0.5,2.8,beyond);
      h = min(base,roadY-0.35);
    }` : `
    let ty = plane.x + plane.y * clamp(d, -(hw + 3.0), hw + 3.0);   // road plane continued sideways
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
  ${E.surveyed ? `let s = station(f); let pitS = s-select(0.0,gen.trackLen,s>gen.trackLen*.5);
  if (has && d<0.0 && pitS>=gen.pit.x && pitS<=gen.pit.y
      && beyond>=0.0 && beyond<=17.2) { cover=2.0; }` : ''}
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

const NORMAL_FS = (G) => /* wgsl */`
${G}
${WGSL_HEIGHT_NC}
@group(1) @binding(0) var heightTex: texture_2d<f32>;
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let r = heightNC(heightTex, vec2i(in.pos.xy), gen.nearSize / f32(textureDimensions(heightTex).x));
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
  // Clearings follow the relief. Meadows favour easy slopes, trees
  // the lower flanks, with stands thinning again toward exposed ridges.
  let pasture = (1.0 - smoothstep(0.03, 0.11, slope)) * (1.0 - smoothstep(150.0, 550.0, h));
  var d = smoothstep(0.32, 0.53, patches + 0.034 - pasture * 0.13 - e.b * 0.9) * alt * steep;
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
//   (terrain rising above the local tangent plane, 20 m .. 1.8 km), a = residual snow cover.
const FAR_MAT_FS = (G, snowLine) => /* wgsl */`
${G}
${bindings({ heightTex: tex2d, eroMap: tex2d, pyr: tex2d, lin: 'sampler' }, 0, 1)}
fn hLoad(q: vec2i, m: vec2i) -> f32 { return textureLoad(heightTex, clamp(q, vec2i(0), m), 0).r; }
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let m = vec2i(textureDimensions(heightTex)) - 1;
  let texel = gen.farSize / f32(m.x + 1);
  let pix = vec2i(in.pos.xy);
  let hc = hLoad(pix, m);
  let g = vec2f(hLoad(pix + vec2i(1, 0), m) - hLoad(pix - vec2i(1, 0), m), hLoad(pix + vec2i(0, 1), m) - hLoad(pix - vec2i(0, 1), m)) / (2.0 * texel);
  var occ = 0.0; var supply = 0.0;
  for (var k = 0; k < 12; k++) {
    let a = (f32(k) + 0.25) / 12.0 * TAU;
    let d = vec2f(cos(a), sin(a));
    let gd = dot(g, d);
    var mt = 0.0; var t = 20.0; var rise = 0.0;
    for (var s = 0; s < 9; s++) {
      var h = 0.0;
      if (t < 90.0) { h = texBil(heightTex, in.pos.xy + d * (t / texel)).r; }
      else { h = textureSampleLevel(pyr, lin, in.uv + d * (t / gen.farSize), max(log2(t / 92.0), 0.0)).r; }
      let slope = (h - hc) / t;
      mt = max(mt, slope - gd);
      // Count steep catchments over the first three rings, 20, 35 and 61 m.
      if (s < 3) { rise = max(rise, slope); }
      t *= 1.75;
    }
    occ += mt * mt / (1.0 + mt * mt);
    supply += sat(rise - 0.85);
  }
  let p = gen.farOrigin + in.uv * gen.farSize;
  let e = texBil(eroMap, in.uv * vec2f(textureDimensions(eroMap))) * (1.0 - surveyMask(p));
  let sky = 1.0 - occ / 12.0;
  ${snowLine == null ? 'let snow = 0.0;' : `// SnowSlide's exponential holding depth normal to the slope, converted to vertical
  // metres (Bernhardt & Schulz 2010). Estimate deposition from upslope area, melt on
  // south faces and cover via a tanh depletion curve (Helbig et al. 2021).
  let n = normalize(vec3f(-g.x, 1.0, -g.y));
  let height = hc - ${snowLine.toFixed(2)};
  let limit = 22.0 * exp(-3.78 * acos(n.y)) / max(0.23, n.y);
  let winter = clamp(1.28 + 0.0018 * height, 0.0, 2.6) + supply * 0.55;
  let melt = (0.37 + 1.13 * exp(-0.0025 * height)) * (1.0 + 0.27 * n.z + 0.58 * (sky - 0.85));
  let snow = tanh(max(0.0, min(winter, limit) - melt) * n.y / 0.33);`}
  return vec4f(e.g, e.b * e.a, sky, snow);
}`;

// ellipse: radius (m) around the terrain centre inside which trees are planted (env.trees.ellipse; 0: none)
const FOREST_FS = (G, nRanges, fields, lake, ellipse) => /* wgsl */`
${G}
${fields ? WGSL_FIELDS : ''}
struct Ranges { r: array<vec4f, ${nRanges}> }   // xy = s range that favours (z > 0) or clears (z < 0) forest, w = lateral reach
${bindings({ heightTex: tex2d, normalTex: tex2d, infoTex: tex2d }, 0, 1)}
${WGSL_STATION}
@group(1) @binding(3) var field: texture_2d<f32>;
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
  let hit = textureLoad(field, pix, 0).xy;
  // Warp forest edges at 90, 23 and 11 m. Fade density across the 20–60 m edge zone (Harper et al. 2005).
  // trees.js samples this probability to place isolated clumps.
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
` : ''}  if (hit.x >= 0.0) {
    let s = station(hit);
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

// The GPU consumes the track as packed records. Interleave straight into
// the mapped allocation, including the one-in-ten height samples.
function trackBuffer(name, n, columns, step = 1) {
  return storageBuffer(name, Math.ceil(n / step) * columns.length * 4, dest => {
    const out = new Float32Array(dest);
    let k = 0;
    for (let i = 0; i < n; i += step) for (let j = 0; j < columns.length; j++) out[k++] = columns[j] ? columns[j][i] : 1;
  });
}

// No land: what the renderer's bindings need while no circuit is loaded (the title and the garage). It is a few pixels, made once.
let none = null;
function noTerrain() {
  configureTerrain({ terrain: { center: [0, 0], farSize: 1024, farRes: 8, nearSize: 512, nearRes: 8, forestRes: 8, leafSize: 64, levels: 1 } });
  if (none) return none;
  const RT = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING, tex = (name, format) => texture(name, format, 8, 8, { usage: RT }), n = 64;
  return none = { heightFar: tex('no-far', 'r32float'), heightNear: tex('no-near', 'r32float'), nearInfo: tex('no-info', 'rgba16float'), paving: tex('no-paving', 'rg8unorm'), normalFar: tex('no-normal-far', 'rgba8unorm'),
    normalNear: tex('no-normal', 'rgba8unorm'), forest: tex('no-forest', 'r8unorm'), farMat: tex('no-mat', 'rgba8unorm'), farPyr: tex('no-pyramid', 'r16float'), surveyed: false,
    cpu: { farH: new Float32Array(n), nearH: new Float32Array(n), infoRaw: new Uint16Array(n * 4), paving: null, pavingRes: 0, origin: TERRAIN.nearOrigin, size: TERRAIN.nearSize, forest: new Uint8Array(n), forestFar: new Uint8Array(n) } };
}

// Bake the land model selected by the circuit. Call configureTerrain(track.def.env) first.
async function generateTerrain(track) {
  const d = gpu.device;
  const T = TERRAIN, env = track.def.env, country = env.kind === 'country';
  const RT = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC;
  for (const site of resolveSites(track, env)) reserveSite(site);
  const grounds = await inPieces(layGrounds(track, T));
  const G = genCode(env);

  // ---- constant data
  const lake = lakePolygon(track, env.lake);
  const lakeData = new Float32Array(Math.max(lake.length, 1) * 4);
  lake.forEach((p, i) => lakeData.set(p, i * 4));
  const idwBuf = trackBuffer('idw', track.n, [track.px, track.pz, track.py, null], 10);     // unit weight
  const sampBuf = trackBuffer('track-samples', track.n, [track.px, track.pz, track.py, track.slope, track.hw, ...track.wall, track.edgeShift]);
  const fieldRadius = Math.max(country ? 300 : 232, ...env.forest.map(r => r[3] || 0));
  const genData = new Float32Array(60);
  genData.set([T.nearOrigin[0], T.nearOrigin[1], T.nearSize, T.farSize, T.farOrigin[0], T.farOrigin[1], env.lake ? lake.length : 0, Math.ceil(track.n / 10),
    T.center[0], T.center[1], track.length, track.n]);
  (env.envelope || []).forEach((e, i) => genData.set([e[0], e[1], e[2], 0], 12 + i * 4));
  if (country) genData.set([8, env.fields.size, env.fields.hedge, 0], 44);
  genData[47] = env.treeLine;
  genData.set([fieldRadius, T.nearRes, ...(track.def.venue?.pits?.lane ?? [1, 0])], 48);
  const map = env.heightfield;
  if (map) {
    // Preserve the precision of the survey's original shader constants.
    const { offset, x0, y0, nx, ny, spacing } = map;
    genData.set([(offset[0] - x0).toFixed(3), (offset[1] - y0).toFixed(3), nx, ny,
      spacing, (SURVEY_FADE / spacing).toFixed(5), track.datum.toFixed(2)], 52);
  }
  const constants = [uniformBuffer('terrain-gen', genData), storageBuffer('lake', lakeData), idwBuf];
  if (map) {
    const { heights } = track.surveyRoad, forest = map.forestBytes || [];
    constants.push(storageBuffer('survey-heights-and-forest', heights.byteLength + forest.length, dest => {
      new Float32Array(dest).set(heights);
      new Uint8Array(dest, heights.byteLength).set(forest);
    }));
  }
  // Forest bias and reach are supplied in blocks of eight track ranges.
  const ranges = new Float32Array(Math.max(1, Math.ceil(env.forest.length / 8)) * 8 * 4);
  env.forest.forEach(([a, b, bias, reach], i) => ranges.set([track.wrapS(track.sOf(a)), track.wrapS(track.sOf(b)), bias, reach], i * 4));
  const rbuf = uniformBuffer('forest-ranges', ranges);
  await breathe();

  const { nearRes: nr, farRes: fr } = T, pyrRes = fr >> 1;
  const target = (name, format, res, mips = 1) => texture(name, format, res, res, { mips });
  const rgba = (name, res) => target(name, 'rgba8unorm', res, mipCount(res, res));
  const base = target('ero-base', 'rg32float', EROSION[country ? 'country' : 'alpine'].res);
  const heightFar = target('heightFar', 'r32float', fr), heightNear = target('heightNear', 'r32float', nr);
  const nearInfo = texture('nearInfo', 'rgba16float', nr, nr, { usage: RT | GPUTextureUsage.COPY_DST });
  const idwTex = target('idw', 'r32float', 512), field = target('track-field', 'rg32float', nr);
  const fieldDepth = texture('fieldDepth', 'depth32float', nr, nr, { usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const normalFar = rgba('normalFar', fr), normalNear = rgba('normalNear', nr), farMat = rgba('farMat', fr);
  const forest = target('forest', 'r8unorm', T.forestRes);
  const farPyr = target('far-pyramid', 'r16float', pyrRes, Math.max(1, Math.floor(Math.log2(pyrRes)) - 2));
  await breathe();
  const paving = dataTexture('paving', 'rg8unorm', grounds.pavingRes, grounds.pavingRes, grounds.paving, 2);

  // Each fullscreen bake owns its output format, view and mip chain. Group
  // zero selects from the world constants, group one reads previous passes.
  const bake = async (name, code, ...targets) => {
    const label = 'terrain-' + name;
    const pipe = await fullscreenPipeline(label, code, targets.map(({ format }) => ({ format })));
    const world = entryBindGroup(pipe, constants, label), views = targets.map(t => layerView(t));
    return (enc, ...sources) => {
      const groups = sources.length ? [world, entryBindGroup(pipe, sources, label, 1)] : [world];
      drawFullscreen(enc, pipe, views, groups, label);
      for (const t of targets) if (t.mipLevelCount > 1) downsampleMips(enc, t, pMip);
    };
  };

  // ---- pipelines
  const fieldModule = shader('track-field', FIELD_WGSL(G)), lakeOn = !!env.lake;
  const earthworks = { surveyed: !!track.surveyRoad, shelf: env.shelf ?? 5, lift: env.liftBand ?? [1.4, 3.0] };
  const [pFarMat, pPyrDown, pBase, pFarNormal, pFar, pIdw, pField, pNear, pNormal, pForest, pMip] = await Promise.all([
    bake('far-mat', FAR_MAT_FS(G, country ? null : env.snowLine), farMat),
    fullscreenPipeline('far-down', PYR_DOWN_FS, [{ format: farPyr.format }]),
    bake('base', BASE_FS(G), base),
    bake('far-normal', FAR_NORMAL_FS(G, country), normalFar),
    bake('far', FAR_FS(G, lakeOn), heightFar),
    bake('idw', IDW_FS(G), idwTex),
    renderPipeline({
      label: 'track-field',
      layout: 'auto',
      vertex: { module: fieldModule, entryPoint: 'vs' },
      fragment: { module: fieldModule, entryPoint: 'fs', targets: [{ format: 'rg32float' }] },
      primitive: { topology: 'triangle-strip' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    }),
    bake('near', NEAR_FS(G, lakeOn, T.infoClamp, earthworks), heightNear, nearInfo),
    bake('normal', NORMAL_FS(G), normalNear),
    bake('forest', FOREST_FS(G, ranges.length / 4, !!env.fields, lakeOn, country ? 0 : (env.trees?.ellipse || 0)), forest),
    fullscreenPipeline('terrain-mip', WGSL_DOWN_COLOR, [{ format: normalFar.format }]),
  ]);

  const submit = fn => { const enc = d.createCommandEncoder(); fn(enc); d.queue.submit([enc.finish()]); };
  submit(pBase);
  const eroMap = await erode(base, T.farSize, env.kind);
  base.destroy();

  // Let the GPU build the far map and track field while the CPU samples
  // the survey footprint for the near map.
  submit(enc => {
    pFar(enc, eroMap);
    pIdw(enc);
    const pass = enc.beginRenderPass({
      colorAttachments: [{ view: field.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [-1, 0, 0, 0] }],
      depthStencilAttachment: { view: fieldDepth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' },
    });
    pass.setPipeline(pField);
    pass.setBindGroup(0, entryBindGroup(pField, constants, 'track-field'));
    pass.setBindGroup(1, bindGroup(pField, 1, [sampBuf]));
    pass.draw(4, Math.ceil(track.n / 2));
    pass.end();
  });
  fieldDepth.destroy();
  const pads = dataTexture('pads', 'rg32float', nr, nr, grounds.pads, 8);
  let road;
  if (track.surveyRoad) {
    const heights = await inPieces(track.surveyRoad.terrainFootprint(T.nearOrigin, T.nearSize, nr));
    road = dataTexture('road-footprint', 'r32float', nr, nr, heights, 4);
  }
  submit(enc => pNear(enc, sampBuf, field, idwTex, eroMap, pads, road));
  pads.destroy(); road?.destroy(); idwTex.destroy(); sampBuf.destroy();

  submit(enc => {
    pFarNormal(enc, heightFar, eroMap);
    pNormal(enc, heightNear);
    // The far material pass reads a pyramid of heights, then the forest
    // pass reads the base normals at both scales.
    let src = heightFar.createView();
    for (let m = 0; m < farPyr.mipLevelCount; m++) {
      const dst = layerView(farPyr, 0, m);
      drawFullscreen(enc, pPyrDown, [dst], [bindGroup(pPyrDown, 0, [src])], 'far-down');
      src = dst;
    }
    pFarMat(enc, heightFar, eroMap, farPyr, sampler('linear'));
    pForest(enc, heightNear, layerView(normalNear), nearInfo, field, rbuf, layerView(normalFar));
  });
  for (const resource of [eroMap, field, rbuf, ...constants]) resource.destroy();

  // ---- CPU copies for placement, culling bounds and height queries
  const [farH, nearH, infoRaw, forestRaw, farNrm] = await Promise.all([
    readTexture(heightFar, 4, Float32Array), readTexture(heightNear, 4, Float32Array),
    readTexture(nearInfo, 8, Uint16Array), readTexture(forest, 1, Uint8Array), readTexture(normalFar, 4, Uint8Array),
  ]);
  await breathe();
  if (track.surveyRoad) await inPieces(markBanks(track.surveyRoad, T, nearH, infoRaw, nearInfo));
  // forest density over the whole far map (alpha of the far normals), for placement beyond the near map
  const forestFar = new Uint8Array(T.farRes * T.farRes);
  for (let i = 0; i < forestFar.length; i++) forestFar[i] = farNrm[i * 4 + 3];
  return { heightFar, heightNear, nearInfo, paving, normalFar, normalNear, forest, farMat, farPyr, surveyed: !!track.surveyRoad, cpu: { farH, nearH, infoRaw, paving: grounds.paving, pavingRes: grounds.pavingRes, origin: T.nearOrigin, size: T.nearSize, forest: forestRaw, forestFar } };
}

// The terrain stays below the survey. In the meadow, negative lift marks
// an overlying mesh and raises the roots to it. Positive lift under the
// road still clips the terrain. Only upload the changed survey strips.
function* markBanks(road, T, heights, info, texture) {
  const R = T.nearRes, step = T.nearSize / R, [x0, z0] = T.nearOrigin;
  const start = toHalf(5), g = {};
  let patch = new Uint16Array(0);
  for (const [left, right, top, bottom] of road.surfaceTiles(T.nearOrigin, step, R)) {
    let lo = right, hi = left;
    for (let j = top; j < bottom; j++) for (let i = left; i < right; i++) {
      const k = j * R + i, beyond = info[4 * k + 1];
      if (beyond <= start || beyond >= 0x8000) continue;        // positive half floats in bit order
      if (!road.road(x0 + (i + 0.5) * step, z0 + (j + 0.5) * step, g) || g.material < 2) continue;
      info[4 * k + 2] = toHalf(Math.min(heights[k] - g.y, -0.001));
      lo = Math.min(lo, i); hi = Math.max(hi, i + 1);
    }
    if (lo < hi) {
      // Pack rows tightly so the browser need not copy the gaps between them.
      const words = 4 * (hi - lo), n = words * (bottom - top);
      if (patch.length < n) patch = new Uint16Array(n * 2);
      for (let j = top; j < bottom; j++) {
        const a = 4 * (j * R + lo);
        patch.set(info.subarray(a, a + words), (j - top) * words);
      }
      gpu.device.queue.writeTexture({ texture, origin: [lo, top] }, patch.subarray(0, n),
        { bytesPerRow: words * 2 }, [hi - lo, bottom - top]);
    }
    yield;
  }
}

// ---- CPU-side sampling --------------------------------------------------------------------------
class TerrainSampler {
  constructor(cpu) {
    this.cpu = cpu;
    const r = cpu.infoRaw;
    if (r instanceof Uint16Array && typeof Float16Array !== 'undefined') this.half = new Float16Array(r.buffer, r.byteOffset, r.length);
    const T = TERRAIN;
    this.nearScale = T.nearRes / T.nearSize;
    this.farScale = T.farRes / T.farSize;
  }
  _bil(arr, res, fx, fy) {
    fx = clamp(fx - 0.5, 0, res - 1); fy = clamp(fy - 0.5, 0, res - 1);
    const x = Math.min(fx | 0, res - 2), y = Math.min(fy | 0, res - 2);
    const u = fx - x, v = fy - y, i = y * res + x;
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
    const i = (py * T.nearRes + px) * 4, r = this.half || this.cpu.infoRaw;
    if (this.half) { o.edge = r[i]; o.beyond = r[i + 1]; o.lift = Math.max(0, r[i + 2]); o.hard = r[i + 3]; }
    else { o.edge = fromHalf(r[i]); o.beyond = fromHalf(r[i + 1]); o.lift = Math.max(0, fromHalf(r[i + 2])); o.hard = fromHalf(r[i + 3]); }
    return o;
  }
  // share of the ground that is paved at a world position (grounds.js), 0 .. 1; kind: 0 asphalt, 1 slabs
  paved(x, z, kind = false) {
    const T = TERRAIN, R = this.cpu.pavingRes;
    const px = Math.floor((x - T.nearOrigin[0]) / T.nearSize * R), py = Math.floor((z - T.nearOrigin[1]) / T.nearSize * R);
    if (px < 0 || py < 0 || px >= R || py >= R) return 0;
    return this.cpu.paving[(py * R + px) * 2 + (kind ? 1 : 0)] / 255;
  }
  // Same bilinear footprint as the shader. Roots, undergrowth and
  // audio reflections follow the painted boundary between texel centres.
  forest(x, z) {
    const T = TERRAIN, r = T.forestRes;
    const u = (x - T.nearOrigin[0]) / T.nearSize, v = (z - T.nearOrigin[1]) / T.nearSize;
    if (u >= 0 && v >= 0 && u < 1 && v < 1) return this._bil(this.cpu.forest, r, u*r, v*r) / 255;
    const fx = (x - T.farOrigin[0]) * this.farScale, fz = (z - T.farOrigin[1]) * this.farScale;
    if (!this.cpu.forestFar || fx < 0 || fz < 0 || fx >= T.farRes || fz >= T.farRes) return 0;
    return this._bil(this.cpu.forestFar, T.farRes, fx, fz) / 255;
  }
  normal(x, z, out = [0, 1, 0]) {
    const e = 1.5;
    const hl = this.height(x - e, z), hr = this.height(x + e, z), hd = this.height(x, z - e), hu = this.height(x, z + e);
    const nx = hl - hr, ny = 2 * e, nzv = hd - hu, l = Math.hypot(nx, ny, nzv);
    out[0] = nx / l; out[1] = ny / l; out[2] = nzv / l;
    return out;
  }
}

export { TERRAIN, SURVEY_FADE, configureTerrain, WGSL_FIELDS, heightSampling, generateTerrain, noTerrain, TerrainSampler, reserveSite, addKeepOut, blocked };
