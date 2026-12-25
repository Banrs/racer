// The surfaces the world is made of, painted by the GPU at load (textures.js): asphalt, concrete, rock, turf, gravel, bark,
// leaf litter, snow, soil, galvanised steel and planks. Each is built of the things it consists of, stones, blades, leaves,
// crumbs, facets, strewn at their real size over a tile that repeats without a seam. A material says what colour each
// place has, how high it stands and how rough it is; its slopes and the shade in its hollows follow from the heights.

// WGSL: noise and strewn things on a lattice that wraps at an integer period per axis, so that a tile meets itself.
const WGSL_PERIODIC = /* wgsl */`
fn pwrap(i: vec2f, per: vec2f) -> vec2f { return i - per * floor(i / per); }
fn ph2(i: vec2f, per: vec2f) -> vec2f { return hash22(pwrap(i, per) + vec2f(11.3, 47.7)); }
fn pgrad(i: vec2f, per: vec2f) -> vec2f { let a = ph2(i, per).x * TAU; return vec2f(cos(a), sin(a)); }
// gradient noise, ~[-1, 1]
fn pnoise2(p: vec2f, per: vec2f) -> f32 {
  let i = floor(p); let f = fract(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let a = dot(pgrad(i, per), f);
  let b = dot(pgrad(i + vec2f(1.0, 0.0), per), f - vec2f(1.0, 0.0));
  let c = dot(pgrad(i + vec2f(0.0, 1.0), per), f - vec2f(0.0, 1.0));
  let d = dot(pgrad(i + vec2f(1.0, 1.0), per), f - vec2f(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y) * 1.42;
}
fn pnoise(p: vec2f, per: f32) -> f32 { return pnoise2(p, vec2f(per)); }
fn pfbm2(p: vec2f, per: vec2f, oct: i32, gain: f32) -> f32 {
  var s = 0.0; var a = 0.5; var f = 1.0; var n = 0.0;
  for (var i = 0; i < oct; i++) { s += a * pnoise2(p * f + vec2f(f32(i) * 13.0), per * f); n += a; a *= gain; f *= 2.0; }
  return s / n;
}
fn pfbm(p: vec2f, per: f32, oct: i32, gain: f32) -> f32 { return pfbm2(p, vec2f(per), oct, gain); }
fn pridged(p: vec2f, per: f32, oct: i32) -> f32 {
  var s = 0.0; var a = 0.5; var f = 1.0; var n = 0.0; var w = 1.0;
  for (var i = 0; i < oct; i++) {
    var r = 1.0 - abs(pnoise(p * f + vec2f(f32(i) * 7.0), per * f)); r = r * r * w; w = sat(r * 2.0);
    s += a * r; n += a; a *= 0.5; f *= 2.0;
  }
  return s / n;
}
// distance to the nearest point of a jittered lattice
fn pworley(p: vec2f, per: f32) -> f32 {
  let i = floor(p); let f = fract(p);
  var near = 8.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let g = vec2f(f32(x), f32(y));
    near = min(near, length(g + ph2(i + g, vec2f(per)) - f));
  } }
  return near;
}`;

// In the order of the texture layers. paint: its function below. What it paints is graded to these: the mean albedo (linear)
// and roughness the lighting works with, and the mean and deviation of the height (0 .. 1) the shaders blend, wet and wear
// by. metres: the size of the tile. depth: metres from its lowest point to its highest, as the eye and the sun find them.
const SURFACES = [
  { key: 'ASPHALT', paint: 'mAsphalt', metres: 1, depth: 0.004, albedo: [0.0780, 0.0788, 0.0740], rough: 0.74, height: [0.62, 0.20] },
  { key: 'CONCRETE', paint: 'mConcrete', metres: 2.5, depth: 0.0035, albedo: [0.366, 0.363, 0.340], rough: 0.84, height: [0.59, 0.10] },
  { key: 'ROCK', paint: 'mRock', metres: 4, depth: 0.37, albedo: [0.238, 0.226, 0.198], rough: 0.86, height: [0.60, 0.17] },
  { key: 'GRASS', paint: 'mTurf', metres: 1.1, depth: 0.03, albedo: [0.065, 0.092, 0.047], rough: 0.86, height: [0.46, 0.21] },
  { key: 'GRAVEL', paint: 'mGravel', metres: 2, depth: 0.022, albedo: [0.369, 0.355, 0.311], rough: 0.90, height: [0.47, 0.20] },
  { key: 'BARK', paint: 'mBark', metres: 1, depth: 0.014, albedo: [0.105, 0.084, 0.065], rough: 0.90, height: [0.60, 0.22] },
  { key: 'FOREST_FLOOR', paint: 'mLitter', metres: 1.8, depth: 0.02, albedo: [0.103, 0.071, 0.038], rough: 0.88, height: [0.52, 0.18] },
  { key: 'SNOW', paint: 'mSnow', metres: 2, depth: 0.026, albedo: [0.842, 0.874, 0.910], rough: 0.62, height: [0.48, 0.07] },
  { key: 'DIRT', paint: 'mSoil', metres: 2, depth: 0.028, albedo: [0.147, 0.125, 0.092], rough: 0.90, height: [0.36, 0.16] },
  { key: 'GALV', paint: 'mSteel', metres: 1.3, depth: 0.0004, albedo: [0.449, 0.471, 0.477], rough: 0.60, height: [0.52, 0.02] },
  { key: 'WOOD', paint: 'mPlanks', metres: 1.6, depth: 0.014, albedo: [0.207, 0.130, 0.068], rough: 0.78, height: [0.63, 0.12] },
  // (eight strips of upright blades, one over the other: colour, and how much of the texel they cover in place of the height)
  { key: 'BLADES', paint: 'mBlades', metres: 1, depth: 0, albedo: [0.066, 0.092, 0.048], rough: 0.8, height: [0, 0] },
];

const WGSL_SURFACES = /* wgsl */`
// c: albedo, z: height (m), r: roughness. (Their means are set afterwards: only what differs from place to place counts.)
struct M { c: vec3f, z: f32, r: f32 }
fn turn(p: vec2f, a: f32) -> vec2f { let c = cos(a); let s = sin(a); return vec2f(c * p.x + s * p.y, c * p.y - s * p.x); }
fn rand4(i: vec2f, per: vec2f, seed: f32) -> vec4f { let c = pwrap(i, per) + vec2f(seed, seed * 1.7); return vec4f(hash22(c + vec2f(3.1, 8.3)), hash22(c.yx + vec2f(51.7, 23.9))); }

// Stones strewn one to a cell, share of the cells filled: the highest here. z: its height over the ground in cells
// (0: none), id: a number of its own, rim: 0 at its edge .. 1. crag: 0 rolled round .. 1 broken.
struct Stone { z: f32, id: f32, rim: f32 }
fn stones(p: vec2f, per: f32, seed: f32, share: f32, crag: f32) -> Stone {
  let i = floor(p); let f = fract(p);
  var top = Stone(0.0, 0.0, 0.0);
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let g = vec2f(f32(x), f32(y)); let h = rand4(i + g, vec2f(per), seed); let k = rand4(i + g, vec2f(per), seed + 19.0);
    if (k.x > share) { continue; }
    let size = mix(0.38, 0.68, k.y * k.y);
    let q = turn(f - g - h.xy, h.z * TAU) / (size * vec2f(1.0, mix(0.62, 0.95, h.w)));
    let a = atan2(q.y, q.x);
    // broken faces: the outline of a polygon with sides of unequal length; rolled ones only bulge a little
    let side = TAU / floor(4.0 + 3.0 * k.z); let off = a + 0.35 * sin(a + k.w * TAU);
    let flat_ = cos(off - side * (floor(off / side) + 0.5)) / cos(side * 0.5);
    let d = length(q) * mix(1.0 + 0.07 * sin(3.0 * a + k.w * 9.0), 0.86 * flat_, crag);
    if (d >= 1.0) { continue; }
    let slant = 1.0 + 0.4 * crag * dot(q, vec2f(k.z - 0.5, k.w - 0.5) * 2.0);
    let z = size * mix(sqrt(1.0 - d * d), min(1.0, (1.0 - d) * 2.6) * slant, crag * 0.75) * mix(0.7, 1.0, h.w);
    if (z > top.z) { top = Stone(z, fract(h.x * 7.3 + k.y * 3.7), 1.0 - d); }
  } }
  return top;
}
// Flat faces at all angles, as rock breaks. x: height in cells, y: distance from the nearest edge, z: a number of its own
fn facets(p: vec2f, per: f32, seed: f32) -> vec3f {
  let i = floor(p); let f = fract(p);
  var f1 = 8.0; var f2 = 8.0; var at = vec2f(0.0); var own = vec4f(0.0);
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let g = vec2f(f32(x), f32(y)); let h = rand4(i + g, vec2f(per), seed); let o = f - g - h.xy; let d = dot(o, o);
    if (d < f1) { f2 = f1; f1 = d; at = o; own = h; } else if (d < f2) { f2 = d; }
  } }
  return vec3f(dot(at, own.zw - 0.5) * 1.5 + (own.x - 0.5) * 0.5, sqrt(f2) - sqrt(f1), own.w);
}
struct Lying { uv: vec2f, id: f32, z: f32 }
// Fallen leaves lying about, the topmost here. uv: along the leaf (0 .. 1) and across (-1 .. 1), id: a number of its own,
// z: how high in the heap (0: none). Slim and broad ones, large and small, whole, bitten, or folded so that one half shows.
fn leaves(p: vec2f, per: f32, seed: f32, n: i32, reach: f32) -> Lying {
  let i = floor(p); let f = fract(p);
  var top = Lying(vec2f(0.0), 0.0, 0.0);
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { for (var j = 0; j < n; j++) {
    let g = vec2f(f32(x), f32(y)); let h = rand4(i + g, vec2f(per), seed + f32(j) * 7.0); let k = rand4(i + g, vec2f(per), seed + f32(j) * 7.0 + 31.0);
    if (k.x <= top.z) { continue; }
    var q = turn(f - g - h.xy, h.z * TAU) / (reach * mix(0.34, 1.0, k.y)); let u = q.x + 0.5;
    if (u <= 0.0 || u >= 1.0) { continue; }
    q.y -= (h.w - 0.5) * 0.7 * (u - 0.5) * (u - 0.5);
    var w = mix(0.12, 0.31, k.z * k.z + 0.3 * h.w * (1.0 - k.z)) * pow(sin(PI * pow(u, mix(0.6, 1.25, fract(k.w * 7.0)))), mix(0.65, 1.15, h.w));
    w *= 1.0 - 0.45 * step(0.6, k.w) * smoothstep(0.35, 0.9, sin(u * 13.0 + h.x * 40.0) * sign(q.y));
    let v = q.y / max(w, 1e-4);
    if (abs(v) < 1.0 && (v > -0.12 || fract(k.w * 3.0) < 0.72)) { top = Lying(vec2f(u, v), fract(h.x * 5.1 + k.w), k.x); }
  } } }
  return top;
}
// Rock as it breaks: tilted, slightly domed faces that meet in creases, without a gap. x: height in cells, y: 0 at a
// crease, z: a number of the face's own
fn faces(p: vec2f, per: vec2f, seed: f32) -> vec3f {
  let i = floor(p); let f = fract(p);
  var a = -9.0; var b = -9.0; var id = 0.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let g = vec2f(f32(x), f32(y)); let h = rand4(i + g, per, seed); let o = f - g - 0.15 - 0.7 * h.xy;
    let z = dot(o, h.zw - 0.5) * 1.3 + 0.5 * fract(h.x * 7.0 + h.w * 3.0) - 0.62 * dot(o, o);
    if (z > a) { b = a; a = z; id = fract(h.y * 9.0 + h.z * 4.0); } else if (z > b) { b = z; }
  } }
  return vec3f(a, a - b, id);
}
// The ridges of bark: long spindles up the stem, shoulder to shoulder, thinning out over one another. x: height (0 .. 1),
// y: a number of the ridge's own
fn spindles(p: vec2f, per: vec2f, seed: f32) -> vec2f {
  let i = floor(p); let f = fract(p);
  var top = vec2f(0.0);
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let g = vec2f(f32(x), f32(y)); let h = rand4(i + g, per, seed); let k = rand4(i + g, per, seed + 9.0); let o = f - g - h.xy;
    let along = o.y / mix(0.5, 1.0, h.z); let across = (o.x + (k.y - 0.5) * 0.9 * o.y) / mix(0.34, 0.8, h.w);
    let z = mix(0.55, 1.0, k.x) * smoothstep(0.0, 0.62, 1.0 - sqrt(across * across + along * along * along * along));
    if (z > top.x) { top = vec2f(z, k.z); }
  } }
  return top;
}

// Stone mastic with 5 to 9 mm stones, rolled flat, the bitumen worn off the tops of most and dark in the voids.
fn mAsphalt(uv: vec2f) -> M {
  let sway = vec2f(pnoise(uv * 90.0, 90.0), pnoise(uv * 90.0 + vec2f(4.7, 1.9), 90.0)) * 0.0022;
  let bed = pfbm(uv * 40.0, 40.0, 4, 0.6); let tooth = pnoise(uv * 420.0, 420.0);
  var z = 0.0; var id = 0.3;
  for (var l = 0; l < 4; l++) {
    let k = array<f32, 4>(300.0, 210.0, 150.0, 122.0)[l]; let s = stones((uv + sway * (f32(l) - 1.5)) * k, k, 1.0 + 9.0 * f32(l), 0.95, 0.75);
    let top = min(s.z, 0.42) / k; if (top > z) { z = top; id = s.id; }
  }
  // (no roller leaves it quite even: a millimetre up and down over a hand's breadth, where rain gathers and stones stand clear)
  let lie = pfbm(uv * 4.0 + vec2f(5.1, 2.7), 4.0, 6, 0.8);
  var stone = mix(vec3f(0.058, 0.058, 0.060), vec3f(0.124, 0.122, 0.116), id);
  stone = mix(stone, vec3f(0.105, 0.092, 0.078), step(id, 0.10)); stone = mix(stone, vec3f(0.185, 0.183, 0.175), step(0.93, id));
  // (worn bare on top, with a film of binder left on a part of them)
  let bare = smoothstep(0.0006, 0.0026, z + bed * 0.0008) * mix(1.0, 0.55, smoothstep(0.0, 0.5, pfbm(uv * 55.0 + vec2f(1.3, 7.1), 55.0, 3, 0.5)));
  return M(mix(vec3f(0.030, 0.030, 0.032), stone, bare) * (1.0 + 0.12 * tooth) * (1.0 + 0.40 * lie), z * 0.7 + 0.0030 * lie + bed * 0.0003 + tooth * 0.0001, mix(0.82, 0.68, bare) + 0.05 * tooth);
}
// Struck off and floated by hand: tone in soft clouds, the float's drag this way and that where it last went, sand.
fn mConcrete(uv: vec2f) -> M {
  let blot = pfbm(uv * 4.0, 4.0, 6, 0.7); let sand = pfbm(uv * 150.0, 150.0, 3, 0.8);
  // (whole numbers in the turn keep the tile whole)
  let bend = 0.012 * vec2f(pfbm(uv * 6.0 + 3.1, 6.0, 3, 0.5), pfbm(uv * 6.0 + 7.7, 6.0, 3, 0.5)); let q = uv + bend; var drag = 0.0;
  for (var j = 0; j < 4; j++) {
    let t = array<vec2f, 4>(vec2f(2.0, 1.0), vec2f(-1.0, 2.0), vec2f(1.0, 3.0), vec2f(-3.0, 1.0))[j]; let l = vec2f(t.x * q.x + t.y * q.y, t.x * q.y - t.y * q.x);
    let here = smoothstep(0.05, 0.45, pfbm(uv * 7.0 + f32(j) * 2.3, 7.0, 3, 0.55));
    drag += here * pfbm2(l * vec2f(38.0, 5.0), vec2f(38.0, 5.0), 4, 0.8);
  }
  let pore = smoothstep(0.30, 0.55, stones(uv * 210.0, 210.0, 6.0, 0.02, 0.4).z);
  return M(vec3f(0.366, 0.363, 0.340) * (1.0 + 0.24 * blot + 0.46 * drag + 0.28 * sand) * (1.0 - 0.3 * pore), 0.0022 * blot + 0.0016 * drag + 0.0007 * sand - 0.0008 * pore, 0.84 + 0.05 * sand - 0.05 * blot);
}
// Blocks between joints: flat faces, each set back and tilted by its own amount, with straight edges that meet at corners.
// x: height in cells, y: distance to the nearest joint in cells, z: a number of the block's own
fn blocks(p: vec2f, per: vec2f, seed: f32, tilt: f32) -> vec3f {
  let i = floor(p); let f = fract(p);
  var d0 = 9.0; var o0 = vec2f(0.0); var h0 = vec4f(0.0);
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let g = vec2f(f32(x), f32(y)); let h = rand4(i + g, per, seed); let o = g + 0.12 + 0.76 * h.xy - f;
    if (dot(o, o) < d0) { d0 = dot(o, o); o0 = o; h0 = h; }
  } }
  var edge = 9.0;
  for (var y = -2; y <= 2; y++) { for (var x = -2; x <= 2; x++) {
    let g = vec2f(f32(x), f32(y)); let h = rand4(i + g, per, seed); let o = g + 0.12 + 0.76 * h.xy - f; let way = o - o0;
    if (dot(way, way) > 1e-5) { edge = min(edge, dot(0.5 * (o + o0), normalize(way))); }
  } }
  let id = fract(h0.x * 7.0 + h0.w * 3.0);
  return vec3f((id - 0.5) + tilt * dot(-o0, h0.zw - 0.5), edge, fract(h0.y * 9.0 + h0.z * 4.0));
}
// A weathered cliff: flat faces leaning every way, that cut into one another in ridges and stand out over each other in
// steps, whole here and shattered there into slabs and chips, with a ledge where a bed runs through.
fn mRock(uv: vec2f) -> M {
  let bend = vec2f(pfbm(uv * 3.0, 3.0, 5, 0.6), pfbm(uv * 3.0 + vec2f(5.2, 1.3), 3.0, 5, 0.6));
  let rag = vec2f(pfbm(uv * 26.0, 26.0, 5, 0.75), pfbm(uv * 26.0 + vec2f(2.2, 9.3), 26.0, 5, 0.75)); let grit = pfbm(uv * 90.0, 90.0, 4, 0.8);
  let q = uv + bend * 0.075 + rag * 0.006;
  let a = blocks(q * vec2f(3.0, 4.0), vec2f(3.0, 4.0), 1.0, 1.9); let b = blocks(q * vec2f(5.0, 4.0) + 0.43, vec2f(5.0, 4.0), 6.0, 2.1);
  let c = blocks((q + rag * 0.004) * vec2f(9.0, 13.0) + 0.37, vec2f(9.0, 13.0), 2.0, 2.0); let d = blocks((q - rag * 0.003) * vec2f(15.0, 11.0) + 0.11, vec2f(15.0, 11.0), 8.0, 2.0);
  let e = blocks((uv + rag * 0.010) * vec2f(39.0, 47.0), vec2f(39.0, 47.0), 3.0, 1.9);
  let broken = smoothstep(-0.12, 0.28, pfbm(uv * 4.0 + vec2f(3.0, 7.0), 4.0, 4, 0.6) + 0.25 * (0.5 - a.z));
  let great = max(a.x, b.x + 0.1); let less = max(c.x, d.x); let bed = uv.y * 3.0 + 0.35 * bend.x + 0.02 * rag.x + 0.4;
  let ledge = smoothstep(0.0, 0.045, fract(bed)) * (1.0 - fract(bed)) * step(0.45, pnoise(vec2f(floor(bed) + 0.5, 0.5), 3.0) + 0.7);
  let z = 0.24 * great + 0.085 * less * mix(0.25, 1.0, broken) + 0.022 * e.x * mix(0.15, 1.0, broken) + 0.12 * bend.y + 0.10 * ledge + 0.022 * rag.y + 0.0045 * grit;
  let face = select(b.z, a.z, a.x > b.x + 0.1); let slab = select(d.z, c.z, c.x > d.x);
  let deep = smoothstep(0.35, -0.35, great) * 0.6 + smoothstep(0.3, -0.2, less) * 0.4 * broken;
  var col = mix(vec3f(0.165, 0.156, 0.136), vec3f(0.310, 0.298, 0.264), sat(0.52 + 0.30 * (face - 0.5) + (0.40 * (slab - 0.5) + 0.30 * (e.z - 0.5)) * broken + 0.40 * bend.x + 0.50 * rag.x));
  col = mix(col, vec3f(0.265, 0.212, 0.150), 0.5 * smoothstep(0.0, 0.45, pfbm(q * 6.0 + vec2f(7.0, 3.0), 6.0, 6, 0.68)));
  col = mix(col, vec3f(0.36, 0.365, 0.32), 0.5 * smoothstep(0.12, 0.42, pfbm(uv * 15.0 + vec2f(7.7, 3.1), 15.0, 6, 0.72)));
  return M(col * (1.0 + 1.3 * grit) * (1.0 - 0.45 * deep), z, 0.86 + 0.14 * grit);
}
// Turf from above, as it is seen from afar: tufts, straw and gaps. (Close by the BLADES stand in it: standing in common.js.)
fn mTurf(uv: vec2f) -> M {
  let clump = pfbm(uv * 6.0, 6.0, 4, 0.6); let tuft = pfbm(uv * 26.0, 26.0, 4, 0.75); let straw = pfbm(uv * 60.0 + vec2f(3.1, 8.7), 60.0, 2, 0.6);
  let c = mix(vec3f(0.040, 0.060, 0.028), vec3f(0.092, 0.126, 0.064), sat(0.5 + 1.5 * tuft + 0.5 * clump));
  return M(mix(c, vec3f(0.150, 0.132, 0.074), 0.7 * smoothstep(0.22, 0.5, straw)), 0.004 * clump + 0.010 * tuft, 0.86);
}
// A row of grass seen from the side, eight different ones up the tile: blades of all heights in loose tufts, leaning and
// bending over, old straw among them. z: 1 on a blade, 0 beside it.
fn mBlades(uv: vec2f) -> M {
  let v = fract(uv.y) * 8.0; let row = floor(v); let y = 1.0 - fract(v); let cells = 72.0;
  var m = M(vec3f(0.066, 0.092, 0.048), 0.0, 0.8); var front = -1.0;
  for (var x = -4; x <= 4; x++) { for (var j = 0; j < 3; j++) {
    let cell = floor(uv.x * cells) + f32(x); let h = rand4(vec2f(cell, row), vec2f(cells, 8.0), 11.0 + 7.0 * f32(j)); let g = rand4(vec2f(cell, row), vec2f(cells, 8.0), 90.0 + 7.0 * f32(j));
    let tuft = 0.5 + 0.5 * pnoise2(vec2f(uv.x * 9.0 + 0.5 + f32(x) / 8.0, row * 3.0 + 0.5), vec2f(9.0, 24.0));
    let tall = (0.30 + 0.68 * h.y * mix(0.7, 1.0, h.z)) * (0.62 + 0.36 * tuft); let t = y / tall;
    if (t >= 1.0 || g.x < front) { continue; }
    let lean = (g.y - 0.5) * 0.050 + (rand4(vec2f(floor(cell / 6.0), row), vec2f(12.0, 8.0), 5.0).x - 0.5) * 0.030;
    let off = uv.x - (cell + h.x) / cells - lean * tall * (0.5 * t + 1.1 * t * t); let half_ = mix(0.0013, 0.0025, h.w) * (0.75 + 0.6 * t) * sqrt(1.0 - t);
    if (abs(off) > half_) { continue; }
    front = g.x; let old = step(0.84, g.z);
    var c = mix(vec3f(0.036, 0.054, 0.025), vec3f(0.114, 0.148, 0.076), sat(0.10 + 0.80 * g.w + 0.25 * t)); c = mix(c, vec3f(0.165, 0.145, 0.080), old);
    m = M(c * (1.0 + 0.18 * off / half_), 1.0, 0.8);
  } }
  return m;
}
// Crushed and tumbled gravel of 4 to 20 mm, heaped several deep: the small lie between the large, and many are half buried.
fn mGravel(uv: vec2f) -> M {
  var z = -0.006; var id = 0.4; var rim = 0.0; var small = 0.0;
  for (var l = 0; l < 6; l++) {
    let k = array<f32, 6>(330.0, 250.0, 190.0, 150.0, 118.0, 92.0)[l]; let s = stones(uv * k + f32(l) * 3.7, k, 2.0 + 5.0 * f32(l), array<f32, 6>(1.0, 1.0, 0.8, 0.62, 0.42, 0.3)[l], array<f32, 6>(0.95, 0.9, 0.86, 0.8, 0.86, 0.78)[l]);
    let sunk = fract(s.id * 11.0); let top = 0.74 * s.z / k + 0.0007 * f32(l) - 0.0030 - 0.0022 * sunk * sunk;
    if (s.z > 0.0 && top > z) { z = top; id = s.id; rim = s.rim; small = 1.0 - f32(l) / 5.0; }
  }
  let grain = pfbm(uv * 230.0, 230.0, 2, 0.9); let vein = pfbm(uv * 60.0 + id * 7.0, 60.0, 2, 0.6);
  var c = mix(vec3f(0.27, 0.255, 0.23), vec3f(0.47, 0.445, 0.395), fract(id * 3.0));
  c = mix(c, vec3f(0.62, 0.61, 0.57), step(0.92, id)); c = mix(c, vec3f(0.19, 0.183, 0.174), step(id, 0.09)); c = mix(c, vec3f(0.38, 0.305, 0.235), step(abs(id - 0.5), 0.05));
  z += 0.0035 * pfbm(uv * 9.0, 9.0, 4, 0.7);
  return M(c * (0.68 + 0.32 * smoothstep(0.0, 0.3, rim)) * (1.0 - 0.10 * small) * (1.0 + 0.22 * grain + 0.25 * vein), z + 0.0002 * grain, 0.9 + 0.03 * grain);
}
// The bark of an old trunk: rough ridges that run together and part again up the stem, cracked across into flakes.
fn mBark(uv: vec2f) -> M {
  let sway = pfbm2(uv * vec2f(5.0, 3.0), vec2f(5.0, 3.0), 4, 0.55); let rag = vec2f(pfbm2(uv * vec2f(48.0, 26.0), vec2f(48.0, 26.0), 5, 0.72), pfbm2(uv * vec2f(48.0, 26.0) + 5.3, vec2f(48.0, 26.0), 5, 0.72));
  let q = uv + vec2f(sway * 0.030, 0.0) + rag * vec2f(0.0085, 0.020); let grit = pfbm(uv * 140.0, 140.0, 3, 0.85);
  let one = spindles(q * vec2f(32.0, 5.0), vec2f(32.0, 5.0), 1.0); let two = spindles(q * vec2f(38.0, 7.0) + 0.37, vec2f(38.0, 7.0), 3.0) * vec2f(0.86, 1.0); let big = select(two, one, one.x > two.x);
  let small = spindles((q + rag * vec2f(0.003, 0.01)) * vec2f(74.0, 19.0), vec2f(74.0, 19.0), 2.0);
  let flake = faces((uv + rag * 0.012) * vec2f(74.0, 37.0), vec2f(74.0, 37.0), 5.0);
  let swell = pfbm2(uv * vec2f(4.0, 3.0) + 2.9, vec2f(4.0, 3.0), 3, 0.6);
  let split = smoothstep(0.0, 0.10, abs(pfbm2(q * vec2f(21.0, 33.0) + 1.7, vec2f(21.0, 33.0), 3, 0.6)));
  let h = big.x * (0.46 + 0.30 * small.x + 0.20 * flake.x) * mix(0.8, 1.0, split) + 0.22 * small.x + 0.10 * rag.x + 0.07 * grit;
  var c = mix(vec3f(0.022, 0.017, 0.013), vec3f(0.120, 0.096, 0.074), smoothstep(0.16, 0.66, h));
  c = mix(c, vec3f(0.190, 0.160, 0.128), 0.75 * smoothstep(0.50, 1.0, h + 0.25 * (big.y - 0.5) + 0.25 * rag.y));
  let moss = smoothstep(0.10, 0.45, pfbm(uv * 6.0 + vec2f(6.1, 2.4), 6.0, 6, 0.68)); c = mix(c, vec3f(0.125, 0.140, 0.062), 0.5 * moss * smoothstep(0.2, 0.6, h));
  return M(c * (1.0 + 0.45 * rag.x + 0.75 * grit) * (0.8 + 0.4 * flake.z), 0.0135 * h + 0.0085 * swell, 0.9 + 0.10 * grit - 0.12 * (h - 0.5));
}
// Last year's leaves of several trees, whole and in pieces, curled, bleached and rotting, over humus, with some twigs.
fn mLitter(uv: vec2f) -> M {
  let mould = pfbm(uv * 90.0, 90.0, 5, 0.78); let drift = pfbm(uv * 4.0 + vec2f(1.7, 6.3), 4.0, 5, 0.65); let rag = 0.0016 * vec2f(mould, pfbm(uv * 70.0 + 3.3, 70.0, 3, 0.7));
  var m = M(vec3f(0.058, 0.040, 0.024) * (1.0 + 0.8 * mould), 0.0015 * mould, 0.93);
  for (var l = 0; l < 6; l++) {
    let k = array<f32, 6>(46.0, 34.0, 25.0, 21.0, 18.0, 15.0)[l]; let b = leaves((uv + rag) * k + f32(l) * 2.3, k, 5.0 + 17.0 * f32(l), array<i32, 6>(3, 3, 2, 2, 2, 2)[l], 1.0);
    if (b.z <= 0.0) { continue; }
    let own = fract(b.id * 13.0); let v = b.uv.y; let bow = b.uv.x - 0.5; let curl = (own - 0.4) * 0.011;
    let z = 0.0016 * f32(l) + 0.003 * b.z + curl * (v * v + 1.2 * bow * bow) + (fract(b.id * 29.0) - 0.5) * 0.006 * v + 0.0006 * mould;
    if (z < m.z - 0.001) { continue; }
    let rib = exp(-90.0 * v * v); let vein = smoothstep(0.30, 0.5, abs(fract(b.uv.x * 6.0 - abs(v) * 1.3) - 0.5));
    var c = mix(vec3f(0.040, 0.025, 0.015), vec3f(0.180, 0.120, 0.064), fract(b.id * 7.0));
    c = mix(c, vec3f(0.275, 0.210, 0.128), step(0.80, b.id)); c = mix(c, vec3f(0.112, 0.092, 0.070), step(0.3, b.id) * step(b.id, 0.42)); c = mix(c, vec3f(0.165, 0.145, 0.035), step(b.id, 0.025));
    // (rot takes a leaf from the edge and in spots, and those deeper in the heap are darker)
    let rot = smoothstep(0.0, 0.7, mould + 0.5 * v * v * own);
    m = M(c * (1.0 - 0.10 * vein) * (1.0 + 0.22 * rib) * (1.0 - 0.45 * rot) * (0.60 + 0.08 * f32(l)) * (1.0 + 0.7 * drift) * (1.0 + 0.16 * sign(curl) * v), z, mix(0.94, 0.72, own));
  }
  let twig = pnoise2(uv * vec2f(9.0, 6.0) + 0.02 * rag, vec2f(9.0, 6.0)); let where_ = pnoise(uv * 11.0 + 5.1, 11.0);
  let t = abs(twig) / (0.006 + 0.004 * where_); if (t < 1.0 && where_ > 0.12) { m = M(vec3f(0.066, 0.052, 0.040) * (1.0 + 0.6 * mould), m.z + 0.004 * sqrt(1.0 - t * t), 0.9); }
  m.z += 0.026 * drift;
  return m;
}
// Settled snow: soft swells under a crust of small crumbs.
fn mSnow(uv: vec2f) -> M {
  let swell = pfbm(uv * 5.0, 5.0, 4, 0.45); let crust = pfbm(uv * 40.0, 40.0, 5, 0.72);
  return M(vec3f(0.86, 0.89, 0.93) * (1.0 + 0.02 * swell + 0.05 * crust), 0.010 * swell + 0.0030 * crust, 0.62 + 0.06 * crust);
}
// Dry soil: trodden hard and dusty in places, broken into crumbs and clods in others, with stones of its own colour.
fn mSoil(uv: vec2f) -> M {
  let lie = pfbm(uv * 5.0, 5.0, 6, 0.62); let rag = pfbm(uv * 60.0, 60.0, 5, 0.75); let dust = pfbm(uv * 170.0, 170.0, 3, 0.85); let damp = pfbm(uv * 6.0 + vec2f(3.0, 8.0), 6.0, 6, 0.68);
  let loose = smoothstep(-0.22, 0.30, pfbm(uv * 4.0 + vec2f(6.0, 1.0), 4.0, 6, 0.66));
  let ground = 0.020 * lie + mix(0.0014, 0.0035, loose) * rag;
  var z = ground + 0.0007 * dust; var tone = mix(0.60, 0.26, loose) + 0.30 * rag + 0.30 * dust; var stone = 0.0;
  for (var l = 0; l < 7; l++) {
    let k = array<f32, 7>(320.0, 230.0, 160.0, 108.0, 70.0, 42.0, 24.0)[l]; let few = array<f32, 7>(0.95, 0.85, 0.65, 0.42, 0.26, 0.15, 0.09)[l];
    let s = stones((uv + vec2f(rag, dust) * 0.0018) * k + f32(l) * 1.9, k, 3.0 + 13.0 * f32(l), few * mix(0.12, 1.2, loose), 0.85);
    if (s.z <= 0.0) { continue; }
    let top = ground + s.z / k * 0.9 - 0.0006 + 0.0006 * dust;
    if (top > z) { z = top; stone = step(0.86, s.id) * step(3.0, f32(l)); tone = (0.26 + 0.5 * s.id) * (0.35 + 0.65 * smoothstep(0.0, 0.5, s.rim)) + 0.30 * dust + 0.22 * rag; }
  }
  let c = mix(vec3f(0.017, 0.0135, 0.009), vec3f(0.275, 0.234, 0.173), sat(tone * 1.45 - 0.16)) * (1.0 - 0.55 * smoothstep(-0.05, 0.5, damp));
  return M(mix(c, vec3f(0.215, 0.200, 0.175) * (0.5 + 0.8 * tone), stone), z, 0.9 + 0.12 * dust + 0.10 * (0.4 - tone));
}
// Hot-dipped steel, weathered dull: zinc crystals a centimetre or two across, a shade apart.
fn mSteel(uv: vec2f) -> M {
  let rag = vec2f(pfbm(uv * 60.0, 60.0, 3, 0.6), pfbm(uv * 60.0 + 4.4, 60.0, 3, 0.6)) * 0.006;
  let a = facets((uv + rag) * 54.0, 54.0, 1.0); let b = facets((uv - rag) * 105.0, 105.0, 2.0); let bloom = pfbm(uv * 8.0, 8.0, 5, 0.6); let grain = pnoise(uv * 300.0, 300.0);
  return M(vec3f(0.454, 0.467, 0.481) * (1.0 + 0.13 * (a.z - 0.5) + 0.06 * (b.z - 0.5) + 0.10 * bloom + 0.02 * grain), 0.00002 * (a.x + grain), 0.6 + 0.10 * (a.z - 0.5) + 0.06 * bloom);
}
// Sawn boards 20 cm wide, side by side, each cut from its own log, so that its rings show as flames or as lines. Weather has
// raised the grain, greyed it in patches and drawn rust from the nails.
fn mPlanks(uv: vec2f) -> M {
  let board = floor(uv.x * 8.0); let x = fract(uv.x * 8.0) - 0.5; let own = rand4(vec2f(board, 5.0), vec2f(8.0, 64.0), 1.0); let more = rand4(vec2f(board, 9.0), vec2f(8.0, 64.0), 2.0);
  let at = vec2f(uv.x * 8.0, uv.y); let drift = pfbm2(at * vec2f(1.0, 2.0) + own.xy * 9.0, vec2f(4096.0, 2.0), 4, 0.55);
  // (how far from the heart of the log: across the board, and deep or shallow as the log bends along it)
  var ring = length(vec2f(x - (own.x - 0.5) * 1.6, 0.16 + 0.5 * own.y + 0.22 * pnoise2(vec2f(own.z * 9.0, uv.y * 2.0), vec2f(4096.0, 2.0)) + 0.05 * drift));
  let d = vec2f(x - (more.x - 0.5) * 0.55, (fract(uv.y - more.y + 0.5) - 0.5) * 8.0) + 0.02 * drift; let has = step(0.55, more.z); let size = 0.035 + 0.035 * more.w; let away = length(d * vec2f(1.0, 0.55));
  ring += has * 0.10 * exp(-away * away / (size * size * 7.0)); let knot = has * (1.0 - smoothstep(size * 0.7, size * 1.05, away + 0.012 * drift));
  let year = fract(ring * mix(13.0, 21.0, own.w) + 0.25 * drift); let late = smoothstep(0.35, 0.92, year) * (1.0 - smoothstep(0.95, 1.0, year));
  let fibre = pfbm2(vec2f(uv.x * 260.0, uv.y * 13.0), vec2f(260.0, 13.0), 3, 0.8); let line = pfbm2(vec2f(uv.x * 120.0, uv.y * 4.0) + 3.1, vec2f(120.0, 4.0), 4, 0.8);
  let worn = pfbm2(uv * vec2f(20.0, 9.0), vec2f(20.0, 9.0), 6, 0.78); let grime = pfbm2(uv * vec2f(12.0, 4.0) + 2.2, vec2f(12.0, 4.0), 6, 0.76); let speck = pfbm(uv * 150.0, 150.0, 3, 0.9);
  let seam = 1.0 - smoothstep(0.470, 0.490, abs(x) + 0.006 * drift);
  let nails = vec2f(abs(x + 0.03 * (own.w - 0.5)) - 0.30 - 0.06 * own.z, (fract(uv.y - own.z * 0.16 - 0.4) - 0.5) * 8.0); let nail = 1.0 - smoothstep(0.018, 0.024, length(nails));
  let rust = exp(-nails.x * nails.x * 900.0) * smoothstep(0.0, 0.03, nails.y) * exp(-max(nails.y, 0.0) * 3.5);
  var c = mix(vec3f(0.262, 0.170, 0.092), vec3f(0.140, 0.082, 0.040), 0.45 * late + 0.10) * (0.84 + 0.32 * own.z) * (1.0 + 0.60 * line + 0.75 * fibre + 0.35 * speck);
  c = mix(c, vec3f(0.250, 0.195, 0.130) * (1.0 + 0.5 * fibre), 0.55 * smoothstep(0.02, 0.45, worn)); c *= 1.0 - 0.55 * smoothstep(0.0, 0.5, grime + 0.35 * worn);
  c = mix(c, vec3f(0.070, 0.040, 0.022) * (0.75 + 0.5 * fract(away / size * 3.0)), 0.8 * knot); c = mix(c, vec3f(0.050, 0.030, 0.020), 0.55 * rust); c = mix(c, vec3f(0.045, 0.040, 0.037), nail);
  return M(c * mix(0.14, 1.0, seam), mix(-0.006, 0.0, seam) + 0.004 * (own.z - 0.5) + 0.0022 * worn + 0.0004 * late + 0.0006 * fibre - 0.0006 * nail, 0.78 + 0.08 * fibre - 0.06 * late + 0.05 * grime);
}`;

export { SURFACES, WGSL_PERIODIC, WGSL_SURFACES };
