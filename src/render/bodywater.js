// Rain water on the bodywork of the cars nearest the camera: drops that land, sit pinned, merge and run.
//
// The water lives on five grids laid over each car model (its top, its two sides, its front and its back: each the
// outermost surface seen along that axis, the same dominant-axis projection the bead shading uses), at 5 mm cells,
// each cell holding at most one drop: its volume, where it sits in the cell and how fast it runs, and the wet trail
// of the drops that ran over it. Each grid's height and normal are read off the car's own mesh once, when the model
// loads (rasterised on the CPU), so that each cell knows the slope of the surface under it, which way the air runs
// over it, whether it lies in the lee of something upstream, and which of the five grids owns that part of the
// surface (the one its normal faces most); a cell another grid owns hands its water over to that one.
//
// The physics is the lattice model of drops on a plate (Kaneda, Kagawa & Yamashita 1993; on curved surfaces, Kaneda,
// Zuyama, Yamashita & Nishita 1996), as on the windscreen (windscreen.js), with each drop at its own place in its
// cell so that it runs smoothly rather than cell by cell:
// - A drop stays put while contact-angle hysteresis pins it: Furmidge (1962), F = gamma w (cos theta_r - cos theta_a),
//   w its width. Water stands at about 85-95 degrees on a sealed or waxed automotive clear coat, and coating makers'
//   tilting-plate tests give sliding angles of about 10 to 45 degrees for drops of 6-25 uL on treated clear coats and
//   glass. With cos theta_r - cos theta_a = 0.35 a 20 uL drop slides at about 32 degrees: F = 0.0504 r (N, r in m),
//   and a bead on a vertical panel starts to run at about 3.3 mm across, as beads on a door do.
// - The forces on it are its weight along the surface, and the inertia of the car (braking, cornering) taken as more
//   gravity the other way, so water surges forward under braking and out of a corner; and the drag of the air over
//   it in the panel's boundary layer, the car's speed outside it where the panel is exposed and much less in the lee
//   of something: the same water core as the windscreen's (windscreen.js WGSL_WATER_CORE: Schlichting's skin friction
//   and Reichardt's wall profile for the air at half the drop's height, a cap of frontal area 1.3 r^2 and drag
//   coefficient 0.6). Milne & Amirfazli (2009) measured the air speed that sheds a sessile drop: of the order of
//   10 m/s and more, lower for bigger drops and more hydrophobic surfaces.
// - When those beat the pinning it runs, at the speed where the dissipation at its contact line takes up the excess
//   (the core's wcRun: cm/s on the edge of moving, under 1.5 m/s when the air drives it), picking its way toward the wetter and more wettable of the cells ahead, so later
//   drops follow the trail of the first into rivulets that wander (Kim, Kim & Kang 2004 on the meandering of
//   rivulets; Kaneda's affinity of wet cells), and now and then it leaves a speck behind.
// - Drops that touch merge into the bigger, at their joint centre of mass; a runner gathers the beads in its path.
// - A drop that runs over the edge of a grid onto a face another grid owns passes to it; at an edge with no surface
//   beyond (a trailing edge, the lip of the engine cover, the edge of a wing's endplate, the foot of a sidepod) the
//   contact line pins on the edge (Gibbs' inequality) and the drop hangs there, gathering water, until it is driven
//   well past its pinning, and then it sheds: at speed off the trailing edges, at rest as drips. Valleys in the
//   surface gather the water running down both sides of them: the gutters along the sidepods and engine cover.
// - Rain lands at the rate the surface sweeps through it: the rain falling plus the car running into it (front
//   faces at speed take far more), and the spray thrown up behind the cars ahead (Gaylard, Kirwan & Lockerby 2017,
//   surface contamination of cars, a review: tyre spray is the main source of water on a car on a wet road); the
//   drops of the Marshall-Palmer sizes, which splash and leave only part of their water at speed (the core's
//   wcLanded).
//
// Each substep is two compute passes over the cells a grid owns: the first decides where each drop goes and adds
// its volume, position and momentum to the target cell with atomics (so a drop may cross to another grid); the
// second gathers what came to each cell, adds the rain and decays the trails. The player's car and the next nearest
// (four in all) are simulated; the rest of the field keeps the statistical beads of the car shader (cars.js), and a
// car taking or giving up a place fades from one to the other. A car that takes a place starts from a field of beads
// as the rain would have left it (seeded at about the sizes a surface of that slope can hold).
import { gpu, shader, computePipeline, uniformBuffer, storageBuffer, buffer, entryBindGroup } from '../gpu/device.js';
import { V, RAIN_TOP, RAIN_RANGE } from './common.js';
import { clamp } from '../core/math.js';
import { WGSL_WATER_CORE } from './windscreen.js';

const CELL = 0.005;                 // m
const MAX_CELLS = 1.4e6;            // per model (the cells grow past 5 mm on a bigger car)
const SLOTS = 4;                    // cars simulated
const MAX_STEPS = 8;                // substeps a frame at most
const CAP = 0.587;                  // a cap of contact angle 85 degrees holds CAP pi r^3
const RAIN_MAX = 15;                // mm/h at the heaviest rain setting (as windscreen.js)
// the five grids: axes a, b across each, and d its outward axis (the depth kept is the outermost along d)
const PROJ = [
  { a: 0, b: 2, d: 1, s: 1 },       // top: x, z; seen from +y
  { a: 2, b: 1, d: 0, s: -1 },      // left side: z, y; from -x
  { a: 2, b: 1, d: 0, s: 1 },       // right side: from +x
  { a: 0, b: 1, d: 2, s: -1 },      // front: x, y; from -z (the car runs toward -z)
  { a: 0, b: 1, d: 2, s: 1 },       // back: from +z
];
// the grid whose outward axis the normal faces most (5: a face turned down, which stays dry); the shaders' projOf
function projOf(x, y, z) {
  const ax = Math.abs(x), ay = Math.abs(y), az = Math.abs(z);
  if (ay >= ax && ay >= az) return y > 0 ? 0 : 5;
  if (ax >= az) return x < 0 ? 1 : 2;
  return z < 0 ? 3 : 4;
}

// The grids of a model: cell size, and per grid its corner (a0, b0), size (W, H) and first cell.
function layoutOf(m) {
  const P = m.body.positions, lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < P.length; i += 3) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], P[i + k]); hi[k] = Math.max(hi[k], P[i + k]); }
  const ext = hi.map((h, k) => h - lo[k] + 0.02);
  const area = PROJ.reduce((s, p) => s + ext[p.a] * ext[p.b], 0);
  const c = Math.max(CELL, Math.sqrt(area / MAX_CELLS));
  let off = 0;
  const proj = PROJ.map((p) => {
    const W = Math.ceil(ext[p.a] / c), H = Math.ceil(ext[p.b] / c), g = { a0: lo[p.a] - 0.01, b0: lo[p.b] - 0.01, W, H, off };
    off += W * H;
    return g;
  });
  return { c, proj, cells: off };
}

const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
const sn8 = (v) => (Math.round(clamp(v, -1, 1) * 127) & 255);

// Rasterises the model's body into its grids: the outermost surface of each, its normal (the mesh's own, smoothed
// across the triangle), and how exposed it is to the air. Returns the cells packed for the GPU (depth bits; normal and
// exposure as snorm8) and the list of cells each grid owns.
function bake(mesh, L) {
  const P = mesh.positions, Nn = mesh.normals, I = mesh.indices, c = L.c, cells = L.cells;
  const depth = new Float32Array(cells).fill(-Infinity), nrm = new Float32Array(cells * 3);
  for (let k = 0; k < 5; k++) {
    const { a, b, d, s } = PROJ[k], G = L.proj[k], W = G.W, H = G.H, off = G.off;
    for (let t = 0; t < I.length; t += 3) {
      const i0 = I[t] * 3, i1 = I[t + 1] * 3, i2 = I[t + 2] * 3;
      const u0 = (P[i0 + a] - G.a0) / c, v0 = (P[i0 + b] - G.b0) / c, u1 = (P[i1 + a] - G.a0) / c, v1 = (P[i1 + b] - G.b0) / c;
      const u2 = (P[i2 + a] - G.a0) / c, v2 = (P[i2 + b] - G.b0) / c;
      const area = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0);
      if (Math.abs(area) < 1e-9) continue;
      const x0 = Math.max(0, Math.ceil(Math.min(u0, u1, u2) - 0.5)), x1 = Math.min(W - 1, Math.floor(Math.max(u0, u1, u2) - 0.5));
      const y0 = Math.max(0, Math.ceil(Math.min(v0, v1, v2) - 0.5)), y1 = Math.min(H - 1, Math.floor(Math.max(v0, v1, v2) - 0.5));
      if (x1 < x0 || y1 < y0) continue;
      const z0 = s * P[i0 + d], z1 = s * P[i1 + d], z2 = s * P[i2 + d];
      const inv = 1 / area;
      for (let y = y0; y <= y1; y++) {
        const py = y + 0.5;
        for (let x = x0; x <= x1; x++) {
          const px = x + 0.5;
          const w0 = ((u1 - px) * (v2 - py) - (u2 - px) * (v1 - py)) * inv, w1 = ((u2 - px) * (v0 - py) - (u0 - px) * (v2 - py)) * inv, w2 = 1 - w0 - w1;
          if (w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6) continue;
          const z = w0 * z0 + w1 * z1 + w2 * z2, idx = off + y * W + x;
          if (z <= depth[idx]) continue;
          depth[idx] = z;
          for (let e = 0; e < 3; e++) nrm[idx * 3 + e] = (w0 * Nn[i0 + e] + w1 * Nn[i1 + e] + w2 * Nn[i2 + e]);
        }
      }
    }
  }
  // (the outermost face seen from its back, a single-sided sheet: its normal turned toward this side)
  for (let k = 0; k < 5; k++) {
    const { d, s } = PROJ[k], G = L.proj[k];
    for (let i = G.off; i < G.off + G.W * G.H; i++) if (depth[i] > -Infinity && s * nrm[i * 3 + d] < 0) for (let e = 0; e < 3; e++) nrm[i * 3 + e] *= -1;
  }
  // Exposure to the air: a cell in the lee of something upstream that stands proud of it (higher on the top grid,
  // wider on the sides) by more than a 1-in-4 line back from it, within about a metre, sees little of the stream.
  const expo = new Float32Array(cells).fill(1);
  const lee = (G, along) => {
    const W = G.W, H = G.H, n = along ? H : W, m = along ? W : H, slope = 0.25 * c;
    for (let j = 0; j < m; j++) {
      let E = -Infinity;
      for (let t = 0; t < n; t++) {
        const idx = G.off + (along ? t * W + j : j * W + t), h = depth[idx];
        if (h > -Infinity) { const ex = E - h; expo[idx] = 1 - Math.min(1, Math.max(0, (ex - 0.01) / 0.07)); }
        E = Math.max(E, h) - slope;
      }
    }
  };
  lee(L.proj[0], true); lee(L.proj[1], false); lee(L.proj[2], false);
  { const G = L.proj[4]; for (let i = G.off; i < G.off + G.W * G.H; i++) expo[i] = 0.25; }       // (the wake)
  const geo = new Uint32Array(cells * 2), own = [];
  for (let k = 0; k < 5; k++) {
    const G = L.proj[k];
    for (let i = G.off; i < G.off + G.W * G.H; i++) {
      if (depth[i] === -Infinity) continue;
      let x = nrm[i * 3], y = nrm[i * 3 + 1], z = nrm[i * 3 + 2];
      const l = Math.hypot(x, y, z) || 1; x /= l; y /= l; z /= l;
      f32[0] = depth[i]; geo[i * 2] = u32[0];
      geo[i * 2 + 1] = (sn8(x) | (sn8(y) << 8) | (sn8(z) << 16) | (sn8(expo[i]) << 24)) >>> 0 || 1;
      // (owned by the grid the packed normal faces most, as the shaders decide it)
      const q = (v) => (sn8(v) << 24) >> 24;
      if (projOf(q(x), q(y), q(z)) === k) own.push((k << 29 | i) >>> 0);
    }
  }
  return { geo, active: Uint32Array.from(own) };
}

const WGSL_BW_COMMON = /* wgsl */`
const BW_MIN = 2e-3;           // mm^3: less is a dry cell
const BW_CAP = ${CAP};
fn bwPcg(v: u32) -> u32 { let s = v * 747796405u + 2891336453u; let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
fn bwRnd(i: u32, salt: u32) -> f32 { return f32(bwPcg(i ^ bwPcg(salt))) * (1.0 / 4294967296.0); }
// base radius (m) of a drop of v mm^3
fn bwRadius(v: f32) -> f32 { return pow(max(v, 0.0) / (BW_CAP * 3.14159265), 1.0 / 3.0) * 1e-3; }
fn bwProjOf(n: vec3f) -> u32 {
  let a = abs(n);
  if (a.y >= a.x && a.y >= a.z) { return select(5u, 0u, n.y > 0.0); }
  if (a.x >= a.z) { return select(2u, 1u, n.x < 0.0); }
  return select(4u, 3u, n.z < 0.0);
}
fn bwAxis(k: u32, w: u32) -> vec3f {
  // (a, b, d per grid, as PROJ in bodywater.js: top x, z, +y; sides z, y, -x / +x; front and back x, y, -z / +z)
  if (w == 0u) { return select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), k == 1u || k == 2u); }
  if (w == 1u) { return select(vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), k == 0u); }
  let sg = select(1.0, -1.0, k == 1u || k == 3u);
  if (k == 0u) { return vec3f(0.0, 1.0, 0.0); }
  return select(vec3f(0.0, 0.0, sg), vec3f(sg, 0.0, 0.0), k < 3u);
}
// a cell's drop: x = volume (mm^3), trail (0..1) as halves; y = place in the cell (x 0.75) and speed (m/s, / 1.5)
fn bwVol(s: vec2u) -> f32 { return unpack2x16float(s.x).x; }
fn bwTrail(s: vec2u) -> f32 { return unpack2x16float(s.x).y; }
fn bwOff(s: vec2u) -> vec2f { return unpack4x8snorm(s.y).xy * 0.75; }
fn bwVel(s: vec2u) -> vec2f { return unpack4x8snorm(s.y).zw * 1.5; }
fn bwPack(v: f32, trail: f32, o: vec2f, vel: vec2f) -> vec2u {
  return vec2u(pack2x16float(vec2f(v, trail)), pack4x8snorm(vec4f(clamp(o, vec2f(-0.75), vec2f(0.75)) / 0.75, clamp(vel, vec2f(-1.5), vec2f(1.5)) / 1.5)));
}
// a surface cell: depth along the grid's outward axis (m), normal and exposure to the air
fn bwSurf(g: vec2u) -> bool { return g.y != 0u; }
fn bwDepth(g: vec2u) -> f32 { return bitcast<f32>(g.x); }
`;

const SIM_CS = /* wgsl */`
${WGSL_BW_COMMON}
${WGSL_WATER_CORE}
const PIN = 0.0504;            // N/m: Furmidge's gamma w (cos theta_r - cos theta_a) per metre of r (0.072 x 2 x 0.35)
const RESID = 4e-3;            // mm^3 a running drop now and then leaves behind
const RAIN_TOP = ${RAIN_TOP}.0; const RAIN_RANGE = ${RAIN_RANGE}.0;
struct WaterU {
  L: array<vec4f, 5>,   // per grid: corner a0, b0 (m), cells across, cells up
  O: array<vec4f, 2>,   // the first cell of each grid, in order
  cell: vec4f,          // cell size (m), 1 / it, the slot's first cell in the state, cells owned (dispatched)
  grav: vec4f,          // gravity less the car's acceleration, in the car (m/s^2); w = the car's speed through the air (m/s)
  rain: vec4f,          // the rain's velocity relative to the car, in the car (m/s); w = water in the air (m^3 / m^3)
  spray: vec4f,         // the same for the spray of the cars ahead
  step: vec4f,          // substep (s), random seed, 1: seed the slot afresh, trail kept per substep
  car: vec4f,           // the car's world position; w = how wet things are (0..1)
  occ: vec4f,           // the rain occlusion map (View.rain)
  drop: vec4f,          // raindrops: mean diameter (mm), -, mean volume (mm^3), evaporation per substep (mm^3)
}
struct StepU { k: vec4f }
@group(0) @binding(0) var<uniform> U: WaterU;
@group(0) @binding(1) var<uniform> S: StepU;
@group(0) @binding(2) var<storage, read_write> state: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> acc: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read_write> flags: array<u32>;
@group(0) @binding(5) var<storage, read> geo: array<vec2u>;
@group(0) @binding(6) var<storage, read> owned: array<u32>;
@group(0) @binding(7) var rainOcc: texture_depth_2d;
fn salt() -> u32 { return bwPcg(u32(U.step.y) * 16u + u32(S.k.x) + bwPcg(u32(U.cell.z))); }
fn aff(i: u32) -> f32 { return 0.4 + 0.6 * bwRnd(i, 7u); }     // the coat's own unevenness: where a drop would rather go
fn inG(q: vec2i, L: vec4f) -> bool { return all(q >= vec2i(0)) && q.x < i32(L.z) && q.y < i32(L.w); }
fn gridFirst(k: u32) -> u32 { return u32(U.O[k / 4u][k % 4u]); }
fn cellIdx(k: u32, q: vec2i) -> u32 { return gridFirst(k) + u32(q.y) * u32(U.L[k].z) + u32(q.x); }
fn nrmOf(g: vec2u) -> vec4f { return unpack4x8snorm(g.y); }
// adds a drop of v mm^3 at o (cells from the centre of cell j) running at vel (m/s along the grid) to what cell j gathers
fn put(j: u32, v: f32, o: vec2f, vel: vec2f) {
  let w = round(v * 1e4);
  if (w < 1.0) { return; }
  let a = j * 5u;
  atomicAdd(&acc[a], i32(w));
  atomicAdd(&acc[a + 1u], i32(round(w * clamp(o.x, -1.5, 1.5) * 32.0)));
  atomicAdd(&acc[a + 2u], i32(round(w * clamp(o.y, -1.5, 1.5) * 32.0)));
  atomicAdd(&acc[a + 3u], i32(round(w * clamp(vel.x, -1.5, 1.5) * 64.0)));
  atomicAdd(&acc[a + 4u], i32(round(w * clamp(vel.y, -1.5, 1.5) * 64.0)));
}
fn dirOf(e: u32) -> vec2i { let a = f32(e) * 0.7853982; return vec2i(i32(round(cos(a))), i32(round(sin(a)))); }

@compute @workgroup_size(64) fn spread(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u32(U.cell.w)) { return; }
  let e = owned[gid.x]; let k = e >> 29u; let i = e & 0x1FFFFFFFu;
  let base = u32(U.cell.z);
  let s = state[base + i];
  let V0 = bwVol(s);
  if (V0 < BW_MIN) { return; }
  let L = U.L[k]; let off0 = gridFirst(k); let W = i32(L.z);
  let loc = i32(i - off0); let q = vec2i(loc % W, loc / W);
  let c = U.cell.x;
  let r = bwRadius(V0) / c;
  let p = bwOff(s);
  // a drop touching a bigger one runs into it, all of it (coalescence), at its own place: the merged drop sits at
  // their centre of mass
  var best = V0; var bj = -1; var bq = vec2i(0);
  for (var dj = -2; dj <= 2; dj++) {
    for (var di = -2; di <= 2; di++) {
      let qq = q + vec2i(di, dj);
      if ((di == 0 && dj == 0) || !inG(qq, L)) { continue; }
      let j = off0 + u32(qq.y * W + qq.x);
      let sn = state[base + j];
      let vn = bwVol(sn);
      if (vn < BW_MIN || vn < best || (vn == best && j < i)) { continue; }
      if (length(vec2f(f32(di), f32(dj)) + bwOff(sn) - p) < r + bwRadius(vn) / c) { best = vn; bj = i32(j); bq = vec2i(di, dj); }
    }
  }
  if (bj >= 0) { put(u32(bj), V0, p - vec2f(bq), vec2f(0.0)); flags[i] = 4u; return; }

  let g = geo[i]; let gn = nrmOf(g); let n = normalize(gn.xyz);
  let A = bwAxis(k, 0u); let B = bwAxis(k, 1u); let D = bwAxis(k, 2u);
  var V = V0;
  // more water than a cell holds (a bead 1 cm across) runs over into the cell downhill
  let gt = U.grav.xyz - n * dot(n, U.grav.xyz);
  let VMAX = BW_CAP * 3.14159265 * pow(0.95 * c * 1e3, 3.0);
  if (V > VMAX) {
    let g2 = vec2f(dot(gt, A), dot(gt, B));
    let st = vec2i(round(g2 / max(max(abs(g2.x), abs(g2.y)), 1e-6)));
    let qq = q + st;
    if (inG(qq, L) && any(st != vec2i(0))) {
      let j = cellIdx(k, qq); let gj = geo[j];
      if (bwSurf(gj) && bwProjOf(nrmOf(gj).xyz) == k) { put(j, V - VMAX, -0.3 * vec2f(st), vec2f(0.0)); }
    }
    V = VMAX;
  }
  // The forces on it: its weight along the surface and the car's inertia (U.grav), and the drag of the air running
  // rearward over the car, against the pinning of its contact line, the less on a wet trail and once it is moving
  // (Furmidge 1962). The air: the car's speed outside the boundary layer where the panel is exposed (gn.w, the lee
  // sweep of the bake), along the panel; the drop sits in the panel's turbulent boundary layer, about a metre of run
  // from the nose, and feels the air at half its height (the water core shared with the glass: windscreen.js).
  let rm = bwRadius(V);
  var F = 1e-6 * V * gt;
  let ua = (vec3f(0.0, 0.0, 1.0) - n * n.z) * (U.grav.w * gn.w);
  let ue = length(ua);
  if (ue > 0.05) { F += wcDrag(rm, wcAirAt(rm, ue, 1.0, U.grav.w)) * ua / ue; }
  let vel0 = bwVel(s);
  let moving = dot(vel0, vel0) > 2.5e-5;
  let pin = PIN * rm * (1.0 - 0.3 * bwTrail(s)) * select(1.0, 0.8, moving);
  let kf = length(F) / max(pin, 1e-12);
  var np = p; var v2 = vec2f(0.0); var t3 = vec3f(0.0);
  if (kf > 1.0) {
    // it runs, faster the more the forces beat its pinning (cm/s on the edge of moving, a metre a second in the
    // air of a fast car), the projection of its path onto the grid shortened where the surface tilts away
    let sp = min(wcRun(length(F), pin, rm), 1.5);
    t3 = F / length(F);
    var f2 = vec2f(dot(t3, A), dot(t3, B));
    let fl = length(f2);
    if (fl > 1e-4) {
      // and leans toward the wetter, more wettable cells ahead (Kaneda: rivulets follow the first drop's trail)
      let fd = f2 / fl;
      var pull = vec2f(0.0); var tot = 0.0;
      for (var d = 0u; d < 8u; d++) {
        let dv = vec2f(dirOf(d)); let dn = normalize(dv);
        let cs = dot(dn, fd);
        if (cs <= 0.3) { continue; }
        let qq = q + dirOf(d);
        if (!inG(qq, L)) { continue; }
        let j = off0 + u32(qq.y * W + qq.x);
        if (!bwSurf(geo[j])) { continue; }
        let sn = state[base + j];
        let wet = max(bwTrail(sn), step(BW_MIN, bwVol(sn)));
        let w = cs * cs * aff(j) * (1.0 + 3.0 * wet);
        pull += dn * w; tot += w;
      }
      var dir = fd;
      if (tot > 0.0) { pull /= tot; dir = normalize(fd + (pull - fd * dot(pull, fd)) * 1.2); }
      v2 = dir * fl * sp;
      let cells = v2 * U.step.x / c;
      let cl = length(cells);
      np = p + cells * min(1.0, 0.95 / max(cl, 1e-6));
    }
  }
  let st = vec2i(floor(np + 0.5));
  if (all(st == vec2i(0))) { put(i, V, np, v2); if (dot(v2, v2) > 2.5e-5) { flags[i] = 1u; } return; }
  // over the edge of its cell: a speck now and then stays behind
  let res = select(0.0, RESID, bwRnd(i, salt() + 1u) < 0.35 && V > 10.0 * RESID);
  let qq = q + st;
  var k2 = 5u; var gone = false; var done = false;
  if (inG(qq, L)) {
    let j = cellIdx(k, qq); let gj = geo[j];
    if (bwSurf(gj)) {
      let kq = bwProjOf(nrmOf(gj).xyz);
      if (kq == k && abs(bwDepth(gj) - bwDepth(g)) < 2.5 * c) { put(j, V - res, np - vec2f(st), v2); done = true; }
      else if (kq != k) { k2 = kq; }
    }
  }
  if (!done) {
    // around an edge, onto the face another grid owns: the one the drop's surface turns onto, or failing that the
    // one facing the way it runs
    if (k2 == 5u) { k2 = bwProjOf(t3); }
    if (k2 < 5u && k2 != k && dot(t3, t3) > 0.5) {
      let P3 = A * (L.x + (f32(q.x) + 0.5 + np.x) * c) + B * (L.y + (f32(q.y) + 0.5 + np.y) * c) + D * bwDepth(g) + t3 * c;
      let A2 = bwAxis(k2, 0u); let B2 = bwAxis(k2, 1u); let D2 = bwAxis(k2, 2u); let L2 = U.L[k2];
      let u = vec2f(dot(P3, A2) - L2.x, dot(P3, B2) - L2.y) / c;
      let q2 = vec2i(floor(u));
      if (inG(q2, L2)) {
        let j2 = cellIdx(k2, q2); let g2 = geo[j2];
        if (bwSurf(g2) && bwProjOf(nrmOf(g2).xyz) == k2 && abs(bwDepth(g2) - dot(P3, D2)) < 3.0 * c) {
          put(j2, V - res, u - vec2f(q2) - 0.5, vec2f(dot(t3, A2), dot(t3, B2)) * length(v2)); done = true;
        }
      }
    }
  }
  if (!done) {
    // an edge with nothing beyond: the contact line pins on it (Gibbs) until the drop is driven well past its
    // pinning, and then it sheds (off a trailing edge in the air, or drips)
    if (kf > 2.5) { gone = true; }
    else { put(i, V, clamp(np, vec2f(-0.49), vec2f(0.49)), vec2f(0.0)); return; }
  }
  if (res > 0.0) { put(i, res, p, vec2f(0.0)); }
  flags[i] = select(1u, 3u, gone);
}

@compute @workgroup_size(64) fn resolve(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= u32(U.cell.w)) { return; }
  let e = owned[gid.x]; let k = e >> 29u; let i = e & 0x1FFFFFFFu;
  let base = u32(U.cell.z);
  let a = i * 5u;
  // (what came to the cell; most cells get nothing, and their sums stay at zero)
  let wv = atomicLoad(&acc[a]);
  var V = 0.0; var o = vec2f(0.0); var vel = vec2f(0.0);
  if (wv != 0) {
    atomicStore(&acc[a], 0);
    let px = atomicExchange(&acc[a + 1u], 0); let py = atomicExchange(&acc[a + 2u], 0);
    let vx = atomicExchange(&acc[a + 3u], 0); let vy = atomicExchange(&acc[a + 4u], 0);
    V = f32(wv) * 1e-4;
    o = vec2f(f32(px), f32(py)) / (f32(wv) * 32.0); vel = vec2f(f32(vx), f32(vy)) / (f32(wv) * 64.0);
  }
  let fl = flags[i];
  if (fl != 0u) { flags[i] = 0u; }
  let g = geo[i]; let n = normalize(unpack4x8snorm(g.y).xyz);
  let sa = salt();
  let c = U.cell.x;
  // (the true area of the surface under the cell, steeper than its grid's plane)
  let area = c * c / max(dot(n, bwAxis(k, 2u)), 0.35);
  var tr = 0.0;
  if (U.step.z > 0.5) {
    // a fresh slot: beads as steady rain leaves them, about half the panel under them, each up to the size the
    // slope lets it hold before it runs (Furmidge: pinning against its weight along the surface), at most 5 mm across
    V = 0.0; o = vec2f(0.0); vel = vec2f(0.0);
    let gt = length(vec3f(0.0, -9.81, 0.0) - n * dot(n, vec3f(0.0, -9.81, 0.0)));
    let rc = min(sqrt(PIN / (1000.0 * max(gt, 0.3) * BW_CAP * 3.14159265)), 2.5e-3);
    if (bwRnd(i, sa + 9u) < 0.6 * U.car.w) {
      let h = bwRnd(i, sa + 10u);
      let rr = rc * mix(0.3, 0.9, h * h);
      V = BW_CAP * 3.14159265 * pow(rr * 1e3, 3.0);
      o = vec2f(bwRnd(i, sa + 11u), bwRnd(i, sa + 12u)) - 0.5;
    }
  } else {
    let s0 = state[base + i];
    tr = bwTrail(s0) * U.step.w;
    tr = select(tr, 0.0, tr < 0.02);
    // a drop that ran out of the cell (or runs in it) leaves it wet: a trail that later drops follow
    if ((fl & 1u) != 0u || dot(vel, vel) > 2.5e-5) { tr = 1.0; }
    // the rain landing: the volume the surface sweeps up (rain falling and the car running into it, and the spray
    // of the cars ahead), unless a roof stands over the car
    let oc = (U.car.xz - U.occ.xy) * U.occ.z;
    var open = 1.0;
    if (U.occ.w > 0.5 && all(oc > vec2f(0.0)) && all(oc < vec2f(1.0))) {
      let dim = vec2i(textureDimensions(rainOcc));
      let top = RAIN_TOP - textureLoad(rainOcc, clamp(vec2i(oc * vec2f(dim)), vec2i(0), dim - 1), 0) * RAIN_RANGE;
      open = smoothstep(-1.5, -0.4, U.car.y + 1.0 - top);
    }
    let flux = open * (U.rain.w * max(-dot(n, U.rain.xyz), 0.0) + U.spray.w * max(-dot(n, U.spray.xyz), 0.0));
    if (bwRnd(i, sa + 3u) < flux * area * U.step.x * 1e9 / U.drop.z) {
      let h = bwRnd(i, sa + 4u);
      // (a drop of the Marshall-Palmer sizes, U.drop.x mm across on average; what it leaves after it splashes, at
      // the speed it meets the panel)
      let d = wcDiameter(U.drop.x, h);
      let vi = wcLanded(0.0, false, d, max(-dot(n, U.rain.xyz), 0.0), bwRnd(i, sa + 7u));
      let oi = vec2f(bwRnd(i, sa + 5u), bwRnd(i, sa + 6u)) - 0.5;
      // (it joins the bead there if it lands on it; elsewhere it splashes into the fine beads the shader draws
      // between the cells' drops: a raindrop hitting a waxed panel breaks into a crown of droplets)
      if (V < BW_MIN || length(oi - o) * c < bwRadius(V) + 0.5e-3 * d) {
        o = (o * V + oi * vi) / (V + vi); vel *= V / (V + vi); V += vi;
      }
    }
    V = max(V - U.drop.w, 0.0);
    // (a dry cell that stays dry: nothing to write)
    if (V < BW_MIN && tr == 0.0 && s0.x == 0u) { return; }
  }
  if (V < BW_MIN) { V = 0.0; o = vec2f(0.0); vel = vec2f(0.0); }
  state[base + i] = bwPack(V, tr, o, vel);
}`;

// The car shader's part (cars.js): the grids of this model as constants, and the drops over a point of the bodywork.
function bodyWaterWgsl(L) {
  const g = (k) => L.proj[k];
  const n = (x) => (Number.isInteger(x) ? x.toFixed(1) : String(x));
  return `
${WGSL_BW_COMMON}
const BW_C = ${n(L.c)};
fn bwGrid(k: u32) -> vec4f {
  switch k {
${[0, 1, 2, 3].map((k) => `    case ${k}u: { return vec4f(${n(g(k).a0)}, ${n(g(k).b0)}, ${n(g(k).W)}, ${n(g(k).H)}); }`).join('\n')}
    default: { return vec4f(${n(g(4).a0)}, ${n(g(4).b0)}, ${n(g(4).W)}, ${n(g(4).H)}); }
  }
}
fn bwFirst(k: u32) -> u32 { var o = array<u32, 5>(${[0, 1, 2, 3, 4].map((k) => g(k).off + 'u').join(', ')}); return o[k]; }
struct BwLayer { slope: vec2f, cover: f32, unres: f32, trail: f32, ridge: vec2f, ok: bool, k: u32 }
// The simulated drops over the point lp (model space) of normal nm, the pixel's footprint fw (m) on the grid; base:
// the car's slot in the water state. As beadLayer: slope (in the grid's axes) of the highest cap, the share of
// the pixel a resolved drop covers, and of the surface under drops too small to resolve; and the wet trail there.
fn bwLayer(lp: vec3f, nm: vec3f, fw3: vec3f, base: u32) -> BwLayer {
  var o: BwLayer; o.ok = false;
  let k = bwProjOf(nm);
  if (k > 4u) { return o; }
  o.k = k;
  let L = bwGrid(k); let A = bwAxis(k, 0u); let B = bwAxis(k, 1u); let D = bwAxis(k, 2u);
  let gp = vec2f(dot(lp, A) - L.x, dot(lp, B) - L.y) / BW_C;
  let q = vec2i(floor(gp));
  let W = i32(L.z);
  if (any(q < vec2i(0)) || q.x >= W || q.y >= i32(L.w)) { return o; }
  let f0 = bwFirst(k);
  let gg = bwGeo[f0 + u32(q.y * W + q.x)];
  // (a surface hidden from this side under another, such as the floor under a sidepod: no grid holds it)
  if (!bwSurf(gg) || abs(dot(lp, D) - bwDepth(gg)) > 0.01 + 2.0 * BW_C) { return o; }
  o.ok = true;
  let fw = max(length(vec2f(dot(fw3, abs(A)), dot(fw3, abs(B)))), 1e-6);
  let f = gp - vec2f(q) - 0.5;
  var bh = 0.0; var unres = 0.0; var tr = 0.0; var tg = vec2f(0.0);
  for (var dj = -1; dj <= 1; dj++) {
    for (var di = -1; di <= 1; di++) {
      let qq = q + vec2i(di, dj);
      if (any(qq < vec2i(0)) || qq.x >= W || qq.y >= i32(L.w)) { continue; }
      let s = bwWater[base + f0 + u32(qq.y * W + qq.x)];
      // the trail, interpolated between the cells' centres (a tent), and its slope
      let e = f - vec2f(f32(di), f32(dj));
      let te = max(1.0 - abs(e), vec2f(0.0));
      let t = bwTrail(s);
      tr += t * te.x * te.y;
      tg += t * vec2f(-sign(e.x) * step(abs(e.x), 1.0) * te.y, -sign(e.y) * step(abs(e.y), 1.0) * te.x);
      let V = bwVol(s);
      if (V < BW_MIN) { continue; }
      let r = min(bwRadius(V) / BW_C, 1.0);
      var d = e - bwOff(s);
      // resolved when it spans a pixel and a half; smaller ones only take the gloss off the coat, their share spread
      // over the cells around them by a tent (the expected cover, without the cells' squares showing)
      let kd = smoothstep(0.75, 1.75, r * BW_C / fw);
      let tent = max(1.0 - abs(d), vec2f(0.0));
      unres += (1.0 - kd) * 3.14159 * r * r * tent.x * tent.y;
      if (kd <= 0.0) { continue; }
      // a running drop: its head round, a tail drawn out behind it the faster it runs
      let vel = bwVel(s); let sp = length(vel);
      if (sp > 0.005) {
        let dir = vel / sp; let a = dot(d, dir);
        let stretch = 1.0 + min(sp * 6.0, 1.6);
        d += dir * (select(a, a / stretch, a < 0.0) - a);
      }
      let dl = length(d);
      if (dl >= r) { continue; }
      // (a cap of 85 degrees)
      let Rs = r / 0.9962;
      let hh = sqrt(Rs * Rs - dl * dl) - Rs * 0.0872;
      if (hh * kd > bh) { bh = hh * kd; o.slope = d / Rs * kd; o.cover = kd; }
    }
  }
  // the trail: a thin film where the drops ran, its ridge across a rivulet a slight lens
  o.trail = tr;
  o.ridge = -tg * 0.12 * smoothstep(0.75, 1.75, BW_C / fw);
  o.unres = min(unres, 1.0);
  return o;
}`;
}

class BodyWater {
  constructor(models, count) {
    this.models = models; this.count = count;
    this.layouts = models.map(layoutOf);
    this.nmax = Math.max(...this.layouts.map((l) => l.cells));
    this.bakes = []; this.bakeMs = [];
    this.slot = Array.from({ length: SLOTS }, () => ({ car: -1, model: -1, w: 0, acc: 0, fresh: false, group: null }));
    this.info = new Float32Array(count * 4);
    this.kin = new Float32Array(count * 8);        // per car: world velocity (3), smoothed acceleration (3), valid
    this.u = new Float32Array(SLOTS * 64);
    this.seed = 0;
    this.enabled = true;
  }
  // GPU buffers shared by every model: the water state of all slots, the per-car record the car shader reads
  initGpu() {
    this.state = storageBuffer('body-water', this.nmax * SLOTS * 8);
    this.accBuf = storageBuffer('body-water-acc', this.nmax * 20);
    this.flagBuf = storageBuffer('body-water-flags', this.nmax * 4);
    this.infoBuf = storageBuffer('body-water-cars', this.info.byteLength);
    this.info.fill(0); for (let i = 0; i < this.count; i++) this.info[i * 4] = -1;
    gpu.device.queue.writeBuffer(this.infoBuf, 0, this.info);
    this.U = buffer('body-water-u', SLOTS * 256, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    this.stepU = uniformBuffer('body-water-steps', 256 * MAX_STEPS);
    const st = new Float32Array(64 * MAX_STEPS);
    for (let k = 0; k < MAX_STEPS; k++) st[k * 64] = k;
    gpu.device.queue.writeBuffer(this.stepU, 0, st);
    const m = shader('body-water', SIM_CS);
    this.pMove = computePipeline({ label: 'body-water-move', layout: 'auto', compute: { module: m, entryPoint: 'spread' } });
    this.pResolve = computePipeline({ label: 'body-water-resolve', layout: 'auto', compute: { module: m, entryPoint: 'resolve' } });
    return Promise.all([this.pMove, this.pResolve]).then(([a, b]) => { this.pMove = a; this.pResolve = b; });
  }
  // the model's grids, baked from its mesh (once, at load; the reflections' simplified mesh will do, within a cell or
  // two of the drawn one): its geometry buffer for the car shader
  bake(idx, mesh = this.models[idx].body) {
    const t0 = performance.now();
    const b = bake(mesh, this.layouts[idx]);
    this.bakeMs[idx] = +(performance.now() - t0).toFixed(1);
    b.geoBuf = storageBuffer(`body-water-geo-${idx}`, b.geo);
    b.activeBuf = storageBuffer(`body-water-active-${idx}`, b.active);
    b.count = b.active.length;
    delete b.geo;
    this.bakes[idx] = b;
    return b.geoBuf;
  }
  wgsl(idx) { return bodyWaterWgsl(this.layouts[idx]); }

  _group(s, k) {
    const sl = this.slot[s], b = this.bakes[sl.model];
    const res = (p, entry) => entryBindGroup(p, SIM_CS, entry, [
      { buffer: this.U, offset: s * 256, size: 256 }, { buffer: this.stepU, offset: 256 * k, size: 16 },
      this.state, this.accBuf, this.flagBuf, b.geoBuf, b.activeBuf, this.occView,
    ], 'body-water');
    return [res(this.pMove, 'spread'), res(this.pResolve, 'resolve')];
  }

  // Each frame, before the cars are drawn: which cars to simulate, the forces on their water, the substeps.
  update(cars, renderer, view, enc) {
    if (!this.state || !this.pMove?.getBindGroupLayout) return;
    const d = gpu.device, vd = view.data, dt = Math.min(vd[V.camFwd + 3] || 1 / 60, 0.1);
    const wet = renderer.wetness || 0, rain = renderer.rain || 0;
    const body = cars.body, IF = body.length / cars.count;
    const n = Math.min(cars.visible, this.count);
    const cx = view.pos[0], cy = view.pos[1], cz = view.pos[2];
    if (!this.occView) this.occView = renderer.rainTex.createView();
    // the cars' motion: world velocity from this frame's and the last frame's poses, acceleration smoothed over about
    // a tenth of a second (the water feels the braking and the cornering, not the frame-to-frame jitter)
    const kin = this.kin;
    for (let i = 0; i < n; i++) {
      const o = i * IF, K = i * 8;
      const v = [(body[o + 3] - body[o + 15]) / dt, (body[o + 7] - body[o + 19]) / dt, (body[o + 11] - body[o + 23]) / dt];
      const sp = Math.hypot(v[0], v[1], v[2]);
      if (sp > 150 || !kin[K + 6]) { kin.set([v[0], v[1], v[2], 0, 0, 0, 1], K); if (sp > 150) kin.fill(0, K, K + 3); continue; }
      const a = 1 - Math.exp(-dt / 0.12);
      for (let e = 0; e < 3; e++) {
        const acc = clamp((v[e] - kin[K + e]) / dt, -60, 60);
        kin[K + 3 + e] += (acc - kin[K + 3 + e]) * a; kin[K + e] = v[e];
      }
    }
    // the nearest cars (the camera's own first) take the slots; a car leaving one fades back to the shader's beads
    // first, and one taking it fades in from them
    const active = wet > 0.001 && this.enabled;
    const dist = [];
    if (active) for (let i = 0; i < n; i++) { const o = i * IF; dist.push([Math.hypot(body[o + 3] - cx, body[o + 7] - cy, body[o + 11] - cz), i]); }
    dist.sort((p, q) => p[0] - q[0]);
    const want = new Set(dist.slice(0, SLOTS).filter((p) => p[0] < 60).map((p) => p[1]));
    for (const sl of this.slot) {
      if (sl.car >= 0 && (!want.has(sl.car) || cars.modelIndex[sl.car] !== sl.model || sl.car >= n)) {
        sl.w = Math.max(0, sl.w - dt / 0.6);
        if (sl.w === 0 || cars.modelIndex[sl.car] !== sl.model || sl.car >= n) sl.car = -1;
      } else if (sl.car >= 0) { sl.w = Math.min(1, sl.w + dt / 0.6); want.delete(sl.car); }
    }
    for (const sl of this.slot) if (sl.car >= 0) want.delete(sl.car);
    for (const sl of this.slot) {
      if (sl.car >= 0 || !want.size) continue;
      const car = want.values().next().value; want.delete(car);
      const mi = cars.modelIndex[car];
      if (!this.bakes[mi]) continue;
      sl.car = car; sl.w = 0; sl.acc = 0; sl.fresh = true;
      if (sl.model !== mi) { sl.model = mi; sl.groups = null; }
    }
    // per car: its slot's first cell (-1: none) and how far the simulated water has taken over from the beads
    const info = this.info;
    for (let i = 0; i < this.count; i++) { info[i * 4] = -1; info[i * 4 + 1] = 0; }
    if (this.shade !== false) this.slot.forEach((sl, s) => { if (sl.car >= 0 && !sl.fresh) { info[sl.car * 4] = s * this.nmax; info[sl.car * 4 + 1] = sl.w; } });
    d.queue.writeBuffer(this.infoBuf, 0, info);
    if (!active && this.slot.every((sl) => sl.car < 0)) return;

    const u = this.u;
    this.seed = (this.seed + 1) % 65536;
    const jobs = [];
    for (let s = 0; s < SLOTS; s++) {
      const sl = this.slot[s];
      if (sl.car < 0) continue;
      const L = this.layouts[sl.model], B = this.bakes[sl.model], o = sl.car * IF, K = sl.car * 8, U = s * 64;
      // the car's rotation (rows of world = R local): world vectors into the car
      const R = [body[o], body[o + 1], body[o + 2], body[o + 4], body[o + 5], body[o + 6], body[o + 8], body[o + 9], body[o + 10]];
      const toCar = (x, y, z) => [R[0] * x + R[3] * y + R[6] * z, R[1] * x + R[4] * y + R[7] * z, R[2] * x + R[5] * y + R[8] * z];
      const vel = toCar(kin[K], kin[K + 1], kin[K + 2]);
      const ge = toCar(-kin[K + 3], -9.81 - kin[K + 4], -kin[K + 5]);
      const speed = Math.max(0, -vel[2]);
      // substeps: 60 a second at rest (drops creep at cm/s), up to 180 when the air drives them (most of a cell a
      // step); half that for a car far enough off that its drops are a pixel or two
      const far = Math.hypot(body[o + 3] - cx, body[o + 7] - cy, body[o + 11] - cz) > 15 ? 0.5 : 1;
      const hz = (60 + 120 * clamp((speed - 3) / 22, 0, 1)) * far;
      let steps = 0;
      if (sl.fresh) steps = 0;
      else { sl.acc += dt * hz; steps = Math.min(MAX_STEPS, Math.floor(sl.acc)); sl.acc -= Math.floor(sl.acc); }
      for (let k = 0; k < 5; k++) { const G = L.proj[k]; u.set([G.a0, G.b0, G.W, G.H], U + k * 4); u[U + 20 + k] = G.off; }
      u.set([L.c, 1 / L.c, s * this.nmax, B.count], U + 28);
      u.set([ge[0], ge[1], ge[2], speed], U + 32);
      // rain: RAIN_MAX at its heaviest, falling at 5 m/s, met by the car
      const lwc = rain * RAIN_MAX / 3.6e6 / 5;
      const rv = toCar(0, -5, 0);
      u.set([rv[0] - vel[0], rv[1] - vel[1], rv[2] - vel[2], lwc], U + 36);
      // the spray of the cars ahead in the same stretch of road: water hanging in the air behind each, more the faster
      // it goes, thinning over a few tens of metres and spreading as it goes (Gaylard et al. 2017)
      let spray = 0;
      for (let j = 0; j < n; j++) {
        if (j === sl.car) continue;
        const p = j * IF, rel = toCar(body[p + 3] - body[o + 3], body[p + 7] - body[o + 7], body[p + 11] - body[o + 11]);
        const ahead = -rel[2];
        if (ahead < 3 || ahead > 80 || Math.abs(rel[0]) > 1.2 + 0.08 * ahead) continue;
        const sj = Math.hypot(kin[j * 8], kin[j * 8 + 1], kin[j * 8 + 2]);
        spray += (sj / 60) ** 2 * Math.exp(-ahead / 25);
      }
      u.set([-vel[0], -vel[1], -vel[2], wet * 1.2e-6 * Math.min(spray, 2)], U + 40);
      u.set([1 / hz, this.seed, sl.fresh ? 1 : 0, Math.exp(-(1 / hz) / (rain > 0.02 ? 3.5 : 1.5))], U + 44);
      u.set([body[o + 3], body[o + 7], body[o + 11], wet], U + 48);
      const vr = V.rain;
      // (the raindrops of the Marshall-Palmer distribution at this rain: mean diameter 1 / Lambda, mean volume pi / Lambda^3)
      const Lm = 4.1 * Math.max(rain * RAIN_MAX, 0.05) ** -0.21;
      u.set([vd[vr], vd[vr + 1], vd[vr + 2], vd[vr + 3], 1 / Lm, 0, Math.PI / Lm ** 3, (rain > 0.01 ? 2e-3 : 1.5e-2) / hz], U + 52);
      if (!sl.groups) sl.groups = Array.from({ length: MAX_STEPS }, (_, k) => this._group(s, k));
      const runs = sl.fresh ? 1 : steps;
      if (sl.fresh) enc.clearBuffer(this.state, s * this.nmax * 8, this.nmax * 8);
      if (runs) { d.queue.writeBuffer(this.U, s * 256, u, U, 64); jobs.push([sl, runs, Math.ceil(B.count / 64), sl.fresh]); }
      sl.fresh = false;
    }
    if (!jobs.length) return;
    const pass = enc.beginComputePass({ label: 'body-water' });
    for (const [sl, runs, wg, fresh] of jobs) {
      for (let k = 0; k < runs; k++) {
        if (!fresh) { pass.setPipeline(this.pMove); pass.setBindGroup(0, sl.groups[k][0]); pass.dispatchWorkgroups(wg); }
        pass.setPipeline(this.pResolve); pass.setBindGroup(0, sl.groups[k][1]); pass.dispatchWorkgroups(wg);
      }
    }
    pass.end();
  }
}

export { BodyWater };
