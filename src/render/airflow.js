// Air flow around the camera: the wind, and the wakes the cars stir into it, solved on a grid every frame.
// Spray, dust, smoke and rain (particles.js, rain.js) move through this field rather than along scripted drifts.
//
// The solver is Stam's "Stable Fluids" (SIGGRAPH 1999) on a box of 128 x 24 x 128 cells of 0.5 m (64 x 12 x 64 m) that
// follows the car the camera watches: semi-Lagrangian advection of the velocity by itself (unconditionally stable at
// any time step), then a pressure projection that makes the flow divergence-free (a Poisson equation, relaxed with
// Jacobi iterations warm-started from the last frame's pressure). Semi-Lagrangian advection on a coarse grid smears
// small eddies away; vorticity confinement (Fedkiw, Stam & Jensen 2001, "Visual simulation of smoke") puts back a
// force along grad|w| x w that spins the surviving vortices up again, so a car's tip vortices survive tens of metres
// instead of dissolving in two cells.
//
// The box is addressed toroidally: a cell's texel is its global grid index modulo the box, so when the box slides
// with the car nothing is copied. A cell that has just entered the box starts from the ambient wind; advection reads
// last frame's field through last frame's origin.
//
// Each car acts on the grid as a moving source (an immersed-boundary or Brinkman penalisation of the field toward the
// body's velocity: Angot, Bruneau & Fabrie 1999):
// - Its body: the air inside the car's box moves with the car, and the projection pushes the air around it aside.
// - Its near wake, a thin slab laid behind the rear wing every frame:
//   - The velocity deficit: the air the car drags along. The car's drag is the momentum it leaves in the wake, so
//     the mean deficit over a wake of the car's width and wing height is CdA / (2 A_wake) of the speed: 0.3 for a
//     2026 F1 car (CdA 1.2 m^2 over 2 m x 1 m), and over half of it on the centre line, the "locally above 50%" that
//     Wilson, Dominy & Straker measured in a race car's wake, reproduced in the tunnel by a bluff-body wake generator
//     (SAE 2008-01-0658: a trailing vortex pair, turbulence intensities over 40%).
//   - The rear wing's counter-rotating tip vortices. An inverted wing's vortices turn so that the air between them
//     rises; each one carries the wing's circulation, Gamma = L_wing / (rho U b) by Kutta-Joukowski (a third of the
//     car's downforce on a 1.23 m span: about 45 m^2/s at 300 km/h). They pull the flow up from close to the ground
//     into the rising "mushroom" the FIA's Tombazis described, and drive each other upward at Gamma / (2 pi b), some 5
//     m/s, so the wake climbs a few metres within the first 40 m behind the car (Newbon, Sims-Williams & Dominy 2017,
//     SAE 2017-01-1546: the deficit is swept up around the vortex cores into a mushroom).
//   - The diffuser's upwash: the floor's air leaves up its ramp (about 15-20 degrees), at its share of the speed.
// The grid then carries the wake on: it rolls up, rises, spreads and decays by itself.
//
// Consumers include WGSL_AIR and bind airU (AirU), airVel (texture_3d), airRep (sampler, linear repeat) and
// groundTex (texture_2d<f32>, rg32float: road height and surface type over a 64 x 64 m map of 1 m cells).
import { gpu, texture, uniformBuffer, sampler, computePassPipeline, entryBindGroup } from '../gpu/device.js';

const AN = [128, 24, 128];        // cells
const AH = 0.5;                   // cell (m)
const GN = 64, GH = 1;            // ground map: cells per side, cell (m)
const MAX_CARS = 24;
const JACOBI = 12;                // (even: the result ends in the first pressure texture)
const CAR_F = 28;                 // floats per car in the uniform
const PUSH_CH = 6;                // the particles' source channels holding their push on the air (particles.js NCH)
const ACC_UNIT = 65536;           // (their fixed point, per m/s)

const WGSL_AIR = /* wgsl */`
const AN = vec3i(${AN[0]}, ${AN[1]}, ${AN[2]});
const AH = ${AH.toFixed(2)};
const GN = ${GN};
// A car, for the air and for anything that lands on it: its frame at the rear axle on the road and its size.
// p: the rear axle's midpoint on the road, w = speed; f: forward, w = half width; u: up, w = height;
// r: right, w = rear overhang (m behind the axle to the wing's trailing edge); v: velocity, w = length ahead of the axle;
// k: x = wake deficit (fraction of the speed), y = wing circulation (m^2/s), z = half the wing span, w = wing height;
// b: x = the body's half width (an open-wheel car's body runs between its wheels, which stand in free air)
struct AirCar { p: vec4f, f: vec4f, u: vec4f, r: vec4f, v: vec4f, k: vec4f, b: vec4f }
struct AirU {
  org: vec4f,      // the box's first cell (global grid index), w = 1 once the field is valid
  prev: vec4f,     // last frame's, w = dt
  wind: vec4f,     // ambient air velocity (m/s), w = car count
  prm: vec4f,      // x vorticity confinement, y turbulent decay time (s), z diffuser angle (sin), w = 1: reset
  gorg: vec4f,     // ground map's first cell (global xz, 1 m cells), z = 1 when it holds anything
  cars: array<AirCar, ${MAX_CARS}>,
}
fn airWrap(g: vec3i) -> vec3i { return ((g % AN) + AN) % AN; }
// inside the box, a margin of m cells from its faces
fn airInside(p: vec3f, m: f32) -> bool {
  let c = p / AH - airU.org.xyz;
  return airU.org.w > 0.5 && all(c >= vec3f(m)) && all(c <= vec3f(AN) - m);
}
// the air's velocity at p (m/s): the solved field inside the box, the wind outside it
fn airAt(p: vec3f) -> vec3f {
  if (!airInside(p, 1.0)) { return airU.wind.xyz; }
  let u = textureSampleLevel(airVel, airRep, p / AH / vec3f(AN), 0.0).xyz;
  // (a band of two cells blends into the wind toward the faces, where the box is relaxed to it)
  let c = p / AH - airU.org.xyz;
  let e = min(min(c, vec3f(AN) - c).x, min(c, vec3f(AN) - c).z);
  return mix(airU.wind.xyz, u, sat((e - 1.0) / 2.0));
}
// The road under a point: (height, surface: 0 asphalt, 1 kerb, 2 grass, 3 gravel, 4 run-off), bilinear in height;
// (-1e9, 0) off the map.
fn groundAt(xz: vec2f) -> vec2f {
  let c = xz - airU.gorg.xy - 0.5;
  if (airU.gorg.z < 0.5 || any(c < vec2f(0.0)) || any(c > vec2f(f32(GN) - 1.0))) { return vec2f(-1e9, 0.0); }
  let i = vec2i(floor(c)); let f = c - vec2f(i);
  let g0 = vec2i(airU.gorg.xy) + i;
  let w = vec2i(GN);
  let a = textureLoad(groundTex, ((g0 % w) + w) % w, 0).xy;
  let b = textureLoad(groundTex, (((g0 + vec2i(1, 0)) % w) + w) % w, 0).xy;
  let cc = textureLoad(groundTex, (((g0 + vec2i(0, 1)) % w) + w) % w, 0).xy;
  let d = textureLoad(groundTex, (((g0 + vec2i(1, 1)) % w) + w) % w, 0).xy;
  let h = mix(mix(a.x, b.x, f.x), mix(cc.x, d.x, f.x), f.y);
  let ty = select(select(a.y, b.y, f.x > 0.5), select(cc.y, d.y, f.x > 0.5), f.y > 0.5);
  return vec2f(h, ty);
}
// the car box a point is inside (-1: none), with the point in that car's frame (x right, y up, z behind the axle)
fn carHit(p: vec3f, q: ptr<function, vec3f>) -> i32 {
  let n = i32(airU.wind.w);
  for (var k = 0; k < n; k++) {
    let c = airU.cars[k];
    let d = p - c.p.xyz;
    let l = vec3f(dot(d, c.r.xyz), dot(d, c.u.xyz), -dot(d, c.f.xyz));
    if (abs(l.x) < c.b.x && l.y > 0.05 && l.y < c.u.w && l.z > -c.v.w && l.z < c.r.w) { *q = l; return k; }
  }
  return -1;
}`;

const CODE = /* wgsl */`
${'' /* (WGSL_COMMON is prepended by the caller below) */}
@group(0) @binding(0) var<uniform> airU: AirU;
@group(0) @binding(1) var airVel: texture_3d<f32>;           // last frame's field (advect) / this frame's stages
@group(0) @binding(2) var airRep: sampler;
@group(0) @binding(3) var groundTex: texture_2d<f32>;
@group(0) @binding(4) var velOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(5) var curlTex: texture_3d<f32>;
@group(0) @binding(6) var curlOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(7) var presTex: texture_3d<f32>;
@group(0) @binding(8) var presOut: texture_storage_3d<r32float, write>;
@group(0) @binding(9) var divTex: texture_3d<f32>;
@group(0) @binding(10) var divOut: texture_storage_3d<r32float, write>;
@group(0) @binding(11) var heatTex: texture_3d<f32>;         // the media carried by this air (particles.js): y the hot gas's temperature excess (K)
@group(0) @binding(12) var<storage, read> push: array<i32>;   // the particles' sources (particles.js): channels 6-8 their push on the air
${WGSL_AIR}
const PUSH_CH = ${PUSH_CH}u;
const PUSH_SCALE = ${(1 / ACC_UNIT).toExponential(6)};        // (fixed point: m/s per unit)

fn cellOf(id: vec3u) -> vec3i { let o = vec3i(airU.org.xyz); return o + airWrap(vec3i(id) - o); }
fn worldOf(g: vec3i) -> vec3f { return (vec3f(g) + 0.5) * AH; }
// the texel of a neighbouring global cell, clamped to the box (a one-sided difference at its faces)
fn nb(g: vec3i, d: vec3i) -> vec3i { let o = vec3i(airU.org.xyz); return airWrap(clamp(g + d, o, o + AN - 1)); }
fn solid(g: vec3i) -> bool { let p = worldOf(g); return p.y < groundAt(p.xz).x; }

// Lamb-Oseen vortex: the velocity a line vortex of circulation gam induces at offset d (in its cross plane) with a
// viscous core of radius rc (the 0.5 m grid cannot hold the few-centimetre core of a real tip vortex: rc is the
// grid's).
fn lambOseen(d: vec2f, gam: f32, rc: f32) -> vec2f {
  let r2 = max(dot(d, d), 1e-4);
  return vec2f(-d.y, d.x) * (gam / (6.2831853 * r2) * (1.0 - exp(-r2 / (rc * rc))));
}

@compute @workgroup_size(4, 4, 4) fn advect(@builtin(global_invocation_id) id: vec3u) {
  if (any(vec3i(id) >= AN)) { return; }
  let g = cellOf(id);
  let p = worldOf(g);
  let dt = airU.prev.w;
  let wind = airU.wind.xyz;
  var u = wind;
  let po = vec3i(airU.prev.xyz);
  let inPrev = airU.org.w > 0.5 && airU.prm.w < 0.5 && all(g >= po) && all(g < po + AN);
  if (inPrev) {
    // second-order (midpoint) backtrace through last frame's field, read through last frame's origin
    let u0 = textureLoad(airVel, vec3i(id), 0).xyz;
    let pm = p - 0.5 * dt * u0;
    let cm = pm / AH - airU.prev.xyz;
    let um = select(wind, textureSampleLevel(airVel, airRep, pm / AH / vec3f(AN), 0.0).xyz, all(cm >= vec3f(1.0)) && all(cm <= vec3f(AN) - 1.0));
    let pb = p - dt * um;
    let cb = pb / AH - airU.prev.xyz;
    if (all(cb >= vec3f(1.0)) && all(cb <= vec3f(AN) - 1.0)) { u = textureSampleLevel(airVel, airRep, pb / AH / vec3f(AN), 0.0).xyz; }
    // Buoyancy of the hot gas the tyres give off (tyre smoke): its temperature excess, a field the air itself carries
    // (particles.js media), lifts it at g dT / T (the Boussinesq approximation, as in Fedkiw et al. 2001).
    let dT = textureLoad(heatTex, vec3i(id), 0).y;
    u.y += dt * 9.81 * clamp(dT, 0.0, 300.0) / 288.0;
    // The push of what the cars throw into the air (two-way coupling, the particle-source-in-cell method of Crowe,
    // Sharma & Stock 1977): the drag the drops and the thrown dust felt last frame, given back to the air of the cell
    // as momentum over its mass, rho_a V. A tyre throws tens of litres of water a second; slowing down in the air it
    // drives the air up and back with it, which is part of what lifts a spray plume (and a dust cloud) above the wake.
    let NA = u32(AN.x * AN.y * AN.z);
    let li = (id.z * u32(AN.y) + id.y) * u32(AN.x) + id.x;
    let pv = vec3f(f32(push[PUSH_CH * NA + li]), f32(push[(PUSH_CH + 1u) * NA + li]), f32(push[(PUSH_CH + 2u) * NA + li])) * PUSH_SCALE;
    u += clamp(pv, vec3f(-30.0), vec3f(30.0));
  }
  // Turbulence the grid cannot resolve drains the wake's energy: relax toward the wind over a few seconds (behind a
  // race car the dirty air is felt for a second or so, 20-40 m at speed).
  u = wind + (u - wind) * exp(-dt / airU.prm.y);
  // the cars
  let n = i32(airU.wind.w);
  for (var k = 0; k < n; k++) {
    let c = airU.cars[k];
    let d = p - c.p.xyz;
    let U = c.p.w;
    let lz = -dot(d, c.f.xyz);                 // behind the rear axle
    let lx = dot(d, c.r.xyz);
    let ly = dot(d, c.u.xyz);
    let hw = c.f.w; let ht = c.u.w; let rear = c.r.w; let front = c.v.w;
    let Ls = max(0.75, U * dt * 1.25);         // the slab laid this frame: a little longer than a frame's travel
    if (lz < -front - 1.0 || lz > rear + Ls + 0.5 || abs(lx) > hw + 2.0 || ly < -0.5 || ly > ht + 2.5) { continue; }
    // body: the air in it moves with the car
    let inBody = smoothstep(0.35, 0.0, max(max(abs(lx) - c.b.x, max(-front - lz, lz - rear)), max(ly - ht, -ly)));
    u = mix(u, c.v.xyz, inBody);
    // near wake
    let s = (lz - rear) / Ls;
    if (s > -0.2 && s < 1.0 && U > 3.0) {
      let wing = vec2f(c.k.z, c.k.w);
      // deficit: a Gaussian across the wake, the car's width and wing height
      let gx = exp(-sq(lx / (0.85 * hw)));
      let gy = exp(-sq((ly - 0.45 * ht) / (0.65 * ht)));
      var tgt = wind + c.v.xyz * (c.k.x * gx * gy);
      // tip vortices: left +Gamma, right -Gamma (in the right-up plane the air between them rises)
      let cross = lambOseen(vec2f(lx + wing.x, ly - wing.y), c.k.y, 0.4) + lambOseen(vec2f(lx - wing.x, ly - wing.y), -c.k.y, 0.4);
      tgt += c.r.xyz * cross.x + c.u.xyz * cross.y;
      // diffuser upwash, low behind the floor between the rear wheels
      let gd = exp(-sq(lx / (0.7 * hw))) * exp(-sq(ly / 0.35));
      tgt += c.u.xyz * (U * (1.0 - c.k.x) * airU.prm.z * gd);
      // imposed across the slab's cross-section, softly at its edges
      let m = smoothstep(-0.2, 0.15, s) * smoothstep(hw + 1.8, hw + 0.6, abs(lx)) * smoothstep(ht + 2.2, ht + 1.0, ly);
      u = mix(u, tgt, m * 0.85);
    }
  }
  // the faces of the box hold the wind; the ground holds still
  let o = vec3i(airU.org.xyz);
  let e = min(g - o, o + AN - 1 - g);
  let edge = min(e.x, e.z);
  if (edge < 2 || e.y < 1) { u = mix(wind, u, select(0.0, 0.5, edge == 1)); }
  if (solid(g)) { u = vec3f(0.0); }
  textureStore(velOut, vec3i(id), vec4f(finite3(u), 0.0));
}

@compute @workgroup_size(4, 4, 4) fn curl(@builtin(global_invocation_id) id: vec3u) {
  if (any(vec3i(id) >= AN)) { return; }
  let g = cellOf(id);
  let xp = textureLoad(airVel, nb(g, vec3i(1, 0, 0)), 0).xyz; let xm = textureLoad(airVel, nb(g, vec3i(-1, 0, 0)), 0).xyz;
  let yp = textureLoad(airVel, nb(g, vec3i(0, 1, 0)), 0).xyz; let ym = textureLoad(airVel, nb(g, vec3i(0, -1, 0)), 0).xyz;
  let zp = textureLoad(airVel, nb(g, vec3i(0, 0, 1)), 0).xyz; let zm = textureLoad(airVel, nb(g, vec3i(0, 0, -1)), 0).xyz;
  let w = vec3f((yp.z - ym.z) - (zp.y - zm.y), (zp.x - zm.x) - (xp.z - xm.z), (xp.y - xm.y) - (yp.x - ym.x)) / (2.0 * AH);
  textureStore(curlOut, vec3i(id), vec4f(w, length(w)));
}

// vorticity confinement: f = eps h (N x w), N = grad|w| / |grad|w||
@compute @workgroup_size(4, 4, 4) fn confine(@builtin(global_invocation_id) id: vec3u) {
  if (any(vec3i(id) >= AN)) { return; }
  let g = cellOf(id);
  var u = textureLoad(airVel, vec3i(id), 0).xyz;
  let w = textureLoad(curlTex, vec3i(id), 0);
  let gw = vec3f(textureLoad(curlTex, nb(g, vec3i(1, 0, 0)), 0).w - textureLoad(curlTex, nb(g, vec3i(-1, 0, 0)), 0).w,
                 textureLoad(curlTex, nb(g, vec3i(0, 1, 0)), 0).w - textureLoad(curlTex, nb(g, vec3i(0, -1, 0)), 0).w,
                 textureLoad(curlTex, nb(g, vec3i(0, 0, 1)), 0).w - textureLoad(curlTex, nb(g, vec3i(0, 0, -1)), 0).w);
  let lg = length(gw);
  if (lg > 1e-5 && !solid(g)) { u += airU.prev.w * airU.prm.x * AH * cross(gw / lg, w.xyz); }
  textureStore(velOut, vec3i(id), vec4f(finite3(u), 0.0));
}

// divergence (walls: no flow through the ground; the box's faces: the wind)
fn uAt(g: vec3i, d: vec3i) -> vec3f {
  let o = vec3i(airU.org.xyz);
  let q = g + d;
  if (any(q < o) || any(q >= o + AN)) { return airU.wind.xyz; }
  if (solid(q)) { return vec3f(0.0); }
  return textureLoad(airVel, airWrap(q), 0).xyz;
}
@compute @workgroup_size(4, 4, 4) fn divergence(@builtin(global_invocation_id) id: vec3u) {
  if (any(vec3i(id) >= AN)) { return; }
  let g = cellOf(id);
  let dv = (uAt(g, vec3i(1, 0, 0)).x - uAt(g, vec3i(-1, 0, 0)).x + uAt(g, vec3i(0, 1, 0)).y - uAt(g, vec3i(0, -1, 0)).y
          + uAt(g, vec3i(0, 0, 1)).z - uAt(g, vec3i(0, 0, -1)).z) / (2.0 * AH);
  textureStore(divOut, vec3i(id), vec4f(select(dv, 0.0, solid(g)), 0.0, 0.0, 0.0));
  // a cell new to the box starts the pressure from zero (the rest keep last frame's: a warm start)
  let po = vec3i(airU.prev.xyz);
  if (airU.prm.w > 0.5 || airU.org.w < 0.5 || any(g < po) || any(g >= po + AN)) { textureStore(presOut, vec3i(id), vec4f(0.0)); }
}
fn pAt(g: vec3i, d: vec3i, pc: f32) -> f32 {
  let o = vec3i(airU.org.xyz);
  let q = g + d;
  if (any(q < o) || any(q >= o + AN)) { return 0.0; }   // open faces
  if (solid(q)) { return pc; }                             // the ground: no gradient through it
  return textureLoad(presTex, airWrap(q), 0).x;
}
@compute @workgroup_size(4, 4, 4) fn jacobi(@builtin(global_invocation_id) id: vec3u) {
  if (any(vec3i(id) >= AN)) { return; }
  let g = cellOf(id);
  let pc = textureLoad(presTex, vec3i(id), 0).x;
  let s = pAt(g, vec3i(1, 0, 0), pc) + pAt(g, vec3i(-1, 0, 0), pc) + pAt(g, vec3i(0, 1, 0), pc) + pAt(g, vec3i(0, -1, 0), pc)
        + pAt(g, vec3i(0, 0, 1), pc) + pAt(g, vec3i(0, 0, -1), pc);
  let dv = textureLoad(divTex, vec3i(id), 0).x;
  textureStore(presOut, vec3i(id), vec4f((s - AH * AH * dv) / 6.0, 0.0, 0.0, 0.0));
}
@compute @workgroup_size(4, 4, 4) fn project(@builtin(global_invocation_id) id: vec3u) {
  if (any(vec3i(id) >= AN)) { return; }
  let g = cellOf(id);
  let pc = textureLoad(presTex, vec3i(id), 0).x;
  var u = textureLoad(airVel, vec3i(id), 0).xyz;
  u -= vec3f(pAt(g, vec3i(1, 0, 0), pc) - pAt(g, vec3i(-1, 0, 0), pc), pAt(g, vec3i(0, 1, 0), pc) - pAt(g, vec3i(0, -1, 0), pc),
             pAt(g, vec3i(0, 0, 1), pc) - pAt(g, vec3i(0, 0, -1), pc)) / (2.0 * AH);
  if (solid(g)) { u = vec3f(0.0); }
  textureStore(velOut, vec3i(id), vec4f(finite3(clamp(u, vec3f(-150.0), vec3f(150.0))), 0.0));
}`;

// The lit fine particulates (mist, smoke, dust: the media of particles.js) for the froxel integration
// (volumetrics.js): two grids of in-scattered radiance per metre (rgb, stored at 1 / MIST_SCALE) and extinction (a,
// 1/m). The near one shares the air box (toroidal, 0.5 m); the far one, 2 m cells over 192 x 24 x 192 m (toroidal
// too), holds the plumes of the cars outside it.
const FN = [96, 12, 96], FH = 2, MIST_SCALE = 64;
const WGSL_MIST = /* wgsl */`
struct MistU { near: vec4f, far: vec4f }   // the first cell (global) of the near and the far grid, w = 1 on
fn mistAt(p: vec3f) -> vec4f {
  var m = vec4f(0.0);
  let cn = p / ${AH.toFixed(2)} - mu.near.xyz;
  if (mu.near.w > 0.5 && all(cn > vec3f(1.0)) && all(cn < vec3f(${AN[0] - 1}.0, ${AN[1] - 1}.0, ${AN[2] - 1}.0))) {
    m += textureSampleLevel(mistNear, mistRep, p / ${AH.toFixed(2)} / vec3f(${AN[0]}.0, ${AN[1]}.0, ${AN[2]}.0), 0.0);
  }
  let cf = p / ${FH.toFixed(1)} - mu.far.xyz;
  if (mu.far.w > 0.5 && all(cf > vec3f(0.5)) && all(cf < vec3f(${FN[0]}.0, ${FN[1]}.0, ${FN[2]}.0) - 0.5)) {
    m += textureSampleLevel(mistFar, mistRep, p / ${FH.toFixed(1)} / vec3f(${FN[0]}.0, ${FN[1]}.0, ${FN[2]}.0), 0.0);
  }
  _ = mistLin;
  return vec4f(m.rgb * ${MIST_SCALE}.0, m.a);
}`;

class AirFlow {
  constructor() {
    this.data = new Float32Array(20 + MAX_CARS * CAR_F);
    this.cars = new Float32Array(MAX_CARS * CAR_F);
    this.carCount = 0;
    this.org = null;               // global cell of the box's corner
    this.gorg = null;              // ground map's
    this.wind = [0, 0, 0];
    this.valid = false;
    this.reset = true;
    this.groundRow = new Float32Array(GN * 2);
    this.hint = -1;
  }

  async init(wgslCommon) {
    const U = GPUTextureUsage;
    const mk = (label, fmt) => texture(label, fmt, AN[0], AN[1], { layers: AN[2], dimension: '3d', usage: U.STORAGE_BINDING | U.TEXTURE_BINDING });
    this.velF = mk('air-vel', 'rgba16float'); this.velT = mk('air-vel-a', 'rgba16float'); this.velC = mk('air-vel-b', 'rgba16float');
    this.curlT = mk('air-curl', 'rgba16float');
    this.presA = mk('air-p0', 'r32float'); this.presB = mk('air-p1', 'r32float'); this.div = mk('air-div', 'r32float');
    this.ground = texture('air-ground', 'rg32float', GN, GN, { usage: U.TEXTURE_BINDING | U.COPY_DST });
    this.ubo = uniformBuffer('air-u', this.data.byteLength);
    const v3 = (t) => t.createView({ dimension: '3d' });
    this.views = { F: v3(this.velF), T: v3(this.velT), C: v3(this.velC), curl: v3(this.curlT), pA: v3(this.presA), pB: v3(this.presB), div: v3(this.div) };
    this.velView = this.views.F;
    this.groundView = this.ground.createView();
    this.sampler = sampler('linearRepeat');
    this.code = wgslCommon + CODE;
    const names = ['advect', 'curl', 'confine', 'divergence', 'jacobi', 'project'];
    const ps = await Promise.all(names.map((n) => computePassPipeline('air-' + n, this.code, n)));
    this.p = Object.fromEntries(names.map((n, i) => [n, ps[i]]));
  }

  // heatView: the media field whose y channel is the air's temperature excess; pushBuf: the particles' sources, whose
  // channels PUSH_CH.. hold their push on the air (particles.js); bound once
  _groups(heatView, pushBuf) {
    const V = this.views, ubo = this.ubo, smp = this.sampler, gv = this.groundView;
    // binding order: airU, airVel, airRep, groundTex, velOut, curlTex, curlOut, presTex, presOut, divTex, divOut, heat, push
    const g = (pipe, entry, r) => entryBindGroup(pipe, this.code, entry, r, 'air-' + entry);
    const base = (vel) => [ubo, vel, smp, gv];
    this.groups = {
      advect: g(this.p.advect, 'advect', [...base(V.F), V.T, null, null, null, null, null, null, heatView, { buffer: pushBuf }]),
      curl: g(this.p.curl, 'curl', [...base(V.T), null, null, V.curl]),
      confine: g(this.p.confine, 'confine', [...base(V.T), V.C, V.curl]),
      divergence: g(this.p.divergence, 'divergence', [...base(V.C), null, null, null, null, V.pA, null, V.div]),
      jacobiA: g(this.p.jacobi, 'jacobi', [...base(V.C), null, null, null, V.pA, V.pB, V.div]),
      jacobiB: g(this.p.jacobi, 'jacobi', [...base(V.C), null, null, null, V.pB, V.pA, V.div]),
      project: g(this.p.project, 'project', [...base(V.C), V.F, null, null, V.pA]),
    };
  }

  // Where the box sits this frame: around the car the camera watches (cx, cy, cz), a little more of it on the side the
  // camera looks toward (ahead of the car for a chase camera, where the cars it follows are; behind it for a camera
  // ahead of the car looking back at its plume); or around the camera itself when that is far from any car (a
  // trackside camera).
  place(cam, focus) {
    let x, y, z;
    if (focus) {
      x = focus[0] + cam[3] * 10; z = focus[2] + cam[4] * 10; y = Math.min(focus[1], cam[1]) - 3;
    } else {
      x = cam[0] + cam[3] * 22; z = cam[2] + cam[4] * 22; y = cam[1] - 6;
    }
    const o = [Math.floor(x / AH) - AN[0] / 2, Math.floor(y / AH), Math.floor(z / AH) - AN[2] / 2];
    return o;
  }

  // Fills the ground map's cells that are new to it (whole map on a jump): the road's height and surface from the
  // track's own query (the one the tyres use).
  _ground(track, cx, cz) {
    const go = [Math.floor(cx / GH) - GN / 2, Math.floor(cz / GH) - GN / 2];
    const old = this.gorg, dev = gpu.device, q = this._q || (this._q = {});
    const fill = (gx, gz) => {
      const r = track.surface((gx + 0.5) * GH, (gz + 0.5) * GH, this.hint, q);
      this.hint = q.i;
      return [r.y, r.type];
    };
    const W = (gx0, gz0, w, h) => {
      const data = new Float32Array(w * h * 2);
      for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
        const v = fill(gx0 + i, gz0 + j);
        data[(j * w + i) * 2] = v[0]; data[(j * w + i) * 2 + 1] = v[1];
      }
      // (toroidal: the block may straddle the map's wrap; written texel by texel run)
      for (let j = 0; j < h; j++) {
        const tz = (((gz0 + j) % GN) + GN) % GN;
        let i = 0;
        while (i < w) {
          const tx = (((gx0 + i) % GN) + GN) % GN, run = Math.min(w - i, GN - tx);
          dev.queue.writeTexture({ texture: this.ground, origin: [tx, tz] }, data, { offset: (j * w + i) * 8, bytesPerRow: run * 8 }, [run, 1]);
          i += run;
        }
      }
    };
    if (!old || Math.abs(go[0] - old[0]) >= GN || Math.abs(go[1] - old[1]) >= GN) {
      this.hint = -1;
      W(go[0], go[1], GN, GN);
    } else {
      const dx = go[0] - old[0], dz = go[1] - old[1];
      // new columns (all rows of the new window), then new rows (the remaining columns)
      if (dx > 0) W(old[0] + GN, go[1], dx, GN); else if (dx < 0) W(go[0], go[1], -dx, GN);
      const x0 = dx > 0 ? go[0] : go[0] - dx, w = GN - Math.abs(dx);
      if (w > 0) { if (dz > 0) W(x0, old[1] + GN, w, dz); else if (dz < 0) W(x0, go[1], w, -dz); }
    }
    this.gorg = go;
  }

  // Per frame, before run: the box's place, the wind (m/s) and the cars (setCar).
  update(dt, cam, focus, wind, track) {
    const o = this.place(cam, focus);
    const prev = this.org || o;
    const jump = Math.abs(o[0] - prev[0]) > AN[0] / 2 || Math.abs(o[2] - prev[2]) > AN[2] / 2;
    if (jump) this.reset = true;
    if (track) this._ground(track, (o[0] + AN[0] / 2) * AH, (o[2] + AN[2] / 2) * AH);
    const u = this.data;
    u.set([o[0], o[1], o[2], 1], 0);
    u.set([prev[0], prev[1], prev[2], Math.min(Math.max(dt, 1e-4), 1 / 20)], 4);
    u.set([wind[0], wind[1], wind[2], this.carCount], 8);
    // confinement strength (Fedkiw et al.'s epsilon, per cell), the wake's decay time, sin(17 deg) diffuser ramp
    u.set([0.35, 2.5, Math.sin(17 * Math.PI / 180), this.reset ? 1 : 0], 12);
    u.set([this.gorg ? this.gorg[0] : 0, this.gorg ? this.gorg[1] : 0, track ? 1 : 0, 0], 16);
    u.set(this.cars.subarray(0, this.carCount * CAR_F), 20);
    gpu.device.queue.writeBuffer(this.ubo, 0, u);
    this.org = o;
    this.wind = wind;
    this.valid = true;
  }

  // A car's frame and aero for the solve (see AirCar): a, the rear-axle midpoint on the road; f, u, r its axes;
  // v its velocity; dims the model's; df, cd its downforce (N) and drag area (m^2).
  setCars(list) {
    const c = this.cars;
    let n = 0;
    for (const e of list) {
      if (n >= MAX_CARS) break;
      const o = n * CAR_F, sp = Math.hypot(e.v[0], e.v[1], e.v[2]);
      const hw = e.width / 2, ht = e.height, span = e.span, rho = 1.2;
      // wake deficit: CdA / (2 A_wake), peaking on the centre line (see the header)
      const deficit = Math.min(0.6, e.cd / (2 * e.width * Math.max(ht, 0.8)) * 1.7);
      // the wing's circulation: a third of the downforce on the span (Kutta-Joukowski)
      const gam = sp > 3 ? (e.df / 3) / (rho * sp * span) : 0;
      c.set([e.a[0], e.a[1], e.a[2], sp, e.f[0], e.f[1], e.f[2], hw, e.u[0], e.u[1], e.u[2], ht, e.r[0], e.r[1], e.r[2], e.rear,
        e.v[0], e.v[1], e.v[2], e.front, deficit, gam, span / 2, e.wingH, e.body ?? hw, 0, 0, 0], o);
      n++;
    }
    this.carCount = n;
  }

  run(enc) {
    if (!this.valid || !this.groups) return;
    const G = this.groups, wg = [AN[0] / 4, AN[1] / 4, AN[2] / 4];
    const c = enc.beginComputePass({ label: 'air-solve' });
    const go = (p, g) => { c.setPipeline(p); c.setBindGroup(0, g); c.dispatchWorkgroups(...wg); };
    go(this.p.advect, G.advect);
    go(this.p.curl, G.curl);
    go(this.p.confine, G.confine);
    go(this.p.divergence, G.divergence);
    for (let i = 0; i < JACOBI; i++) go(this.p.jacobi, i & 1 ? G.jacobiB : G.jacobiA);
    go(this.p.project, G.project);
    c.end();
    this.reset = false;
  }
}

const AIR_N = AN, AIR_H = AH, FAR_N = FN, FAR_H = FH;
export { AirFlow, WGSL_AIR, WGSL_MIST, AIR_N, AIR_H, FAR_N, FAR_H, MIST_SCALE, MAX_CARS, CAR_F };
