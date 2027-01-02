// Water on curved windscreens, the SF-26 visor and exposed cameras. Depth-test the glazing against the cockpit.
// Rain and spray read its UV, depth and coverage from glassMeta. Tiled drops and the 512² film feed the same
// blade flow. Glass, visor and camera share cap optics in linear light before bloom.
import { bindings, tex2d, tex3d, texCube, uniform, read, readWrite } from './bindings.js';
import { CAP_OPTICS, LENS_OPTICS, lensRays } from './lens.js';
import { gpu, buffer, shader, FULLSCREEN_VS, computePipeline, fullscreenPipeline, renderPipeline, uniformBuffer, storageBuffer, texture, bindGroup, entryBindGroup, sampler } from '../gpu/device.js';
import { WGSL_DRAG, PaneRain, PANE_BINS, CAP_VOLUME } from './rainPhysics.js';
import { REFERENCE_FILM } from '../world/track/drainage.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_VIEW_RAY, VERTEX_LAYOUT, DEPTH_FORMAT, WGSL_SHARED } from './common.js';

// The wiper's sweep profile, in WGSL for the blade cars.js draws and in JS for the area this clears (they must match).
const WIPER_K = 0.9, ASIN_K = Math.asin(WIPER_K);
const wiperProfileWgsl = (x) => `(asin(${WIPER_K.toFixed(2)} * sin(${x})) / ${ASIN_K.toFixed(7)})`;
const wiperProfile = (x) => Math.asin(WIPER_K * Math.sin(x)) / ASIN_K;
const wiperPeriod = (rain) => 60 / (40 + 20 * Math.min(Math.max(rain, 0), 1));

// Shared drop and simulation uniforms for glass, the visor and exposed cameras.
const WGSL_GLASS = /* wgsl */`
struct WDrop {
  p: vec4f,    // xy = current normalized UV [0..1], zw = previous normalized UV
  v: vec4f,    // xy = velocity (UV / s), z = radius (m; 0 = inactive), w = stretch factor (1..3.6)
  m: vec4f,    // x = age (s), y = random seed [0..1], z = leaves a trail, w = wobble phase
}
struct GlassSimU {
  dims: vec4f,    // x = width (m), y = height (m), zw spray near plane and inverse log depth range
  sim: vec4f,     // x = dt (s), y = speed (m/s), z = rain (0..1), w = spray (0..1)
  env: vec4f,     // x = frame seed, y = gravity down glass (m/s^2), z = fade (0..1) as the wet timer runs out, w = mode (0 windscreen, 1 visor, 2 on-board camera lens, 3 door glass)
  wiper: vec4f,   // x = pivot u_norm, y = pivot v_norm, z = armLen (m), w = wiper active (0/1)
  wipe: vec4f,    // x = prevAngle (rad), y = curAngle (rad), z = bladeStartFrac, w = angular velocity (rad/s)
  frame0: vec4f,  // world-to-car row 0. For the lens, xy slipstream, z visible fraction, w shutter (s)
  frame1: vec4f,  // r1
  frame2: vec4f,  // r2
  glass: vec4f,   // x = the angle the blade turned round at (rad), y = which way it had been going (+-1), z = sy, w = sz
  ext: vec4f,     // xy = the car's acceleration as felt on the pane (m/s^2 along u, v: braking throws the drops down
                  // a raked windscreen, a corner across it), z = fraction of the load released at a turn, w = reset
  gust: vec4f,    // xy = relative wind, z = aspect, w = time
  inlet: vec4f,   // resolved arrivals, resolved µL, fine depth (µm), pupil diameter (m)
  catchment: vec4f, // exposure (s), speed into pane (m/s), fine area per µm of water, rain tickets before lens spray
  reach: vec4f,   // blade contact radii at start and mid-angle. For the lens, x rain event offset
  bins: array<vec4f, ${PANE_BINS}>, // end index, footprint radius (m), µL per impact, cumulative µL
}
fn wPcg(v: u32) -> u32 { let s = v * 747796405u + 2891336453u; let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
fn wRnd(i: u32, salt: u32) -> f32 { return f32(wPcg(i ^ wPcg(salt))) * (1.0 / 4294967296.0); }
// Smooth 2D value noise for organic rivulet meandering and turbulent gusts
fn wNoise(p: vec2f) -> f32 {
  let i = vec2i(floor(p)); let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let a = wRnd(u32(i.x + i.y * 57), 17u);
  let b = wRnd(u32(i.x + 1 + i.y * 57), 17u);
  let c = wRnd(u32(i.x + (i.y + 1) * 57), 17u);
  let d = wRnd(u32(i.x + 1 + (i.y + 1) * 57), 17u);
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
// Pane velocity in m/s (+u right, +v up). Flow fans out from the cowl on glass. On the visor and lens it
// spreads radially.
fn paneAirflow(uv: vec2f, speed: f32, mode: f32, gust: vec2f, time: f32) -> vec2f {
  let centered = uv - vec2f(0.5, 0.5);
  if (mode < 0.5) {
    // Windscreen: natural upward climb with gentle lateral sweep toward A-pillars (no artificial bottom-center starburst)
    let su = centered.x * 2.0;
    let cowl = smoothstep(0.0, 0.45, uv.y);
    let vy = (0.24 + 0.86 * cowl) * speed;
    let vx = su * (0.08 + 0.24 * uv.y) * speed * (0.65 + 0.35 * abs(su));
    let turb = (vec2f(wNoise(uv * 5.0 + vec2f(time * 1.4, -time * 2.3)), wNoise(uv * 5.0 + vec2f(-time * 1.8, time * 1.1))) - 0.5) * (0.14 * speed);
    return vec2f(vx, vy) + gust * vec2f(0.78, (0.24 + 0.86 * cowl)) + turb;
  }
  if (mode > 2.5) {
    // On the doors the air slips aft, rising a little towards the roof.
    let aft = max(0.0, speed + gust.y) * (0.54 + 0.31 * uv.y);
    return vec2f(aft, 0.11 * aft - select(-1.0, 1.0, uv.x >= 0.5) * gust.x * 0.45);
  }
  // Helmet visor or camera lens. A visor curves away from the wind: the flow parts low on it and is fast again a
  // finger's breadth away. A camera's window would stand in dead air, so its pod blows ram air over it from the lower
  // edge: water creeps at walking pace, and is gone as soon as the car is quick.
  let stag = select(vec2f(0.5, 0.5), vec2f(0.5, 0.38), mode < 1.5);
  let d = (uv - stag) * vec2f(max(U.gust.z, 1.0), 1.0);
  let dist = length(d) + 1e-4;
  let radial = select(normalize(vec2f(d.x * 0.7, 1.0)), d / dist, mode < 1.5);
  let k = select(0.55, 0.65 * dist / (dist + 0.09), mode < 1.5);
  // Local gusts displace the stagnation point and curve the runoff.
  let eddy = vec2f(sin(time * 3.7 + d.y * 8.0), cos(time * 3.1 + d.x * 7.0));
  return radial * (speed * k) + gust * (speed * 0.2) + eddy * (speed * 0.048) + U.frame0.xy;
}
// Segment distance from point p to segment a..b (in normalized UV, aspect-scaled to metres)
fn segDistM(p: vec2f, a: vec2f, b: vec2f, span: vec2f) -> vec2f {
  let pa = (p - a) * span; let ba = (b - a) * span;
  let l2 = dot(ba, ba);
  let h = select(clamp(dot(pa, ba) / max(l2, 1e-10), 0.0, 1.0), 0.0, l2 < 1e-10);
  return vec2f(length(pa - ba * h), h);
}
// A cap of height 0.8r holds πh(3r²+h²)/6. Furmidge retention 2rσΔcos gives K/r² for Δcos≈0.216. Tune shear to
// remove a millimetre bead near 25 m/s.
const CAP = ${CAP_VOLUME};
const PIN_K = 2.06e-5;
const AIR_K = 3.3e-5;
fn beadHold(r: f32) -> f32 { return PIN_K / max(r * r, 1e-10); }
fn beadAir(u: vec2f, r: f32) -> vec2f { return AIR_K * u * length(u) / max(r, 1e-5); }
// Cell centres run from the inboard rubber contact to the tip. The loaded ridge
// has roughly constant contact angle, so its width scales with sqrt(cross section).
const BLADE_N = 64u;
fn cellLength() -> f32 { return max(1e-5, U.wiper.z * (1.0 - U.wipe.z) / f32(BLADE_N)); }
fn cellCoord(rho: f32) -> f32 { return (rho - U.wipe.z * U.wiper.z) / cellLength(); }
// The tip rolls down the curved shoulder near either stop. Evaluate its
// reach at the angle that crossed this point, even at low frame rates.
fn reachAt(t: f32) -> vec2f {
  let end = vec2f(U.wipe.z * U.wiper.z, U.wiper.z);
  let start = U.reach.xy;
  return mix(start, end, t) + t * (1.0 - t) * (4.0 * U.reach.zw - 2.0 * (start + end));
}
// Half the width of the RB17 wiping lip. The load starts on its
// upstream face, not at the centre of the opaque rubber.
const LIP = 0.0017;
fn ridgeWidthMM(areaMM2: f32) -> f32 { return max(3.5, 3.8 * sqrt(areaMM2)); }
// Test the actual angular interval. Account for the half-width of the lip
// and bead for discrete drops. Count a water-map texel only as its centre crosses.
fn contactCell(uv: vec2f, pad: f32) -> i32 {
  if (U.wiper.w < 0.5 || U.wipe.y == U.wipe.x) { return -1; }
  let rel = (uv - U.wiper.xy) * U.dims.xy;
  let rho = length(rel);
  let phi = atan2(rel.x, rel.y);
  let margin = pad / max(rho, 0.1);
  if (phi <= min(U.wipe.x, U.wipe.y) - margin || phi > max(U.wipe.x, U.wipe.y) + margin) { return -1; }
  let r = reachAt(clamp((phi - U.wipe.x) / (U.wipe.y - U.wipe.x), 0.0, 1.0));
  if (rho < r.x || rho > r.y) { return -1; }
  return min(i32((rho - r.x) * f32(BLADE_N) / max(r.y - r.x, 1e-5)), i32(BLADE_N) - 1);
}
fn swept(uv: vec2f, pad: f32) -> bool { return contactCell(uv, pad) >= 0; }
`;

// ---- 1. Curved-Glass Prepass Shader (renders existing car glazing index subset into glassMeta) --------------------
const GLASS_META_WGSL = /* wgsl */`
${WGSL_VIEW}
struct MetaU {
  glass: vec4f,  // x = baseY, y = baseZ, z = sy, w = sz
  ext: vec4f,    // x = xlo, y = xhi, z = L, w = depth where the side pane starts to unfold
  door: vec4f,   // z0, y0, inverse full depth, inverse height
  parts: vec4f,  // articulated door indices
  pivots: array<vec4f, 2>,
  hinges: array<vec4f, 2>, // xyz axis, w instantaneous angle
}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> mu: MetaU;

struct VIn {
  @location(0) pos: vec3f,
  @location(1) normal: vec4f,
  @location(2) uv: vec2f,
  @location(3) color: vec4f,
  @location(4) m0: vec4f, @location(5) m1: vec4f, @location(6) m2: vec4f,
}
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) local: vec3f,
  @location(1) linZ: f32,
  @location(2) @interpolate(flat) part: f32,
  @location(3) n: vec3f,
}
fn hinge(v: vec3f, h: vec4f) -> vec3f {
  return v * cos(h.w) + cross(h.xyz, v) * sin(h.w) + h.xyz * dot(h.xyz, v) * (1.0 - cos(h.w));
}
@vertex fn vs(v: VIn) -> VOut {
  var o: VOut;
  o.local = v.pos;
  o.part = round(v.color.b * 255.0);
  var pos = v.pos;
  var n = v.normal.xyz;
  if (mu.parts.x > 0.0 && (o.part == mu.parts.x || o.part == mu.parts.y)) {
    let side = select(0u, 1u, o.part == mu.parts.y);
    let pivot = mu.pivots[side].xyz;
    pos = pivot + hinge(pos - pivot, mu.hinges[side]);
    n = hinge(n, mu.hinges[side]);
  }
  let rp = localPoint(v.m0, v.m1, v.m2, pos, view.camPos.xyz, view.eyeLo.xyz);
  o.pos = projectLocal(view.viewProj, rp);
  o.n = vec3f(dot(v.m0.xyz, n), dot(v.m1.xyz, n), dot(v.m2.xyz, n));
  // Test the outside of a ~5 mm pane against opaque trim and sun strips.
  // Scale reversed Z along the sight line. Preserve UVs and the actual rain depth.
  let normalDistance = max(0.1, abs(dot(rp, o.n)));
  o.pos.z *= normalDistance / (normalDistance + 0.005);
  o.linZ = o.pos.w;
  return o;
}
struct GlassOut { @location(0) mask: vec4f, @location(1) normal: vec4f }
@fragment fn fs(in: VOut) -> GlassOut {
  let shape = vec4f(0.5 + 0.5 * normalize(in.n), 1.0);
  let lp = in.local;
  if (mu.parts.x > 0.0 && (in.part == mu.parts.x || in.part == mu.parts.y)) {
    // Negative V selects the door atlas. The original depth and coverage
    // stay intact for the exterior rain and particle occlusion passes.
    let uv = (lp.zy - mu.door.xy) * mu.door.zw;
    return GlassOut(vec4f(uv.x + select(0.0, 0.5, in.part == mu.parts.y), -0.125 - uv.y, in.linZ, 1.0), shape);
  }
  let dy = lp.y - mu.glass.x;
  let dz = lp.z - mu.glass.y;
  let sy = mu.glass.z; let sz = mu.glass.w;
  let v = sy * dy + sz * dz;
  // h = signed distance off tangent plane along outward normal (negative = curving backward toward pillars/side glass)
  let h = sz * dy - sy * dz;
  // Smoothly unfold curved wraparound canopy & side glazing into conformal u coordinate without pinching at pillars
  let uUnfold = lp.x + sign(lp.x) * max(-h - mu.ext.w, 0.0) * 0.72;
  let span = max(mu.ext.y - mu.ext.x, 0.2);
  let uNorm = (uUnfold - mu.ext.x) / span;
  let vNorm = v / max(mu.ext.z, 0.2);
  return GlassOut(vec4f(uNorm, vNorm, in.linZ, 1.0), shape);
}
`;

// How long the eye gathers a drop on the move (s): its streak on the glass
const GAZE = 0.01;
// ---- 2. Continuous Drop Simulation + Tile Binning + Persistent Rivulet Trail Map ----------------------------------
const makeSimWgsl = (nDrops, tileX, tileY, maxTile, trailFormat) => /* wgsl */`
const PI = 3.14159265358979;
const TAU = 6.28318530718;
const N_DROPS = ${nDrops}u;
const TILE_X = ${tileX}u;
const TILE_Y = ${tileY}u;
const MAX_TILE = ${maxTile}u;
${WGSL_GLASS}
${bindings({
  U: uniform('GlassSimU'), dropsIn: read('array<WDrop>'), dropsOut: readWrite('array<WDrop>'),
  tileCount: readWrite('array<atomic<u32>>'), tileIdx: readWrite('array<u32>'),
  trailIn: tex2d, trailOut: `texture_storage_2d<${trailFormat}, write>`,
  blade: readWrite('array<vec4f, BLADE_N>'),  // mm³, m/s, tip reservoir and ejected mm³
  pickup: readWrite('array<atomic<u32>, BLADE_N + 1u>'), // nL, then arrival counter
  flux: readWrite('array<vec2f>'), landed: readWrite('array<atomic<u32>>'), // pL
  plume: readWrite('array<f32, 5>'), sprayGrid: tex3d, linear: 'sampler',
})}

// Use the same water (R channel, extinction per metre) that scattered the
// headlights. Probe the incoming flow just ahead of the nose, before the
// body displaces it. Blend in time to represent travel to the windscreen.
@compute @workgroup_size(3) fn samplePlume(@builtin(local_invocation_index) i: u32) {
  var density = 0.0;
  for (var k = 0u; k < 6u; k++) {
    let z = 1.75 + 0.39 * f32(k);
    let s = log(z / U.dims.z) * U.dims.w;
    let uv = vec2f(0.5 + (f32(i) - 1.0) * (0.53 / z), 0.49 + 0.09 / z);
    density += textureSampleLevel(sprayGrid, linear, vec3f(uv, s), 0.0).r;
  }
  let exposure = density / 6.0;  // measured extinction coefficient (1/m)
  let prev = select(plume[i], 0.0, U.ext.w > 0.5);
  let rate = select(5.2, 9.0 + 0.28 * U.sim.y, exposure > prev);
  let depth = mix(prev, exposure, 1.0 - exp(-rate * U.sim.x));
  plume[i] = depth;
  // The visor / lens is only a few cm across. Take the centre column of
  // the same plume as the windscreen. Count captured spray as optical
  // beads, carrying the unassigned volume in m³ across frames.
  if (i == 1u && U.env.w > 0.5) {
    let area = U.dims.x * U.dims.y;
    let liquid = depth * (40e-6 * intercept(40e-6) + 250e-6 * intercept(250e-6)) / 6.0;
    let water = select(plume[4], 0.0, U.ext.w > 0.5) + 0.035 * liquid * area * U.catchment.y * U.sim.x;
    let r = U.inlet.z;
    let volume = CAP * r * r * r;
    plume[3] = floor(water / volume);
    plume[4] = max(0.0, water - plume[3] * volume);
  }
}
fn extinctionAt(x: f32) -> f32 {
  // At low quality the analytic wake estimates a liquid volume fraction.
  if (U.dims.z <= 0.0) { return U.sim.w * (6e-7 * 3.0 / 145e-6); }
  let side = select(plume[0], plume[2], x > 0.5);
  return mix(plume[1], side, abs(x * 2.0 - 1.0));
}

${WGSL_DRAG}
// A drop's aerodynamic response time relative to time to turn up the
// windscreen. The first-order interception estimate lets small mist follow
// the air. Drag correction uses the drop Reynolds number in air.
fn intercept(d: f32) -> f32 {
  let speed = U.catchment.y;
  let re = d * speed * (RHO_A / MU_A);
  let stopping = speed / (stokesRate(d, RHO_W) * dragRatio(re));
  return stopping / (stopping + U.dims.y);
}
fn sprayDepth(x: f32) -> vec2f {
  // Invert extinction = 3 V / D using the two suspended populations
  // from Game._effects. Similar extinction in each. Output is µm of water.
  let k = extinctionAt(x) * U.catchment.x * U.catchment.y / 6.0;
  return k * vec2f(40.0 * intercept(40e-6), 250.0 * intercept(250e-6));
}

// Reserve slots for water coming off the tip even when rain fills the pool.
const TIP_SLOTS = 96u;
// Transfer them once, before coalescence, without leaving a trail across the wipe.
fn collected(uv: vec2f, r: f32) -> bool {
  let i = contactCell(uv, r + 0.001);
  if (i < 0) { return false; }
  let mm = r * 1000.0;
  atomicAdd(&pickup[i], u32(round(CAP * 1000.0 * mm * mm * mm)));
  return true;
}

// A drop spreads beyond its resting radius on impact. Keep its settled optical area once it relaxes.
fn encounterRadius(d: WDrop) -> f32 {
  let r = d.v.z;
  if (U.env.w < 0.5 || U.env.w > 2.5 || d.m.x > 0.0) { return r; }
  let diameter = r * pow(6.0 * CAP / PI, 1.0 / 3.0);
  let we = 1000.0 * diameter * U.catchment.y * U.catchment.y / 0.072;
  return clamp(0.5 * diameter * sqrt(sqrt(we)), r, 3.55 * r);
}

// Only reciprocal pairs combine. A cluster of three cannot donate the
// same volume to two neighbours or drop a middle bead on the floor.
fn partner(i: u32, d: WDrop) -> u32 {
  let t = vec2u(clamp(d.p.xy * vec2f(f32(TILE_X), f32(TILE_Y)), vec2f(0), vec2f(f32(TILE_X - 1u), f32(TILE_Y - 1u))));
  let id = t.y * TILE_X + t.x;
  let n = min(atomicLoad(&tileCount[id]), MAX_TILE);
  let ri = encounterRadius(d);
  var choice = i;
  var best = 1.0;
  for (var k = 0u; k < n; k++) {
    let j = tileIdx[id * MAX_TILE + k];
    if (j == i) { continue; }
    let o = dropsIn[j];
    if (U.env.w > 2.5 && (d.p.x < 0.5) != (o.p.x < 0.5)) { continue; }
    let delta = (d.p.xy - o.p.xy) * U.dims.xy;
    let contact = ri + encounterRadius(o);
    let score = dot(delta, delta) / max(contact * contact, 1e-12);
    if (score >= best || o.v.z <= 0.0 || swept(o.p.xy, o.v.z + 0.001)) { continue; }
    choice = j; best = score;
  }
  return choice;
}

// Integrate number and water independently of available slots. Always
// allocate the largest impacts first. Unresolved water goes into the film.
fn binFor(ticket: u32) -> vec4f {
  var lo = 0u;
  var hi = ${PANE_BINS}u;
  while (lo < hi) {
    let mid = (lo + hi) >> 1u;
    if (f32(ticket) < U.bins[mid].x) { hi = mid; } else { lo = mid + 1u; }
  }
  return U.bins[min(lo, ${PANE_BINS - 1}u)];
}
fn overflowDepth() -> f32 {
  let taken = atomicLoad(&pickup[BLADE_N]);
  if (f32(taken) >= U.inlet.x) { return 0.0; }
  let bin = binFor(taken);
  let missing = U.inlet.y - bin.w + (bin.x - f32(taken)) * bin.z;
  return max(0.0, missing) / (1e6 * U.dims.x * U.dims.y);
}

@compute @workgroup_size(64) fn simDrops(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N_DROPS) { return; }
  var d = dropsIn[i];
  var dt = U.sim.x;
  let speed = U.sim.y;
  let rain = U.sim.z;
  let spray = U.sim.w;
  let mode = U.env.w;
  let lens = mode > 0.5 && mode < 2.5;
  let prefill = lens && U.ext.w > 0.5;

  if (U.ext.w > 0.5 || d.v.z <= 1e-6) {
    d = WDrop(vec4f(-2.0), vec4f(0.0), vec4f(0.0));
    let pane = mode < 0.5;
    var arrivals = U.inlet.x;
    if (lens && U.dims.z > 0.0) { arrivals = U.catchment.w + plume[3]; }
    if ((!pane || i < N_DROPS - TIP_SLOTS) && arrivals > 0.0) {
      let ticket = atomicAdd(&pickup[BLADE_N], 1u);
      if (f32(ticket) < arrivals) {
        let rainHit = lens && f32(ticket) < U.catchment.w;
        let event = select(u32(U.env.x) * 65537u, u32(U.reach.x), rainHit) + ticket;
        // A frontal collector sees the whole field, including its stagnation point.
        let uv = vec2f(wRnd(event, 1u), wRnd(event, 2u));
        var rHit = binFor(ticket).y;
        if (!pane && mode < 2.5) {
          if (f32(ticket) >= U.catchment.w) {
            rHit = U.inlet.z;  // capture by the fine spray already on the cover
          } else {
            // A high-speed hit splashes off a small coated cover. Use the
            // normal Weber number for a fitted retained fraction, then take
            // the cube root for footprint radius. Excess leaves the cover.
            let diameter = rHit * pow(6.0 * CAP / PI, 1.0 / 3.0);
            let we = 1000.0 * diameter * U.catchment.y * U.catchment.y / 0.072;
            let retained = 1.0 / (1.0 + sqrt(we / 1800.0));
            rHit *= pow(retained, 1.0 / 3.0);
          }
        }
        // An event later than the lip crossing remains on the pane.
        var metBlade = false;
        if (pane && U.ext.w < 0.5 && swept(uv, rHit + 0.001)) {
          let rel = (uv - U.wiper.xy) * U.dims.xy;
          let crossed = (atan2(rel.x, rel.y) - U.wipe.x) / (U.wipe.y - U.wipe.x);
          if (wRnd(event, 3u) <= crossed) { metBlade = collected(uv, rHit); }
        }
        if (!metBlade) {
          d = WDrop(vec4f(uv, uv), vec4f(0.0, 0.0, rHit, 1.0),
                    vec4f(0.0, wRnd(event, 4u), 0.0, TAU * wRnd(event, 5u)));
        }
      }
    }
    if (!prefill || d.v.z <= 0.0) { dropsOut[i] = d; return; }
    // Random arrival times over the collection interval. Older drops have
    // already slipped, evaporated or drained. The old tile list is invalid.
    dt = U.catchment.x * d.m.y;
  }

  var r = d.v.z;
  var pos = d.p.xy;
  let prevPos = pos;
  var vel = d.v.xy;
  let age = d.m.x + dt;
  let seed = d.m.y;

  if (collected(pos, r)) {
    d.v = vec4f(0.0); d.p = vec4f(-2.0); d.m = vec4f(0.0);
    dropsOut[i] = d;
    return;
  }

  var j = i;
  if (!prefill) { j = partner(i, d); }
  var vol = r * r * r;
  if (j != i && partner(j, dropsIn[j]) == i) {
    let o = dropsIn[j];
    if (o.v.z > r || (o.v.z == r && j > i)) {
      dropsOut[i] = WDrop(vec4f(-2.0), vec4f(0.0), vec4f(0.0));
      return;
    }
    let dv = o.v.z * o.v.z * o.v.z;
    vol += dv;
    pos = mix(pos, o.p.xy, dv / vol);
    vel = mix(vel, o.v.xy, dv / vol);
  }
  // No latent radius gain. Only mergers add volume to a resolved cap.
  if (vol > r * r * r) { r = pow(vol, 1.0 / 3.0); }
  if (mode > 2.5) { r = min(r, 0.0025); }

  // The forces on the bead (beadHold, beadAir): the air over the glass, gravity and the car's acceleration against
  // what its rim holds, less where a drop has just run and left the glass wet (it recedes over water, not glass)
  let airM = paneAirflow(pos, speed, mode, U.gust.xy, U.gust.w);
  var accelM = vec2f(U.ext.x, U.ext.y - U.env.y) + beadAir(airM, r);
  let tDim = vec2i(textureDimensions(trailIn));
  let ij = clamp(vec2i(pos * vec2f(tDim)), vec2i(0), tDim - 1);
  let water = select(textureLoad(trailIn, ij, 0), vec4f(0.0), prefill);
  // Contact-line hysteresis drops once in motion. A pre-wetted track
  // depins more easily. Imperfections are fixed to the pane, not the bead.
  let moving = smoothstep(0.008, 0.072, length(vel * U.dims.xy));
  let surface = 0.77 + 0.46 * wNoise(pos * U.dims.xy * 85.0);
  let wet = clamp(water.r + water.a * 3.5, 0.0, 1.0);
  // Lower contact-angle hysteresis on the water-repellent pod and visor.
  let coating = select(1.0, 0.22, mode > 0.5 && mode < 2.5);
  let pinAccel = beadHold(r) * coating * surface * (1.0 - 0.37 * moving) * (1.0 - 0.58 * wet);
  let fMag = length(accelM);

  var targetVelM = vec2f(0.0);
  if (fMag > pinAccel) {
    let excess = fMag - pinAccel;
    let runSpd = min(excess * 17400.0 * r * r, 5.6);
    let dir = accelM / max(fMag, 1e-6);
    let perp = vec2f(-dir.y, dir.x);
    let p = clamp(ij, vec2i(1), tDim - 2);
    let dx = vec2i(1,0); let dy = vec2i(0,1);
    let grad = vec2f(textureLoad(trailIn,p+dx,0).r - textureLoad(trailIn,p-dx,0).r,
                     textureLoad(trailIn,p+dy,0).r - textureLoad(trailIn,p-dy,0).r);
    let bias = select(dot(grad, perp) * 0.48, 0.0, prefill) + (wNoise(pos * U.dims.xy * 65.0) - 0.5) * 0.29;
    targetVelM = normalize(dir + perp * bias) * runSpd;
  }

  // Exact displacement during exponential approach to terminal velocity.
  let tau = clamp(17400.0 * r * r, 0.012, 0.094);
  let deltaV = vel * U.dims.xy - targetVelM;
  let decay = exp(-dt / tau);
  let velM = targetVelM + deltaV * decay;
  vel = velM / U.dims.xy;
  pos += (targetVelM * dt + deltaV * (tau * (1.0 - decay))) / U.dims.xy;
  if (collected(pos, r)) {
    dropsOut[i] = WDrop(vec4f(-2.0), vec4f(0.0), vec4f(0.0));
    return;
  }

  let spdM = length(velM);
  let distance = length((pos - prevPos) * U.dims.xy);
  // Feed the trail from the cap's lost volume. Evaporation leaves no trail.
  let dry = select(0.000025, 0.000008, mode > 0.5) * (1.0 - 0.75 * clamp(rain + spray, 0.0, 1.0));
  let before = max(0.0, r - dry * dt);
  var loss = distance * select(0.00125, 0.003, mode > 0.5);
  if (lens && distance > 0.0) {
    // Approximate a draining film with Landau-Levich's Ca^(2/3) law.
    // The integral of the trail's cross section is its half-width.
    let ca = (0.001 / 0.072) * spdM;
    let h = 0.94 * before * pow(ca, 2.0 / 3.0);
    let perMetre = 0.52 * before * h;
    let volume = CAP * before * before * before;
    loss = before * (1.0 - exp(-perMetre * distance / max(3.0 * volume, 1e-15)));
  }
  r = max(0.0, before - loss);
  let shedMM3 = CAP * (before * before * before - r * r * r) * 1e9;

  // Kill if evaporated or left the pane
  // Drain at the glass boundary so runoff cannot accumulate in the last tile.
  let margin = select(0.0, 0.06, mode > 0.5 && mode < 2.5);
  let crossedDoor = mode > 2.5 && (pos.x < 0.5) != (prevPos.x < 0.5);
  if (crossedDoor || r < select(0.00005, 0.00009, mode > 0.5) || pos.x < -margin || pos.x > 1.0 + margin || pos.y < -margin || pos.y > 1.0 + margin) {
    d.v = vec4f(0.0); d.p = vec4f(-2.0); d.m = vec4f(0.0);
    dropsOut[i] = d;
    return;
  }

  var stretch = mix(d.v.w, 1.0 + min(spdM * 1.4, 1.85), 1.0 - exp(-dt / 0.032));
  if (lens || mode > 2.5) {
    // Inertial stress relative to capillarity. The surface responds on
    // the capillary time sqrt(rho r³ / sigma), damped at the contact line.
    let we = 1000.0 * spdM * spdM * r / 0.072;
    let relax = max(0.004, 4.0 * sqrt(1000.0 * r * r * r / 0.072));
    stretch = mix(d.v.w, 1.0 + 2.6 * we / (we + 2.0), 1.0 - exp(-dt / relax));
  }
  d.p = vec4f(pos, prevPos);
  d.v = vec4f(vel, r, stretch);
  d.m = vec4f(age, seed, shedMM3, d.m.w);
  dropsOut[i] = d;
}

@compute @workgroup_size(64) fn clearTiles(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= TILE_X * TILE_Y) { return; }
  atomicStore(&tileCount[i], 0u);
}

@compute @workgroup_size(64) fn binDrops(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N_DROPS) { return; }
  let d = dropsOut[i];
  let r = d.v.z;
  if (r <= 1e-6) { return; }
  let optical = select(max(r * d.v.w, 2.0 * r) + U.inlet.w * 1.1, r * d.v.w * 1.12 + U.inlet.w, U.env.w > 0.5);
  let smear = length(d.v.xy * U.dims.xy) * select(${GAZE}, U.frame0.w, U.env.w == 1.0 || U.env.w == 2.0);
  let footprint = max(optical + smear, encounterRadius(d));
  let pad = vec2f(footprint) / U.dims.xy;
  let grid = vec2f(f32(TILE_X), f32(TILE_Y));
  let tile = U.dims.xy / grid;
  let halfDiag = length(tile) * 0.5;
  let texel = U.dims.xy / vec2f(textureDimensions(trailIn));
  let trailW = max(r * 0.52, 1.15 * max(texel.x, texel.y));
  let trailPad = vec2f(trailW) / U.dims.xy;
  let lo = min(d.p.xy - pad, d.p.zw - trailPad);
  let hi = max(d.p.xy + pad, d.p.zw + trailPad);
  let tx0 = clamp(i32(floor(lo.x * f32(TILE_X))), 0, i32(TILE_X) - 1);
  let tx1 = clamp(i32(floor(hi.x * f32(TILE_X))), 0, i32(TILE_X) - 1);
  let ty0 = clamp(i32(floor(lo.y * f32(TILE_Y))), 0, i32(TILE_Y) - 1);
  let ty1 = clamp(i32(floor(hi.y * f32(TILE_Y))), 0, i32(TILE_Y) - 1);
  for (var ty = ty0; ty <= ty1; ty++) {
    for (var tx = tx0; tx <= tx1; tx++) {
      // A fast diagonal path can span dozens of tiles. Only its head
      // requires the optical footprint. Cull empty corners of the box.
      let centre = (vec2f(f32(tx), f32(ty)) + 0.5) / grid;
      if (any(abs(centre - d.p.xy) > pad + 0.5 / grid) &&
          segDistM(centre, d.p.zw, d.p.xy, U.dims.xy).x > trailW + halfDiag) { continue; }
      let tid = u32(ty) * TILE_X + u32(tx);
      let slot = atomicAdd(&tileCount[tid], 1u);
      if (slot < MAX_TILE) { tileIdx[tid * MAX_TILE + slot] = i; }
    }
  }
}

// Splitting each wedge's *volume* preserves the load at all angles, even
// for a ridge narrower than a couple of cells. Use the inverse triangular
// CDF for the wedge profile. Any water beyond the pane drains away.
fn land(p: vec2i, dim: vec2i, amount: f32) {
  if (all(p >= vec2i(0)) && all(p < dim)) {
    atomicAdd(&landed[u32(p.y * dim.x + p.x)], u32(round(amount)));
  }
}
@compute @workgroup_size(8, 6) fn releaseBlade(@builtin(global_invocation_id) gid: vec3u) {
  let vol = blade[gid.x].x * U.ext.z;
  if (vol <= 0.0) { return; }
  let dim = vec2i(textureDimensions(trailIn));
  let dr = max(1e-5, (U.reach.y - U.reach.x) / f32(BLADE_N));
  let w = ridgeWidthMM(vol / (1000.0 * dr)) * 0.001;
  let rho = U.reach.x + (f32(gid.x) + (f32(gid.y) + 0.5) / 12.0) * dr;
  let phi = U.glass.x;
  let axis = vec2f(sin(phi), cos(phi));
  let step = vec2f(axis.y, -axis.x) * U.glass.y;
  let samplePL = vol * (1e6 / 144.0);
  for (var j = 0u; j < 12u; j++) {
    let t = 1.0 - sqrt((f32(j) + 0.5) / 12.0);
    let uv = U.wiper.xy + (rho * axis + (LIP + t * w) * step) / U.dims.xy;
    let pos = uv * vec2f(dim) - 0.5;
    let p = vec2i(floor(pos));
    let f = fract(pos);
    land(p, dim, samplePL * (1.0 - f.x) * (1.0 - f.y));
    land(p + vec2i(1, 0), dim, samplePL * f.x * (1.0 - f.y));
    land(p + vec2i(0, 1), dim, samplePL * (1.0 - f.x) * f.y);
    land(p + vec2i(1, 1), dim, samplePL * f.x * f.y);
  }
}

// trail.a stores film thickness in mm. Solve in SI units (docs/LIGHTING.md). A shared 12×12 tile covers every
// 5×5 stencil of an 8×8 workgroup.
var<workgroup> heightTile: array<f32, 144>;
fn tileHeight(lx: i32, ly: i32) -> f32 {
  return 0.001 * heightTile[u32((ly + 2) * 12 + (lx + 2))];
}
fn headAt(lx: i32, ly: i32, dx: vec2f) -> f32 {
  let h = tileHeight(lx, ly);
  let lap = (tileHeight(lx - 1, ly) + tileHeight(lx + 1, ly) - 2.0 * h) / (dx.x * dx.x)
          + (tileHeight(lx, ly - 1) + tileHeight(lx, ly + 1) - 2.0 * h) / (dx.y * dx.y);
  return 9.81 * U.glass.w * h - 7.28e-5 * lap;
}
@compute @workgroup_size(8, 8) fn filmFlow(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let dim = textureDimensions(trailIn);
  let dI = vec2i(dim);
  let base = vec2i(gid.xy) - vec2i(i32(lid.x), i32(lid.y));
  let k0 = lid.y * 8u + lid.x;
  for (var k = k0; k < 144u; k += 64u) {
    let q = base + vec2i(i32(k % 12u) - 2, i32(k / 12u) - 2);
    heightTile[k] = textureLoad(trailIn, clamp(q, vec2i(0), dI - 1), 0).a;
  }
  workgroupBarrier();
  let i = gid.y * dim.x + gid.x;
  let lx = i32(lid.x);
  let ly = i32(lid.y);
  let h = tileHeight(lx, ly);
  if (h < 2e-6 || U.ext.w > 0.5) { flux[i] = vec2f(0.0); return; }
  let dx = U.dims.xy / vec2f(dim);
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(dim);
  let air = paneAirflow(uv, U.sim.y, U.env.w, U.gust.xy, U.gust.w);
  let shear = 0.0018 * air * length(air); // Pa, 0.5 rho_air Cf with Cf ~0.003
  let grad = vec2f(headAt(lx + 1, ly, dx) - headAt(lx - 1, ly, dx), headAt(lx, ly + 1, dx) - headAt(lx, ly - 1, dx)) / (2.0 * dx);
  let gravity = vec2f(U.ext.x, U.ext.y - U.env.y);
  let mobility = h * h / 3e-6; // h² / (3 nu)
  let speed = mobility * gravity + shear * (h / 0.002);
  // Limit the explicit capillary contribution and total outgoing Courant
  // number. Every neighbour gathers exactly the flux debited here.
  let step = U.sim.x / dx;
  let cap = clamp(mobility * grad * step, vec2f(-0.09), vec2f(0.09));
  let courant = (speed * step - cap) * smoothstep(2e-6, 26e-6, h);
  flux[i] = h * 1000.0 * courant / max(1.0, 1.16 * (abs(courant.x) + abs(courant.y)));
}
var<workgroup> sprayCols: array<vec2f, 8>;
var<workgroup> overflowShared: f32;
var<workgroup> fluxTile: array<vec2f, 100>;
fn advectedFilm(lx: u32, ly: u32, gx: u32, gy: u32, dim: vec2u, old: f32) -> f32 {
  let c = (ly + 1u) * 10u + (lx + 1u);
  var h = old - dot(abs(fluxTile[c]), vec2f(1.0));
  if (gx > 0u) { h += max(0.0, fluxTile[c - 1u].x); }
  if (gx + 1u < dim.x) { h += max(0.0, -fluxTile[c + 1u].x); }
  if (gy > 0u) { h += max(0.0, fluxTile[c - 10u].y); }
  if (gy + 1u < dim.y) { h += max(0.0, -fluxTile[c + 10u].y); }
  return max(0.0, h);
}

// R = wet trail, G = fine mist and residual film, B = unresolved bead
// depth since contact, A = mobile water depth. Visor and lens use R only.
@compute @workgroup_size(8, 8) fn updateTrail(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let dim = textureDimensions(trailOut);
  // Channels G and B store deposited water, in units of 12 and 18 µm.
  // This is a storage scale only. Accumulation, optical area and removal
  // all use the same incoming volume. Drops too fine for the pool go here.
  let pane = U.env.w < 0.5;
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(dim);
  var incoming = vec2f(0.0);
  var overflow = 0.0;
  if (pane) {
    let base = gid.xy - lid.xy;
    if (lid.x == 0u && lid.y == 0u) { overflowShared = overflowDepth(); }
    if (lid.y == 0u) {
      let col = f32(base.x + lid.x);
      sprayCols[lid.x] = sprayDepth((col + 0.5) / f32(dim.x));
    }
    if (U.ext.w <= 0.5) {
      let dI = vec2i(i32(dim.x), i32(dim.y));
      let bI = vec2i(i32(base.x), i32(base.y));
      let k0 = lid.y * 8u + lid.x;
      for (var k = k0; k < 100u; k += 64u) {
        let q = bI + vec2i(i32(k % 10u) - 1, i32(k / 10u) - 1);
        var fv = vec2f(0.0);
        if (all(q >= vec2i(0)) && all(q < dI)) { fv = flux[u32(q.y) * dim.x + u32(q.x)]; }
        fluxTile[k] = fv;
      }
    }
  }
  workgroupBarrier();
  if (pane) {
    incoming = (sprayCols[lid.x] + vec2f(0.0, U.inlet.z)) / vec2f(12.0, 18.0);
    overflow = overflowShared;
  }
  if (gid.x >= dim.x || gid.y >= dim.y) { return; }
  if (U.ext.w > 0.5) {
    textureStore(trailOut, vec2i(gid.xy), vec4f(0.0, incoming, overflow));
    return;
  }
  let prev = textureLoad(trailIn, vec2i(gid.xy), 0);
  let dt = U.sim.x;
  var riv = prev.r * exp(-dt / mix(0.75, 1.35, clamp(U.sim.z + U.sim.w, 0.0, 1.0)));
  let drying = 0.12 + 0.25 * clamp(U.sim.y / 40.0, 0.0, 2.0);
  var haze = prev.g * exp(-dt * drying) + incoming.x;
  var acc = prev.b * exp(-dt * (0.14 + U.sim.y * 0.003)) + incoming.y;
  var edge = 0.0;
  if (pane) { edge = advectedFilm(lid.x, lid.y, gid.x, gid.y, dim, prev.a) * exp(-dt * (0.16 + U.sim.y / 175.0)); }

  // Stamp moving drops in this tile as fine, delicate continuous rivulet threads
  let tx = u32(clamp(i32(uv.x * f32(TILE_X)), 0, i32(TILE_X) - 1));
  let ty = u32(clamp(i32(uv.y * f32(TILE_Y)), 0, i32(TILE_Y) - 1));
  let tid = ty * TILE_X + tx;
  let cnt = min(atomicLoad(&tileCount[tid]), MAX_TILE);
  for (var k = 0u; k < cnt; k++) {
    let j = tileIdx[tid * MAX_TILE + k];
    let d = dropsOut[j];
    let r = d.v.z;
    if (r <= 1e-6 || d.m.z <= 0.0) { continue; }
    let sd = segDistM(uv, d.p.zw, d.p.xy, U.dims.xy);
    let trailW = max(r * 0.52, 1.15 * max(U.dims.x / f32(dim.x), U.dims.y / f32(dim.y)));
    if (sd.x >= trailW) { continue; }
    let stamp = 1.0 - smoothstep(0.0, trailW, sd.x);
    // Integral of this smooth cross section over a segment plus its round ends.
    let dist = length((d.p.xy - d.p.zw) * U.dims.xy);
    let areaMM2 = 1e6 * trailW * (dist + 0.3 * PI * trailW);
    let depth = stamp * d.m.z / areaMM2;
    if (pane) { edge += depth; }
    riv = max(riv, min(0.86, select(52.0, 12.0, pane) * depth));
  }

  // Collect advected film, deposited trail water, mist and unresolved beads.
  // R is wetting history, so the same trail volume cannot be picked up twice.
  // Only precipitation arriving *after* contact can build up behind the blade.
  let cell = contactCell(uv, 0.0);
  if (cell >= 0) {
    let rel = (uv - U.wiper.xy) * U.dims.xy;
    let rho = length(rel);
    let after = clamp((U.wipe.y - atan2(rel.x, rel.y)) / (U.wipe.y - U.wipe.x), 0.0, 1.0);
    let oldMM = edge + (haze - after * incoming.x) * 0.012 + (acc - after * incoming.y) * 0.018
              + overflow * (1.0 - after);
    let speed = abs(U.wipe.w) * rho;
    // Faster sliding lets more water through the contact (Deleau, ch. 3).
    // Bound the sub-micron residue by the water actually available here.
    let filmMM = min(oldMM, 0.00008 + 0.00048 * speed / (speed + 1.2));
    let texelMM = U.dims.xy * 1000.0 / vec2f(dim);
    atomicAdd(&pickup[cell], u32(round((oldMM - filmMM) * texelMM.x * texelMM.y * 1000.0)));
    riv = 0.0;
    edge = 0.0;
    overflow *= after;
    acc = incoming.y * after;
    haze = filmMM / 0.012 + incoming.x * after;
  }
  edge += overflow;
  if (U.ext.z > 0.0) {
    let massPL = atomicExchange(&landed[gid.y * dim.x + gid.x], 0u);
    let texelMM = U.dims.xy * 1000.0 / vec2f(dim);
    edge += f32(massPL) * 1e-6 / (texelMM.x * texelMM.y);
  }
  if (riv < 0.004) { riv = 0.0; }
  if (haze < 1e-7) { haze = 0.0; }
  if (edge < 1e-7) { edge = 0.0; }
  textureStore(trailOut, vec2i(gid.xy), vec4f(riv, haze, acc, edge));
}

// A single workgroup advances a finite volume per length of rubber. Each
// interface transfers the same volume out of one cell and into the next.
// The two open ends drain to the scuttle and the outer edge of the pane.
var<workgroup> flow: array<vec2f, BLADE_N>;
@compute @workgroup_size(64) fn advanceBlade(@builtin(local_invocation_index) i: u32) {
  let captured = f32(atomicExchange(&pickup[i], 0u)) * 0.001;
  let old = blade[i];
  let dt = U.sim.x;
  let dr = cellLength();
  let rho = U.wipe.z * U.wiper.z + (f32(i) + 0.5) * dr;
  let axis = vec2f(sin(U.wipe.y), cos(U.wipe.y));
  let a = rho * U.wipe.w * U.wipe.w + dot(axis, vec2f(U.ext.x, U.ext.y - U.env.y));
  // Damped radial flow. Bound the flux to the volume present at this step.
  let velocity = mix(old.y, a * 0.036, 1.0 - exp(-dt / 0.036));
  let fraction = clamp(velocity * dt / dr, -0.98, 0.98);
  var volume = old.x * (1.0 - U.ext.z) + captured;
  flow[i] = volume * vec2f(max(-fraction, 0.0), max(fraction, 0.0));
  workgroupBarrier();
  volume -= flow[i].x + flow[i].y;
  if (i > 0u) { volume += flow[i - 1u].y; }
  if (i + 1u < BLADE_N) { volume += flow[i + 1u].x; }
  if (U.ext.w > 0.5 || U.wiper.z <= 0.0) { blade[i] = vec4f(0.0); return; }

  // The inner end drains into the cowl. At the free end, water wraps
  // around the tip, pools until detachment, then leaves with the velocity
  // of the rubber plus the outward flow. New caps enter the next tile pass.
  var pool = old.z;
  var ejected = 0.0;
  if (i == BLADE_N - 1u) {
    let over = max(0.0, volume - 1.1 * dr * 1000.0) * (1.0 - exp(-dt * abs(U.wipe.w) * 5.0));
    volume -= over;
    pool += flow[i].y + over;
    for (var k = 0u; k < TIP_SLOTS && pool >= 6.0; k++) {
      let slot = N_DROPS - 1u - k;
      if (dropsOut[slot].v.z > 0.0) { continue; }
      let key = u32(U.env.x) * 31u + k;
      let v = min(pool, 6.0 + 34.0 * wRnd(key, 56u));
      let rad = pow(v / CAP, 1.0 / 3.0) * 0.001;
      let t = wRnd(key, 17u);
      let phi = mix(U.wipe.x, U.wipe.y, t);
      let axisTip = vec2f(sin(phi), cos(phi));
      let radial = max(0.08, velocity) + 0.18 * wRnd(key, 90u);
      let tip = reachAt(t).y;
      let tipRate = (U.wiper.z - U.reach.y) / max(dt, 1e-5);
      let vM = axisTip * (radial + tipRate) + vec2f(axisTip.y, -axisTip.x) * (U.wipe.w * tip * 0.65);
      let uv = U.wiper.xy + axisTip * (tip + rad + 0.001) / U.dims.xy;
      dropsOut[slot] = WDrop(vec4f(uv, uv), vec4f(vM / U.dims.xy, rad, 1.35),
                             vec4f(0.0, t, 0.0, TAU * wRnd(key, 39u)));
      pool -= v; ejected += v;
    }
  }
  blade[i] = vec4f(max(volume, 0.0), velocity, pool, ejected);
}
`;

// Buffers, kernel constants and draw passes use the same grid description.
function grid(prefix, nDrops, tx, ty, maxTile, tw, th) {
  const pane = prefix === 'glass', format = pane ? 'rgba16float' : 'rgba8unorm';
  return { prefix, nDrops, tx, ty, maxTile, tw, th, pane, format, code: makeSimWgsl(nDrops, tx, ty, maxTile, format) };
}
const FRONT = grid('glass', 24576, 112, 112, 80, 512, 512);
const SIDE = grid('windows', 8192, 128, 32, 32, 512, 128); // both doors, separated by a dry margin
const LENS = grid('lens', 1536, 32, 18, 32, 256, 144);
const LENS_MAX_TILE = LENS.maxTile;

// Water on the curved windscreen and door windows.
// Coverage and largest visible cap on the glass. sight is the way the eye looks along the pane,
// oblique a cap's projection at that angle: the cosine to the normal, the half axis of its silhouette, its shift.
const WGSL_BEADS = /* wgsl */`
// How long the eye gathers a drop on the move (s)
const GAZE = ${GAZE};
struct Beads { point: vec2f, alpha: f32, radius: f32, peak: f32 }
fn beadsAt(uv: vec2f, tid: u32, stride: u32, blur: f32, sight: vec2f, oblique: vec3f) -> Beads {
  var b: Beads;
  let cnt = min(tileCount[tid], stride);
  for (var k = 0u; k < cnt; k++) {
    let d = drops[tileIdx[tid * stride + k]];
    let r = d.v.z;
    let st = d.v.w;
    var delta = (uv - d.p.xy) * U.dims.xy;
    delta += sight * ((oblique.x - 1.0) * dot(delta, sight) + r * oblique.z);
    let velocity = d.v.xy * U.dims.xy;
    let speed = length(velocity); let smear = speed * GAZE;
    let limit = r * st + blur + smear;
    if (dot(delta, delta) >= limit * limit) { continue; }
    // Its path while the eye gathers it: the same cap at every point, each for its share of the time.
    if (speed > 0.001) {
      let way = velocity / speed; let a = dot(delta, way);
      delta -= way * clamp(a, -smear, 0.0);
    }
    let share = 2.0 * r / (2.0 * r + smear);
    delta += sight * (dot(delta, sight) * (1.0 / oblique.y - 1.0));
    // Use the equal-area disk of the footprint on the curved pane. The
    // trailing half stretches as on the visor, holding cap volume fixed.
    let along = dot(delta, velocity);
    let scale = select(1.0, 1.0 / st, along < 0.0);
    let local = delta + velocity * (along * (scale - 1.0) / max(dot(velocity, velocity), 1e-10));
    let radius = r * pow(2.0 / (1.0 + st), 1.0 / 3.0);
    let p = local / radius;
    let aperture = (blur / radius) * sqrt(scale / oblique.y);
    let coverage = footprint(p, aperture).x * share;
    if (coverage > b.peak) { b.peak = coverage; b.point = p; b.radius = aperture; }
    b.alpha += (1.0 - b.alpha) * coverage;
  }
  return b;
}

// Preserve nearby detail through smooth film. A cap images a wider cone
// and sees the surrounding environment where the cabin hides the world.
fn throughGlass(ray: vec3f, rough: f32, area: f32) -> vec3f {
  let q = wetProjection(ray);
  let uv = 0.5 + 0.5 * q;
  let edge = max(abs(q.x), abs(q.y));
  let hit = textureSampleLevel(glassMeta, lin, uv, 0.0);
  let valid = smoothstep(0.6, 1.0, hit.a) * (1.0 - smoothstep(0.93, 1.0, edge));
  var col = vec3f(0.0);
  if (valid > 0.0) {
    if (rough < 0.45) { col = textureSampleLevel(fineTex, lin, uv, 0.0).rgb; }
    if (rough < 0.1) {
      let sharp = textureSampleLevel(sceneTex, lin, uv, 0.0).rgb;
      col = mix(sharp, col, rough * 10.0);
    } else {
      let z = max(0.04, dot(ray, view.camFwd.xyz));
      let coarse = textureSampleLevel(coarseTex, lin, uv, 0.5 * log2(area / (z*z*z)));
      col = mix(col, coarse.rgb / max(coarse.a, 0.01), smoothstep(0.1, 0.45, rough));
    }
  }
  if (valid < 1.0) {
    let outside = textureSampleLevel(skyTex, lin, ray, 1.25).rgb * view.preExp.x;
    col = mix(outside, col, valid);
  }
  return col;
}

fn windowLight(b: Beads, t: vec3f, axes: mat3x3f) -> vec3f {
  let radius = b.radius;
  // The cone that escapes has a projected area of π(R/n)² / tz.
  // Estimate the visible fraction and its centre under the disk pupil.
  // A grazing pupil sees the edge of the transmitting ellipse clipped by
  // the contact circle. Fit its segment area and first moment in disk space.
  let cut = max(0.0, length(t.xy) - 0.48);
  let loss = 1.115 * cut * sqrt(cut);
  let offset = (0.225 - 0.94 * loss) * t.xy / t.z;
  let inv = sqrt(t.z / (1.0 - loss)) / (1.025 * 0.75);
  let a = (b.point - offset) * inv;
  let passPart = footprint(a, radius * inv);
  let ratio = min(1.0, passPart.x / max(1e-5, b.peak));
  let centre = a * passPart.y;
  let extent = sqrt(passPart.z);
  var sum = vec3f(0.0);
  const N = 4u;
  // At r² = 1/2 the exit cone covers 0.168 sr per unit disk area
  // (lensRays). Use half the width near the mask of the car interior.
  let focal = 0.5 * vec2f(textureDimensions(coarseTex)) / view.misc.xy;
  let area = max(1e-5, passPart.z * focal.x * focal.y * (0.042 * PI / f32(N)));
  var u = vec2f(0.5, 0.5);
  for (var j = 0u; j < N; j++) {
    let q = centre + extent * u;
    u = vec2f(u.y, -u.x);
    let x = q * inverseSqrt(max(1.0, 1.035 * dot(q, q)));
    let pt = offset + 0.76875 * (x + t.xy * (dot(x, t.xy) * (1.0 / (t.z * (1.0 + t.z)) - 2.5 * loss)));
    let w = capExit(pt, t);
    if (w.w > 0.0) { sum += throughGlass(axes * w.xyz, radius, area) * w.w; }
  }
  // The full pupil transmits 0.934 on average versus 0.972 at r² = 1/2.
  return sum * (ratio * (1.0 - 0.04 * passPart.z) / f32(N));
}`;

const DRAW_FS = /* wgsl */`
${WGSL_SHARED}
${WGSL_GLASS}
${WGSL_VIEW_RAY}
const TILE_X = ${FRONT.tx}u;
const TILE_Y = ${FRONT.ty}u;
const MAX_TILE = ${FRONT.maxTile}u;

${bindings({
  view: uniform('View'), U: uniform('GlassSimU'), drops: read('array<WDrop>'),
  tileCount: read('array<u32>'), tileIdx: read('array<u32>'), trailTex: tex2d, glassMeta: tex2d,
  sceneTex: tex2d, fineTex: tex2d, coarseTex: tex2d, lin: 'sampler', skyTex: texCube,
  bladeVolume: read('array<vec4f, BLADE_N>'), glassNormals: tex2d,
})}

fn toWorld(d: vec3f) -> vec3f { return U.frame0.xyz * d.x + U.frame1.xyz * d.y + U.frame2.xyz * d.z; }

// The eye looks past the pane, so its pupil sees a disc of it, not a point: the middle and four places around it stand
// for that disc.
const PUPIL = array<vec2f, 5>(vec2f(0.0), vec2f(0.62, 0.24), vec2f(-0.24, 0.62), vec2f(-0.62, -0.24), vec2f(0.24, -0.62));

// The water the blade drives ahead of it: a ridge along its leading edge, tallest against the rubber and thinning
// ahead, as wide as the water it has gathered, broken into beads along the blade. xy slope (glass u, v), z cover.
fn bladeBow(uv: vec2f, blur: f32, ray: vec2f) -> vec3f {
  if (U.wiper.w < 0.5 || U.wipe.y == U.wipe.x) { return vec3f(0.0); }
  let rel = (uv - U.wiper.xy) * U.dims.xy;
  let rho = length(rel);
  if (rho < U.wipe.z * U.wiper.z || rho > U.wiper.z) { return vec3f(0.0); }
  let phi = atan2(rel.x, rel.y);
  let dir = sign(U.wipe.y - U.wipe.x);
  let ahead = (phi - U.wipe.y) * dir * rho - LIP;
  let coord = clamp(cellCoord(rho) - 0.5, 0.0, f32(BLADE_N - 1u));
  let i = u32(coord);
  let volume = mix(bladeVolume[i].x, bladeVolume[min(i + 1u, BLADE_N - 1u)].x, fract(coord));
  let area = volume / (cellLength() * 1000.0);
  if (area < 0.005) { return vec3f(0.0); }
  // The water bank widens as the blade loads up. Small variations of
  // width along the edge make the crest bulge and pinch. For each
  // section, h = 3 A (1-x)^2 / width integrates back to the stored A.
  let rough = wNoise(vec2f(rho * 123.0, phi * 5.0));
  let film = wNoise(vec2f(rho * 42.0, phi * 2.5));
  let fast = smoothstep(0.25, 1.85, abs(U.wipe.w) * rho);
  let width = ridgeWidthMM(area) * (0.72 + 0.52 * rough + 0.31 * film + 0.28 * fast);
  let tangent = vec2f(cos(phi), -sin(phi)) * dir;
  // Match the variance of the projected pupil with a box across the
  // ridge. A narrow ridge can only obscure a fraction of that aperture.
  let b = 866.0254 * blur * sqrt(1.0 + sq(dot(ray, tangent)));
  let ends = clamp((ahead * 1000.0 + vec2f(-b, b)) / width, vec2f(0.0), vec2f(1.0));
  if (ends.x >= ends.y) { return vec3f(0.0); }
  let x = 0.5 * (ends.x + ends.y);
  let height = 3.0 * area * (sq(1.0 - x) + sq(ends.y - ends.x) / 12.0) / width;
  let outward = vec2f(sin(phi), cos(phi));
  let across = 6.0 * area * (1.0 - x) / (width * width);
  let along = 0.16 * (rough - film) + (bladeVolume[min(i + 1u, BLADE_N - 1u)].x
             - bladeVolume[max(i, 1u) - 1u].x) / max(0.1, 2.0 * width * sq(1000.0 * cellLength()));
  let cover = sat((ends.y - ends.x) * width / (2.0 * b)) * smoothstep(0.002, 0.052, height);
  return vec3f(tangent * across + outward * along, cover);
}

${CAP_OPTICS}
${WGSL_BEADS}
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  // Reconstruct the pane at the unjittered display pixel. A nearest UV from
  // the render-resolution prepass makes small drops jump at every FSR phase.
  let metaUV = in.uv + view.jitter.xy * vec2f(0.5, -0.5);
  let gm = textureSampleLevel(glassMeta, lin, metaUV, 0.0);
  let door = U.env.w > 2.5;
  if (gm.a < 0.5 || (gm.y < -0.06 * gm.a) != door) { discard; }
  let edgeAA = smoothstep(0.5, 0.99, gm.a);
  let rawUV = gm.xy / gm.a;
  let uvG = select(rawUV, vec2f(rawUV.x, -0.125 - rawUV.y), door);
  let inPane = uvG.x >= -0.02 && uvG.x <= 1.02 && uvG.y >= -0.02 && uvG.y <= 1.02;
  if (!inPane) { return vec4f(0.0); }
  let uvC = clamp(uvG, vec2f(0.0), vec2f(1.0));


  let viewDir = normalize(viewRayUV(in.uv, vec2f(0.0)));
  let signX = select(-1.0, 1.0, uvG.x >= 0.5);
  let s3 = select(vec3f(0.0, U.glass.z, U.glass.w), vec3f(signX * U.glass.x, 1.0, 0.0), door);
  let nGlassCar = select(vec3f(0.0, U.glass.w, -U.glass.z), vec3f(signX, -U.glass.x, -U.glass.y), door);
  let axis = select(vec3f(1.0, 0.0, 0.0), vec3f(signX * U.glass.y, 0.0, 1.0), door);
  // The solver uses a metric atlas. Its optical frame follows the mesh
  // under the pixel, including the roll at the RB17's curved shoulders.
  let encoded = textureSampleLevel(glassNormals, lin, metaUV, 0.0);
  let measured = 2.0 * encoded.xyz - encoded.w;
  var gNorm = normalize(select(toWorld(nGlassCar), measured, dot(measured, measured) > 0.04));
  if (dot(gNorm, viewDir) > 0.0) { gNorm = -gNorm; }
  let ax = normalize(toWorld(axis));
  let ay = normalize(toWorld(s3));
  let sideTangent = ax - gNorm * dot(ax, gNorm);
  let fallback = cross(ay, gNorm);
  let gRight = normalize(select(fallback, sideTangent, dot(sideTangent, sideTangent) > 0.002));
  let ortho = cross(gRight, gNorm);
  let gUp = select(-ortho, ortho, dot(ortho, ay) > 0.0);
  let grazing = max(0.23, dot(gNorm, -viewDir));
  let tangent = vec2f(dot(viewDir, gRight), dot(viewDir, gUp));
  let pixelM = 2.0 * view.misc.y * (gm.z / gm.a) / view.outSize.y;
  // Focus distance is shared with the on-board rain. Match second
  // moments of a circular pupil and one square display pixel.
  let pupilR = 0.5 * U.inlet.w * abs(1.0 - gm.z / (40.0 * gm.a));
  let blur = sqrt(pupilR * pupilR + pixelM * pixelM / 3.0);
  // The sphere supporting a cap of height 0.8r has radius 1.025r and its
  // centre sits 0.225r below the contact plane. Project its silhouette,
  // including the ellipse of contact, into the plane perpendicular to sight.
  let sine = length(tangent);
  let alongView = tangent / max(sine, 1e-5);
  let upper = select(grazing, 1.025 - 0.225 * sine, sine > 0.225 / 1.025);
  let semiAxis = (upper + grazing) * 0.5;
  let centreShift = (upper - grazing) * 0.5;
  let grid = select(vec2u(TILE_X, TILE_Y), vec2u(${SIDE.tx}u, ${SIDE.ty}u), door);
  let stride = select(MAX_TILE, ${SIDE.maxTile}u, door);
  let tile = min(vec2u(uvC * vec2f(grid)), grid - 1u);
  let tid = tile.y * grid.x + tile.x;
  let beads = beadsAt(uvC, tid, stride, blur, alongView, vec3f(grazing, semiAxis, centreShift));

  // Trails and the water left at wiper reversals.
  let tStep = 1.0 / vec2f(textureDimensions(trailTex));
  let reach = max(vec2f(blur) / U.dims.xy, 0.5 * tStep);
  var tr: array<vec4f, 5>; var trC = vec4f(0.0); var wet = 0.0;
  let bow = bladeBow(uvC, blur, tangent / grazing);
  for (var k = 0; k < 5; k++) {
    tr[k] = textureSampleLevel(trailTex, lin, uvC + PUPIL[k] * reach, 0.0);
    trC += 0.2 * tr[k];
    wet += 0.2 * max(smoothstep(0.08, 0.42, tr[k].r) * 0.34, smoothstep(0.009, 0.22, tr[k].a));
  }
  wet = max(wet, bow.z);
  // Unresolved area is volume × π/(CAP × effective radius). Poisson coverage accounts for overlaps.
  let mistArea = PI * (trC.g * 12.0) / (CAP * 28.0);
  let fineArea = trC.b * 18.0 * select(PI / (CAP * 175.0), U.catchment.z, U.catchment.z > 0.0);
  let haze = 1.0 - exp(-(mistArea + fineArea) * (semiAxis / grazing));
  // Resolve three disjoint shares of the pupil. The blade or film lies
  // under the resolved drops. Mist covers a fraction of the rest.
  let film = wet * (1.0 - beads.alpha);
  let fog = haze * ((1.0 - beads.alpha) - film);
  let fade = edgeAA * U.env.z;
  let opacity = beads.alpha + film + fog;
  if (opacity <= 0.0001) { return vec4f(0.0); }
  let axes = mat3x3f(gRight, gUp, -gNorm);
  let into = transpose(axes) * refract(viewDir, gNorm, 0.75);
  var col = vec3f(0.0);
  if (beads.alpha > 0.0) { col = windowLight(beads, into, axes) * beads.alpha; }
  if (film > 0.0) {
    // Central differences in metres at each place in the pupil. Water wets the glass it has just run over, so no film
    // stands steeper than about 15 degrees.
    for (var k = 0; k < 5; k++) {
      let at = uvC + PUPIL[k] * reach;
      let trR = textureSampleLevel(trailTex, lin, at + vec2f(tStep.x, 0.0), 0.0); let trL = textureSampleLevel(trailTex, lin, at - vec2f(tStep.x, 0.0), 0.0);
      let trU = textureSampleLevel(trailTex, lin, at + vec2f(0.0, tStep.y), 0.0); let trD = textureSampleLevel(trailTex, lin, at - vec2f(0.0, tStep.y), 0.0);
      let trailSlope = vec2f(trL.r - trR.r, trD.r - trU.r) * (0.0005 / select(12.0, 52.0, door)) / (U.dims.xy * tStep);
      let bandSlope = vec2f(trL.a - trR.a, trD.a - trU.a) * 0.0005 / (U.dims.xy * tStep);
      let steep = mix(mix(trailSlope, bandSlope, smoothstep(0.009, 0.22, tr[k].a)), bow.xy * (1.0 + 0.5 * PUPIL[k].x), bow.z);
      let slope = steep / max(1.0, length(steep) / 0.27);
      let exitRay = waterExit(into, normalize(vec3f(slope, 1.0)));
      if (exitRay.w > 0.0) {
        col += throughGlass(axes * exitRay.xyz, 0.12 + 0.3 * length(slope), 1e-4) * (0.2 * exitRay.w * film);
      }
    }
  }
  if (fog > 0.0) {
    let base = textureSampleLevel(fineTex, lin, in.uv, 0.0).rgb;
    let sky = textureSampleLevel(skyTex, lin, viewDir, 2.25).rgb * view.preExp.x;
    let wide = textureSampleLevel(coarseTex, lin, in.uv, 0.0).rgb;
    col += (base * 0.71 + sky * 0.09 + wide * 0.20) * fog;
  }
  return vec4f(hdr3(col * fade), opacity * fade);
}
`;

// ---- 4. Shared Ping-Pong Drop & Trail Simulation Base -------------------------------------------------------------
class DropSimBase {
  constructor() {
    this.u = new Float32Array(56 + 4 * PANE_BINS);
    this.rain = new PaneRain();
    this.bins = this.u.subarray(56);
    this.clear();
    this.key = '';
    this.seed = 0;
    this._time = 0;
    this._trailFlip = 0;
    this._paused = false;
  }

  clear() {
    this.active = false;
    this.reset = true;
    this._wetTimer = 0;
  }

  async _initSim({ prefix, nDrops, tx, ty, maxTile, tw, th, pane, format, code }, extraPipes = []) {
    const U = GPUTextureUsage, module = shader(prefix + '-sim', code);
    const pipeline = (name, entryPoint) => computePipeline({
      label: prefix + '-' + name, layout: 'auto', compute: { module, entryPoint },
    });
    this.prefix = prefix;
    this.U = uniformBuffer(prefix + '-u', this.u.byteLength);
    this.dropsBufs = [storageBuffer(prefix + '-drops-a', nDrops * 48), storageBuffer(prefix + '-drops-b', nDrops * 48)];
    this.tileCount = storageBuffer(prefix + '-tile-cnt', tx * ty * 4);
    this.tileIdx = storageBuffer(prefix + '-tile-idx', tx * ty * maxTile * 4);
    this.trails = [
      texture(prefix + '-trail-a', format, tw, th, { usage: U.STORAGE_BINDING | U.TEXTURE_BINDING }),
      texture(prefix + '-trail-b', format, tw, th, { usage: U.STORAGE_BINDING | U.TEXTURE_BINDING }),
    ];
    this.trailViews = this.trails.map((t) => t.createView());
    this.blade = storageBuffer(prefix + '-blade', 64 * 16);
    this.pickup = storageBuffer(prefix + '-pickup', (64 + 1) * 4);
    this.flux = storageBuffer(prefix + '-flux', pane ? tw * th * 8 : 8);
    this.landed = storageBuffer(prefix + '-release', pane ? tw * th * 4 : 4);
    this.plume = storageBuffer(prefix + '-incoming', 5 * 4);
    // Compile each kernel with its dispatch size and both ping-pong groups.
    // The order here is also the order of execution, including the wiper passes.
    const inputs = [0, 1].map(f => [this.U, this.dropsBufs[f], this.dropsBufs[1 - f], this.tileCount, this.tileIdx,
      this.trailViews[f], this.trailViews[1 - f], this.blade, this.pickup, this.flux, this.landed, this.plume]);
    const step = async (name, entry, x, y = 1, enabled = null) => {
      const pipe = await pipeline(name, entry);
      const groups = inputs.map(res => entryBindGroup(pipe, res, prefix + '-' + name));
      return { pipe, groups, x, y, enabled };
    };
    const drops = Math.ceil(nDrops / 64);
    const stages = [
      step('sim-drops', 'simDrops', drops),
      step('clear-tiles', 'clearTiles', Math.ceil(tx * ty / 64)),
      step('bin-drops', 'binDrops', drops),
      pane && step('film-flow', 'filmFlow', tw / 8, th / 8, u => u[39] <= 0.5),
      pane && step('release', 'releaseBlade', 8, 2, u => u[38] > 0),
      step('trail', 'updateTrail', tw / 8, th / 8),
      pane && step('blade', 'advanceBlade', 1),
    ].filter(Boolean);
    const plume = (pane || prefix === 'lens') && pipeline('incoming', 'samplePlume');
    const [steps, incoming, extra] = await Promise.all([Promise.all(stages), plume, Promise.all(extraPipes)]);
    this.steps = steps;
    this.pPlume = incoming;
    return extra;
  }

  setPlume(view, vol) {
    this.u[2] = 0;
    if (!this.active || !view) return;
    this.u[2] = vol.near;
    this.u[3] = 1 / Math.log(vol.far / vol.near);
    if (view === this._plumeView) return;
    this._plumeView = view;
    const inputs = [this.U];
    inputs[11] = this.plume; inputs[12] = view; inputs[13] = sampler('linear');
    this.gPlume = entryBindGroup(this.pPlume, inputs, this.prefix + '-incoming');
  }

  _stepSim(enc) {
    if (this._paused && !this.reset) return;
    gpu.device.queue.writeBuffer(this.U, 0, this.u);
    const f = this._trailFlip;
    enc.clearBuffer(this.pickup, 64 * 4, 4);
    const c = enc.beginComputePass({ label: this.prefix + '-sim' });
    if (this.pPlume && this.u[2] > 0) {
      c.setPipeline(this.pPlume); c.setBindGroup(0, this.gPlume); c.dispatchWorkgroups(1);
    }
    for (const { pipe, groups, x, y, enabled } of this.steps) {
      if (enabled && !enabled(this.u)) continue;
      c.setPipeline(pipe);
      c.setBindGroup(0, groups[f]);
      c.dispatchWorkgroups(x, y);
    }
    c.end();
    this._trailFlip = 1 - f;
    this.reset = false;
  }
}

// ---- 5. Windscreen Class ------------------------------------------------------------------------------------------
class Windscreen extends DropSimBase {
  constructor() {
    super();
    this.frame = new Float32Array(33);
    this.metaU = new Float32Array(32);
    this.side = new DropSimBase();
    this._glassDrawn = false;
  }

  async init() {
    const U = GPUTextureUsage;
    const metaMod = shader('glass-meta', GLASS_META_WGSL);
    const inst = {
      arrayStride: 48 * 4, stepMode: 'instance',
      attributes: [4, 5, 6].map((loc, i) => ({ shaderLocation: loc, offset: i * 16, format: 'float32x4' })),
    };
    [this.pDraw, this.pMeta] = await this._initSim(FRONT, [
      fullscreenPipeline('glass-water', DRAW_FS, [{ format: 'rgba16float' }]),
      renderPipeline({
        label: 'glass-meta', layout: 'auto',
        vertex: { module: metaMod, entryPoint: 'vs', buffers: [VERTEX_LAYOUT, inst] },
        fragment: { module: metaMod, entryPoint: 'fs', targets: [{ format: 'rgba16float' }, { format: 'rgba8unorm' }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: 'greater-equal' },
      }),
      this.side._initSim(SIDE),
    ]);
    this.metaUbo = uniformBuffer('glass-meta-u', this.metaU.byteLength);
    this._dummyMeta = texture('glass-meta-dummy', 'rgba16float', 1, 1, { usage: U.TEXTURE_BINDING | U.RENDER_ATTACHMENT });
    this._dummyMetaView = this._dummyMeta.createView();
  }

  get glassMetaView() {
    return this._glassDrawn && this._glassMetaView ? this._glassMetaView : this._dummyMetaView;
  }

  // A 1x1 stand-in for glassMeta, for views without a cockpit glass (the rear-view mirrors: particles.js)
  get dummyMetaView() { return this._dummyMetaView; }

  setInputs(viewUbo, fineView, coarseView, sceneViews) {
    this._viewUbo = viewUbo;
    this._fineView = fineView;
    this._coarseView = coarseView;
    this._sceneViews = sceneViews;
    this._drawGroups = this._doorGroups = null;
    this._boundMeta = null;
    this._boundSky = null;
  }

  releaseMeta() {
    this._glassDrawn = false;
    this._glassMeta?.destroy();
    this._glassNormals?.destroy();
    this._glassMeta = this._glassNormals = this._glassMetaView = this._normalView = null;
    this._drawGroups = this._doorGroups = this._boundMeta = null;
  }

  // Render the player car's existing curved glazing mesh into render-res glassMeta (u, v, linearDepth, mask).
  // Runs right after G-buffer so rain.js & particles.js get pixel-exact closed-cockpit occlusion.
  renderGlassPrepass(enc, cars, view, carIdx, depthView, particles) {
    this._glassDrawn = false;
    const cg = this.pMeta && (this.active || particles) && carIdx >= 0 && cars?.cockpitGlassOf(carIdx);
    if (!cg) {
      // Keep both targets through brief camera changes and gaps between bursts of spray.
      if (this._glassMeta && ++this._idleFrames >= 90) this.releaseMeta();
      return;
    }
    this._idleFrames = 0;
    const rw = view.width || 1, rh = view.height || 1;
    if (this._glassMeta?.width !== rw || this._glassMeta.height !== rh) {
      this.releaseMeta();
      const opts = { usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING };
      this._glassMeta = texture('glass-meta', 'rgba16float', rw, rh, opts);
      this._glassMetaView = this._glassMeta.createView();
      this._glassNormals = texture('glass-normals', 'rgba8unorm', rw, rh, opts);
      this._normalView = this._glassNormals.createView();
    }
    if (this._metaViewUbo !== view.ubo) {
      this._metaViewUbo = view.ubo;
      this._metaGroup = bindGroup(this.pMeta, 0, [view.ubo, this.metaUbo], 'glass-meta');
    }
    const g = cg.glass, mu = this.metaU;
    mu[0] = g[0]; mu[1] = g[1]; mu[2] = g[2]; mu[3] = g[3];
    mu[4] = g[4]; mu[5] = g[5]; mu[6] = g[6];
    // Keep the swept part of the curved RB17 canopy in spindle coordinates.
    // At full throw the RB17 tip sits 208 mm behind the tangent plane.
    mu[7] = cg.rigged ? 0.22 : 0.04;
    const w = this.windows = cg.windows;
    mu[12] = 0;
    if (w) {
      mu[8] = w.z0; mu[9] = w.y0; mu[10] = 0.5 / w.dz; mu[11] = 1 / w.dy;
      mu[12] = w.left; mu[13] = w.right;
      for (let i = 0; i < 2; i++) {
        const h = w.hinges[i], pose = cars.body[48 * carIdx + (i ? 44 : 47)];
        if (!h.axis || !h.pivot || !h.angle) { mu[27 + i*4] = 0; continue; }
        mu.set(h.pivot, 16 + i*4);
        mu.set(h.axis, 24 + i*4);
        mu[27 + i*4] = h.angle[0] + (h.angle[1] - h.angle[0]) * pose;
      }
    }
    gpu.device.queue.writeBuffer(this.metaUbo, 0, mu);
    const pass = enc.beginRenderPass({
      label: 'glass-meta',
      colorAttachments: [this._glassMetaView, this._normalView].map((view, i) => ({
        view, loadOp: 'clear', storeOp: i && !this.active ? 'discard' : 'store', clearValue: [0, 0, 0, 0],
      })),
      depthStencilAttachment: { view: depthView, depthReadOnly: true },
    });
    pass.setPipeline(this.pMeta);
    pass.setBindGroup(0, this._metaGroup);
    pass.setVertexBuffer(0, cg.mesh.vb);
    pass.setVertexBuffer(1, cg.bodyBuf);
    pass.setIndexBuffer(cg.mesh.ib, cg.mesh.indexFormat);
    pass.drawIndexed(cg.mesh.indexCount, 1, 0, 0, cg.instance);
    pass.end();
    this._glassDrawn = true;
  }

  // accel: the car's acceleration (world, m/s^2: Car.accel), which the drops feel as a force the other way
  set(frame, rain, speed, dt, key = '', spray = 0, accel = null, velocity = null, wind = null, rate = rain * 10, pupil = 0.003) {
    if (!frame) { this.active = false; return; }
    dt = dt === undefined ? 1 / 60 : Math.min(Math.max(dt, 0), 0.05);
    this._paused = dt <= 0;
    const spNorm = Math.min(1, spray / 6e-7);
    if (rain > 0.01 || spNorm > 0.02) this._wetTimer = 18;
    else if ((this._wetTimer = Math.max(0, this._wetTimer - dt)) <= 0) this.reset = true;   // (the next wet spell starts afresh)
    this.active = this._wetTimer > 0;
    if (!this.active) return;
    if (key !== this.key) { this.key = key; this.reset = true; }
    if (this._paused && !this.reset) return;
    this._time += dt;
    const u = this.u;
    const xlo = frame[16], xhi = frame[17], L = Math.max(frame[18], 0.25);
    const spanU = Math.max(xhi - xlo, 0.4);
    const sy = frame[14], sz = frame[15];
    const native = frame[25] === 2;
    // Both endpoints come from the very poses used for drawing. Apparent rain
    // density can differ from the rain driving the blade, especially in spray.
    const amp = frame[23], park = frame[24];
    const prevAng = park + amp * (native ? frame[27] : wiperProfile(frame[27]));
    const curAng = park + amp * (native ? frame[26] : wiperProfile(frame[26]));
    if (this.reset) this._wdir = 0;
    // Flip at the last *rendered* angle. A parked blade releases the remainder
    // once, even after the rain stops. Pause and reset must never create a turn.
    const omega = dt > 0 ? (curAng - prevAng) / dt : 0;
    const dir = Math.sign(omega), oldDir = this._wdir || 0;
    const depAng = dir ? prevAng : u[17];
    const release = oldDir && dir !== oldDir ? (dir ? 0.84 : 1) : 0;
    this._wdir = dir;
    u[0] = spanU; u[1] = L; u[2] = 0;
    u[4] = dt; u[5] = speed; u[6] = rain; u[7] = spNorm;
    // (the beads fade out over the wet timer's last 3 s instead of vanishing at once)
    u[8] = this.seed = (this.seed + 1) % 65536; u[9] = 9.81 * sy; u[10] = Math.min(1, this._wetTimer / 3); u[11] = 0; // mode 0 = windscreen
    u[12] = (frame[20] - xlo) / spanU; u[13] = frame[21] / L; u[14] = frame[22]; u[15] = dir ? 1 : 0;
    u[16] = prevAng; u[17] = curAng; u[18] = native ? frame[28] / frame[22] : 0.22; u[19] = omega;
    if (native) u.set(frame.subarray(29, 33), 52);
    else {
      u[52] = u[54] = u[18] * u[14];
      u[53] = u[55] = u[14];
    }
    u.set(frame.subarray(0, 12), 20);
    u[32] = depAng; u[33] = oldDir; u[34] = sy; u[35] = sz; u[38] = release;
    // (smoothed over a sixth of a second: the drops answer the car's weight transfer, not every kerb's jolt)
    const ia = this._inertia || (this._inertia = [0, 0]);
    let au = 0, av = 0;
    if (accel) {
      const cx = frame[0] * accel[0] + frame[1] * accel[1] + frame[2] * accel[2];
      const cy = frame[4] * accel[0] + frame[5] * accel[1] + frame[6] * accel[2];
      const cz = frame[8] * accel[0] + frame[9] * accel[1] + frame[10] * accel[2];
      au = -cx; av = -(cy * sy + cz * sz);
    }
    const k = this.reset ? 1 : 1 - Math.exp(-dt / 0.16);
    ia[0] += (Math.max(-40, Math.min(40, au)) - ia[0]) * k; ia[1] += (Math.max(-40, Math.min(40, av)) - ia[1]) * k;
    u[36] = ia[0]; u[37] = ia[1];
    u[39] = this.reset ? 1 : 0;
    // Ambient wind and sideslip relative to the glass, in car axes. Use
    // the same world velocity and wind as the exterior rain and spray.
    let closing = speed * sy;
    u[40] = u[41] = 0;
    if (velocity && wind) {
      const x = wind[0] - velocity[0], y = wind[1] - velocity[1], z = wind[2] - velocity[2];
      u[40] = x * frame[0] + y * frame[1] + z * frame[2];
      u[41] = (x * frame[8] + y * frame[9] + z * frame[10]) - speed;
      closing = sy * (speed + u[41]) - sz * (x * frame[4] + y * frame[5] + z * frame[6]);
    }
    u[42] = spanU / L; u[43] = this._time;
    // Initialize an already wet pane with half a stroke of rain. After that,
    // only elapsed game time can deliver water, even across frame rate changes.
    if (this.reset) this.rain.reset();
    const elapsed = this.reset ? 0.5 * wiperPeriod(rain) : dt;
    const ny = sz * frame[5] - sy * frame[9], area = spanU * L;
    this.rain.integrate(this.bins, rate, area, closing, ny, elapsed);
    u[44] = this.rain.events; u[45] = this.rain.resolvedVolume;
    u[46] = this.rain.fineVolume / (1000 * area); u[47] = pupil;
    u[48] = elapsed; u[49] = Math.max(0, closing);
    u[50] = this.rain.fineVolume > 0 ? this.rain.fineArea / (1000 * this.rain.fineVolume) : 0;
  }

  sprayAhead(race, me, wet, depths) {
    if (!race || !me || wet < 0.05) return 0;
    let c = 0;
    for (let i = 0; i < race.cars.length; i++) {
      const o = race.cars[i];
      if (o === me) continue;
      const dx = o.pos[0] - me.pos[0], dy = o.pos[1] - me.pos[1], dz = o.pos[2] - me.pos[2];
      const ahead = dx * me.fwd[0] + dy * me.fwd[1] + dz * me.fwd[2];
      if (ahead < 1 || ahead > 160) continue;
      const side = dx * me.right[0] + dy * me.right[1] + dz * me.right[2];
      const pickup = depths?.length === race.cars.length ? 0.85 * depths[i] / REFERENCE_FILM : wet;
      c += 1e-6 * pickup * Math.min(1, Math.max(0, (o.speed - 8) / 40)) * Math.exp(-ahead / 40 - (side / 1.8) ** 2);
    }
    return c;
  }

  _stepDoors(enc) {
    const w = this.windows, s = this.side, u = s.u;
    s._paused = this._paused;
    if (this.reset) { s.reset = true; s.rain.reset(); }
    if (s._paused && !s.reset) return;
    const elapsed = s.reset ? 1.6 : this.u[4];
    const normal = Math.hypot(1, w.a, w.b);
    const closing = Math.max(0, w.b * (this.u[5] + this.u[41]) / normal);
    s.rain.integrate(s.bins, this.rain.rate, w.span * w.height, closing, -w.a / normal, elapsed);
    u.set(this.u.subarray(0, 44));
    u[0] = w.span; u[1] = w.height; u[2] = 0;
    u[8] += 8192; u[9] = 9.81 / Math.hypot(1, w.a); u[11] = 3;
    u[15] = 0; u[32] = w.a; u[33] = w.b;
    u[36] = u[37] = u[38] = 0; u[39] = s.reset ? 1 : 0;
    u[44] = s.rain.events; u[47] = this.u[47];
    s._stepSim(enc);
  }

  _ensureDrawGroups(metaView) {
    if (this._drawGroups && this._boundMeta === metaView && this._boundSky === this.sky) return;
    this._boundMeta = metaView;
    this._boundSky = this.sky;
    const lin = sampler('linear');
    const groups = (s) => this._sceneViews.map((sv) => [0, 1].map((f) => entryBindGroup(this.pDraw, [
      this._viewUbo, s.U, s.dropsBufs[f], s.tileCount, s.tileIdx, s.trailViews[f],
      metaView, sv, this._fineView, this._coarseView, lin, this.sky, s.blade, this._normalView,
    ], 'glass-water')));
    this._drawGroups = groups(this);
    this._doorGroups = groups(this.side);
  }

  run(enc, srcIdx, target) {
    if (!this.active || !this._glassDrawn || !this._viewUbo || !this.sky) return false;
    this._ensureDrawGroups(this.glassMetaView);
    if (this.windows) this._stepDoors(enc);
    this._stepSim(enc);
    const sIdx = Math.min(srcIdx, this._drawGroups.length - 1);
    // Windscreen and door water occupy complementary pixels of the same pane map.
    // Draw both in one pass so the target is cleared and stored once.
    const pass = enc.beginRenderPass({
      label: 'glass-water',
      colorAttachments: [{ view: target, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }],
    });
    pass.setPipeline(this.pDraw);
    pass.setBindGroup(0, this._drawGroups[sIdx][this._trailFlip]);
    pass.draw(3);
    if (this.windows) {
      pass.setBindGroup(0, this._doorGroups[sIdx][this.side._trailFlip]);
      pass.draw(3);
    }
    pass.end();
    return true;
  }
}

// Open helmets and exposed cameras use the same physical drops. The
// wet trail and the defocused cap images accumulate into one HDR layer.
const LENS_DRAW = FULLSCREEN_VS + WGSL_VIEW + WGSL_COMMON + WGSL_GLASS + WGSL_VIEW_RAY + LENS_OPTICS;
class LensWater extends DropSimBase {
  constructor() {
    super();
    this.mode = '';
    this.aspect = 16 / 9;
  }

  async init() {
    const module = shader('lens-water', LENS_DRAW);
    this.rays = buffer('lens-rays', lensRays(), GPUBufferUsage.UNIFORM);
    const layer = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' };
    const draw = (label, vertex, fragment, topology, blend) => renderPipeline({
      label, layout: 'auto', vertex: { module, entryPoint: vertex, buffers: [] }, primitive: { topology },
      fragment: { module, entryPoint: fragment, targets: [{ format: 'rgba16float', blend }] },
    });
    [this.pFilm, this.pDrops] = await this._initSim(LENS, [
      draw('lens-film', 'vs_full', 'fs_trail', 'triangle-list'),
      draw('lens-drops', 'vs_drop', 'fs_drop', 'triangle-strip', { color: layer, alpha: layer }),
    ]);
  }

  setInputs(view, scene, coarse) {
    this._inputs = [view, this.U, null, coarse, sampler('linear')];
    this._sky = null;
    this.gFilm = scene.map(src => this.trailViews.map(trail =>
      entryBindGroup(this.pFilm, [...this._inputs, null, null, trail, src], 'lens-film')));
  }

  get trailIndex() { return this._trailFlip; }

  set(rain, speed, dt, mode = 'lens', key = '', spray = 0, rate = rain * 10, pupil = 0.003,
    camera = null, car = null, wind = null, fov = 0.96, shutter = 1 / 600, sprayGrid = false) {
    if (key !== this.key || mode !== this.mode) {
      this.key = key; this.mode = mode; this.clear();
    }
    dt = dt === undefined ? 1 / 60 : Math.min(Math.max(dt, 0), 0.05);
    this._paused = dt <= 0;
    const spNorm = Math.min(1, (spray || 0) / 6e-7);
    if (rain > 0.01 || spNorm > 0.03 || sprayGrid) this._wetTimer = mode === 'visor' ? 14 : 9;
    else if ((this._wetTimer = Math.max(0, this._wetTimer - dt)) <= 0) this.reset = true;
    this.active = this._wetTimer > 0 && key !== 'glass';
    if (!this.active || (this._paused && !this.reset)) return;
    this._time += dt;
    const visor = mode === 'visor';
    // Fixed physical cover. A different field of view crops it without
    // resizing the existing water. Distances from pupil to cover in metres.
    const H = visor ? 0.072 : 0.034, z = visor ? 0.05 : 0.021;
    const W = H * Math.max(this.aspect || 1.778, 1.0);
    const u = this.u;
    u[0] = W; u[1] = H; u[2] = 0;
    u[4] = dt; u[5] = speed; u[6] = rain; u[7] = spNorm;
    u[8] = this.seed = (this.seed + 1) % 65536; u[9] = 9.81; u[10] = Math.min(1, this._wetTimer / 3); u[11] = visor ? 1 : 2;
    u[12] = 0; u[13] = 0; u[14] = 0; u[15] = 0;
    u[16] = 0; u[17] = 0; u[18] = 0;
    u[39] = this.reset ? 1 : 0;
    // The protective window is tilted slightly upward. A newly selected
    // wet camera has already collected rain for a short residence time.
    // Integrate the actual rain spectrum, with no per-slot spawn lottery.
    const ny = visor ? 0.36 : 0.26, area = W * H;
    const nz = Math.sqrt(1 - ny * ny);
    let closing = Math.max(0, speed) * nz;
    u[20] = u[21] = 0;
    u[22] = Math.min(1, 2 * z * Math.tan(fov / 2) / H); u[23] = shutter;
    if (camera && car) {
      // Project world air and specific force onto the same tilted cover.
      // Camera matrix columns are right, up, back. A rear-facing camera
      // sheds more slowly and catches very little of the headwind.
      const project = (a, i) => a ? a[0]*camera[i] + a[1]*camera[i+1] + a[2]*camera[i+2] : 0;
      const air = (i) => project(wind, i) - project(car.vel, i);
      const normal = nz * air(8) - ny * air(4);
      closing = Math.max(0, normal);
      u[5] = Math.abs(normal);
      u[20] = air(0) * 0.52;
      u[21] = (air(4)*nz + air(8)*ny) * 0.32;
      const k = this.reset ? 1 : 1 - Math.exp(-dt / 0.12);
      const force = (i) => -project(car.accel, i) - 9.81 * camera[i+1];
      u[36] += (Math.max(-40, Math.min(40, force(0))) - u[36]) * k;
      u[37] += (Math.max(-40, Math.min(40, force(4)*nz + force(8)*ny)) - u[37]) * k;
      u[9] = 0;  // already in the local force
    } else { u[36] = u[37] = 0; }
    const elapsed = this.reset ? 12 / (1 + closing * 0.16) : dt;
    if (this.reset) { this.rain.reset(); this.sprayCarry = 0; this.impacts = 0; }
    this.rain.integrate(this.bins, rain > 0.01 ? rate : 0, area, closing, ny, elapsed);
    // sprayAhead is water volume per air volume. Fine mist mostly follows
    // the flow around the pod. Pool the captured fraction at the
    // optical resolution of the cover to avoid storing invisible mist.
    const mistRadius = Math.min(0.00032, Math.max(0.00021, pupil * (visor ? 0.064 : 0.095)));
    const mistVolume = 0.035 * Math.max(0, spray) * area * closing * elapsed;
    const mist = this.sprayCarry + mistVolume / (CAP_VOLUME * mistRadius ** 3);
    this.sprayCarry = mist - Math.floor(mist);
    u[44] = this.rain.events + Math.floor(mist);
    u[45] = this.rain.resolvedVolume; u[46] = mistRadius;
    u[52] = this.impacts; this.impacts = (this.impacts + this.rain.events) % 16777216;
    // Focus ahead at 40 m. Eye pupil follows adaptation. The fixed
    // onboard lens is a 3.4 mm f/2.8 with its own entrance pupil.
    u[47] = (visor ? pupil / 2 : 0.0034 / (2 * 2.8)) * (1 - z / 40);
    u[48] = elapsed; u[49] = closing; u[51] = this.rain.events;
    // A continuous crossflow in simulation time is stable at any frame rate.
    const t = this._time, strength = 0.04 + 0.1 * spNorm;
    u[40] = strength * (Math.sin(7.11 * t) + 0.65 * Math.cos(11.31 * t));
    u[41] = strength * (Math.cos(6.3 * t) + 0.5 * Math.sin(14.55 * t));
    u[42] = this.aspect || 1.778; u[43] = this._time;
  }

  run(enc, src, target, sky) {
    if (!this.active || !sky) return false;
    if (sky !== this._sky) {
      this._sky = sky;
      this.gDrops = this.dropsBufs.map(buf => bindGroup(this.pDrops, 0, [...this._inputs.with(2, buf), sky, this.rays], 'lens-drops'));
    }
    this._stepSim(enc);
    const pass = enc.beginRenderPass({ label: 'lens-water',
      colorAttachments: [{ view: target, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }],
    });
    pass.setPipeline(this.pFilm);
    pass.setBindGroup(0, this.gFilm[src][this._trailFlip]);
    pass.draw(3);
    pass.setPipeline(this.pDrops);
    pass.setBindGroup(0, this.gDrops[this._trailFlip]);
    pass.draw(4, LENS.nDrops);
    pass.end();
    return true;
  }
}

export { Windscreen, LensWater, wiperPeriod, wiperProfileWgsl, LENS_MAX_TILE };
