// Photorealistic curved-glass cockpit windscreen rain + helmet visor (SF-26) & chase-cam lens water.
//
// Architecture:
//  1. Curved-Glass Prepass (renderGlassPrepass): renders the player car's existing ZONE.GLASS / m.glazing index subset
//     (zero car mesh geometry edits) depth-tested against the opaque cockpit G-buffer into glassMeta (u_norm, v_norm,
//     linearDepth, mask). Gives pixel-exact curved glazing alignment, automatic A-pillar/dash/mirror/rear-view LCD
//     occlusion, and bulletproof cockpit occlusion for falling rain (rain.js) and spray (particles.js).
//  2. Continuous Hybrid Drop + Rivulet Simulation (3 lightweight compute passes/frame, <2.5 MB VRAM):
//     - Continuous floating-point drops (pos, prevPos, vel, radius, stretch, age) advected smoothly by gravity +
//       analytic cowl-to-pillar windscreen airflow + turbulent gusts + car speed, with tile-accelerated coalescence
//       and continuous-phase curved wiper sweep (synchronized 1:1 with cars.js wiper animation).
//     - Persistent 512x512 rg16float rivulet & wiper-film map stamped smoothly along moving drop segments (zero cell
//       hopping, zero gaps, cleanly swept by the wiper blade).
//  3. Photoreal Glass Shading (DRAW_FS): smooth SDF droplet caps + rivulet trail normals + multi-scale micro-beads,
//     crisp Snell refraction of the post-AA scene (blended smoothly by curvature), real sky-cubemap Fresnel reflections,
//     and sun/moon/floodlight/headlight specular glints (composited pre-bloom in post.js so glints glow naturally).
import { gpu, shader, computePipeline, fullscreenPipeline, renderPipeline, uniformBuffer, storageBuffer, texture, bindGroup, entryBindGroup, drawFullscreen, sampler } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_VIEW_RAY, WGSL_BRDF, VERTEX_LAYOUT, DEPTH_FORMAT } from './common.js';

const RAIN_MAX = 15;          // mm/h at heaviest rain setting
const D_DROP_MAX = 4;         // mm: largest raindrop diameter
const WIPER_K = 0.9;
const WIPER_PEAK = WIPER_K / Math.asin(WIPER_K);
const wiperProfileWgsl = (x) => `(asin(${WIPER_K.toFixed(2)} * sin(${x})) / ${Math.asin(WIPER_K).toFixed(7)})`;
const wiperPeriod = (rain) => 60 / (40 + 20 * Math.min(Math.max(rain, 0), 1));
const wiperPeriodWgsl = (rain) => `(60.0 / (40.0 + 20.0 * clamp(${rain}, 0.0, 1.0)))`;

// Windscreen continuous drop pool & acceleration grid
const N_DROPS = 1536;
const TILE_X = 48, TILE_Y = 36, MAX_TILE = 12;
const TRAIL_W = 512, TRAIL_H = 512;

// Visor / chase-cam lens continuous drop pool & acceleration grid
const LENS_DROPS = 256;
const LENS_TX = 32, LENS_TY = 18, LENS_MAX_TILE = 10;
const LENS_TW = 256, LENS_TH = 144;
const LENS_ROWS = 48, LENS_SPAN = 2.4; // legacy constant exports

function rainFlux(rain, ny, nz, v) {
  const R = rain * RAIN_MAX;
  if (R < 0.05) return [0, 1];
  const L = 4.1 * R ** -0.21, N = 8000 / L;
  return [N * Math.max(0, 5 * ny - v * nz), 1 / L];
}

function sprayAhead(race, me, wet) {
  if (!race || !me || wet < 0.05) return 0;
  let c = 0;
  for (const o of race.cars) {
    if (o === me) continue;
    const dx = o.pos[0] - me.pos[0], dy = o.pos[1] - me.pos[1], dz = o.pos[2] - me.pos[2];
    const ahead = dx * me.fwd[0] + dy * me.fwd[1] + dz * me.fwd[2];
    if (ahead < 1 || ahead > 160) continue;
    const side = dx * me.right[0] + dy * me.right[1] + dz * me.right[2];
    c += 1e-6 * wet * Math.min(1, Math.max(0, (o.speed - 8) / 40)) * Math.exp(-ahead / 40 - (side / 1.8) ** 2);
  }
  return c;
}

const rainContent = (rain) => { const R = rain * RAIN_MAX; if (R < 0.05) return 0; const L = 4.1 * R ** -0.21; return Math.PI * 8000 / L ** 4 * 1e-9; };
// No-op export retained for compatibility with any caller still importing carSolid.
const carSolid = () => null;

// Minimal shared water core snippet (kept for export compatibility)
const WGSL_WATER_CORE = /* wgsl */`
fn wcWiper(ph: f32) -> f32 { return ${wiperProfileWgsl('ph')}; }
fn wcFresnel(c: f32) -> f32 { return 0.025 + 0.975 * pow(1.0 - clamp(c, 0.0, 1.0), 5.0); }
`;

// Shared drop & simulation uniform struct for both Windscreen and LensWater
const WGSL_DROP_SIM_COMMON = /* wgsl */`
${WGSL_WATER_CORE}
struct WDrop {
  p: vec4f,    // xy = current normalized UV [0..1], zw = previous normalized UV
  v: vec4f,    // xy = velocity (UV / s), z = radius (m; 0 = inactive), w = stretch factor (1..2.8)
  m: vec4f,    // x = age (s), y = random seed [0..1], z = state (0 normal, 1 wiper-pushed), w = wobble phase
}
struct GlassSimU {
  dims: vec4f,    // x = width (m), y = height (m), z = tileX, w = tileY
  sim: vec4f,     // x = dt (s), y = speed (m/s), z = rain (0..1), w = spray (0..1)
  env: vec4f,     // x = frame seed, y = gravity down glass (m/s^2), z = wetness/evap scale, w = mode (0 windscreen, 1 visor, 2 chase lens)
  wiper: vec4f,   // x = pivot u_norm, y = pivot v_norm, z = armLen (m), w = wiper active (0/1)
  wipe: vec4f,    // x = prevAngle (rad), y = curAngle (rad), z = bladeStartFrac, w = parkAngle (rad)
  frame0: vec4f,  // r0 (world-to-car row 0)
  frame1: vec4f,  // r1
  frame2: vec4f,  // r2
  glass: vec4f,   // x = baseY, y = baseZ, z = sy, w = sz
  ext: vec4f,     // x = xlo, y = xhi, z = L, w = reset (1 = clear all)
  gust: vec4f,    // xy = gust/yaw flow offset, z = aspect (for lens/visor), w = time (s)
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
// Analytic airflow velocity on the pane (in m/s, along glass u right and v up):
// - Windscreen (mode 0): slow stagnation near lower cowl center, accelerating smoothly up the rake and fanning outward
//   toward the A-pillars, with dynamic gust turbulence.
// - Visor (mode 1): radial outflow from center-lower stagnation point over the curved helmet visor.
// - Chase lens (mode 2): gentle radial outflow shedding drops off the edges at speed.
fn paneAirflow(uv: vec2f, speed: f32, mode: f32, gust: vec2f, time: f32) -> vec2f {
  let centered = uv - vec2f(0.5, 0.5);
  if (mode < 0.5) {
    // Windscreen: natural upward climb with gentle lateral sweep toward A-pillars (no artificial bottom-center starburst)
    let su = centered.x * 2.0;
    let cowl = smoothstep(0.0, 0.45, uv.y);
    let vy = (0.24 + 0.86 * cowl) * speed;
    let vx = su * (0.08 + 0.24 * uv.y) * speed * (0.65 + 0.35 * abs(su));
    let turb = (vec2f(wNoise(uv * 5.0 + vec2f(time * 1.4, -time * 2.3)), wNoise(uv * 5.0 + vec2f(-time * 1.8, time * 1.1))) - 0.5) * (0.14 * speed);
    return vec2f(vx, vy) + gust * speed + turb;
  }
  // Helmet visor or camera lens: radial shedding from stagnation center
  let stag = select(vec2f(0.5, 0.5), vec2f(0.5, 0.38), mode < 1.5);
  let d = (uv - stag) * vec2f(max(U.gust.z, 1.0), 1.0);
  let dist = length(d) + 1e-4;
  let radial = d / dist;
  let k = select(0.75, 0.95, mode < 1.5) * smoothstep(0.03, 0.65, dist);
  return radial * (speed * k) + gust * (speed * 0.35);
}
// Segment distance from point p to segment a..b (in normalized UV, aspect-scaled to metres)
fn segDistM(p: vec2f, a: vec2f, b: vec2f, span: vec2f) -> vec2f {
  let pa = (p - a) * span; let ba = (b - a) * span;
  let l2 = dot(ba, ba);
  let h = select(clamp(dot(pa, ba) / max(l2, 1e-10), 0.0, 1.0), 0.0, l2 < 1e-10);
  return vec2f(length(pa - ba * h), h);
}
// Whether point uv (m relative to pivot) was swept by the wiper blade moving from a0 to a1 (rad from +v toward +u)
fn wiperSwept(uv: vec2f) -> f32 {
  if (U.wiper.w < 0.5) { return 0.0; }
  let rel = (uv - U.wiper.xy) * U.dims.xy;
  let rho = length(rel);
  if (rho < U.wipe.z * U.wiper.z || rho > U.wiper.z * 1.03) { return 0.0; }
  let phi = atan2(rel.x, rel.y);
  let lo = min(U.wipe.x, U.wipe.y) - 0.015;
  let hi = max(U.wipe.x, U.wipe.y) + 0.015;
  if (phi >= lo && phi <= hi) { return select(-1.0, 1.0, U.wipe.y >= U.wipe.x); }
  return 0.0;
}
`;

// Kept as legacy name export for post.js/lens compatibility
const WGSL_GLASS = WGSL_DROP_SIM_COMMON;

// ---- 1. Curved-Glass Prepass Shader (renders existing car glazing index subset into glassMeta) --------------------
const GLASS_META_WGSL = /* wgsl */`
${WGSL_VIEW}
struct MetaU {
  glass: vec4f,  // x = baseY, y = baseZ, z = sy, w = sz
  ext: vec4f,    // x = xlo, y = xhi, z = L, w = 1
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
}
@vertex fn vs(v: VIn) -> VOut {
  var o: VOut;
  let p = vec4f(v.pos, 1.0);
  let wp = vec3f(dot(v.m0, p), dot(v.m1, p), dot(v.m2, p));
  o.pos = view.viewProj * vec4f(wp, 1.0);
  o.local = v.pos;
  o.linZ = dot(wp - view.camPos.xyz, view.camFwd.xyz);
  return o;
}
@fragment fn fs(in: VOut) -> @location(0) vec4f {
  if (in.linZ <= 0.05) { discard; }
  let lp = in.local;
  let dy = lp.y - mu.glass.x;
  let dz = lp.z - mu.glass.y;
  let sy = mu.glass.z; let sz = mu.glass.w;
  let v = sy * dy + sz * dz;
  // h = signed distance off tangent plane along outward normal (negative = curving backward toward pillars/side glass)
  let h = sz * dy - sy * dz;
  // Smoothly unfold curved wraparound canopy & side glazing into conformal u coordinate without pinching at pillars
  let uUnfold = lp.x + sign(lp.x) * max(-h - 0.04, 0.0) * 0.72;
  let span = max(mu.ext.y - mu.ext.x, 0.2);
  let uNorm = (uUnfold - mu.ext.x) / span;
  let vNorm = v / max(mu.ext.z, 0.2);
  return vec4f(uNorm, vNorm, in.linZ, 1.0);
}
`;

// ---- 2. Continuous Drop Simulation + Tile Binning + Persistent Rivulet Trail Map ----------------------------------
const makeSimWgsl = (nDrops, tileX, tileY, maxTile) => /* wgsl */`
const PI = 3.14159265358979;
const TAU = 6.28318530718;
const N_DROPS = ${nDrops}u;
const TILE_X = ${tileX}u;
const TILE_Y = ${tileY}u;
const MAX_TILE = ${maxTile}u;
${WGSL_DROP_SIM_COMMON}
@group(0) @binding(0) var<uniform> U: GlassSimU;
@group(0) @binding(1) var<storage, read_write> drops: array<WDrop>;
@group(0) @binding(2) var<storage, read_write> tileCount: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> tileIdx: array<u32>;
@group(0) @binding(4) var trailIn: texture_2d<f32>;
@group(0) @binding(5) var trailOut: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(64) fn simDrops(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N_DROPS) { return; }
  var d = drops[i];
  let dt = U.sim.x;
  let speed = U.sim.y;
  let rain = U.sim.z;
  let spray = U.sim.w;
  let mode = U.env.w;
  let salt = u32(U.env.x) * 37u + i * 193u;

  if (U.ext.w > 0.5) {
    // Seed a natural initial field of beads immediately when entering rain so windscreen isn't dry on frame 1
    let initProb = clamp((rain + spray * 0.8) * select(0.50, 0.34, mode > 0.5), 0.0, 0.68);
    if (wRnd(i, salt + 1u) < initProb) {
      var u = wRnd(i, salt + 2u);
      var v = wRnd(i, salt + 3u);
      // On SF-26 visor (mode 1), keep lower steering-wheel HUD area cleaner; on chase lens (mode 2), favor outer margins
      if (mode > 1.5) {
        let ang = wRnd(i, salt + 4u) * TAU;
        let rad = mix(0.28, 0.62, sqrt(wRnd(i, salt + 5u)));
        u = 0.5 + cos(ang) * rad; v = 0.5 + sin(ang) * rad;
      } else if (mode > 0.5) {
        v = mix(0.28, 0.98, pow(v, 0.78));
      }
      let h = wRnd(i, salt + 6u);
      let rMin = select(0.0014, 0.00018, mode > 0.5);
      let rMax = select(0.0046, 0.00062, mode > 0.5);
      let radM = mix(rMin, rMax, h * h);
      d.p = vec4f(u, v, u, v);
      d.v = vec4f(0.0, 0.0, radM, 1.0);
      d.m = vec4f(wRnd(i, salt + 7u) * 3.0, wRnd(i, salt + 8u), 0.0, wRnd(i, salt + 9u) * TAU);
    } else {
      d.v = vec4f(0.0); d.p = vec4f(-2.0); d.m = vec4f(0.0);
    }
    drops[i] = d;
    return;
  }

  var r = d.v.z;
  // Spawn into empty slots proportional to rain + spray intensity
  if (r <= 1e-6) {
    let intensity = rain * 0.85 + spray * 1.15;
    // Speed sweeps more drops onto the windscreen/visor
    let speedBoost = 1.0 + clamp(speed / 45.0, 0.0, 1.6);
    let spawnRate = intensity * speedBoost * select(1.35, select(0.75, 0.36, mode > 1.5), mode > 0.5);
    if (wRnd(i, salt + 11u) < spawnRate * dt) {
      var u = wRnd(i, salt + 12u);
      var v = wRnd(i, salt + 13u);
      if (mode > 1.5) {
        let ang = wRnd(i, salt + 14u) * TAU;
        let rad = mix(0.28, 0.64, sqrt(wRnd(i, salt + 15u)));
        u = 0.5 + cos(ang) * rad; v = 0.5 + sin(ang) * rad;
      } else if (mode > 0.5) {
        v = mix(0.28, 0.98, pow(v, 0.78));
      }
      let h = wRnd(i, salt + 16u);
      let rMin = select(0.0012, 0.00016, mode > 0.5);
      let rMax = select(0.0042, 0.00058, mode > 0.5);
      // Heavy rain & spray produce more varied drop sizes
      let radM = mix(rMin, rMax, pow(h, 1.7)) * mix(0.75, 1.12, clamp(intensity, 0.0, 1.0));
      d.p = vec4f(u, v, u, v);
      d.v = vec4f(0.0, 0.0, radM, 1.0);
      d.m = vec4f(0.0, wRnd(i, salt + 17u), 0.0, wRnd(i, salt + 18u) * TAU);
    }
    drops[i] = d;
    return;
  }

  var pos = d.p.xy;
  let prevPos = pos;
  var vel = d.v.xy;
  let age = d.m.x + dt;
  let seed = d.m.y;

  // Check continuous wiper blade sweep (windscreen only)
  let sw = wiperSwept(pos);
  if (sw != 0.0) {
    // Push a fraction of drops along the leading edge of the blade as a crisp dynamic bow; clear the rest!
    let rel = (pos - U.wiper.xy) * U.dims.xy;
    let rho = max(length(rel), 1e-4);
    let nextPhi = U.wipe.y + sw * 0.025;
    let pushed = U.wiper.xy + vec2f(sin(nextPhi) * rho, cos(nextPhi) * rho) / U.dims.xy;
    if (wRnd(i, salt + 21u) < 0.22 && r > 0.0016 && pushed.x > 0.02 && pushed.x < 0.98 && pushed.y > 0.02 && pushed.y < 0.98) {
      let tang = vec2f(cos(nextPhi), -sin(nextPhi)) * (sw * rho * abs(U.wipe.y - U.wipe.x) / max(dt, 1e-3));
      d.p = vec4f(pushed, prevPos);
      d.v = vec4f(tang / U.dims.xy, min(r * 1.08, 0.0055), 1.35);
      d.m = vec4f(age, seed, 1.0, d.m.w);
    } else {
      // Cleanly wiped off the glass
      d.v = vec4f(0.0); d.p = vec4f(-2.0); d.m = vec4f(0.0);
    }
    drops[i] = d;
    return;
  }

  // Coalescence: check drops in current tile (from previous frame's tile grid)
  let tx = u32(clamp(i32(pos.x * f32(TILE_X)), 0, i32(TILE_X) - 1));
  let ty = u32(clamp(i32(pos.y * f32(TILE_Y)), 0, i32(TILE_Y) - 1));
  let tid = ty * TILE_X + tx;
  let cnt = min(atomicLoad(&tileCount[tid]), MAX_TILE);
  var mergedIntoBigger = false;
  var vol = r * r * r;
  for (var k = 0u; k < cnt; k++) {
    let j = tileIdx[tid * MAX_TILE + k];
    if (j == i || j >= N_DROPS) { continue; }
    let o = drops[j];
    let ro = o.v.z;
    if (ro <= 1e-6) { continue; }
    let distM = length((pos - o.p.xy) * U.dims.xy);
    if (distM < (r + ro) * 0.92) {
      if (ro > r || (ro == r && j > i)) {
        mergedIntoBigger = true;
        break;
      } else {
        // Absorb smaller drop volume
        vol += ro * ro * ro;
      }
    }
  }
  if (mergedIntoBigger) {
    d.v = vec4f(0.0); d.p = vec4f(-2.0); d.m = vec4f(0.0);
    drops[i] = d;
    return;
  }
  let rCap = select(0.0052, 0.00078, mode > 0.5);
  r = min(pow(vol, 1.0 / 3.0), rCap);

  // Physical forces: gravity down glass + analytic aerodynamic drag in turbulent boundary layer
  let airM = paneAirflow(pos, speed, mode, U.gust.xy, U.gust.w);
  let airSpd = length(airM);
  // Larger drops protrude further into the fast outer boundary layer (u ~ r^0.25)
  let blFactor = clamp(pow(r * select(420.0, 1600.0, mode > 0.5), 0.35), 0.18, 1.0);
  let uEff = airM * blFactor;
  let dragAccel = 0.042 * uEff * length(uEff) / max(r, 0.00018); // a_drag ~ (rho_a/rho_w) * u^2 / r
  var accelM = vec2f(0.0, -U.env.y) + dragAccel;

  // Contact-angle pinning (Furmidge hysteresis: smaller drops stay pinned longer; wet trails reduce pinning!)
  let tDim = vec2i(textureDimensions(trailIn));
  let trailSample = textureLoad(trailIn, clamp(vec2i(pos * vec2f(tDim)), vec2i(0), tDim - 1), 0).r;
  let pinScale = select(0.011, 0.00085, mode > 0.5) * (1.0 - 0.55 * trailSample);
  let pinAccel = pinScale / max(r * r, 1e-8); // a_pin ~ gamma / (rho_w * r^2)
  let fMag = length(accelM);

  var targetVelM = vec2f(0.0);
  if (fMag > pinAccel * 0.85) {
    let excess = max(fMag - pinAccel * 0.72, 0.0);
    // Contact-line viscous dissipation caps smooth run velocity
    let runSpd = clamp(excess * r * select(14.0, 32.0, mode > 0.5), 0.0, select(2.4, 0.55, mode > 0.5));
    var dir = accelM / max(fMag, 1e-6);
    // Organic meandering wobble along surface micro-roughness + bias toward pre-wetted rivulet paths
    let wob = (wNoise(pos * 18.0 + vec2f(seed * 31.0, age * 0.4)) - 0.5) * 0.55;
    let perp = vec2f(-dir.y, dir.x);
    dir = normalize(dir + perp * wob);
    targetVelM = dir * runSpd;
  }

  // Smooth inertial velocity relaxation (eliminates jerky cell-hopping completely!)
  let velM = mix(vel * U.dims.xy, targetVelM, 1.0 - exp(-dt * 12.0));
  vel = velM / U.dims.xy;
  pos += vel * dt;

  // Shed tiny amount of mass into the rivulet trail as it slides fast, plus slow evaporation when dry
  let spdM = length(velM);
  let evap = (select(0.000025, 0.000008, mode > 0.5) * (1.0 - 0.75 * clamp(rain + spray, 0.0, 1.0)) + spdM * select(0.00014, 0.00006, mode > 0.5)) * dt;
  r -= evap;

  // Kill if evaporated or left the pane
  let margin = 0.06;
  if (r < select(0.00045, 0.00009, mode > 0.5) || pos.x < -margin || pos.x > 1.0 + margin || pos.y < -margin || pos.y > 1.0 + margin) {
    d.v = vec4f(0.0); d.p = vec4f(-2.0); d.m = vec4f(0.0);
    drops[i] = d;
    return;
  }

  let stretch = 1.0 + clamp(spdM * select(1.4, 5.0, mode > 0.5), 0.0, select(1.85, 2.6, mode > 0.5));
  d.p = vec4f(pos, prevPos);
  d.v = vec4f(vel, r, stretch);
  d.m = vec4f(age, seed, select(0.0, 1.0, spdM > 0.04), d.m.w);
  drops[i] = d;
}

@compute @workgroup_size(64) fn clearTiles(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= TILE_X * TILE_Y) { return; }
  atomicStore(&tileCount[i], 0u);
}

@compute @workgroup_size(64) fn binDrops(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N_DROPS) { return; }
  let d = drops[i];
  let r = d.v.z;
  if (r <= 1e-6) { return; }
  let pad = vec2f(r * d.v.w * 1.45) / U.dims.xy;
  let lo = min(d.p.xy, d.p.zw) - pad;
  let hi = max(d.p.xy, d.p.zw) + pad;
  let tx0 = clamp(i32(floor(lo.x * f32(TILE_X))), 0, i32(TILE_X) - 1);
  let tx1 = clamp(i32(floor(hi.x * f32(TILE_X))), 0, i32(TILE_X) - 1);
  let ty0 = clamp(i32(floor(lo.y * f32(TILE_Y))), 0, i32(TILE_Y) - 1);
  let ty1 = clamp(i32(floor(hi.y * f32(TILE_Y))), 0, i32(TILE_Y) - 1);
  for (var ty = ty0; ty <= ty1; ty++) {
    for (var tx = tx0; tx <= tx1; tx++) {
      let tid = u32(ty) * TILE_X + u32(tx);
      let slot = atomicAdd(&tileCount[tid], 1u);
      if (slot < MAX_TILE) { tileIdx[tid * MAX_TILE + slot] = i; }
    }
  }
}

// Persistent rivulet trail + smooth wiper micro-film pass (zero atomics, anti-aliased capsules)
@compute @workgroup_size(8, 8) fn updateTrail(@builtin(global_invocation_id) gid: vec3u) {
  let dim = textureDimensions(trailOut);
  if (gid.x >= dim.x || gid.y >= dim.y) { return; }
  if (U.ext.w > 0.5) {
    textureStore(trailOut, vec2i(gid.xy), vec4f(0.0));
    return;
  }
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(dim);
  let prev = textureLoad(trailIn, vec2i(gid.xy), 0).rg;
  let dt = U.sim.x;
  // Rivulets dry smoothly in ~0.75-1.35 s; wiper micro-film clears in ~0.16 s (no persistent cloudy smears)
  var riv = prev.r * exp(-dt / mix(0.75, 1.35, clamp(U.sim.z + U.sim.w, 0.0, 1.0)));
  var film = prev.g * exp(-dt / 0.16);

  // Stamp moving drops in this tile as fine, delicate continuous rivulet threads
  let tx = u32(clamp(i32(uv.x * f32(TILE_X)), 0, i32(TILE_X) - 1));
  let ty = u32(clamp(i32(uv.y * f32(TILE_Y)), 0, i32(TILE_Y) - 1));
  let tid = ty * TILE_X + tx;
  let cnt = min(atomicLoad(&tileCount[tid]), MAX_TILE);
  for (var k = 0u; k < cnt; k++) {
    let j = tileIdx[tid * MAX_TILE + k];
    let d = drops[j];
    let r = d.v.z;
    if (r <= 1e-6 || d.m.z < 0.5) { continue; }
    let sd = segDistM(uv, d.p.zw, d.p.xy, U.dims.xy);
    let trailW = r * 0.36;
    let stamp = smoothstep(trailW, trailW * 0.12, sd.x);
    riv = max(riv, stamp * 0.62);
  }

  // Exact continuous wiper sweep: cleanly clears rivulets and leaves a subtle fast-clearing micro-film
  if (wiperSwept(uv) != 0.0) {
    riv = 0.0;
    film = max(film, 0.65);
  }
  if (riv < 0.004) { riv = 0.0; }
  if (film < 0.004) { film = 0.0; }
  textureStore(trailOut, vec2i(gid.xy), vec4f(riv, film, 0.0, 0.0));
}
`;

const WINDSCREEN_SIM_CS = makeSimWgsl(N_DROPS, TILE_X, TILE_Y, MAX_TILE);
const LENS_SIM_CS = makeSimWgsl(LENS_DROPS, LENS_TX, LENS_TY, LENS_MAX_TILE);

// ---- 3. Photorealistic Curved-Glass Windscreen Drawing Shader -----------------------------------------------------
const DRAW_FS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_BRDF}
${WGSL_DROP_SIM_COMMON}
${WGSL_VIEW_RAY}
const TILE_X = ${TILE_X}u;
const TILE_Y = ${TILE_Y}u;
const MAX_TILE = ${MAX_TILE}u;

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> U: GlassSimU;
@group(0) @binding(2) var<storage, read> drops: array<WDrop>;
@group(0) @binding(3) var<storage, read> tileCount: array<u32>;
@group(0) @binding(4) var<storage, read> tileIdx: array<u32>;
@group(0) @binding(5) var trailTex: texture_2d<f32>;
@group(0) @binding(6) var glassMeta: texture_2d<f32>;
@group(0) @binding(7) var sceneTex: texture_2d<f32>;
@group(0) @binding(8) var fineTex: texture_2d<f32>;
@group(0) @binding(9) var coarseTex: texture_2d<f32>;
@group(0) @binding(10) var lin: sampler;
@group(0) @binding(11) var skyTex: texture_cube<f32>;

fn toWorld(d: vec3f) -> vec3f { return U.frame0.xyz * d.x + U.frame1.xyz * d.y + U.frame2.xyz * d.z; }

// Procedural fine static micro-droplet spray layer (0.5-1.1 mm) wiped clean inside recently swept wiper arc
fn microDrops(pM: vec2f, rainCov: f32, film: f32) -> vec3f {
  let cov = rainCov * (1.0 - smoothstep(0.05, 0.35, film));
  if (cov <= 0.01) { return vec3f(0.0); }
  let cell = 0.011;
  let q = pM / cell; let b = floor(q); let f = fract(q);
  let h = hash22(b + vec2f(3.1, 7.7));
  if (h.x > cov * 0.55) { return vec3f(0.0); }
  let ctr = vec2f(0.25) + 0.5 * hash22(b + vec2f(17.3, 5.9));
  let r = mix(0.14, 0.28, h.y * h.y);
  let d = f - ctr;
  let dl = length(d);
  if (dl >= r) { return vec3f(0.0); }
  let x = dl / r;
  let mask = smoothstep(1.0, 0.68, x);
  return vec3f(d / max(r, 1e-4) * mask, mask);
}

@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  // Exact curved-glass pixel lookup from render-res prepass (automatic A-pillar/dash/mirror/rear-view LCD occlusion!)
  let mDim = vec2i(textureDimensions(glassMeta));
  let mp = clamp(vec2i(in.uv * vec2f(mDim)), vec2i(0), mDim - 1);
  let gm = textureLoad(glassMeta, mp, 0);
  if (gm.a < 0.5) { return vec4f(0.0); }

  // Soft 1-pixel edge anti-aliasing against interior silhouettes
  let mL = textureLoad(glassMeta, max(mp - vec2i(1, 0), vec2i(0)), 0).a;
  let mR = textureLoad(glassMeta, min(mp + vec2i(1, 0), mDim - 1), 0).a;
  let mD = textureLoad(glassMeta, max(mp - vec2i(0, 1), vec2i(0)), 0).a;
  let mU = textureLoad(glassMeta, min(mp + vec2i(0, 1), mDim - 1), 0).a;
  let edgeAA = smoothstep(0.0, 0.85, (gm.a * 4.0 + mL + mR + mD + mU) * 0.125);

  let uvG = gm.xy;
  let inPane = uvG.x >= -0.02 && uvG.x <= 1.02 && uvG.y >= -0.02 && uvG.y <= 1.02;
  if (!inPane) { return vec4f(0.0); }
  let uvC = clamp(uvG, vec2f(0.0), vec2f(1.0));
  let pM = uvC * U.dims.xy;

  // 1. Evaluate continuous drops in this tile (smooth SDF teardrop caps, zero 8-tap rosette!)
  let tx = u32(clamp(i32(uvC.x * f32(TILE_X)), 0, i32(TILE_X) - 1));
  let ty = u32(clamp(i32(uvC.y * f32(TILE_Y)), 0, i32(TILE_Y) - 1));
  let tid = ty * TILE_X + tx;
  let cnt = min(tileCount[tid], MAX_TILE);

  var bestH = 0.0;
  var dropSlope = vec2f(0.0);
  var dropAlpha = 0.0;
  var dropSize = 0.0;
  for (var k = 0u; k < cnt; k++) {
    let j = tileIdx[tid * MAX_TILE + k];
    let d = drops[j];
    let r = d.v.z;
    if (r <= 1e-6) { continue; }
    let dM = (uvC - d.p.xy) * U.dims.xy;
    let velM = d.v.xy * U.dims.xy;
    let spd = length(velM);
    let dir = select(vec2f(0.0, 1.0), velM / spd, spd > 0.015);
    let perp = vec2f(-dir.y, dir.x);
    let st = d.v.w;
    // Teardrop profile: round leading head, smoothly stretched trailing tail
    let along = dot(dM, dir);
    let across = dot(dM, perp);
    let aScaled = select(along / st, along, along >= 0.0);
    // Subtle organic shape irregularity on larger drops (> 2 mm)
    let ang = atan2(across, aScaled);
    let wob = 1.0 + smoothstep(0.0018, 0.0042, r) * (0.07 * sin(3.0 * ang + d.m.w) + 0.04 * cos(5.0 * ang - d.m.w * 1.3));
    let dl = length(vec2f(aScaled, across)) / max(r * wob, 1e-5);
    if (dl >= 1.05) { continue; }
    // Anti-aliased dome cap
    let aa = clamp(0.00035 / max(r, 1e-4), 0.04, 0.22);
    let aMask = smoothstep(1.0, 1.0 - aa, dl);
    let h = sqrt(max(1.0 - min(dl, 1.0) * min(dl, 1.0), 0.0)) * r;
    if (h * aMask > bestH) {
      bestH = h * aMask;
      // Normal slope in glass UV tangent frame (u right, v up)
      let sl = (dir * (aScaled / max(r, 1e-5)) + perp * (across / max(r, 1e-5))) / max(sqrt(max(1.0 - dl * dl * 0.85, 0.08)), 0.25);
      dropSlope = clamp(sl, vec2f(-1.6), vec2f(1.6));
      dropAlpha = max(dropAlpha, aMask);
      dropSize = r;
    }
  }

  // 2. Delicate translucent rivulet trail gradient from persistent 512x512 trail map
  let tStep = vec2f(1.0 / ${TRAIL_W}.0, 1.0 / ${TRAIL_H}.0);
  let trC = textureSampleLevel(trailTex, lin, uvC, 0.0).rg;
  let trR = textureSampleLevel(trailTex, lin, uvC + vec2f(tStep.x, 0.0), 0.0).r;
  let trL = textureSampleLevel(trailTex, lin, uvC - vec2f(tStep.x, 0.0), 0.0).r;
  let trU = textureSampleLevel(trailTex, lin, uvC + vec2f(0.0, tStep.y), 0.0).r;
  let trD = textureSampleLevel(trailTex, lin, uvC - vec2f(0.0, tStep.y), 0.0).r;
  let trailSlope = vec2f(trL - trR, trD - trU) * 1.45;
  let trailMask = smoothstep(0.08, 0.42, trC.r) * 0.34;
  let wiperFilm = trC.g;

  // 3. Crisp tiny micro-spray beads outside freshly wiped areas
  let rainCov = clamp(U.sim.z * 0.75 + U.sim.w * 0.65, 0.0, 1.0);
  let micro = microDrops(pM, rainCov, wiperFilm);

  // Combine slopes & coverage: clear glass between drops stays 100% transparent (alpha = 0)!
  var slope = trailSlope * trailMask + micro.xy * (1.0 - trailMask) * 0.65;
  var waterMask = max(trailMask, micro.z * 0.62);
  if (dropAlpha > 0.01) {
    slope = mix(slope, dropSlope, dropAlpha);
    waterMask = max(waterMask, dropAlpha);
  }

  // Whisper-subtle transient wiper micro-film refraction right behind the blade (zero yellow/grey haze!)
  let filmMask = smoothstep(0.15, 0.9, wiperFilm) * (1.0 - waterMask) * 0.05;
  let totalAlpha = sat(max(waterMask, filmMask)) * edgeAA;
  if (totalAlpha <= 0.004) { return vec4f(0.0); }

  // Build world-space view ray and INWARD-FACING glass normal (critical: must face viewer so Fresnel isn't 1.0!)
  let viewDir = normalize(viewRayUV(in.uv, vec2f(0.0)));
  let s3 = vec3f(0.0, U.glass.z, U.glass.w);
  let nGlassCar = vec3f(0.0, U.glass.w, -U.glass.z);
  let gRight = normalize(toWorld(vec3f(1.0, 0.0, 0.0)));
  let gUp = normalize(toWorld(s3));
  var gNorm = normalize(toWorld(nGlassCar));
  if (dot(gNorm, viewDir) > 0.0) { gNorm = -gNorm; }

  let sLen = length(slope);
  let nWater = normalize(gNorm + gRight * (slope.x * 0.62) + gUp * (slope.y * 0.62));
  let ndv = sat(dot(nWater, -viewDir));
  // Physically realistic dielectric water Fresnel (F ~ 0.025..0.32 at grazing rim, never opaque mirror!)
  let F = min(wcFresnel(ndv), 0.38);

  // 4. Crisp Snell refraction of the post-AA scene (exterior-guarded: never leak black interior A-pillars/mirror pods!)
  let refrScale = mix(0.007, 0.030, dropAlpha) * mix(0.55, 1.12, clamp(dropSize * 260.0, 0.0, 1.0));
  let uvShift = vec2f(-slope.x, slope.y) * refrScale;
  let rawRefrUV = clamp(in.uv + uvShift, vec2f(0.002), vec2f(0.998));
  // If refracted UV jumps onto an interior cabin pixel (A-pillar, roof liner, camera pod), stay on exterior glass!
  let refrMp = clamp(vec2i(rawRefrUV * vec2f(mDim)), vec2i(0), mDim - 1);
  let refrExterior = textureLoad(glassMeta, refrMp, 0).a;
  let safeShift = uvShift * select(0.18, 1.0, refrExterior > 0.5);
  let refrUV = clamp(in.uv + safeShift, vec2f(0.002), vec2f(0.998));
  let refrR = clamp(in.uv + safeShift * 1.04, vec2f(0.002), vec2f(0.998));
  let refrB = clamp(in.uv + safeShift * 0.96, vec2f(0.002), vec2f(0.998));

  let defocus = sat(dropAlpha * 0.20 + filmMask * 0.35);
  let sharpCol = vec3f(
    textureSampleLevel(sceneTex, lin, refrR, 0.0).r,
    textureSampleLevel(sceneTex, lin, refrUV, 0.0).g,
    textureSampleLevel(sceneTex, lin, refrB, 0.0).b
  );
  let softCol = textureSampleLevel(fineTex, lin, refrUV, 0.0).rgb;
  var refrCol = mix(sharpCol, softCol, defocus);

  // 5. Real upper-hemisphere Fresnel sky reflection (crystal-clear beads over bright fog, zero dark-inked rings!)
  let reflDir = reflect(viewDir, nWater);
  let skyDir = normalize(vec3f(reflDir.x, max(reflDir.y, 0.12), reflDir.z));
  let skyRefl = textureSampleLevel(skyTex, lin, skyDir, 0.55).rgb * view.preExp.x;
  // When refracted ray would have hit an interior pillar, blend smoothly with exterior sky/ambient instead of dark rim
  if (refrExterior < 0.5) {
    let localExt = textureSampleLevel(fineTex, lin, in.uv, 0.0).rgb;
    refrCol = mix(localExt, skyRefl, 0.35);
  }
  let rimDark = 1.0 - 0.06 * smoothstep(0.95, 1.55, sLen) * dropAlpha;
  var col = refrCol * ((1.0 - F) * rimDark) + skyRefl * (F * 0.92);

  // 6. Crisp specular glints from Sun/Moon + Night Floodlights / Headlights / Taillights (blooms cleanly in post.js!)
  let L = normalize(view.sunDir.xyz);
  let H = normalize(L - viewDir);
  let ndh = sat(dot(nWater, H));
  let ndl = sat(dot(nWater, L));
  let sunGlint = D_GGX(ndh, 0.038) * 0.28 * max(F, 0.05) * ndl * view.sunDir.w;
  col += view.sunColor.rgb * (sunGlint * 0.018 * view.preExp.x) * waterMask;

  // Local bright-light catchlight (floodlights, oncoming headlights, red rain-lights glowing in drop crescents at night!)
  let glowUV = clamp(in.uv + vec2f(-slope.x, slope.y) * 0.085, vec2f(0.01), vec2f(0.99));
  let localLight = textureSampleLevel(coarseTex, lin, glowUV, 0.0).rgb;
  let crest = smoothstep(0.32, 1.15, sLen) * dropAlpha;
  col += localLight * (crest * (0.32 + 0.45 * F));

  // Whisper-subtle transient wiper film uses purely refracted fine scene (no yellow/green tint!)
  if (filmMask > 0.005) {
    let fCol = textureSampleLevel(fineTex, lin, in.uv, 0.0).rgb;
    col = mix(col, fCol, filmMask / max(totalAlpha, 1e-4));
  }

  return vec4f(hdr3(col * totalAlpha), totalAlpha);
}
`;

// ---- 4. Windscreen Class ------------------------------------------------------------------------------------------
class Windscreen {
  constructor() {
    this.frame = new Float32Array(28);
    this.u = new Float32Array(44);
    this.metaU = new Float32Array(8);
    this.active = false;
    this.reset = true;
    this.key = '';
    this.seed = 0;
    this._time = 0;
    this._trailFlip = 0;
    this._glassDrawn = false;
    this._metaW = 0;
    this._metaH = 0;
    this._wetTimer = 0;
  }

  async init() {
    const U = GPUTextureUsage;
    const simMod = shader('glass-sim', WINDSCREEN_SIM_CS);
    const metaMod = shader('glass-meta', GLASS_META_WGSL);
    const inst = {
      arrayStride: 48 * 4, stepMode: 'instance',
      attributes: [4, 5, 6].map((loc, i) => ({ shaderLocation: loc, offset: i * 16, format: 'float32x4' })),
    };
    [this.pSim, this.pClear, this.pBin, this.pTrail, this.pDraw, this.pMeta] = await Promise.all([
      computePipeline({ label: 'glass-sim-drops', layout: 'auto', compute: { module: simMod, entryPoint: 'simDrops' } }),
      computePipeline({ label: 'glass-clear-tiles', layout: 'auto', compute: { module: simMod, entryPoint: 'clearTiles' } }),
      computePipeline({ label: 'glass-bin-drops', layout: 'auto', compute: { module: simMod, entryPoint: 'binDrops' } }),
      computePipeline({ label: 'glass-trail', layout: 'auto', compute: { module: simMod, entryPoint: 'updateTrail' } }),
      fullscreenPipeline('glass-water', DRAW_FS, [{ format: 'rgba16float' }]),
      renderPipeline({
        label: 'glass-meta', layout: 'auto',
        vertex: { module: metaMod, entryPoint: 'vs', buffers: [VERTEX_LAYOUT, inst] },
        fragment: { module: metaMod, entryPoint: 'fs', targets: [{ format: 'rgba16float' }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: 'greater-equal' },
      }),
    ]);
    this.U = uniformBuffer('glass-u', this.u.byteLength);
    this.metaUbo = uniformBuffer('glass-meta-u', this.metaU.byteLength);
    this.drops = storageBuffer('glass-drops', N_DROPS * 48);
    this.tileCount = storageBuffer('glass-tile-cnt', TILE_X * TILE_Y * 4);
    this.tileIdx = storageBuffer('glass-tile-idx', TILE_X * TILE_Y * MAX_TILE * 4);
    this.trails = [
      texture('glass-trail-a', 'rgba8unorm', TRAIL_W, TRAIL_H, { usage: U.STORAGE_BINDING | U.TEXTURE_BINDING }),
      texture('glass-trail-b', 'rgba8unorm', TRAIL_W, TRAIL_H, { usage: U.STORAGE_BINDING | U.TEXTURE_BINDING }),
    ];
    this.trailViews = this.trails.map((t) => t.createView());
    this._dummyMeta = texture('glass-meta-dummy', 'rgba16float', 1, 1, { usage: U.TEXTURE_BINDING | U.RENDER_ATTACHMENT });
    this._dummyMetaView = this._dummyMeta.createView();
    // Pre-build ping-pong bind groups for simulation & trail passes (zero per-frame allocs)
    this.gSim = [0, 1].map((f) => entryBindGroup(this.pSim, WINDSCREEN_SIM_CS, 'simDrops', [this.U, this.drops, this.tileCount, this.tileIdx, this.trailViews[f]], 'glass-sim'));
    this.gClear = entryBindGroup(this.pClear, WINDSCREEN_SIM_CS, 'clearTiles', [this.U, this.drops, this.tileCount, this.tileIdx], 'glass-clear');
    this.gBin = entryBindGroup(this.pBin, WINDSCREEN_SIM_CS, 'binDrops', [this.U, this.drops, this.tileCount, this.tileIdx], 'glass-bin');
    this.gTrail = [0, 1].map((f) => entryBindGroup(this.pTrail, WINDSCREEN_SIM_CS, 'updateTrail', [this.U, this.drops, this.tileCount, this.tileIdx, this.trailViews[f], this.trailViews[1 - f]], 'glass-trail'));
  }

  get glassMetaView() {
    return this._glassDrawn && this._glassMetaView ? this._glassMetaView : this._dummyMetaView;
  }

  resize(w, h, viewUbo, depthView, fineView, coarseView, sceneViews = null) {
    // Draw windscreen drops at full display resolution (1080p/1440p) or half-area on 4K for razor-sharp edges
    this.ds = h > 1600 ? 2 : 1;
    if (this.tex) this.tex.destroy();
    this.tex = texture('glass-water', 'rgba16float', Math.ceil(w / this.ds), Math.ceil(h / this.ds));
    this.view = this.tex.createView();
    this._viewUbo = viewUbo;
    this._fineView = fineView;
    this._coarseView = coarseView;
    this._sceneViews = sceneViews || [fineView];
    this._drawGroups = null;
    this._boundMeta = null;
    this._boundSky = null;
  }

  // Render the player car's existing curved glazing mesh into render-res glassMeta (u, v, linearDepth, mask).
  // Runs right after G-buffer so rain.js & particles.js get pixel-exact closed-cockpit occlusion.
  renderGlassPrepass(enc, cars, view, carIdx, depthView) {
    this._glassDrawn = false;
    if (!this.pMeta || !cars || carIdx < 0) return;
    const cg = cars.cockpitGlassOf?.(carIdx);
    if (!cg) return;
    const rw = view.width || 1, rh = view.height || 1;
    if (this._metaW !== rw || this._metaH !== rh) {
      if (this._glassMeta) this._glassMeta.destroy();
      this._glassMeta = texture('glass-meta', 'rgba16float', rw, rh, { usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
      this._glassMetaView = this._glassMeta.createView();
      this._metaW = rw; this._metaH = rh;
      this._drawGroups = null;
    }
    if (this._metaViewUbo !== view.ubo) {
      this._metaViewUbo = view.ubo;
      this._metaGroup = bindGroup(this.pMeta, 0, [view.ubo, this.metaUbo], 'glass-meta');
    }
    const g = cg.glass, mu = this.metaU;
    mu[0] = g[0]; mu[1] = g[1]; mu[2] = g[2]; mu[3] = g[3];
    mu[4] = g[4]; mu[5] = g[5]; mu[6] = g[6]; mu[7] = 1;
    gpu.device.queue.writeBuffer(this.metaUbo, 0, mu);
    const pass = enc.beginRenderPass({
      label: 'glass-meta',
      colorAttachments: [{ view: this._glassMetaView, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }],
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

  set(frame, rain, speed, dt, key = '', time = 0, car = 0, _vox = null, spray = 0) {
    if (!frame) { this.active = false; return; }
    dt = Math.min(Math.max(dt || 1 / 60, 1e-4), 0.05);
    const spNorm = Math.min(1, spray / 6e-7);
    if (rain > 0.01 || spNorm > 0.02) this._wetTimer = 18;
    else this._wetTimer = Math.max(0, this._wetTimer - dt);
    this.active = this._wetTimer > 0;
    if (!this.active) return;
    if (key !== this.key) { this.key = key; this.reset = true; }
    this._time += dt;
    const u = this.u;
    const xlo = frame[16], xhi = frame[17], L = Math.max(frame[18], 0.25);
    const spanU = Math.max(xhi - xlo, 0.4);
    const sy = frame[14], sz = frame[15];
    // Continuous wiper phase synchronized 1:1 with cars.js prepare() (frame[27] holds previous frame's phase)
    const on = rain >= 0.02 && frame[25] > 0.5;
    let prevAng = frame[24], curAng = frame[24];
    if (on) {
      const omega = (2 * Math.PI) / wiperPeriod(rain);
      const TAU = Math.PI * 2;
      let p0 = frame[27];
      if (p0 <= 0) p0 = ((car * 0.618) % 1) * TAU + 1e-4;
      const p1 = (p0 + omega * dt) % TAU;
      const prof = (x) => Math.asin(WIPER_K * Math.sin(x)) / Math.asin(WIPER_K);
      prevAng = frame[24] + frame[23] * prof(p0);
      curAng = frame[24] + frame[23] * prof(p1);
    }
    u[0] = spanU; u[1] = L; u[2] = TILE_X; u[3] = TILE_Y;
    u[4] = dt; u[5] = speed; u[6] = rain; u[7] = spNorm;
    u[8] = this.seed = (this.seed + 1) % 65536; u[9] = 9.81 * sy; u[10] = 1; u[11] = 0; // mode 0 = windscreen
    u[12] = (frame[20] - xlo) / spanU; u[13] = frame[21] / L; u[14] = frame[22]; u[15] = on ? 1 : 0;
    u[16] = prevAng; u[17] = curAng; u[18] = 0.22; u[19] = frame[24];
    u.set(frame.subarray(0, 12), 20);
    u[32] = frame[12]; u[33] = frame[13]; u[34] = sy; u[35] = sz;
    u[36] = xlo; u[37] = xhi; u[38] = L; u[39] = this.reset ? 1 : 0;
    u[40] = 0; u[41] = 0; u[42] = spanU / L; u[43] = this._time;
  }

  sprayAhead(race, me, wet) { return sprayAhead(race, me, wet); }

  _ensureDrawGroups(metaView) {
    if (this._drawGroups && this._boundMeta === metaView && this._boundSky === this.sky) return;
    this._boundMeta = metaView;
    this._boundSky = this.sky;
    const lin = sampler('linear');
    this._drawGroups = this._sceneViews.map((sv) => [0, 1].map((f) => entryBindGroup(this.pDraw, DRAW_FS, 'fs_main', [
      this._viewUbo, this.U, this.drops, this.tileCount, this.tileIdx, this.trailViews[f],
      metaView, sv, this._fineView, this._coarseView, lin, this.sky,
    ], 'glass-water')));
  }

  run(enc, srcIdx = 0) {
    if (!this.active || !this._glassDrawn || !this._viewUbo || !this.sky) return false;
    const metaView = this.glassMetaView;
    this._ensureDrawGroups(metaView);
    gpu.device.queue.writeBuffer(this.U, 0, this.u);
    const f = this._trailFlip;
    const c = enc.beginComputePass({ label: 'glass-sim' });
    c.setPipeline(this.pSim); c.setBindGroup(0, this.gSim[f]); c.dispatchWorkgroups(Math.ceil(N_DROPS / 64));
    c.setPipeline(this.pClear); c.setBindGroup(0, this.gClear); c.dispatchWorkgroups(Math.ceil((TILE_X * TILE_Y) / 64));
    c.setPipeline(this.pBin); c.setBindGroup(0, this.gBin); c.dispatchWorkgroups(Math.ceil(N_DROPS / 64));
    c.setPipeline(this.pTrail); c.setBindGroup(0, this.gTrail[f]); c.dispatchWorkgroups(TRAIL_W / 8, TRAIL_H / 8);
    c.end();
    this._trailFlip = 1 - f;
    this.reset = false;
    const sIdx = Math.min(srcIdx, this._drawGroups.length - 1);
    drawFullscreen(enc, this.pDraw, [this.view], [this._drawGroups[sIdx][this._trailFlip]], 'glass-water', [0, 0, 0, 0]);
    return true;
  }
}

// ---- 5. Visor (SF-26) & Chase-Cam Lens Water (Continuous Drop + Trail Engine, Zero mapAsync!) ---------------------
class LensWater {
  constructor() {
    this.u = new Float32Array(44);
    this.active = false;
    this.reset = true;
    this.key = '';
    this.mode = '';
    this.seed = 0;
    this._time = 0;
    this._trailFlip = 0;
    this._wetTimer = 0;
    this.aspect = 16 / 9;
  }

  async init() {
    const U = GPUTextureUsage;
    const simMod = shader('lens-sim', LENS_SIM_CS);
    [this.pSim, this.pClear, this.pBin, this.pTrail] = await Promise.all([
      computePipeline({ label: 'lens-sim-drops', layout: 'auto', compute: { module: simMod, entryPoint: 'simDrops' } }),
      computePipeline({ label: 'lens-clear-tiles', layout: 'auto', compute: { module: simMod, entryPoint: 'clearTiles' } }),
      computePipeline({ label: 'lens-bin-drops', layout: 'auto', compute: { module: simMod, entryPoint: 'binDrops' } }),
      computePipeline({ label: 'lens-trail', layout: 'auto', compute: { module: simMod, entryPoint: 'updateTrail' } }),
    ]);
    this.U = uniformBuffer('lens-u', this.u.byteLength);
    this.drops = storageBuffer('lens-drops', LENS_DROPS * 48);
    this.tileCount = storageBuffer('lens-tile-cnt', LENS_TX * LENS_TY * 4);
    this.tileIdx = storageBuffer('lens-tile-idx', LENS_TX * LENS_TY * LENS_MAX_TILE * 4);
    this.trails = [
      texture('lens-trail-a', 'rgba8unorm', LENS_TW, LENS_TH, { usage: U.STORAGE_BINDING | U.TEXTURE_BINDING }),
      texture('lens-trail-b', 'rgba8unorm', LENS_TW, LENS_TH, { usage: U.STORAGE_BINDING | U.TEXTURE_BINDING }),
    ];
    this.trailViews = this.trails.map((t) => t.createView());
    this.gSim = [0, 1].map((f) => entryBindGroup(this.pSim, LENS_SIM_CS, 'simDrops', [this.U, this.drops, this.tileCount, this.tileIdx, this.trailViews[f]], 'lens-sim'));
    this.gClear = entryBindGroup(this.pClear, LENS_SIM_CS, 'clearTiles', [this.U, this.drops, this.tileCount, this.tileIdx], 'lens-clear');
    this.gBin = entryBindGroup(this.pBin, LENS_SIM_CS, 'binDrops', [this.U, this.drops, this.tileCount, this.tileIdx], 'lens-bin');
    this.gTrail = [0, 1].map((f) => entryBindGroup(this.pTrail, LENS_SIM_CS, 'updateTrail', [this.U, this.drops, this.tileCount, this.tileIdx, this.trailViews[f], this.trailViews[1 - f]], 'lens-trail'));
  }

  get trailIndex() { return this._trailFlip; }

  set(rain, speed, dt, mode = 'lens', key = '', spray = 0) {
    if (key !== this.key || mode !== this.mode) {
      this.key = key; this.mode = mode; this.reset = true; this._wetTimer = 0;
    }
    dt = Math.min(Math.max(dt || 1 / 60, 1e-4), 0.05);
    const spNorm = Math.min(1, (spray || 0) / 6e-7);
    if (rain > 0.01 || spNorm > 0.03) this._wetTimer = mode === 'visor' ? 14 : 9;
    else this._wetTimer = Math.max(0, this._wetTimer - dt);
    this.active = this._wetTimer > 0 && key !== 'glass';
    if (!this.active) return;
    this._time += dt;
    const visor = mode === 'visor';
    const H = visor ? 0.044 : 0.032;
    const W = H * Math.max(this.aspect || 1.778, 1.0);
    const u = this.u;
    u[0] = W; u[1] = H; u[2] = LENS_TX; u[3] = LENS_TY;
    u[4] = dt; u[5] = speed; u[6] = rain; u[7] = spNorm;
    u[8] = this.seed = (this.seed + 1) % 65536; u[9] = 9.81; u[10] = 1; u[11] = visor ? 1 : 2;
    u[12] = 0; u[13] = 0; u[14] = 0; u[15] = 0;
    u[16] = 0; u[17] = 0; u[18] = 0; u[19] = 0;
    u[39] = this.reset ? 1 : 0;
    // Gentle turbulence gust across visor/lens
    const tu = 0.08 + 0.25 * spNorm, e = Math.exp(-dt / 0.14), q = tu * Math.sqrt(1 - e * e);
    u[40] = u[40] * e + q * (Math.random() * 2 - 1);
    u[41] = u[41] * e + q * (Math.random() * 2 - 1);
    u[42] = this.aspect || 1.778; u[43] = this._time;
  }

  run(enc) {
    if (!this.active || !this.pSim) return false;
    gpu.device.queue.writeBuffer(this.U, 0, this.u);
    const f = this._trailFlip;
    const c = enc.beginComputePass({ label: 'lens-sim' });
    c.setPipeline(this.pSim); c.setBindGroup(0, this.gSim[f]); c.dispatchWorkgroups(Math.ceil(LENS_DROPS / 64));
    c.setPipeline(this.pClear); c.setBindGroup(0, this.gClear); c.dispatchWorkgroups(Math.ceil((LENS_TX * LENS_TY) / 64));
    c.setPipeline(this.pBin); c.setBindGroup(0, this.gBin); c.dispatchWorkgroups(Math.ceil(LENS_DROPS / 64));
    c.setPipeline(this.pTrail); c.setBindGroup(0, this.gTrail[f]); c.dispatchWorkgroups(LENS_TW / 8, LENS_TH / 8);
    c.end();
    this._trailFlip = 1 - f;
    this.reset = false;
    return true;
  }
}

export { Windscreen, LensWater, carSolid, sprayAhead, wiperPeriod, wiperPeriodWgsl, wiperProfileWgsl, rainContent, rainFlux, WGSL_GLASS, WGSL_WATER_CORE, LENS_ROWS, LENS_SPAN, LENS_TX, LENS_TY, LENS_MAX_TILE, LENS_TW, LENS_TH };
