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
//     - Persistent 512x512 rgba8unorm rivulet & wiper-film map stamped smoothly along moving drop segments (zero cell
//       hopping, zero gaps, cleanly swept by the wiper blade).
//  3. Photoreal Glass Shading (DRAW_FS): smooth SDF droplet caps + rivulet trail normals + multi-scale micro-beads,
//     crisp Snell refraction of the post-AA scene (blended smoothly by curvature), real sky-cubemap Fresnel reflections,
//     and sun/moon/floodlight/headlight specular glints (composited pre-bloom in post.js so glints glow naturally).
import { gpu, shader, computePipeline, fullscreenPipeline, renderPipeline, uniformBuffer, storageBuffer, texture, bindGroup, entryBindGroup, drawFullscreen, sampler } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_VIEW_RAY, WGSL_BRDF, VERTEX_LAYOUT, DEPTH_FORMAT } from './common.js';

// The wiper's sweep profile, in WGSL for the blade cars.js draws and in JS for the area this clears (they must match).
const WIPER_K = 0.9, ASIN_K = Math.asin(WIPER_K);
const wiperProfileWgsl = (x) => `(asin(${WIPER_K.toFixed(2)} * sin(${x})) / ${ASIN_K.toFixed(7)})`;
const wiperProfile = (x) => Math.asin(WIPER_K * Math.sin(x)) / ASIN_K;
const wiperPeriod = (rain) => 60 / (40 + 20 * Math.min(Math.max(rain, 0), 1));

// Windscreen continuous drop pool & acceleration grid
const N_DROPS = 1536;
const TILE_X = 48, TILE_Y = 36, MAX_TILE = 12;
const TRAIL_W = 512, TRAIL_H = 512;

// Visor / chase-cam lens continuous drop pool & acceleration grid
const LENS_DROPS = 512;
const LENS_TX = 32, LENS_TY = 18, LENS_MAX_TILE = 10;
const LENS_TW = 256, LENS_TH = 144;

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

// Shared drop & simulation uniform struct for both Windscreen and LensWater (and post.js's lens drops)
const WGSL_GLASS = /* wgsl */`
fn wcFresnel(c: f32) -> f32 { return 0.025 + 0.975 * pow(1.0 - clamp(c, 0.0, 1.0), 5.0); }
struct WDrop {
  p: vec4f,    // xy = current normalized UV [0..1], zw = previous normalized UV
  v: vec4f,    // xy = velocity (UV / s), z = radius (m; 0 = inactive), w = stretch factor (1..2.8)
  m: vec4f,    // x = age (s), y = random seed [0..1], z = state (0 normal, 1 wiper-pushed), w = wobble phase
}
struct GlassSimU {
  dims: vec4f,    // x = width (m), y = height (m), zw unused
  sim: vec4f,     // x = dt (s), y = speed (m/s), z = rain (0..1), w = spray (0..1)
  env: vec4f,     // x = frame seed, y = gravity down glass (m/s^2), z = fade (0..1) as the wet timer runs out, w = mode (0 windscreen, 1 visor, 2 chase lens)
  wiper: vec4f,   // x = pivot u_norm, y = pivot v_norm, z = armLen (m), w = wiper active (0/1)
  wipe: vec4f,    // x = prevAngle (rad), y = curAngle (rad), z = bladeStartFrac, w = the water the blade is driving
                  // ahead of it (0 at a turn .. 1 across the whole sweep, times how wet the glass is)
  frame0: vec4f,  // r0 (world-to-car row 0)
  frame1: vec4f,  // r1
  frame2: vec4f,  // r2
  glass: vec4f,   // x = the angle the blade turned round at (rad), y = which way it had been going (+-1), z = sy, w = sz
  ext: vec4f,     // xy = the car's acceleration as felt on the pane (m/s^2 along u, v: braking throws the drops down
                  // a raked windscreen, a corner across it), z = the water the blade left where it turned round this
                  // frame (0 none), w = reset (1 = clear all)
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
  // Helmet visor or camera lens: radial shedding from stagnation center. A camera's window is the face of its pod,
  // turned into the wind: the air over it is the stagnation flow, nothing at its middle and well under the car's speed
  // at its rim (about half, as over the face of a blunt body); a helmet sits in the cockpit's wake, at about two thirds.
  let stag = select(vec2f(0.5, 0.5), vec2f(0.5, 0.38), mode < 1.5);
  let d = (uv - stag) * vec2f(max(U.gust.z, 1.0), 1.0);
  let dist = length(d) + 1e-4;
  let radial = d / dist;
  let k = select(0.5, 0.65, mode < 1.5) * smoothstep(0.03, 0.65, dist);
  return radial * (speed * k) + gust * (speed * 0.2);
}
// Segment distance from point p to segment a..b (in normalized UV, aspect-scaled to metres)
fn segDistM(p: vec2f, a: vec2f, b: vec2f, span: vec2f) -> vec2f {
  let pa = (p - a) * span; let ba = (b - a) * span;
  let l2 = dot(ba, ba);
  let h = select(clamp(dot(pa, ba) / max(l2, 1e-10), 0.0, 1.0), 0.0, l2 < 1e-10);
  return vec2f(length(pa - ba * h), h);
}
// The forces on a bead standing on the glass, per unit of its mass (m/s^2): a spherical cap of radius r at about 90
// degrees, as on the water-repellent coating of a race car's screen.
// - What holds it: the contact angle's hysteresis along its rim (Furmidge 1962), F = sigma 2r (cos tr - cos ta), with
//   cos tr - cos ta about 0.3: 3 sigma 0.3 / (pi rho r^2) = 2.06e-5 / r^2. A bead of 2 mm radius just holds on a
//   raked screen at rest; larger ones run down it.
// - The air over the glass, at the bead's height in the boundary layer: its drag, as u|u| / r, calibrated to the
//   speed at which sessile drops shed in a wind tunnel (Milne & Amirfazli 2009: about 25 m/s of the air over the glass
//   for a millimetre bead). So the larger beads go first: 2 mm at 64 km/h of air, 1 mm at 90, 0.5 mm at 127, 0.2 mm at
//   200 and 0.1 mm at 285; at racing speed only the finest stay (the haze, updateTrail).
// - Gravity down the pane and the car's own acceleration (env.y, ext.xy).
const PIN_K = 2.06e-5;
const AIR_K = 3.3e-5;
fn beadHold(r: f32) -> f32 { return PIN_K / max(r * r, 1e-10); }
fn beadAir(u: vec2f, r: f32) -> vec2f { return AIR_K * u * length(u) / max(r, 1e-5); }
// How far ahead of the blade (m) the water it drives reaches, for the water it has gathered (0..1)
fn bowWidth(load: f32) -> f32 { return 0.004 + 0.012 * load; }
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
${WGSL_GLASS}
@group(0) @binding(0) var<uniform> U: GlassSimU;
@group(0) @binding(1) var<storage, read> dropsIn: array<WDrop>;
@group(0) @binding(2) var<storage, read_write> dropsOut: array<WDrop>;
@group(0) @binding(3) var<storage, read_write> tileCount: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> tileIdx: array<u32>;
@group(0) @binding(5) var trailIn: texture_2d<f32>;
@group(0) @binding(6) var trailOut: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(64) fn simDrops(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N_DROPS) { return; }
  var d = dropsIn[i];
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
        let rad = mix(0.12, 0.64, sqrt(wRnd(i, salt + 5u)));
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
    dropsOut[i] = d;
    return;
  }

  var r = d.v.z;
  // Spawn into empty slots proportional to rain + spray intensity
  if (r <= 1e-6) {
    let intensity = rain * 0.85 + spray * 1.15;
    // Speed sweeps more drops onto the windscreen/visor
    let speedBoost = 1.0 + clamp(speed / 45.0, 0.0, 1.6);
    // (a camera's window faces the rain it drives into: at speed it sweeps up drops across its whole face)
    let spawnRate = intensity * speedBoost * select(0.6, select(0.75, 0.8, mode > 1.5), mode > 0.5);
    if (wRnd(i, salt + 11u) < spawnRate * dt) {
      var u = wRnd(i, salt + 12u);
      var v = wRnd(i, salt + 13u);
      if (mode > 1.5) {
        let ang = wRnd(i, salt + 14u) * TAU;
        let rad = mix(0.12, 0.66, sqrt(wRnd(i, salt + 15u)));
        u = 0.5 + cos(ang) * rad; v = 0.5 + sin(ang) * rad;
      } else if (mode > 0.5) {
        v = mix(0.28, 0.98, pow(v, 0.78));
      }
      let h = wRnd(i, salt + 16u);
      // (a drop lands on the windscreen as a small bead and grows as more land on it and it merges: so glass the blade
      // has just cleared fills with specks first, and the large beads stand where it has not been for a while)
      let rMin = select(0.0005, 0.00016, mode > 0.5);
      let rMax = select(0.0017, 0.00058, mode > 0.5);
      // Heavy rain & spray produce more varied drop sizes
      let radM = mix(rMin, rMax, pow(h, 1.7)) * mix(0.75, 1.12, clamp(intensity, 0.0, 1.0));
      d.p = vec4f(u, v, u, v);
      d.v = vec4f(0.0, 0.0, radM, 1.0);
      d.m = vec4f(0.0, wRnd(i, salt + 17u), 0.0, wRnd(i, salt + 18u) * TAU);
    }
    dropsOut[i] = d;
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
    if (wRnd(i, salt + 21u) < 0.08 && r > 0.0016 && pushed.x > 0.02 && pushed.x < 0.98 && pushed.y > 0.02 && pushed.y < 0.98) {
      let tang = vec2f(cos(nextPhi), -sin(nextPhi)) * (sw * rho * abs(U.wipe.y - U.wipe.x) / max(dt, 1e-3));
      d.p = vec4f(pushed, prevPos);
      d.v = vec4f(tang / U.dims.xy, min(r * 1.08, 0.0055), 1.35);
      d.m = vec4f(age, seed, 1.0, d.m.w);
    } else {
      // Cleanly wiped off the glass
      d.v = vec4f(0.0); d.p = vec4f(-2.0); d.m = vec4f(0.0);
    }
    dropsOut[i] = d;
    return;
  }

  // Coalescence: read-only scan of previous-frame dropsIn via previous frame's tile grid (zero read-write race)
  let tx = u32(clamp(i32(pos.x * f32(TILE_X)), 0, i32(TILE_X) - 1));
  let ty = u32(clamp(i32(pos.y * f32(TILE_Y)), 0, i32(TILE_Y) - 1));
  let tid = ty * TILE_X + tx;
  let cnt = min(atomicLoad(&tileCount[tid]), MAX_TILE);
  var mergedIntoBigger = false;
  var vol = r * r * r;
  for (var k = 0u; k < cnt; k++) {
    let j = tileIdx[tid * MAX_TILE + k];
    if (j == i || j >= N_DROPS) { continue; }
    let o = dropsIn[j];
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
    dropsOut[i] = d;
    return;
  }
  let rCap = select(0.0052, 0.00078, mode > 0.5);
  // (the rain landing on a bead adds to it: a windscreen's grow about a millimetre in a few seconds of heavy rain)
  let gain = select(0.00035, 0.0, mode > 0.5) * clamp(rain * 0.85 + spray * 1.15, 0.0, 1.5) * dt;
  r = min(pow(vol, 1.0 / 3.0) + gain, rCap);

  // The forces on the bead (beadHold, beadAir): the air over the glass, gravity and the car's acceleration against
  // what its rim holds, less where a drop has just run and left the glass wet (it recedes over water, not glass)
  let airM = paneAirflow(pos, speed, mode, U.gust.xy, U.gust.w);
  var accelM = vec2f(U.ext.x, U.ext.y - U.env.y) + beadAir(airM, r);
  let tDim = vec2i(textureDimensions(trailIn));
  let trailSample = textureLoad(trailIn, clamp(vec2i(pos * vec2f(tDim)), vec2i(0), tDim - 1), 0).r;
  let pinAccel = beadHold(r) * (1.0 - 0.55 * trailSample);
  let fMag = length(accelM);

  var targetVelM = vec2f(0.0);
  if (fMag > pinAccel) {
    // It runs at the speed where the rest of the force is spent in the viscous wedge at its rim:
    // (a - a_hold) m = k mu r v, with m = rho 2/3 pi r^3 and k about 100: 1 mm bead at 300 km/h of air, 3.5 m/s
    let excess = fMag - pinAccel;
    // (on a lens or a visor a few centimetres across, a drop that runs is gone in a few hundredths of a second)
    let runSpd = min(excess * 20940.0 * r * r, select(6.0, 0.6, mode > 0.5));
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
    dropsOut[i] = d;
    return;
  }

  let stretch = 1.0 + clamp(spdM * select(1.4, 5.0, mode > 0.5), 0.0, select(1.85, 2.6, mode > 0.5));
  d.p = vec4f(pos, prevPos);
  d.v = vec4f(vel, r, stretch);
  d.m = vec4f(age, seed, select(0.0, 1.0, spdM > 0.04), d.m.w);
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

// The pane's water map, every texel: r rivulet trails, g the haze (droplets under a tenth of a millimetre: the spray's
// mist, and at speed the raindrops that shatter on the glass; too small to see one by one or to run off, beadAir, they
// veil and soften the view until the blade takes them), b how far the beads have built up since the blade last passed
// (0 just wiped .. 1 covered: the rain lands at its rate, and at speed the glass sweeps up more of it), a the water the
// blade drove ahead of it and left in a band where it turned round. The lens and the visor read r only.
@compute @workgroup_size(8, 8) fn updateTrail(@builtin(global_invocation_id) gid: vec3u) {
  let dim = textureDimensions(trailOut);
  if (gid.x >= dim.x || gid.y >= dim.y) { return; }
  let wetNow = clamp(U.sim.z * 0.85 + U.sim.w * 1.15, 0.0, 1.0);
  if (U.ext.w > 0.5) {
    textureStore(trailOut, vec2i(gid.xy), vec4f(0.0, 0.2 * U.sim.w, 0.35 * wetNow, 0.0));
    return;
  }
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(dim);
  let prev = textureLoad(trailIn, vec2i(gid.xy), 0);
  let dt = U.sim.x;
  // Rivulets dry smoothly in ~0.75-1.35 s
  var riv = prev.r * exp(-dt / mix(0.75, 1.35, clamp(U.sim.z + U.sim.w, 0.0, 1.0)));
  // The haze: the mist of the spray ahead lands on the glass as fast as the car sweeps it up (a veil within a second
  // or two in a car's plume), and the rain at speed adds its shattered drops. It goes again as fast as the air over
  // the glass dries it (droplets of tens of microns, in a wind of tens of metres a second: seconds, Ranz & Marshall)
  // and the larger drops landing on it gather it up: out of the plume it clears in a few seconds, not at the blade
  let dep = (U.sim.w * 2.2 + U.sim.z * 0.15 * clamp(U.sim.y / 40.0, 0.0, 2.0)) * dt;
  var haze = prev.g + (0.55 - prev.g) * (1.0 - exp(-dep));
  haze *= exp(-dt * (0.12 + 0.25 * clamp(U.sim.y / 40.0, 0.0, 2.0) + 0.15 * U.sim.z));
  let fill = (U.sim.z * 0.85 + U.sim.w * 1.15) * (1.0 + clamp(U.sim.y / 30.0, 0.0, 2.0)) * 0.32;
  var acc = prev.b + (1.0 - prev.b) * (1.0 - exp(-dt * fill));
  var edge = prev.a * exp(-dt * (0.4 + U.sim.y / 60.0));

  // Stamp moving drops in this tile as fine, delicate continuous rivulet threads
  let tx = u32(clamp(i32(uv.x * f32(TILE_X)), 0, i32(TILE_X) - 1));
  let ty = u32(clamp(i32(uv.y * f32(TILE_Y)), 0, i32(TILE_Y) - 1));
  let tid = ty * TILE_X + tx;
  let cnt = min(atomicLoad(&tileCount[tid]), MAX_TILE);
  for (var k = 0u; k < cnt; k++) {
    let j = tileIdx[tid * MAX_TILE + k];
    let d = dropsOut[j];
    let r = d.v.z;
    if (r <= 1e-6 || d.m.z < 0.5) { continue; }
    let sd = segDistM(uv, d.p.zw, d.p.xy, U.dims.xy);
    let trailW = r * 0.36;
    let stamp = smoothstep(trailW, trailW * 0.12, sd.x);
    riv = max(riv, stamp * 0.62);
  }

  // The blade's sweep this frame: the glass behind it is clear but for its film; the band it left at a turn goes only
  // when the blade itself passes over it again (not the sweep's margin)
  let sw = wiperSwept(uv);
  if (sw != 0.0) {
    riv = 0.0; acc = 0.0; haze = 0.0;
    let rel = (uv - U.wiper.xy) * U.dims.xy;
    let phi = atan2(rel.x, rel.y);
    if (phi > min(U.wipe.x, U.wipe.y) && phi < max(U.wipe.x, U.wipe.y)) { edge = 0.0; }
  }
  // the blade turned round this frame: the water it drove ahead of it stays there, in a band along the blade
  if (U.ext.z > 0.0) {
    let rel = (uv - U.wiper.xy) * U.dims.xy;
    let rho = length(rel);
    if (rho > U.wipe.z * U.wiper.z && rho < U.wiper.z * 1.02) {
      let ahead = (atan2(rel.x, rel.y) - U.glass.x) * U.glass.y * rho;
      let w = bowWidth(U.ext.z);
      if (ahead > -0.0012 && ahead < w) { edge = max(edge, U.ext.z * (1.0 - smoothstep(0.0, w, ahead)) * 0.95); }
    }
  }
  if (riv < 0.004) { riv = 0.0; }
  if (haze < 0.004) { haze = 0.0; }
  if (edge < 0.004) { edge = 0.0; }
  textureStore(trailOut, vec2i(gid.xy), vec4f(riv, haze, acc, edge));
}
`;

const WINDSCREEN_SIM_CS = makeSimWgsl(N_DROPS, TILE_X, TILE_Y, MAX_TILE);
const LENS_SIM_CS = makeSimWgsl(LENS_DROPS, LENS_TX, LENS_TY, LENS_MAX_TILE);

// ---- 3. Photorealistic Curved-Glass Windscreen Drawing Shader -----------------------------------------------------
const DRAW_FS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_BRDF}
${WGSL_GLASS}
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

// Fine drops sitting on the glass, a layer of cells each holding at most one: a cell's drop lands once the build-up
// since the blade last passed (acc) reaches its own share, so after a wipe they come back one by one, the small ones
// first and faster. Two sizes: about 1 mm and about 2-3 mm.
// air: the air over the glass here (m/s), acc: gravity and the car's acceleration (m/s^2): a bead stands only while
// its rim holds it against them (beadHold, beadAir), so as the car gathers speed the largest go first and at racing
// speed none of these do (only the haze stays). The ones that run are the simulated drops' business (simDrops).
fn microLayer(pM: vec2f, cell: f32, cov: f32, rMin: f32, rMax: f32, salt: f32, air: vec2f, acc: vec2f) -> vec3f {
  let q = pM / cell; let b = floor(q); let f = fract(q);
  let h = hash22(b + vec2f(3.1, 7.7) + salt);
  if (h.x >= cov) { return vec3f(0.0); }
  let r = mix(rMin, rMax, h.y * h.y);
  let rm = r * cell;
  let stand = smoothstep(1.15, 0.85, length(beadAir(air, rm) + acc) / beadHold(rm));
  if (stand <= 0.0) { return vec3f(0.0); }
  let ctr = vec2f(0.25) + 0.5 * hash22(b + vec2f(17.3, 5.9) + salt);
  let d = f - ctr;
  let dl = length(d);
  if (dl >= r) { return vec3f(0.0); }
  let mask = smoothstep(1.0, 0.68, dl / r) * stand;
  return vec3f(d / max(r, 1e-4) * mask, mask);
}
fn microDrops(pM: vec2f, rainCov: f32, acc: f32, air: vec2f, g: vec2f) -> vec3f {
  if (rainCov * acc <= 0.004) { return vec3f(0.0); }
  // (half a millimetre to a millimetre, and 1.8 to 3.9 mm)
  let fine = microLayer(pM, 0.003, rainCov * 0.55 * sqrt(acc), 0.16, 0.3, 0.0, air, g);
  let mid = microLayer(pM, 0.006, rainCov * 0.6 * acc, 0.16, 0.3, 23.0, air, g);
  let big = microLayer(pM, 0.013, rainCov * 0.5 * acc * acc, 0.14, 0.3, 41.0, air, g);
  var m = select(fine, mid, mid.z > fine.z);
  return select(m, big, big.z > m.z);
}
// The water the blade drives ahead of it: a ridge along its leading edge, tallest against the rubber and thinning
// ahead, as wide as the water it has gathered, broken into beads along the blade. xy slope (glass u, v), z cover.
fn bladeBow(uv: vec2f) -> vec3f {
  if (U.wiper.w < 0.5 || U.wipe.w <= 0.02 || U.wipe.y == U.wipe.x) { return vec3f(0.0); }
  let rel = (uv - U.wiper.xy) * U.dims.xy;
  let rho = length(rel);
  if (rho < U.wipe.z * U.wiper.z || rho > U.wiper.z) { return vec3f(0.0); }
  let phi = atan2(rel.x, rel.y);
  let dir = sign(U.wipe.y - U.wipe.x);
  let ahead = (phi - U.wipe.y) * dir * rho;
  let w = bowWidth(U.wipe.w);
  if (ahead < -0.0006 || ahead > w) { return vec3f(0.0); }
  let x = clamp(ahead / w, 0.0, 1.0);
  let beads = 0.7 + 0.3 * sin(rho * 1400.0 + floor(rho * 160.0) * 2.1);
  let cover = smoothstep(1.0, 0.45, x / beads) * smoothstep(-0.0006, 0.0, ahead);
  // the ridge's slope across the blade, along the way the blade moves ((cos, -sin) of the blade's angle): steep
  // against the rubber, a long shallow slope ahead (a wedge, not a line)
  let t = vec2f(cos(phi), -sin(phi)) * dir;
  let sl = mix(1.3, 0.35, smoothstep(0.0, 0.5, x));
  return vec3f(t * sl * cover, cover * min(0.35 + U.wipe.w * 1.2, 1.0));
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

  // 2. Rivulet trails and the band of water the blade left where it turned, from the pane's water map
  let tStep = vec2f(1.0 / ${TRAIL_W}.0, 1.0 / ${TRAIL_H}.0);
  let trC = textureSampleLevel(trailTex, lin, uvC, 0.0);
  let trR = textureSampleLevel(trailTex, lin, uvC + vec2f(tStep.x, 0.0), 0.0);
  let trL = textureSampleLevel(trailTex, lin, uvC - vec2f(tStep.x, 0.0), 0.0);
  let trU = textureSampleLevel(trailTex, lin, uvC + vec2f(0.0, tStep.y), 0.0);
  let trD = textureSampleLevel(trailTex, lin, uvC - vec2f(0.0, tStep.y), 0.0);
  let trailSlope = vec2f(trL.r - trR.r, trD.r - trU.r) * 1.45;
  let trailMask = smoothstep(0.08, 0.42, trC.r) * 0.34;
  let haze = trC.g;
  // (the band breaks into a line of beads: pinned water does not lie in an even sheet)
  let bandBeads = 0.55 + 0.45 * hash22(floor(pM / 0.004)).x;
  let bandMask = smoothstep(0.12, 0.45, trC.a * bandBeads);
  let bandSlope = vec2f(trL.a - trR.a, trD.a - trU.a) * 3.0;

  // 3. Fine drops built up since the blade last passed (none on glass it has just wiped)
  let rainCov = clamp(U.sim.z * 0.75 + U.sim.w * 0.65, 0.0, 1.0);
  let micro = microDrops(pM, rainCov, select(1.0, trC.b, U.wiper.w > 0.5), paneAirflow(uvC, U.sim.y, U.env.w, U.gust.xy, U.gust.w), vec2f(U.ext.x, U.ext.y - U.env.y));
  let bow = bladeBow(uvC);

  // Combine slopes & coverage: clear glass between drops stays 100% transparent (alpha = 0)!
  var slope = trailSlope * trailMask + micro.xy * (1.0 - trailMask) * 0.65;
  var waterMask = max(trailMask, micro.z * 0.62);
  slope = mix(slope, bandSlope + micro.xy * 0.3, bandMask);
  waterMask = max(waterMask, bandMask * 0.85);
  slope = mix(slope, bow.xy, bow.z);
  waterMask = max(waterMask, bow.z);
  if (dropAlpha > 0.01) {
    slope = mix(slope, dropSlope, dropAlpha);
    waterMask = max(waterMask, dropAlpha);
  }

  // The haze where nothing larger stands: a veil of droplets too fine to see one by one (the blade leaves the glass
  // clean behind it: a good blade leaves no film to speak of, and no streaks)
  let hazeMask = haze * 0.4 * (1.0 - waterMask);
  // (env.z fades the water out with the wet timer; the haze's share of the colour is taken before the fade)
  let cover = sat(waterMask + hazeMask) * edgeAA;
  let totalAlpha = cover * U.env.z;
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
  // (the blade's ridge and the band it leaves are thick water, and bend the view as a large drop does)
  let thick = max(dropAlpha, max(bow.z, bandMask) * 0.8);
  let refrScale = mix(0.007, 0.030, thick) * mix(0.55, 1.12, clamp(max(dropSize, bow.z * 0.004) * 260.0, 0.0, 1.0));
  let uvShift = vec2f(-slope.x, slope.y) * refrScale;
  let rawRefrUV = clamp(in.uv + uvShift, vec2f(0.002), vec2f(0.998));
  // If refracted UV jumps onto an interior cabin pixel (A-pillar, roof liner, camera pod), stay on exterior glass!
  let refrMp = clamp(vec2i(rawRefrUV * vec2f(mDim)), vec2i(0), mDim - 1);
  let refrExterior = textureLoad(glassMeta, refrMp, 0).a;
  let safeShift = uvShift * select(0.18, 1.0, refrExterior > 0.5);
  let refrUV = clamp(in.uv + safeShift, vec2f(0.002), vec2f(0.998));
  let refrR = clamp(in.uv + safeShift * 1.04, vec2f(0.002), vec2f(0.998));
  let refrB = clamp(in.uv + safeShift * 0.96, vec2f(0.002), vec2f(0.998));

  let defocus = sat(dropAlpha * 0.20);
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
  let crest = smoothstep(0.32, 1.15, sLen) * thick;
  col += localLight * (crest * (0.32 + 0.45 * F));

  // The haze: the scene softened, greyed by the sky's light the droplets scatter, and the lamps beyond it haloed
  if (hazeMask > 0.005) {
    let hCol = textureSampleLevel(fineTex, lin, in.uv, 0.0).rgb * 0.8 + skyRefl * 0.12 + textureSampleLevel(coarseTex, lin, in.uv, 0.0).rgb * 0.35;
    col = mix(col, hCol, hazeMask / max(cover / max(edgeAA, 1e-4), 1e-4));
  }

  return vec4f(hdr3(col * totalAlpha), totalAlpha);
}
`;

// ---- 4. Shared Ping-Pong Drop & Trail Simulation Base -------------------------------------------------------------
class DropSimBase {
  constructor() {
    this.u = new Float32Array(44);
    this.active = false;
    this.reset = true;
    this.key = '';
    this.seed = 0;
    this._time = 0;
    this._trailFlip = 0;
    this._wetTimer = 0;
    this._paused = false;
  }

  async _initSim(prefix, simCode, nDrops, tx, ty, maxTile, tw, th, extraPipes = []) {
    const U = GPUTextureUsage;
    const simMod = shader(prefix + '-sim', simCode);
    const res = await Promise.all([
      computePipeline({ label: prefix + '-sim-drops', layout: 'auto', compute: { module: simMod, entryPoint: 'simDrops' } }),
      computePipeline({ label: prefix + '-clear-tiles', layout: 'auto', compute: { module: simMod, entryPoint: 'clearTiles' } }),
      computePipeline({ label: prefix + '-bin-drops', layout: 'auto', compute: { module: simMod, entryPoint: 'binDrops' } }),
      computePipeline({ label: prefix + '-trail', layout: 'auto', compute: { module: simMod, entryPoint: 'updateTrail' } }),
      ...extraPipes,
    ]);
    [this.pSim, this.pClear, this.pBin, this.pTrail] = res;
    this._simCfg = { prefix, nDrops, tx, ty, tw, th };
    this.U = uniformBuffer(prefix + '-u', this.u.byteLength);
    this.dropsBufs = [storageBuffer(prefix + '-drops-a', nDrops * 48), storageBuffer(prefix + '-drops-b', nDrops * 48)];
    this.tileCount = storageBuffer(prefix + '-tile-cnt', tx * ty * 4);
    this.tileIdx = storageBuffer(prefix + '-tile-idx', tx * ty * maxTile * 4);
    this.trails = [
      texture(prefix + '-trail-a', 'rgba8unorm', tw, th, { usage: U.STORAGE_BINDING | U.TEXTURE_BINDING }),
      texture(prefix + '-trail-b', 'rgba8unorm', tw, th, { usage: U.STORAGE_BINDING | U.TEXTURE_BINDING }),
    ];
    this.trailViews = this.trails.map((t) => t.createView());
    this.gSim = [0, 1].map((f) => entryBindGroup(this.pSim, simCode, 'simDrops', [this.U, this.dropsBufs[f], this.dropsBufs[1 - f], this.tileCount, this.tileIdx, this.trailViews[f]], prefix + '-sim'));
    this.gClear = entryBindGroup(this.pClear, simCode, 'clearTiles', [this.U, this.dropsBufs[0], this.dropsBufs[1], this.tileCount, this.tileIdx], prefix + '-clear');
    this.gBin = [0, 1].map((f) => entryBindGroup(this.pBin, simCode, 'binDrops', [this.U, this.dropsBufs[f], this.dropsBufs[1 - f], this.tileCount, this.tileIdx], prefix + '-bin'));
    this.gTrail = [0, 1].map((f) => entryBindGroup(this.pTrail, simCode, 'updateTrail', [this.U, this.dropsBufs[f], this.dropsBufs[1 - f], this.tileCount, this.tileIdx, this.trailViews[f], this.trailViews[1 - f]], prefix + '-trail'));
    return res.slice(4);
  }

  _stepSim(enc) {
    if (this._paused && !this.reset) return;
    const { prefix, nDrops, tx, ty, tw, th } = this._simCfg;
    gpu.device.queue.writeBuffer(this.U, 0, this.u);
    const f = this._trailFlip;
    const c = enc.beginComputePass({ label: prefix + '-sim' });
    c.setPipeline(this.pSim); c.setBindGroup(0, this.gSim[f]); c.dispatchWorkgroups(Math.ceil(nDrops / 64));
    c.setPipeline(this.pClear); c.setBindGroup(0, this.gClear); c.dispatchWorkgroups(Math.ceil((tx * ty) / 64));
    c.setPipeline(this.pBin); c.setBindGroup(0, this.gBin[f]); c.dispatchWorkgroups(Math.ceil(nDrops / 64));
    c.setPipeline(this.pTrail); c.setBindGroup(0, this.gTrail[f]); c.dispatchWorkgroups(tw / 8, th / 8);
    c.end();
    this._trailFlip = 1 - f;
    this.reset = false;
  }
}

// ---- 5. Windscreen Class ------------------------------------------------------------------------------------------
class Windscreen extends DropSimBase {
  constructor() {
    super();
    this.frame = new Float32Array(28);
    this.metaU = new Float32Array(8);
    this._glassDrawn = false;
    this._metaW = 0;
    this._metaH = 0;
  }

  async init() {
    const U = GPUTextureUsage;
    const metaMod = shader('glass-meta', GLASS_META_WGSL);
    const inst = {
      arrayStride: 48 * 4, stepMode: 'instance',
      attributes: [4, 5, 6].map((loc, i) => ({ shaderLocation: loc, offset: i * 16, format: 'float32x4' })),
    };
    [this.pDraw, this.pMeta] = await this._initSim('glass', WINDSCREEN_SIM_CS, N_DROPS, TILE_X, TILE_Y, MAX_TILE, TRAIL_W, TRAIL_H, [
      fullscreenPipeline('glass-water', DRAW_FS, [{ format: 'rgba16float' }]),
      renderPipeline({
        label: 'glass-meta', layout: 'auto',
        vertex: { module: metaMod, entryPoint: 'vs', buffers: [VERTEX_LAYOUT, inst] },
        fragment: { module: metaMod, entryPoint: 'fs', targets: [{ format: 'rgba16float' }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: 'greater-equal' },
      }),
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

  // accel: the car's acceleration (world, m/s^2: Car.accel), which the drops feel as a force the other way
  set(frame, rain, speed, dt, key = '', time = 0, car = 0, spray = 0, accel = null) {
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
    // Continuous wiper phase synchronized 1:1 with cars.js prepare() (frame[27] holds previous frame's phase)
    const on = rain >= 0.02 && frame[25] > 0.5;
    let prevAng = frame[24], curAng = frame[24], bow = 0, dep = 0, depAng = 0, depDir = 0;
    if (this.reset) this._wdir = 0;
    if (on) {
      const omega = (2 * Math.PI) / wiperPeriod(rain);
      const TAU = Math.PI * 2;
      let p0 = frame[27];
      if (p0 <= 0) p0 = ((car * 0.618) % 1) * TAU + 1e-4;
      const p1 = (p0 + omega * dt) % TAU;
      const q0 = wiperProfile(p0), q1 = wiperProfile(p1), amp = frame[23];
      prevAng = frame[24] + amp * q0;
      curAng = frame[24] + amp * q1;
      // The water the blade drives ahead of it grows across a stroke (what it has gathered, as wet as the glass is);
      // where it turns round, it leaves it there in a band (updateTrail) and starts back with none.
      const dq = Math.sign(q1 - q0), wet = Math.min(1, (rain + spNorm) * 1.2);
      if (dq) {
        if (this._wdir && dq !== this._wdir) { dep = Math.max(this._bow || 0, 0.25 * wet); depAng = frame[24] + amp * this._wdir; depDir = Math.sign(amp) * this._wdir; }
        this._wdir = dq;
        bow = (q1 * dq + 1) / 2 * wet;
      }
      this._bow = bow;
    } else this._wdir = 0;
    u[0] = spanU; u[1] = L;
    u[4] = dt; u[5] = speed; u[6] = rain; u[7] = spNorm;
    // (the beads fade out over the wet timer's last 3 s instead of vanishing at once)
    u[8] = this.seed = (this.seed + 1) % 65536; u[9] = 9.81 * sy; u[10] = Math.min(1, this._wetTimer / 3); u[11] = 0; // mode 0 = windscreen
    u[12] = (frame[20] - xlo) / spanU; u[13] = frame[21] / L; u[14] = frame[22]; u[15] = on ? 1 : 0;
    u[16] = prevAng; u[17] = curAng; u[18] = 0.22; u[19] = bow;
    u.set(frame.subarray(0, 12), 20);
    u[32] = depAng; u[33] = depDir; u[34] = sy; u[35] = sz; u[38] = dep;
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
    u[40] = 0; u[41] = 0; u[42] = spanU / L; u[43] = this._time;
  }

  sprayAhead(race, me, wet) { return sprayAhead(race, me, wet); }

  _ensureDrawGroups(metaView) {
    if (this._drawGroups && this._boundMeta === metaView && this._boundSky === this.sky) return;
    this._boundMeta = metaView;
    this._boundSky = this.sky;
    const lin = sampler('linear');
    this._drawGroups = this._sceneViews.map((sv) => [0, 1].map((f) => entryBindGroup(this.pDraw, DRAW_FS, 'fs_main', [
      this._viewUbo, this.U, this.dropsBufs[f], this.tileCount, this.tileIdx, this.trailViews[f],
      metaView, sv, this._fineView, this._coarseView, lin, this.sky,
    ], 'glass-water')));
  }

  run(enc, srcIdx = 0) {
    if (!this.active || !this._glassDrawn || !this._viewUbo || !this.sky) return false;
    this._ensureDrawGroups(this.glassMetaView);
    this._stepSim(enc);
    const sIdx = Math.min(srcIdx, this._drawGroups.length - 1);
    drawFullscreen(enc, this.pDraw, [this.view], [this._drawGroups[sIdx][this._trailFlip]], 'glass-water', [0, 0, 0, 0]);
    return true;
  }
}

// ---- 6. Visor (SF-26) & Chase-Cam Lens Water (Continuous Drop + Trail Engine, Zero mapAsync!) ---------------------
class LensWater extends DropSimBase {
  constructor() {
    super();
    this.mode = '';
    this.aspect = 16 / 9;
  }

  async init() {
    await this._initSim('lens', LENS_SIM_CS, LENS_DROPS, LENS_TX, LENS_TY, LENS_MAX_TILE, LENS_TW, LENS_TH);
  }

  get trailIndex() { return this._trailFlip; }

  set(rain, speed, dt, mode = 'lens', key = '', spray = 0) {
    if (key !== this.key || mode !== this.mode) {
      this.key = key; this.mode = mode; this.reset = true; this._wetTimer = 0;
    }
    dt = dt === undefined ? 1 / 60 : Math.min(Math.max(dt, 0), 0.05);
    this._paused = dt <= 0;
    const spNorm = Math.min(1, (spray || 0) / 6e-7);
    if (rain > 0.01 || spNorm > 0.03) this._wetTimer = mode === 'visor' ? 14 : 9;
    else if ((this._wetTimer = Math.max(0, this._wetTimer - dt)) <= 0) this.reset = true;
    this.active = this._wetTimer > 0 && key !== 'glass';
    if (!this.active || (this._paused && !this.reset)) return;
    this._time += dt;
    const visor = mode === 'visor';
    const H = visor ? 0.044 : 0.032;
    const W = H * Math.max(this.aspect || 1.778, 1.0);
    const u = this.u;
    u[0] = W; u[1] = H;
    u[4] = dt; u[5] = speed; u[6] = rain; u[7] = spNorm;
    u[8] = this.seed = (this.seed + 1) % 65536; u[9] = 9.81; u[10] = Math.min(1, this._wetTimer / 3); u[11] = visor ? 1 : 2;
    u[12] = 0; u[13] = 0; u[14] = 0; u[15] = 0;
    u[16] = 0; u[17] = 0; u[18] = 0;
    u[39] = this.reset ? 1 : 0;
    // Gentle turbulence gust across visor/lens
    const tu = 0.08 + 0.25 * spNorm, e = Math.exp(-dt / 0.14), q = tu * Math.sqrt(1 - e * e);
    u[40] = u[40] * e + q * (Math.random() * 2 - 1);
    u[41] = u[41] * e + q * (Math.random() * 2 - 1);
    u[42] = this.aspect || 1.778; u[43] = this._time;
  }

  run(enc) {
    if (!this.active || !this.pSim) return false;
    this._stepSim(enc);
    return true;
  }
}

export { Windscreen, LensWater, wiperPeriod, wiperProfileWgsl, WGSL_GLASS, LENS_TX, LENS_TY, LENS_MAX_TILE, LENS_TW, LENS_TH };
