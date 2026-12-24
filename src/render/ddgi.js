// Diffuse light from a probe volume around the camera (Low, Medium and High; Ultra keeps it as the multi-bounce cache
// for ssr.js shadeHit): sky, its occlusion by the venue and the light bounced off the venue and the ground, as Dynamic
// Diffuse Global Illumination builds it (Majercik, Guertin, Nowrouzezahrai & McGuire, "Dynamic Diffuse Global
// Illumination with Ray-Traced Irradiance Fields", JCGT 2019; and the clipmap of "Scaling Probe-Based Real-Time Dynamic
// Global Illumination for Production", Majercik, Marrs, Spjut & McGuire, JCGT 2021).
//
// Probes stand on a grid of columns that follows the camera: three nested cascades on High and Ultra, two on Medium,
// one on Low, each 32 x 32 columns of 8 probes, 1.5, 4.5 and 13.5 m apart (the finest reaches 24 m around the camera,
// the coarsest 216 m). A column's probes follow the land: the lowest stands half a metre above the ground (or the
// lake), the rest one spacing above each other, so no probe is buried in the hillside and the few levels are spent
// where the venue stands. The grid scrolls with the camera in whole columns; a column that wraps around to the leading
// edge is new and is not used until it has been traced (Majercik et al. 2021, infinite scrolling).
// Each probe keeps, in octahedral maps, the irradiance / pi it receives from every direction (6 x 6 texels) and the
// mean and mean square of the distance to the nearest surface in every direction (10 x 10). Each frame a band of each
// cascade's 32 rows (TIER_ROWS, finest first: 2 on Low; 4 and 2 on Medium; 8, 4 and 2 on High and Ultra) updates visible and
// newly exposed probes, with a slower turn for settled offscreen probes. Each update shoots 64 rays through the venue's bounding-volume hierarchy and
// the land, a spherical Fibonacci set turned at random every frame, and blends what they bring back into its maps.
// What a ray meets is shaded with the sun (the shadow cascades where they reach, else a shadow ray through the
// venue), the floodlights and the probe volume's own light there: the probes light each other, so every update
// carries the light one bounce further (DDGI's multi-bounce feedback). The lamps' own emitters are left out: their
// light already reaches every surface through the lamp list. The forest crossed on the way dims a ray as the
// ray-traced diffuse light of Ultra does (rtscene.js canopyPass).
// A surface reads the eight probes around it: trilinear weights, a wrap term that turns away probes behind the
// surface, and Chebyshev's inequality on the distance moments, which drops a probe that cannot see the point (the
// far side of a garage wall or a stand's roof), so the light does not leak through thin walls.
import { gpu, texture, uniformBuffer, storageBuffer, sampler, entryBindGroup, computePassPipeline } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON } from './common.js';
import { WGSL_SHADOW_U, WGSL_SHADOW_TAP } from './shadows.js';
import { WGSL_ATMO, WGSL_DOME_UV, WGSL_SKY_RAD } from './atmosphere.js';
import { WGSL_FAR_U, WGSL_TERRAIN_SUN } from './farfield.js';
import { WGSL_LIGHTS_DIFFUSE } from './lights.js';
import { WGSL_RT_COMMON, WGSL_WORLD, rtTraceWgsl } from './rtscene.js';

const N = 32;                   // columns per side of a cascade
const NY = 8;                   // probes per column
const IRR = 8;                  // irradiance map per probe, with its one-texel border (6 x 6 inside)
const DEP = 12;                 // distance map per probe, with its border (10 x 10 inside)
const RAYS = 64;                // rays per probe update
const SPACING = [1.5, 4.5, 13.5];
const MAX_CASCADES = SPACING.length;
const PROBES = N * N * NY;      // per cascade

const WGSL_DDGI_U = /* wgsl */`
struct DdgiU {
  grid: vec4f,                 // x = columns per side, y = probes per column, z = cascades
  upd: vec4f,                  // x = band counter, y = per-cascade replace bitmask (bit c: no history),
                               // z = first venue triangle in rtScene (vec4s), w = staging row stride (maxRows)
  rot0: vec4f, rot1: vec4f, rot2: vec4f,   // xyz = this frame's random rotation; w = rows traced this frame for cascades 0, 1, 2
  cas: array<vec4f, ${MAX_CASCADES}>,      // per cascade: xy = world column index of its first column (x, z), z = spacing (m), w = first atlas row traced
}`;

// A probe's index in ddMeta (cascade c, column x, z, level y), and the atlas uv of direction d in the map of the probe
// whose tile is tile (maps of size texels, border included). Shared by WGSL_DDGI_SAMPLE and WGSL_DDGI_FAST.
const WGSL_DDGI_ADDR = /* wgsl */`
fn ddIndex(c: i32, x: i32, y: i32, z: i32) -> i32 { return ((c * ${N} + z) * ${NY} + y) * ${N} + x; }
fn ddUV(tile: vec2i, d: vec3f, size: f32, dims: vec2f) -> vec2f {
  let o = octEncode(normalize(d)) * 0.5 + 0.5;
  return (vec2f(tile) * size + 1.0 + o * (size - 2.0)) / dims;
}`;

// The probe volume's irradiance at a surface. The including shader declares ddU (DdgiU), ddIrr and ddDep
// (texture_2d_array<f32>: one layer per cascade), ddMeta (storage array<vec4f>: two per probe, first its column's world
// index (xy), the column's base height (z) and w = the updates it has had, 0 before the first; then the probe's
// relocation offset from its grid point (xyz, m)) and the linear clamp sampler lin.
const WGSL_DDGI_SAMPLE = /* wgsl */`
${WGSL_DDGI_ADDR}
// One cascade: rgb = irradiance / pi (the probes' normalised blend), a = how much of the point the cascade answers
// (the trilinear share of probes that have been traced, faded out over the last two columns and above the top level).
fn ddCascadeBiased(c: i32, p: vec3f, n: vec3f, v: vec3f, biasM: f32) -> vec4f {
  let cs = ddU.cas[c];
  let s = cs.z;
  // the shading point moved off the surface, mostly toward the viewer: the self-shadowing bias of Majercik et al. 2019
  let q = p + (n * 0.2 + v * 0.8) * biasM;
  let invS = 1.0 / s;
  let g = q.xz * invS;
  let gl = floor(g);
  let i0 = vec2i(gl); let f = g - gl;
  let lo = vec2i(cs.xy);
  let e = min(g - vec2f(lo), vec2f(lo + vec2i(${N - 1})) - g);
  let edge = sat((min(e.x, e.y) - 0.5) * 0.5);
  if (edge <= 0.0) { return vec4f(0.0); }
  let irrDims = vec2f(textureDimensions(ddIrr)); let depDims = vec2f(textureDimensions(ddDep));
  let invIrrDims = 1.0 / irrDims; let invDepDims = 1.0 / depDims;
  // The irradiance lookup direction n is the same for all eight probes of this cascade: encode it once.
  let on = octEncode(normalize(n)) * 0.5 + 0.5;
  let irrOff = 1.0 + on * ${IRR - 2}.0;
  let depBase = ${1 + (DEP - 2) / 2}.0;
  let depScale = ${(DEP - 2) * 0.5}.0;
  var sum = vec3f(0.0); var wsum = 0.0; var cover = 0.0; var top = 1.0;
  for (var k = 0; k < 4; k++) {
    let o = vec2i(k & 1, k >> 1);
    let col = i0 + o;
    let slot = col & vec2i(${N - 1});
    let colBase = ((c * ${N} + slot.y) * ${NY}) * ${N} + slot.x;
    let m = ddMeta[colBase * 2];
    let colF = vec2f(col);
    if (m.w < 0.5 || m.x != colF.x || m.y != colF.y) { continue; }      // a column not traced yet
    let wxz = max(mix(1.0 - f.x, f.x, f32(o.x)), 0.001) * max(mix(1.0 - f.y, f.y, f32(o.y)), 0.001);
    let ky = (q.y - m.z) * invS;
    top = min(top, sat(f32(${NY}) - ky));
    let k0 = clamp(i32(floor(ky)), 0, ${NY - 2});
    let fy = clamp(ky - f32(k0), 0.0, 1.0);
    let tileIrr = vec2f(f32(slot.x * ${IRR}), f32(slot.y * ${IRR})) + irrOff;
    let tileDep = vec2f(f32(slot.x * ${DEP}), f32(slot.y * ${DEP})) + depBase;
    for (var j = 0; j < 2; j++) {
      let lvl = k0 + j;
      let tri = wxz * max(mix(1.0 - fy, fy, f32(j)), 0.001);
      // (the weights above stay on the grid; where the probe stands, relocated, sets its direction and visibility)
      let pMeta = ddMeta[(colBase + lvl * ${N}) * 2 + 1];
      let pp = vec3f(colF.x * s, m.z + f32(lvl) * s, colF.y * s) + pMeta.xyz;
      let irr = textureSampleLevel(ddIrr, lin, (tileIrr + vec2f(f32(lvl * ${N * IRR}), 0.0)) * invIrrDims, c, 0.0).rgb / max(pMeta.w, 1e-12);
      // smooth backface test: a probe behind the surface counts little
      let tp = pp - p;
      let tn = dot(tp, n) * inverseSqrt(max(dot(tp, tp), 1e-20));
      var w = sq((tn + 1.0) * 0.5) + 0.2;
      // visibility: Chebyshev's bound on the chance that the probe sees the (biased) point, from the mean and mean
      // square of the distances its rays travelled in that direction (variance shadow maps, Donnelly & Lauritzen 2006)
      let dv = q - pp;
      let dl2 = dot(dv, dv);
      let invDl = inverseSqrt(max(dl2, 1e-30));
      let dist = dl2 * invDl;
      let depUV = (tileDep + vec2f(f32(lvl * ${N * DEP}), 0.0) + octEncode(dv * invDl) * depScale) * invDepDims;
      let mom = textureSampleLevel(ddDep, lin, depUV, c, 0.0).rg;
      if (dist > mom.x) {
        let vr = abs(mom.x * mom.x - mom.y);
        let dd = dist - mom.x;
        let ch = vr / (vr + dd * dd);
        w *= max(0.05, ch * ch * ch);
      }
      w = max(w, 1e-6);
      // weights that small are crushed toward zero, so a hidden probe cannot shift the blend (RTXGI's crush threshold)
      if (w < 0.2) { w *= w * w / 0.04; }
      w *= tri;
      // (blended in square-root space, which keeps a dark probe from bleeding as far as a linear blend would:
      // the perceptual encoding of DDGI's irradiance)
      sum += sqrt(max(irr, vec3f(0.0))) * w; wsum += w; cover += tri;
    }
  }
  if (wsum <= 0.0) { return vec4f(0.0); }
  let r = sum / wsum;
  return vec4f(r * r, sat(cover) * edge * top);
}
fn ddCascade(c: i32, p: vec3f, n: vec3f, v: vec3f) -> vec4f {
  return ddCascadeBiased(c, p, n, v, 0.75 * ddU.cas[c].z * 0.3);
}
// All cascades, the finest first: rgb = irradiance / pi times the share answered, a = that share (0..1).
fn ddgiIrradiance(p: vec3f, n: vec3f, v: vec3f) -> vec4f {
  var acc = vec3f(0.0); var left = 1.0;
  for (var c = 0; c < i32(ddU.grid.z); c++) {
    let r = ddCascade(c, p, n, v);
    acc += r.rgb * (r.a * left); left *= 1.0 - r.a;
    if (left < 0.01) { break; }
  }
  return vec4f(acc, 1.0 - left);
}`;

// Fast 1-probe DDGI lookup for off-screen secondary bounces (ssr.js shadeHit): selects the single finest cascade
// containing p and takes 1 nearest-probe ddIrr fetch (no ddDep Chebyshev fetches — ~40x faster than full ddgiIrradiance).
const WGSL_DDGI_FAST = /* wgsl */`
${WGSL_DDGI_ADDR}
fn ddgiBounceAt(p: vec3f, n: vec3f) -> vec4f {
  let nc = i32(ddU.grid.z);
  let irrDims = vec2f(textureDimensions(ddIrr));
  let invIrrDims = 1.0 / irrDims;
  let irrOff = 1.0 + (octEncode(normalize(n)) * 0.5 + 0.5) * ${IRR - 2}.0;
  for (var c = 0; c < nc; c++) {
    let cs = ddU.cas[c];
    let s = cs.z;
    let invS = 1.0 / s;
    let q = p + n * (0.25 * s);
    let g = q.xz * invS;
    let lo = vec2f(cs.xy);
    let e = min(g - lo, lo + vec2f(${N - 1}.0) - g);
    if (min(e.x, e.y) < 0.5) { continue; }
    let col = vec2i(round(g));
    let slot = col & vec2i(${N - 1});
    let m = ddMeta[ddIndex(c, slot.x, 0, slot.y) * 2];
    if (m.w < 0.5 || m.x != f32(col.x) || m.y != f32(col.y)) { continue; }
    let ky = (q.y - m.z) * invS;
    if (ky >= f32(${NY})) { continue; }
    let lvl = clamp(i32(round(ky)), 0, ${NY - 1});
    let tile = vec2i(lvl * ${N} + slot.x, slot.y);
    let pPre = max(ddMeta[ddIndex(c, slot.x, lvl, slot.y) * 2 + 1].w, 1e-12);
    let irr = textureSampleLevel(ddIrr, lin, (vec2f(tile) * ${IRR}.0 + irrOff) * invIrrDims, c, 0.0).rgb / pPre;
    return vec4f(irr, 1.0);
  }
  return vec4f(0.0);
}`;

const UPDATE_CS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_ATMO}
${WGSL_DDGI_U}
${WGSL_SHADOW_U}
${WGSL_FAR_U}
${WGSL_LIGHTS_DIFFUSE}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> ddU: DdgiU;
@group(0) @binding(2) var ddIrr: texture_2d_array<f32>;
@group(0) @binding(3) var ddDep: texture_2d_array<f32>;
@group(0) @binding(4) var<storage, read> ddMeta: array<vec4f>;
@group(0) @binding(5) var lin: sampler;
@group(0) @binding(6) var stIrr: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(7) var stDep: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(8) var<storage, read_write> stMeta: array<vec4f>;
@group(0) @binding(9) var<storage, read> rtScene: array<vec4f>;
@group(0) @binding(10) var signTex: texture_2d<f32>;
@group(0) @binding(11) var heightNear: texture_2d<f32>;
@group(0) @binding(12) var nearInfo: texture_2d<f32>;
@group(0) @binding(13) var forestMask: texture_2d<f32>;
@group(0) @binding(14) var<uniform> ff: FarU;
@group(0) @binding(15) var horizonTex: texture_2d<f32>;
@group(0) @binding(16) var<uniform> shadowU: ShadowU;
@group(0) @binding(17) var shadowTex: texture_depth_2d_array;
@group(0) @binding(18) var shadowCmp: sampler_comparison;
@group(0) @binding(19) var irrSky: texture_cube<f32>;
@group(0) @binding(20) var<uniform> au: AtmoU;
@group(0) @binding(21) var skyTex: texture_2d<f32>;
@group(0) @binding(22) var domeTex: texture_2d<f32>;
@group(0) @binding(23) var rep: sampler;
@group(0) @binding(24) var<uniform> lightU: LightU;
@group(0) @binding(25) var<storage, read> staticLights: array<Light>;
@group(0) @binding(26) var<storage, read> lightCells: array<vec4u>;
@group(0) @binding(27) var pavingTex: texture_2d<f32>;    // share paved, 1 where with slabs (grounds.js)
${WGSL_SHADOW_TAP}
${WGSL_DOME_UV}
${WGSL_SKY_RAD}
${WGSL_TERRAIN_SUN}
${WGSL_RT_COMMON}
${WGSL_WORLD}
${rtTraceWgsl('traceVenue', 'rtScene')}
${rtTraceWgsl('occVenue', 'rtScene', true)}
${WGSL_DDGI_SAMPLE}

// Sun reaching a point: the finest shadow cascade that holds it (trees and cars included), else a shadow ray through
// the venue; the terrain horizon in both cases.
fn sunVis(q: vec3f) -> f32 {
  let ts = terrainSun(q);
  if (view.sunDir.w > 0.5) {
    let st = shadowTap(q, vec3f(1.5, 0.0, 0.0));
    if (st.y > 0.5) { return ts.y * st.x; }
  }
  if (ts.x <= 0.0) { return 0.0; }
  let h = occVenue(q, view.sunDir.xyz, 400.0, 0u, u32(ddU.upd.z));
  return select(ts.x, 0.0, h.tri >= 0);
}
// Radiance leaving a surface the rays met: the sun, the lamps and the probes' own light there (where the volume
// does not answer yet, the sky over an open site and a tenth of the ground's light for what faces down). The lamps:
// the static ones that burn now (lights.js staticLightsDiffuse); the headlamps stay out, they move faster than the
// probes follow.
fn shade(p: vec3f, N: vec3f, alb: vec3f, emis: vec3f, rd: vec3f, up: vec3f, nUp: bool) -> vec3f {
  let L = view.sunDir.xyz;
  let ndl = dot(N, L);
  var sun = vec3f(0.0);
  if (ndl > 0.0 && hasSun(view.sunColor.rgb, view.pad.y)) { sun = view.sunColor.rgb * (ndl * sunVis(p + N * 0.06)); }
  let pr = ddgiIrradiance(p, N, -rd);
  // (up is this workgroup's shared sample of the zenith, also taken for N on the ground)
  var openSky = up;
  if (!nUp) { openSky = textureSampleLevel(irrSky, lin, N, 0.0).rgb; }
  let ind = pr.rgb + openAmbient(openSky, up, N) * (1.0 - pr.a);
  return alb * (sun / PI + ind) + emis + staticLightsDiffuse(p, N, alb);
}
struct ProbeGround { alb: vec3f, n: vec3f }
// The land where a probe's ray meets it. Beyond the barriers the paddocks, aprons and promenades have the tone of
// their paving (terrain.js lays it by the same maps), else the stands and garages on them were lit green from below,
// and a bank faces the light by its own slope. (Not within 6 m of the barrier: there the height map steps down under
// the corridor's mesh.)
fn probeGround(hp: vec3f) -> ProbeGround {
  var g = ProbeGround(groundAlbedo(hp), vec3f(0.0, 1.0, 0.0));
  let uv = nearUV(hp.xz);
  let m = vec2i(textureDimensions(nearInfo)) - 1;
  let i = clamp(vec2i(uv * vec2f(m + 1)), vec2i(0), m);
  let info = textureLoad(nearInfo, i, 0);
  if (info.y <= 0.0) { return g; }
  if (info.y > 6.0) {
    let hl = textureLoad(heightNear, clamp(i - vec2i(1, 0), vec2i(0), m), 0).r;
    let hr = textureLoad(heightNear, clamp(i + vec2i(1, 0), vec2i(0), m), 0).r;
    let hd = textureLoad(heightNear, clamp(i - vec2i(0, 1), vec2i(0), m), 0).r;
    let hu = textureLoad(heightNear, clamp(i + vec2i(0, 1), vec2i(0), m), 0).r;
    g.n = normalize(vec3f(hl - hr, 2.0 * ff.nearSize / f32(m.x + 1), hd - hu));
  }
  let pv = textureSampleLevel(pavingTex, lin, uv, 0.0).rg;
  let apron = smoothstep(1.55, 1.95, info.w);
  let laid = smoothstep(0.35, 0.65, pv.r) * (1.0 - smoothstep(0.028, 0.036, 1.0 - g.n.y));      // (no paving climbs a bank)
  let slabs = smoothstep(0.35, 0.65, pv.g) * (1.0 - apron);
  let tone = mix(vec3f(0.09, 0.088, 0.085), vec3f(0.33, 0.325, 0.31), slabs) * mix(1.0, 0.6, sat(view.misc.w * 1.6));
  g.alb = mix(g.alb, tone, max(apron, laid));
  return g;
}
// set by traceProbe: the distance to the venue triangle the ray met (1e9 when it met none)
var<private> venueT = 1e9;
// What a probe's ray meets: xyz = radiance toward the probe, w = distance (1e9 for the sky).
fn traceProbe(ro: vec3f, rd: vec3f, reach: f32, up: vec3f, h0: f32) -> vec4f {
  var tMax = reach;
  var kind = 0;
  let tg = traceGround(ro, rd, tMax, 1e9, h0);
  if (tg > 0.0) { tMax = tg; kind = 1; }
  let vh = traceVenue(ro, rd, tMax, 0u, u32(ddU.upd.z));
  if (vh.tri >= 0) { tMax = vh.t; kind = 3; }
  venueT = select(1e9, vh.t, vh.tri >= 0);
  var Lr = vec3f(0.0);
  var t = tMax;
  let hp = ro + rd * tMax;
  if (kind == 0) {
    t = 1e9;
    // the sky, or below the horizon the land at large beyond the near map
    if (rd.y > -0.02) { Lr = skyAt(rd); }
    else { Lr = vec3f(0.055, 0.08, 0.03) * (view.sunColor.rgb * max(view.sunDir.y, 0.0) * view.sunDir.w / PI + up); }
  } else if (kind == 1) {
    if (hp.y < ff.lake) { Lr = lakeRad(rd, up); }
    else { let g = probeGround(hp); Lr = shade(hp, g.n, g.alb, vec3f(0.0), rd, up, true); }
  } else {
    // a venue triangle: the average colour and glow of its material (rtscene.js venueMaterial)
    let tb = u32(ddU.upd.z) + u32(vh.tri) * 4u;
    let t0 = rtScene[tb]; let t1 = rtScene[tb + 1u]; let t2 = rtScene[tb + 2u]; let t3 = rtScene[tb + 3u];
    var Nh = normalize(cross(t1.xyz, t2.xyz));
    if (dot(Nh, rd) > 0.0) { Nh = -Nh; }
    let uv = vec2f(t1.w, t2.w) * (1.0 - vh.u - vh.v) + t3.xy * vh.u + t3.zw * vh.v;
    let vm = venueMaterial(bitcast<u32>(t0.w), uv, false);
    // (a probe takes the sheen as spread light: bare zinc has little other, and sends back about half in all. A metal's
    // sheen has the metal's own tint, which venueMaterial keeps in alb, 0.3 for untinted zinc)
    let sheen = select(vec3f(vm.f0), vm.alb * (vm.f0 / 0.3), vm.f0 > 0.3);
    Lr = shade(hp, Nh, vm.alb * (1.0 - vm.f0) + 0.75 * sheen, vm.emis, rd, up, false);
  }
  // the forest on the way, in its own light
  let T = canopyPass(ro, rd, t);
  Lr = Lr * T + canopyRad(up) * (1.0 - T);
  // one ray of 64 that meets a sunlit glint or a sign must not flash the whole probe
  Lr *= min(1.0, 8.0 / max(luma(Lr) * view.sunColor.w, 1e-6));
  return vec4f(finite3(max(Lr, vec3f(0.0))), t);
}
// The frame's rotation alone would give every probe of the band the same rays, and their errors would line up along
// the band as stripes: each probe also turns its set by a rotation of its own (a uniform random rotation from three
// hashes, Shoemake 1992).
fn probeTurn(k: vec3f) -> mat3x3f {
  let h = vec3f(hash21(k.xz + k.y * 7.31), hash21(k.zx * 1.37 + k.y * 3.17 + 11.0), hash21(k.xz * 0.71 - k.y * 5.3 + 29.0));
  let a = sqrt(1.0 - h.x); let b = sqrt(h.x);
  let x = a * sin(TAU * h.y); let y = a * cos(TAU * h.y); let z = b * sin(TAU * h.z); let w = b * cos(TAU * h.z);
  return mat3x3f(
    vec3f(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)),
    vec3f(2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w)),
    vec3f(2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)));
}
fn fibDir(i: f32) -> vec3f {
  let phi = TAU * fract(i * 0.6180339887);
  let ct = 1.0 - (2.0 * i + 1.0) / ${RAYS}.0;
  let st = sqrt(max(0.0, 1.0 - ct * ct));
  return vec3f(cos(phi) * st, sin(phi) * st, ct);
}
// The interior texel a texel of an octahedral map holds (size texels, one of them border on each side): the border
// repeats the interior across each edge, mirrored, so bilinear filtering wraps around the octahedron.
fn borderSrc(t: vec2i, size: i32) -> vec2i {
  let I = size - 2;
  let bx = t.x == 0 || t.x == size - 1; let by = t.y == 0 || t.y == size - 1;
  if (bx && by) { return vec2i(select(1, I, t.x == 0), select(1, I, t.y == 0)); }
  if (by) { return vec2i(size - 1 - t.x, select(I, 1, t.y == 0)); }
  if (bx) { return vec2i(select(I, 1, t.x == 0), size - 1 - t.y); }
  return t;
}

var<workgroup> rays: array<vec4f, ${RAYS}>;
var<workgroup> priorUsed: bool;
var<workgroup> ddPp: vec3f;                      // relocated probe position
var<workgroup> ddOff: vec3f;                     // relocation offset
var<workgroup> ddN: f32;                         // probe's update count before this one
var<workgroup> ddFresh: bool;
var<workgroup> ddPrior: bool;
var<workgroup> ddOldPre: f32;
var<workgroup> ddOld: array<vec4f, 2>;
var<workgroup> ddColBase: vec4f;                 // column index xy, terrain base z
var<workgroup> ddGroundH: f32;                   // terrain height at the relocated probe position
var<workgroup> ddUp: vec3f;                      // zenith irradiance shared by the probe's rays
var<workgroup> ddRot: array<vec4f, 3>;           // this probe's ray-set rotation (columns)
var<workgroup> ddRayD: array<vec2f, ${RAYS}>;     // per ray: clamped distance, distance squared
var<workgroup> dirs: array<vec4f, ${RAYS}>;      // xyz direction, w = distance to the venue along it (1e9: none)
var<workgroup> shIrr: array<vec3f, ${(IRR - 2) * (IRR - 2)}>;
var<workgroup> shDep: array<vec2f, ${(DEP - 2) * (DEP - 2)}>;
// A probe can affect a visible receiver one cell away on each axis plus
// its normal/view bias. Test the unrelocated grid site against the four
// side planes, expanded by that radius. Ignore the far plane.
fn visibleProbe(p: vec3f, s: f32) -> bool {
  let v = p - view.camPos.xyz;
  let xy = abs(vec2f(dot(v, view.camRight.xyz), dot(v, view.camUp.xyz)));
  let tanHalf = view.misc.xy;
  let side = xy - dot(v, view.camFwd.xyz) * tanHalf;
  return all(side <= (2.1 * s) * sqrt(1.0 + tanHalf * tanHalf));
}
var<workgroup> reuseProbe: bool;

// The entire band is copied back together after tracing. Reused tiles must
// carry both borders, both metadata entries and the original pre-exposure.
fn carryProbe(tile: i32, z: i32, c: i32, row: i32, li: u32, old: vec4f, old1: vec4f) {
  let it = vec2i(i32(li) % ${IRR}, i32(li) / ${IRR});
  textureStore(stIrr, vec2i(tile, row) * ${IRR} + it, c, textureLoad(ddIrr, vec2i(tile, z) * ${IRR} + it, c, 0));
  for (var k = i32(li); k < ${DEP * DEP}; k += ${RAYS}) {
    let dt = vec2i(k % ${DEP}, k / ${DEP});
    textureStore(stDep, vec2i(tile, row) * ${DEP} + dt, c, textureLoad(ddDep, vec2i(tile, z) * ${DEP} + dt, c, 0));
  }
  if (li == 0u) {
    let mi = ((c * i32(ddU.upd.w) + row) * ${N * NY} + tile) * 2;
    stMeta[mi] = old;
    stMeta[mi + 1] = old1;
  }
}

// Pack the bands back-to-back in Y. A rectangular dispatch padded to the
// widest band would launch thousands of idle 64-lane groups on High.
@compute @workgroup_size(${RAYS}) fn update(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let n0 = i32(ddU.rot0.w); let n1 = i32(ddU.rot1.w);
  let band = i32(wg.y);
  let c = select(select(0, 1, band >= n0), 2, band >= n0 + n1);
  let rowCnt = select(select(n0, n1, c == 1), i32(ddU.rot2.w), c == 2);
  let row = band - select(select(0, n0, c == 1), n0 + n1, c == 2);
  let tile = i32(wg.x);
  let cs = ddU.cas[c];
  let z = (i32(cs.w) + row) % ${N};
  let s = cs.z;
  // Everything shared by the probe's 64 rays is loaded/computed once by lane 0; workgroupUniformLoad below
  // synchronizes it (and gives the uniform branch for the reused-probe fast path).
  if (li == 0u) {
    let x = tile % ${N}; let y = tile / ${N};
    let lo = vec2i(cs.xy);
    let col = lo + ((vec2i(x, z) - lo) & vec2i(${N - 1}));
    let cxz = vec2f(col) * s;
    let base = max(groundH(cxz), ff.lake) + 0.5;
    let i0 = ddIndex(c, x, y, z) * 2;
    let old0 = ddMeta[i0];
    let old1 = ddMeta[i0 + 1];
    let repl = (u32(ddU.upd.y) & (1u << u32(c))) != 0u;
    let fresh = repl || old0.w < 0.5 || old0.x != f32(col.x) || old0.y != f32(col.y);
    let prior = fresh && !repl && c + 1 < i32(ddU.grid.z);
    let site = vec3f(cxz.x, base + f32(y) * s, cxz.y);
    let off = select(old1.xyz, vec3f(0.0), fresh);
    let pp = site + off;
    // Phase by whole passes over this cascade. A bare frame counter
    // aliases the row stride and would starve the same probes forever.
    let visit = i32(ddU.upd.x) * rowCnt / ${N};
    let refresh = ((x + 3 * y + z + visit) & 3) == 0;
    reuseProbe = !fresh && old0.w >= 4.0 && !refresh && !visibleProbe(site, s);
    ddOld[0] = old0; ddOld[1] = old1;
    ddPp = pp; ddOff = off;
    ddN = select(old0.w, 0.0, fresh);
    ddFresh = fresh; ddPrior = prior;
    ddOldPre = max(old1.w, 1e-12);
    ddColBase = vec4f(vec2f(col), base, 0.0);
    if (!reuseProbe) {
      let priorBias = 0.25 * s;
      priorUsed = prior && ddCascadeBiased(c + 1, pp, vec3f(0.0, 1.0, 0.0), vec3f(0.0, 1.0, 0.0), priorBias).a > 0.5;
      // Once per probe rather than once per ray: zenith sky irradiance and the probe's ray-set rotation.
      ddGroundH = groundHFast(pp.xz);
      ddUp = textureSampleLevel(irrSky, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
      let R0 = mat3x3f(ddU.rot0.xyz, ddU.rot1.xyz, ddU.rot2.xyz) * probeTurn(vec3f(vec2f(col), f32(y + c * ${NY})));
      ddRot[0] = vec4f(R0[0], 0.0); ddRot[1] = vec4f(R0[1], 0.0); ddRot[2] = vec4f(R0[2], 0.0);
    }
  }
  if (workgroupUniformLoad(&reuseProbe)) {
    carryProbe(tile, z, c, row, li, ddOld[0], ddOld[1]);
    return;
  }
  let pp = ddPp;
  let n = ddN;
  let fresh = ddFresh;
  let prior = ddPrior;
  let oldPre = ddOldPre;
  let priorBias = 0.25 * s;
  let R = mat3x3f(ddRot[0].xyz, ddRot[1].xyz, ddRot[2].xyz);
  let dir = R * fibDir(f32(li));
  // (the coarser cascades see farther: their probes stand farther apart, and a ray should reach the next ones)
  let ray = traceProbe(pp, dir, clamp(64.0 * s, 120.0, 700.0), ddUp, ddGroundH);
  rays[li] = ray;
  dirs[li] = vec4f(dir, venueT);
  let rd0 = min(ray.w, 2.0 * s);
  ddRayD[li] = vec2f(rd0, rd0 * rd0);
  workgroupBarrier();
  let pu = priorUsed;
  let pn = select(n, 3.0, prior && pu);
  let hist = min(0.97, pn / (pn + 1.0));   // most history kept per update
  // irradiance / pi: integrate interior texels only (36 of 64), then copy borders from shared memory (-44% work)
  {
    let t = vec2i(i32(li) % ${IRR}, i32(li) / ${IRR});
    if (t.x > 0 && t.x < ${IRR - 1} && t.y > 0 && t.y < ${IRR - 1}) {
      let td = octDecode((vec2f(t - 1) + 0.5) / f32(${IRR - 2}) * 2.0 - 1.0);
      var acc = vec3f(0.0); var wa = 0.0;
      for (var r = 0; r < ${RAYS}; r++) {
        let w = max(dot(td, dirs[r].xyz), 0.0);
        acc += rays[r].rgb * w; wa += w;
      }
      let at = vec2i(tile * ${IRR}, z * ${IRR}) + t;
      let prev = textureLoad(ddIrr, at, c, 0).rgb / oldPre;
      let cur = acc / max(wa, 1e-4);
      var h = select(hist, 0.0, fresh); var pv = prev;
      if (prior) {
        let pc = ddCascadeBiased(c + 1, pp, td, td, priorBias);
        if (pc.a > 0.5) { pv = pc.rgb; h = 0.75; }
      }
      shIrr[(t.y - 1) * ${IRR - 2} + (t.x - 1)] = hdr3(max(mix(cur, pv, h), vec3f(0.0)) * view.preExp.x);
    }
    workgroupBarrier();
    let q = borderSrc(t, ${IRR});
    let val = shIrr[(q.y - 1) * ${IRR - 2} + (q.x - 1)];
    textureStore(stIrr, vec2i(tile * ${IRR}, row * ${IRR}) + t, c, vec4f(val, 1.0));
  }
  // distance moments: integrate interior 10x10 texels only (100 of 144), then copy borders from shared memory (-31% pow(,50))
  let dMax = 2.0 * s;
  for (var k = i32(li); k < ${(DEP - 2) * (DEP - 2)}; k += ${RAYS}) {
    let ix = k % ${DEP - 2}; let iy = k / ${DEP - 2};
    let t = vec2i(ix + 1, iy + 1);
    let td = octDecode((vec2f(f32(ix), f32(iy)) + 0.5) / f32(${DEP - 2}) * 2.0 - 1.0);
    var acc = vec2f(0.0); var wa = 0.0;
    for (var r = 0; r < ${RAYS}; r++) {
      let x = max(dot(td, dirs[r].xyz), 0.0);
      let x2 = x * x; let x4 = x2 * x2; let x8 = x4 * x4; let x16 = x8 * x8;
      let w = (x16 * x16) * x16 * x2;
      acc += ddRayD[r] * w; wa += w;
    }
    let at = vec2i(tile * ${DEP}, z * ${DEP}) + t;
    let prev = textureLoad(ddDep, at, c, 0).rg;
    let fb = select(prev, vec2f(dMax, dMax * dMax), fresh);
    let cur = select(fb, acc / max(wa, 1e-6), wa > 1e-6);
    shDep[k] = mix(cur, prev, select(hist, 0.0, fresh));
  }
  workgroupBarrier();
  for (var k = i32(li); k < ${DEP * DEP}; k += ${RAYS}) {
    let t = vec2i(k % ${DEP}, k / ${DEP});
    let q = borderSrc(t, ${DEP});
    let val = shDep[(q.y - 1) * ${DEP - 2} + (q.x - 1)];
    textureStore(stDep, vec2i(tile * ${DEP}, row * ${DEP}) + t, c, vec4f(val, 0.0, 0.0));
  }
  if (li == 0u) {
    // Probe relocation with smooth hysteresis so probes near walls do not jitter on single-frame ray variance.
    let want = 0.25 * s;
    var dmin = 1e9; var dn = vec3f(0.0); var close = 0;
    for (var r = 0; r < ${RAYS}; r++) {
      let d = dirs[r].w;
      if (d < want) { close++; }
      if (d < dmin) { dmin = d; dn = dirs[r].xyz; }
    }
    let off = ddOff;
    var noff = off;
    if (dmin < want && close * 4 <= ${RAYS}) {
      let goal = clamp(off - dn * (want - dmin), vec3f(-0.45 * s), vec3f(0.45 * s));
      noff = mix(off, goal, select(0.25, 1.0, fresh));
    }
    let cb = ddColBase;
    let mi = ((c * i32(ddU.upd.w) + row) * ${N * NY} + tile) * 2;
    stMeta[mi] = vec4f(cb.xy, cb.z, min(pn + 1.0, 64.0));
    stMeta[mi + 1] = vec4f(noff, max(view.preExp.x, 1e-12));
  }
}`;

// a uniformly random rotation (Shoemake, "Uniform random rotations", Graphics Gems III, 1992) written directly into `out`
function writeRandomRotation(out, o) {
  const u1 = Math.random(), u2 = Math.random() * 2 * Math.PI, u3 = Math.random() * 2 * Math.PI;
  const a = Math.sqrt(1 - u1), b = Math.sqrt(u1);
  const x = a * Math.sin(u2), y = a * Math.cos(u2), z = b * Math.sin(u3), w = b * Math.cos(u3);
  out[o] = 1 - 2 * (y * y + z * z); out[o + 1] = 2 * (x * y - z * w); out[o + 2] = 2 * (x * z + y * w);
  out[o + 4] = 2 * (x * y + z * w); out[o + 5] = 1 - 2 * (x * x + z * z); out[o + 6] = 2 * (y * z - x * w);
  out[o + 8] = 2 * (x * z - y * w); out[o + 9] = 2 * (y * z + x * w); out[o + 10] = 1 - 2 * (x * x + y * y);
}

const TIER_ROWS = { low: [2], medium: [4, 2], high: [8, 4, 2], ultra: [8, 4, 2] };

class DDGI {
  constructor() {
    this.enabled = false; this.cascades = 0; this.maxRows = 0;
    this.rowCounts = [2, 0, 0];
    this.rows = [0, 0, 0];
    this.replace = [0, 0, 0];
    this.band = 0;
    this.group = null; this.tex = null;
    this.data = new Float32Array(32);
  }
  async init() {
    this.pUpdate = await computePassPipeline('ddgi-update', UPDATE_CS, 'update');
    this.ubo = uniformBuffer('ddgi', this.data.byteLength);
  }
  // Per-cascade row budgets (TIER_ROWS).
  setTier(t) {
    const plan = TIER_ROWS[t] || null;
    const on = !!plan;
    const cascades = on ? plan.length : 0;
    const maxRows = on ? plan[0] : 0;
    this.enabled = on;
    for (let c = 0; c < MAX_CASCADES; c++) this.rowCounts[c] = plan && c < plan.length ? plan[c] : 0;
    if (cascades === this.cascades && maxRows === this.maxRows) return false;
    this.cascades = cascades;
    this.maxRows = maxRows;
    if (this.tex) { for (const x of Object.values(this.tex)) x.destroy(); this.tex = null; }
    this.group = null;
    if (on) {
      const U = GPUTextureUsage;
      const atlas = (label, size) => texture(label, 'rgba16float', N * NY * size, N * size, { layers: cascades, usage: U.TEXTURE_BINDING | U.COPY_DST });
      const stage = (label, size) => texture(label, 'rgba16float', N * NY * size, maxRows * size, { layers: cascades, usage: U.STORAGE_BINDING | U.COPY_SRC });
      this.tex = {
        irr: atlas('ddgi-irradiance', IRR), dep: atlas('ddgi-distance', DEP),
        stIrr: stage('ddgi-stage-irradiance', IRR), stDep: stage('ddgi-stage-distance', DEP),
        meta: storageBuffer('ddgi-meta', cascades * PROBES * 32), stMeta: storageBuffer('ddgi-stage-meta', cascades * maxRows * N * NY * 32),
      };
      this.irrView = this.tex.irr.createView({ dimension: '2d-array' });
      this.depView = this.tex.dep.createView({ dimension: '2d-array' });
      this.rows.fill(0); this.replace.fill(0);
    }
    if (this._world) this.bindWorld(this._world);
    return true;
  }
  get ready() { return this.enabled && !!this.tex; }
  // The world the rays are traced through: { viewUbo, rt (RtScene, built), signTex, terrain, farfield, shadows,
  // atmosphere, clouds, lights }; call again whenever one of them re-creates a resource.
  bindWorld(res) {
    this._world = res;
    const T = this.tex, L = res.lights, A = res.atmosphere;
    if (!T || !res.rt || !res.rt.scene || !res.signTex || !L.cellBuf) { this.group = null; return; }
    this.triBase = res.rt.triBase;
    this.group = entryBindGroup(this.pUpdate, UPDATE_CS, 'update', [
      res.viewUbo, this.ubo, this.irrView, this.depView, T.meta, sampler('linear'), T.stIrr.createView({ dimension: '2d-array' }),
      T.stDep.createView({ dimension: '2d-array' }), T.stMeta, res.rt.scene, res.signTex, res.terrain.heightNear, res.terrain.nearInfo,
      res.terrain.forest, res.farfield.ubo, res.farfield.horizonView, res.shadows.ubo, res.shadows.arrayView, sampler('shadow'),
      A.irrSkyView, A.ubo, A.skyTex, res.clouds.domeView, sampler('linearRepeat'), L.ubo, L.staticBuf, L.cellBuf,
      res.terrain.paving,
    ], 'ddgi-update');
  }
  // A new world: every probe is forgotten.
  reset(enc) { if (this.tex) enc.clearBuffer(this.tex.meta); }
  // The light changed at a stroke (sun for moon, a jump in the time of day): for one full pass over each cascade every
  // probe takes its new rays without history.
  replaceAll() {
    for (let c = 0; c < this.cascades; c++) this.replace[c] = this.rowCounts[c] > 0 ? Math.ceil(N / this.rowCounts[c]) : 0;
  }
  // Per frame, after the shadow cascades: centre the cascades on the camera and trace this frame's bands of probes.
  // A sun that moved more than about a degree since last frame replaces every probe.
  update(enc, camPos, sunDir) {
    const S0 = this._sun ||= [...sunDir];
    if (S0[0] * sunDir[0] + S0[1] * sunDir[1] + S0[2] * sunDir[2] < 0.99985) this.replaceAll();
    S0[0] = sunDir[0]; S0[1] = sunDir[1]; S0[2] = sunDir[2];
    if (!this.ready || !this.group) return;
    const u = this.data, C = this.cascades;
    let repMask = 0;
    for (let c = 0; c < C; c++) if (this.replace[c] > 0) repMask |= (1 << c);
    u[0] = N; u[1] = NY; u[2] = C;
    u[4] = this.band;
    this.band = (this.band + 1) % (4 * N);
    u[5] = repMask; u[6] = this.triBase; u[7] = this.maxRows;
    writeRandomRotation(u, 8);
    u[11] = this.rowCounts[0]; u[15] = this.rowCounts[1]; u[19] = this.rowCounts[2];
    for (let c = 0; c < C; c++) {
      const s = SPACING[c], o = 20 + c * 4;
      u[o] = Math.round(camPos[0] / s) - N / 2;
      u[o + 1] = Math.round(camPos[2] / s) - N / 2;
      u[o + 2] = s;
      u[o + 3] = this.rows[c];
    }
    gpu.device.queue.writeBuffer(this.ubo, 0, u);
    const T = this.tex;
    const pass = enc.beginComputePass({ label: 'ddgi' });
    pass.setPipeline(this.pUpdate); pass.setBindGroup(0, this.group);
    pass.dispatchWorkgroups(N * NY, this.rowCounts[0] + this.rowCounts[1] + this.rowCounts[2]);
    pass.end();
    const stride = this.maxRows * N * NY * 32;
    for (let c = 0; c < C; c++) {
      const r0 = this.rows[c], rc = this.rowCounts[c];
      if (rc <= 0) continue;
      enc.copyTextureToTexture({ texture: T.stIrr, origin: [0, 0, c] }, { texture: T.irr, origin: [0, r0 * IRR, c] }, [N * NY * IRR, rc * IRR, 1]);
      enc.copyTextureToTexture({ texture: T.stDep, origin: [0, 0, c] }, { texture: T.dep, origin: [0, r0 * DEP, c] }, [N * NY * DEP, rc * DEP, 1]);
      enc.copyBufferToBuffer(T.stMeta, c * stride, T.meta, (c * PROBES + r0 * N * NY) * 32, rc * N * NY * 32);
      this.rows[c] = (r0 + rc) % N;
      if (this.replace[c] > 0) this.replace[c]--;
    }
  }
}

export { DDGI, WGSL_DDGI_U, WGSL_DDGI_SAMPLE, WGSL_DDGI_FAST };
