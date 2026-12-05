// Diffuse light from a probe volume around the camera (High and Medium): sky, its occlusion by the venue and the
// light bounced off the venue and the ground, as Dynamic Diffuse Global Illumination builds it (Majercik, Guertin,
// Nowrouzezahrai & McGuire, "Dynamic Diffuse Global Illumination with Ray-Traced Irradiance Fields", JCGT 2019; and
// the clipmap of "Scaling Probe-Based Real-Time Dynamic Global Illumination for Production", Majercik, Marrs, Spjut &
// McGuire, JCGT 2021).
//
// Probes stand on a grid of columns that follows the camera: three nested cascades on High, two on Medium, each 32 x 32
// columns of 8 probes, 1.5, 4.5 and 13.5 m apart (the finest reaches 24 m around the camera, the coarsest 216 m). A
// column's probes follow the land: the lowest stands half a metre above the ground (or the lake), the rest one spacing
// above each other, so no probe is buried in the hillside and the few levels are spent where the venue stands. The
// grid scrolls with the camera in whole columns; a column that wraps around to the leading edge is new and is not
// used until it has been traced (Majercik et al. 2021, infinite scrolling).
// Each probe keeps, in octahedral maps, the irradiance / pi it receives from every direction (6 x 6 texels) and the
// mean and mean square of the distance to the nearest surface in every direction (10 x 10). Each frame a band of the
// grid (an eighth on Medium, a quarter on High) shoots 64 rays per probe through the venue's bounding-volume hierarchy and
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
import { WGSL_VIEW, WGSL_COMMON, WGSL_BRDF } from './common.js';
import { WGSL_SHADOW_U, WGSL_SHADOW_TAP } from './shadows.js';
import { WGSL_ATMO, WGSL_DOME_UV, WGSL_SKY_RAD } from './atmosphere.js';
import { WGSL_FAR_U, WGSL_TERRAIN_SUN } from './farfield.js';
import { WGSL_LIGHTS_CORE, LIGHTS_PER_CELL } from './lights.js';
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
  grid: vec4f,                 // x = columns per side, y = probes per column, z = cascades, w = most history kept per update
  upd: vec4f,                  // x = first atlas row traced this frame, y = 1: no history (the light changed at a stroke),
                               // z = first venue triangle in rtScene (vec4s), w = rows traced per frame
  rot0: vec4f, rot1: vec4f, rot2: vec4f,   // this frame's random rotation of the ray set
  cas: array<vec4f, ${MAX_CASCADES}>,      // per cascade: xy = world column index of its first column (x, z), z = spacing (m)
}`;

// The probe volume's irradiance at a surface. The including shader declares ddU (DdgiU), ddIrr and ddDep
// (texture_2d_array<f32>: one layer per cascade), ddMeta (storage array<vec4f>: two per probe, first its column's world
// index (xy), the column's base height (z) and w = the updates it has had, 0 before the first; then the probe's
// relocation offset from its grid point (xyz, m)) and the linear clamp sampler lin.
const WGSL_DDGI_SAMPLE = /* wgsl */`
fn ddIndex(c: i32, x: i32, y: i32, z: i32) -> i32 { return ((c * ${N} + z) * ${NY} + y) * ${N} + x; }
// atlas uv of direction d in the map of the probe whose tile is tile (maps of size texels, border included)
fn ddUV(tile: vec2i, d: vec3f, size: f32, dims: vec2f) -> vec2f {
  let o = octEncode(normalize(d)) * 0.5 + 0.5;
  return (vec2f(tile) * size + 1.0 + o * (size - 2.0)) / dims;
}
// One cascade: rgb = irradiance / pi (the probes' normalised blend), a = how much of the point the cascade answers
// (the trilinear share of probes that have been traced, faded out over the last two columns and above the top level).
fn ddCascade(c: i32, p: vec3f, n: vec3f, v: vec3f) -> vec4f {
  let cs = ddU.cas[c];
  let s = cs.z;
  // the shading point moved off the surface, mostly toward the viewer, by about a quarter spacing: the
  // self-shadowing bias of Majercik et al. 2019, so a surface's own probes do not see it as occluded
  let q = p + (n * 0.2 + v * 0.8) * (0.75 * s * 0.3);
  let g = q.xz / s;
  let i0 = vec2i(floor(g)); let f = g - floor(g);
  let lo = vec2i(cs.xy);
  let e = min(g - vec2f(lo), vec2f(lo + vec2i(${N - 1})) - g);
  let edge = sat((min(e.x, e.y) - 0.5) * 0.5);
  if (edge <= 0.0) { return vec4f(0.0); }
  let irrDims = vec2f(textureDimensions(ddIrr)); let depDims = vec2f(textureDimensions(ddDep));
  var sum = vec3f(0.0); var wsum = 0.0; var cover = 0.0; var top = 1.0;
  for (var k = 0; k < 4; k++) {
    let o = vec2i(k & 1, k >> 1);
    let col = i0 + o;
    let slot = ((col % vec2i(${N})) + vec2i(${N})) % vec2i(${N});
    let m = ddMeta[ddIndex(c, slot.x, 0, slot.y) * 2];
    if (m.w < 0.5 || m.x != f32(col.x) || m.y != f32(col.y)) { continue; }      // a column not traced yet
    let wxz = max(mix(1.0 - f.x, f.x, f32(o.x)), 0.001) * max(mix(1.0 - f.y, f.y, f32(o.y)), 0.001);
    let ky = (q.y - m.z) / s;
    top = min(top, sat(f32(${NY}) - ky));
    let k0 = clamp(i32(floor(ky)), 0, ${NY - 2});
    let fy = clamp(ky - f32(k0), 0.0, 1.0);
    for (var j = 0; j < 2; j++) {
      let lvl = k0 + j;
      let tri = wxz * max(mix(1.0 - fy, fy, f32(j)), 0.001);
      let tile = vec2i(lvl * ${N} + slot.x, slot.y);
      // (the weights above stay on the grid; where the probe stands, relocated, sets its direction and visibility)
      let pp = vec3f(f32(col.x) * s, m.z + f32(lvl) * s, f32(col.y) * s) + ddMeta[ddIndex(c, slot.x, lvl, slot.y) * 2 + 1].xyz;
      let irr = textureSampleLevel(ddIrr, lin, ddUV(tile, n, ${IRR}.0, irrDims), c, 0.0);
      // smooth backface test: a probe behind the surface counts little
      let toP = normalize(pp - p);
      var w = sq((dot(toP, n) + 1.0) * 0.5) + 0.2;
      // visibility: Chebyshev's bound on the chance that the probe sees the (biased) point, from the mean and mean
      // square of the distances its rays travelled in that direction (variance shadow maps, Donnelly & Lauritzen 2006)
      let dv = q - pp;
      let dist = length(dv);
      let mom = textureSampleLevel(ddDep, lin, ddUV(tile, dv, ${DEP}.0, depDims), c, 0.0).rg;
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
      sum += sqrt(max(irr.rgb, vec3f(0.0))) * w; wsum += w; cover += tri;
    }
  }
  if (wsum <= 0.0) { return vec4f(0.0); }
  let r = sum / wsum;
  return vec4f(r * r, sat(cover) * edge * top);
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

const UPDATE_CS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_ATMO}
${WGSL_BRDF}
${WGSL_DDGI_U}
${WGSL_SHADOW_U}
${WGSL_FAR_U}
${WGSL_LIGHTS_CORE}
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
${WGSL_SHADOW_TAP}
${WGSL_DOME_UV}
${WGSL_SKY_RAD}
${WGSL_TERRAIN_SUN}
${WGSL_RT_COMMON}
${WGSL_WORLD}
${rtTraceWgsl('traceVenue', 'rtScene', 'rtScene', true)}
${rtTraceWgsl('occVenue', 'rtScene', 'rtScene', true, true)}
${WGSL_DDGI_SAMPLE}

// The static lamps that burn now (the floodlights by their dimmer, the garages' work lights all day), as the lighting
// pass's lamp loop takes them (lights.js); the headlamps stay out: they move faster than the probes follow.
fn staticLamps(p: vec3f, N: vec3f, Vv: vec3f, alb: vec3f) -> vec3f {
  var sum = vec3f(0.0);
  let level = lightU.head2.y;
  if (level <= 0.0 && lightU.head2.z < 0.5) { return sum; }
  let dim = i32(lightU.head.w);
  let c = vec2i(floor((p.xz - lightU.head.xy) / lightU.head.z));
  if (c.x < 0 || c.y < 0 || c.x >= dim || c.y >= dim) { return sum; }
  let ci = u32(c.y * dim + c.x) * ${LIGHTS_PER_CELL / 8}u;
  let nv = max(dot(N, Vv), 0.05);
  for (var k = 0u; k < ${LIGHTS_PER_CELL}u; k++) {
    let id = (lightCells[ci + (k >> 3u)][(k >> 1u) & 3u] >> ((k & 1u) * 16u)) & 0xffffu;
    if (id == 0xffffu) { break; }
    let lv = select(level, 1.0, staticLights[id].pos.w < 0.0);
    if (lv <= 0.0) { break; }
    sum += evalLight(staticLights[id], p, N, Vv, alb, vec3f(0.04), 0.7, nv, 0.0) * lv;
  }
  return sum;
}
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
// does not answer yet, the sky over an open site and a tenth of the ground's light for what faces down).
fn shade(p: vec3f, N: vec3f, alb: vec3f, emis: vec3f, rd: vec3f) -> vec3f {
  let L = view.sunDir.xyz;
  let ndl = dot(N, L);
  var sun = vec3f(0.0);
  if (ndl > 0.0 && view.sunColor.r + view.sunColor.g + view.sunColor.b > 1.0) { sun = view.sunColor.rgb * (ndl * sunVis(p + N * 0.06)); }
  let pr = ddgiIrradiance(p, N, -rd);
  let skyUp = textureSampleLevel(irrSky, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
  let open = textureSampleLevel(irrSky, lin, N, 0.0).rgb * 0.85 + vec3f(0.1) * (view.sunColor.rgb * max(L.y, 0.0) / PI + skyUp) * sat(0.5 - 0.5 * N.y);
  let ind = pr.rgb + open * (1.0 - pr.a);
  return alb * (sun / PI + ind) + emis + staticLamps(p, N, -rd, alb);
}
// set by traceProbe: the distance to the venue triangle the ray met (1e9 when it met none)
var<private> venueT = 1e9;
// What a probe's ray meets: xyz = radiance toward the probe, w = distance (1e9 for the sky).
fn traceProbe(ro: vec3f, rd: vec3f, reach: f32) -> vec4f {
  var tMax = reach;
  var kind = 0;
  let tg = traceGround(ro, rd, tMax);
  if (tg > 0.0) { tMax = tg; kind = 1; }
  let vh = traceVenue(ro, rd, tMax, 0u, u32(ddU.upd.z));
  if (vh.tri >= 0) { tMax = vh.t; kind = 3; }
  venueT = select(1e9, vh.t, vh.tri >= 0);
  let up = textureSampleLevel(irrSky, lin, vec3f(0.0, 1.0, 0.0), 0.0).rgb;
  var Lr = vec3f(0.0);
  var t = tMax;
  let hp = ro + rd * tMax;
  if (kind == 0) {
    t = 1e9;
    // the sky, or below the horizon the land at large beyond the near map
    if (rd.y > -0.02) { Lr = skyAt(rd); }
    else { Lr = vec3f(0.055, 0.08, 0.03) * (view.sunColor.rgb * max(view.sunDir.y, 0.0) * view.sunDir.w / PI + up); }
  } else if (kind == 1) {
    if (hp.y < ff.lake) {
      let F = 0.02 + 0.98 * pow(1.0 - max(-rd.y, 0.0), 5.0);
      Lr = mix(vec3f(0.012, 0.035, 0.04) * up, skyAt(vec3f(rd.x, -rd.y, rd.z)), F);
    } else {
      Lr = shade(hp, vec3f(0.0, 1.0, 0.0), groundAlbedo(hp), vec3f(0.0), rd);
    }
  } else {
    // a venue triangle: the average colour and glow of its material (rtscene.js venueMaterial)
    let tb = u32(ddU.upd.z) + u32(vh.tri) * 4u;
    let t0 = rtScene[tb]; let t1 = rtScene[tb + 1u]; let t2 = rtScene[tb + 2u]; let t3 = rtScene[tb + 3u];
    var Nh = normalize(cross(t1.xyz, t2.xyz));
    if (dot(Nh, rd) > 0.0) { Nh = -Nh; }
    let uv = vec2f(t1.w, t2.w) * (1.0 - vh.u - vh.v) + t3.xy * vh.u + t3.zw * vh.v;
    let vm = venueMaterial(bitcast<u32>(t0.w), uv, false);
    Lr = shade(hp, Nh, vm.alb, vm.emis, rd);
  }
  // the forest on the way: the needles' own light, from the sky and a share of the sun in the crowns' outer layer
  let T = canopyPass(ro, rd, t);
  let canopyRad = vec3f(0.05, 0.085, 0.032) * (up + view.sunColor.rgb * (max(view.sunDir.y, 0.0) * view.sunDir.w * 0.3 / PI));
  Lr = Lr * T + canopyRad * (1.0 - T);
  // one ray of 64 that meets a sunlit glint or a sign must not flash the whole probe
  Lr *= min(1.0, 8.0 / max(luma(Lr) * view.sunColor.w, 1e-6));
  return vec4f(finite3(min(Lr, vec3f(6.0e4))), t);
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
fn texelDir(t: vec2i, size: i32) -> vec3f {
  let q = borderSrc(t, size);
  return octDecode((vec2f(q - 1) + 0.5) / f32(size - 2) * 2.0 - 1.0);
}

var<workgroup> rays: array<vec4f, ${RAYS}>;
var<workgroup> priorUsed: bool;
var<workgroup> dirs: array<vec4f, ${RAYS}>;      // xyz direction, w = distance to the venue along it (1e9: none)
// One workgroup per probe: x = the probe's tile in its band (level * N + column), y = row of the band, z = cascade.
@compute @workgroup_size(${RAYS}) fn update(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let c = i32(wg.z);
  let tile = i32(wg.x);
  let x = tile % ${N}; let y = tile / ${N};
  let z = i32(ddU.upd.x) + i32(wg.y);
  let cs = ddU.cas[c];
  let s = cs.z;
  let lo = vec2i(cs.xy);
  let col = lo + ((vec2i(x, z) - lo) % vec2i(${N}) + vec2i(${N})) % vec2i(${N});
  let cxz = vec2f(col) * s;
  let base = max(groundH(cxz), ff.lake) + 0.5;
  let old = ddMeta[ddIndex(c, x, y, z) * 2];
  // A probe's maps are the running mean of its updates until they hold about 32 (then an exponential average that
  // keeps 97%, so the light can change): a new probe's first 64 rays do not linger as blotches, as they would under a
  // fixed history. A probe that has just entered the cascade starts from the coarser cascade's light where that one
  // reaches, as one more update's worth (the camera meets the new probes at the leading edge within a few updates).
  // That prior is the coarser probes' converged light, far less noisy than one update of 64 rays: it counts as
  // three updates (a Bayesian prior of that weight), so the new probe starts from it and its own rays take over as
  // they accumulate, and a column scrolled in at speed does not mottle the road with its first rays.
  let fresh = ddU.upd.y > 0.5 || old.w < 0.5 || old.x != f32(col.x) || old.y != f32(col.y);
  let prior = fresh && ddU.upd.y < 0.5 && c + 1 < i32(ddU.grid.z);
  let off = select(ddMeta[ddIndex(c, x, y, z) * 2 + 1].xyz, vec3f(0.0), fresh);
  let pp = vec3f(cxz.x, base + f32(y) * s, cxz.y) + off;
  let n = select(old.w, 0.0, fresh);
  if (prior && li == 0u) { priorUsed = ddCascade(c + 1, pp, vec3f(0.0, 1.0, 0.0), vec3f(0.0, 1.0, 0.0)).a > 0.5; }
  let R = mat3x3f(ddU.rot0.xyz, ddU.rot1.xyz, ddU.rot2.xyz) * probeTurn(vec3f(vec2f(col), f32(y + c * ${NY})));
  let dir = R * fibDir(f32(li));
  // (the coarser cascades see farther: their probes stand farther apart, and a ray should reach the next ones)
  rays[li] = traceProbe(pp, dir, clamp(64.0 * s, 120.0, 700.0));
  dirs[li] = vec4f(dir, venueT);
  workgroupBarrier();
  let pu = workgroupUniformLoad(&priorUsed);
  let pn = select(n, 3.0, prior && pu);
  let hist = min(ddU.grid.w, pn / (pn + 1.0));
  // irradiance / pi: the cosine-weighted mean of the rays' radiance around each texel's direction
  {
    let t = vec2i(i32(li) % ${IRR}, i32(li) / ${IRR});
    let td = texelDir(t, ${IRR});
    var acc = vec3f(0.0); var wa = 0.0;
    for (var r = 0; r < ${RAYS}; r++) {
      let w = max(dot(td, dirs[r].xyz), 0.0);
      acc += rays[r].rgb * w; wa += w;
    }
    let at = vec2i(tile * ${IRR}, z * ${IRR}) + t;
    let prev = textureLoad(ddIrr, at, c, 0).rgb;
    var cur = acc / max(wa, 1e-4);
    var h = select(hist, 0.0, fresh); var pv = prev;
    if (prior) {
      let pc = ddCascade(c + 1, pp, td, td);
      if (pc.a > 0.5) { pv = pc.rgb; h = 0.75; }
    }
    textureStore(stIrr, vec2i(tile * ${IRR}, i32(wg.y) * ${IRR}) + t, c, vec4f(mix(cur, pv, h), 1.0));
  }
  // distance moments: a sharp power-cosine lobe (DDGI's exponent of 50), distances capped at two spacings (the
  // farthest a shaded point can be from the probes around it)
  let dMax = 2.0 * s;
  for (var k = i32(li); k < ${DEP * DEP}; k += ${RAYS}) {
    let t = vec2i(k % ${DEP}, k / ${DEP});
    let td = texelDir(t, ${DEP});
    var acc = vec2f(0.0); var wa = 0.0;
    for (var r = 0; r < ${RAYS}; r++) {
      let w = pow(max(dot(td, dirs[r].xyz), 0.0), 50.0);
      let d = min(rays[r].w, dMax);
      acc += vec2f(d, d * d) * w; wa += w;
    }
    let at = vec2i(tile * ${DEP}, z * ${DEP}) + t;
    let prev = textureLoad(ddDep, at, c, 0).rg;
    let cur = select(prev, acc / max(wa, 1e-6), wa > 1e-6);
    // (the distances have no prior: a fresh probe takes its own)
    textureStore(stDep, vec2i(tile * ${DEP}, i32(wg.y) * ${DEP}) + t, c, vec4f(mix(cur, prev, select(hist, 0.0, fresh)), 0.0, 0.0));
  }
  if (li == 0u) {
    // Probe relocation (Majercik, Marrs, Spjut & McGuire, "Scaling Probe-Based Real-Time Dynamic Global Illumination
    // for Production", JCGT 2021): a probe within a quarter spacing of a surface of the venue (a stand's thin roof, a
    // wall) sees it as a wall across half its sphere, and its distance moments cannot tell the two sides of the plate
    // apart at the shading points around it, which shows as a wave along the plate's edge. Such a probe steps away
    // from the nearest surface its rays met, by what it lacks of that distance, staying within its cell (0.45 spacing
    // per axis). The venue's triangles carry no reliable facing (drawn double-sided), so the backface count that tells
    // a probe buried in a solid is not used; a probe ringed by close surfaces (more than a quarter of its rays) stays
    // put rather than wander. Its maps then follow it over the next updates.
    let want = 0.25 * s;
    var dmin = 1e9; var dn = vec3f(0.0); var close = 0;
    for (var r = 0; r < ${RAYS}; r++) {
      let d = dirs[r].w;
      if (d < want) { close++; }
      if (d < dmin) { dmin = d; dn = dirs[r].xyz; }
    }
    var noff = off;
    if (dmin < want && close * 4 <= ${RAYS}) { noff = clamp(off - dn * (want - dmin), vec3f(-0.45 * s), vec3f(0.45 * s)); }
    let mi = ((c * i32(ddU.upd.w) + i32(wg.y)) * ${N * NY} + tile) * 2;
    stMeta[mi] = vec4f(vec2f(col), base, min(pn + 1.0, 64.0));
    stMeta[mi + 1] = vec4f(noff, 0.0);
  }
}`;

// a uniformly random rotation (Shoemake, "Uniform random rotations", Graphics Gems III, 1992): three vec4s, the last
// component unused
function randomRotation() {
  const u1 = Math.random(), u2 = Math.random() * 2 * Math.PI, u3 = Math.random() * 2 * Math.PI;
  const a = Math.sqrt(1 - u1), b = Math.sqrt(u1);
  const x = a * Math.sin(u2), y = a * Math.cos(u2), z = b * Math.sin(u3), w = b * Math.cos(u3);
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0,
    2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0,
    2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0,
  ];
}

class DDGI {
  constructor() {
    this.enabled = false; this.cascades = 0; this.rows = 1;
    // Most history kept per update: 0.97, the hysteresis of Majercik et al. 2019 (and RTXGI's default). At 0.93 each
    // update of 64 rays moved a probe by 7% of its own noise, every probe of a band in the same frame, so the light
    // under a stand's roof stepped as the band swept the grid: the crawl under the soffits. 0.97 leaves the steps 43%
    // as large and the noise that persists 65% (its variance goes as (1 - h) / (1 + h)). A probe is updated every 4
    // (High), 8 (Medium) or 16 (Low) frames, so it remembers about 130, 270 or 530 frames; a change of the light at a
    // stroke (sun for moon, a jump in the time of day) replaces the history outright (replaceAll), and a new probe
    // averages its first updates evenly (the running mean of the update shader) whatever this is.
    this.hysteresis = 0.97;
    this.row = 0; this.replace = 0; this.group = null; this.tex = null;
    this.data = new Float32Array(32);
  }
  async init() {
    this.pUpdate = await computePassPipeline('ddgi-update', UPDATE_CS, 'update');
    this.ubo = uniformBuffer('ddgi', this.data.byteLength);
  }
  // Medium: two cascades, four rows of each traced per frame; High and Ultra: three cascades, eight rows. On Ultra the
  // probes are not the diffuse light itself but its fallback: where the traced light's history is short (moving
  // objects, disocclusion, speed) the GI resolve leans on them, as Lumen's screen probes fall back on the radiance
  // cache (Wright, SIGGRAPH 2022) and GI-1.0 on its world cache (Boisse et al. 2022). 0.4-0.66 ms at 4K.
  // True when the textures were made anew (whatever samples them must re-bind).
  // Low: the finest cascade alone, two rows a frame (the whole grid every 16 frames): without it Low lit a garage's
  // inside with the open sky times the meshes' baked occlusion, which knows nothing of the walls and roof around it;
  // the probes' visibility does (and keeps the light from leaking through them), for a few hundredths of a millisecond.
  setTier(t) {
    const on = t === 'medium' || t === 'high' || t === 'low' || t === 'ultra';
    const big = t === 'high' || t === 'ultra';
    const cascades = on ? (big ? 3 : t === 'medium' ? 2 : 1) : 0;
    this.rows = big ? 8 : t === 'medium' ? 4 : 2;
    this.enabled = on;
    if (cascades === this.cascades) return false;
    this.cascades = cascades;
    if (this.tex) { for (const x of Object.values(this.tex)) x.destroy(); this.tex = null; }
    this.group = null;
    if (on) {
      const U = GPUTextureUsage;
      const atlas = (label, size) => texture(label, 'rgba16float', N * NY * size, N * size, { layers: cascades, usage: U.TEXTURE_BINDING | U.COPY_DST });
      const stage = (label, size) => texture(label, 'rgba16float', N * NY * size, this.rows * size, { layers: cascades, usage: U.STORAGE_BINDING | U.COPY_SRC });
      this.tex = {
        irr: atlas('ddgi-irradiance', IRR), dep: atlas('ddgi-distance', DEP),
        stIrr: stage('ddgi-stage-irradiance', IRR), stDep: stage('ddgi-stage-distance', DEP),
        meta: storageBuffer('ddgi-meta', cascades * PROBES * 32), stMeta: storageBuffer('ddgi-stage-meta', MAX_CASCADES * this.rows * N * NY * 32),
      };
      this.irrView = this.tex.irr.createView({ dimension: '2d-array' });
      this.depView = this.tex.dep.createView({ dimension: '2d-array' });
      this.row = 0; this.replace = 0;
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
    ], 'ddgi-update');
  }
  // A new world: every probe is forgotten.
  reset(enc) { if (this.tex) enc.clearBuffer(this.tex.meta); }
  // The light changed at a stroke (sun for moon, a jump in the time of day): for one full pass over the grid every
  // probe takes its new rays without history.
  replaceAll() { this.replace = N / this.rows; }
  // Per frame, after the shadow cascades: centre the cascades on the camera and trace this frame's band of probes.
  update(enc, camPos) {
    if (!this.ready || !this.group) return;
    const u = this.data;
    u.set([N, NY, this.cascades, this.hysteresis, this.row, this.replace > 0 ? 1 : 0, this.triBase, this.rows], 0);
    u.set(randomRotation(), 8);
    for (let c = 0; c < this.cascades; c++) {
      const s = SPACING[c];
      u[20 + c * 4] = Math.round(camPos[0] / s) - N / 2; u[21 + c * 4] = Math.round(camPos[2] / s) - N / 2; u[22 + c * 4] = s;
    }
    gpu.device.queue.writeBuffer(this.ubo, 0, u);
    const T = this.tex, C = this.cascades;
    const pass = enc.beginComputePass({ label: 'ddgi' });
    pass.setPipeline(this.pUpdate); pass.setBindGroup(0, this.group);
    pass.dispatchWorkgroups(N * NY, this.rows, C);
    pass.end();
    for (const [st, at, size] of [[T.stIrr, T.irr, IRR], [T.stDep, T.dep, DEP]]) {
      enc.copyTextureToTexture({ texture: st }, { texture: at, origin: [0, this.row * size, 0] }, [N * NY * size, this.rows * size, C]);
    }
    const band = this.rows * N * NY * 32;          // (two vec4f per probe: its column, its relocation)
    for (let c = 0; c < C; c++) enc.copyBufferToBuffer(T.stMeta, c * band, T.meta, (c * PROBES + this.row * N * NY) * 32, band);
    this.row = (this.row + this.rows) % N;
    if (this.replace > 0) this.replace--;
  }
}

export { DDGI, WGSL_DDGI_U, WGSL_DDGI_SAMPLE };
