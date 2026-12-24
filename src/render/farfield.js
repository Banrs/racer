// Far-field terrain services for lighting: a filtered height pyramid, the sun-horizon map (terrain shadows at
// kilometre scale — the valley falls into shade while the peaks stay lit) and ray marching against the terrain
// (lake reflections).
import { gpu, texture, uniformBuffer, fullscreenPipeline, bindGroup, drawFullscreen, sampler } from '../gpu/device.js';
import { TERRAIN } from '../world/terrain/terraingen.js';
import { smoothstep } from '../core/math.js';

const HORIZON_RES = 768;

// The including shader declares: ff (FarU), farPyr, farNormal, horizonTex (and forestMask when withForest=true), plus a
// linear clamp sampler named `lin`; PI and sat() come from the common chunk.
const WGSL_FAR_U = /* wgsl */`
struct FarU {
  origin: vec2f, size: f32, sunTan: f32,        // far map origin (world xz) and extent (m); tan of the sun's elevation
  sunXZ: vec2f, nearSize: f32, lake: f32,       // sun azimuth on the ground plane; near map extent; lake level
  nearOrigin: vec2f, time: f32, invSize: f32,   // invSize = 1 / size (avoids a division in hot lookups)
}`;
const WGSL_TERRAIN_SUN = /* wgsl */`
// Sun visibility past the terrain. x: any occluder (for points beyond the shadow cascades);
// y: occluders farther than ~550 m only (the cascades cover the rest).
fn terrainSun(p: vec3f) -> vec2f {
  let hz = textureSampleLevel(horizonTex, lin, (p.xz - ff.origin) * ff.invSize, 0.0);
  let above = clamp(p.y - hz.a, -10.0, 400.0);
  let w = 0.011;
  return vec2f(smoothstep(-w, w, ff.sunTan - hz.r), smoothstep(-w, w, ff.sunTan - (hz.g - above / max(hz.b, 500.0))));
}`;
const wgslFarTrace = (withForest = true) => /* wgsl */`
// March a ray against the far terrain, with the forest canopy near the circuit. Returns the hit distance or -1. A rising
// ray above yMax, a bound on the land's height, cannot meet it. The forest mask adds at most 17 m to the far surface:
// while the ray clears the far height by more than that, no canopy tap can turn the sample into a hit, so the tap is
// only fetched if the next step hits and needs the previous sample's penetration.
fn traceFar(ro: vec3f, rd: vec3f, t0: f32, steps: i32, yMax: f32) -> f32 {
  let uv0 = (ro.xz - ff.origin) * ff.invSize;
  let duv = rd.xz * ff.invSize;
${withForest ? `  let uvN0 = (ro.xz - ff.nearOrigin) / ff.nearSize;
  let duvN = rd.xz / ff.nearSize;
  var prevSkip = false; var prevT = 0.0; var prevQy = 0.0; var prevH = 0.0;
` : ''}  var t = t0; var pt = 0.0; var pd = 1.0;
  for (var i = 0; i < steps; i++) {
    let qy = ro.y + rd.y * t;
    if (rd.y >= 0.0 && qy > yMax) { return -1.0; }
    let uv = uv0 + duv * t;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || qy > 4200.0) { return -1.0; }
    let stepLen = t * 0.13 + 10.0;
    var h = textureSampleLevel(farPyr, lin, uv, max(log2(stepLen * 0.020833333333333332), 0.0)).r;
${withForest ? `    let skipped = qy - h > 17.01;
    let uvN = uvN0 + duvN * t;
    if (!skipped && uvN.x > 0.0 && uvN.x < 1.0 && uvN.y > 0.0 && uvN.y < 1.0) { h += textureSampleLevel(forestMask, lin, uvN, 0.0).r * 17.0; }
` : ''}    let d = qy - h;
    if (d < 0.0) {
${withForest ? `      if (prevSkip && i > 0) {
        let puvN = uvN0 + duvN * prevT;
        var ph = prevH;
        if (puvN.x > 0.0 && puvN.x < 1.0 && puvN.y > 0.0 && puvN.y < 1.0) { ph += textureSampleLevel(forestMask, lin, puvN, 0.0).r * 17.0; }
        pd = prevQy - ph;
      }
` : ''}      return select(t, mix(pt, t, sat(pd / (pd - d))), i > 0);
    }
    pt = t; pd = d;
${withForest ? `    prevSkip = skipped; prevT = t; prevQy = qy; prevH = h;
` : ''}    t += stepLen;
  }
  return -1.0;
}
// Diffuse colour of the land seen from afar, matching the terrain material's zones.
fn farAlbedo(p: vec3f, N: vec3f, forest: f32) -> vec3f {
  let slope = 1.0 - N.y;
  let alpine = smoothstep(820.0, 1140.0, p.y);
  let rock = smoothstep(0.26, 0.5, slope + alpine * 0.1);
  let snow = smoothstep(1290.0, 1560.0, p.y) * smoothstep(0.78, 0.4, slope) * (1.0 - rock * 0.55);
  let wood = smoothstep(0.3, 0.7, forest);
  var c = mix(vec3f(0.058, 0.078, 0.036), vec3f(0.017, 0.028, 0.013), wood);
  c = mix(c, vec3f(0.11, 0.1, 0.075), alpine * 0.6 * (1.0 - wood));
  c = mix(c, vec3f(0.215, 0.2, 0.18), rock);
  return mix(c, vec3f(0.84, 0.86, 0.9), snow);
}
// Radiance leaving a far terrain point toward the viewer: sun (with terrain shadow) plus ambient. amb = E / pi.
fn shadeFar(hit: vec3f, sunE: vec3f, L: vec3f, amb: vec3f) -> vec3f {
  let uv = (hit.xz - ff.origin) * ff.invSize;
  let fn4 = textureSampleLevel(farNormal, lin, uv, 1.0);
  let nm = fn4.xy * 2.0 - 1.0;
  let N = normalize(vec3f(nm.x, sqrt(max(1.0 - dot(nm, nm), 0.0)), nm.y));
  var forest = fn4.w;                  // forest density baked with the far normals
${withForest ? `  let uvN = (hit.xz - ff.nearOrigin) / ff.nearSize;
  if (uvN.x > 0.0 && uvN.x < 1.0 && uvN.y > 0.0 && uvN.y < 1.0) { forest = max(forest, textureSampleLevel(forestMask, lin, uvN, 0.0).r); }
` : ''}  let alb = farAlbedo(hit, N, forest);
  return alb * (sunE * terrainSun(hit).x * sat(dot(N, L)) / PI + amb * mix(1.0, 0.6, forest));
}`;
const WGSL_FARFIELD = `${WGSL_FAR_U}\n${WGSL_TERRAIN_SUN}\n${wgslFarTrace(true)}`;

// For every texel: the steepest terrain seen toward the sun's azimuth, as a tangent. r: all occluders from 36 m out,
// g: occluders beyond 550 m, b: distance of that far occluder, a: ground height here.
const HORIZON_FS = /* wgsl */`
${WGSL_FAR_U}
@group(0) @binding(0) var<uniform> ff: FarU;
@group(0) @binding(1) var farPyr: texture_2d<f32>;
@group(0) @binding(2) var lin: sampler;
@fragment fn fs_main(in: FsOut) -> @location(0) vec4f {
  let y0 = textureSampleLevel(farPyr, lin, in.uv, 0.0).r;
  let uv0 = in.uv;
  let duv = ff.sunXZ * ff.invSize;
  var t = 36.0; var tanAll = -1.0; var tanFar = -1.0; var dFar = 600.0;
  for (var i = 0; i < 72; i++) {
    let uv = uv0 + duv * t;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) { break; }
    let stepLen = t * 0.06 + 14.0;
    let h = textureSampleLevel(farPyr, lin, uv, max(log2(stepLen * 0.020833333333333332), 0.0)).r;
    let tn = (h - y0) / t;
    tanAll = max(tanAll, tn);
    if (t > 550.0 && tn > tanFar) { tanFar = tn; dFar = t; }
    t += stepLen;
  }
  return vec4f(tanAll, tanFar, dFar, y0);
}`;

class FarField {
  // tex: the result of generateTerrain()
  constructor(tex) {
    this.tex = tex;
    this.data = new Float32Array(12);
    this._az = 1e9;
    this.dirty = true;
  }

  async init() {
    const T = TERRAIN;
    const RT = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    this.horizon = texture('sun-horizon', 'rgba16float', HORIZON_RES, HORIZON_RES, { usage: RT });
    this.pyrView = this.tex.farPyr.createView();
    this.horizonView = this.horizon.createView();
    this.ubo = uniformBuffer('farfield', 48);
    this.pHor = await fullscreenPipeline('sun-horizon', HORIZON_FS, [{ format: 'rgba16float' }]);
    this.gHor = bindGroup(this.pHor, 0, [this.ubo, this.pyrView, sampler('linear')]);
    const u = this.data;
    u[0] = T.farOrigin[0]; u[1] = T.farOrigin[1]; u[2] = T.farSize; u[11] = 1 / T.farSize;
    u[6] = T.nearSize; u[7] = T.lakeLevel; u[8] = T.nearOrigin[0]; u[9] = T.nearOrigin[1];
  }

  destroy() { this.horizon.destroy(); this.ubo.destroy(); }

  // Per frame: refresh the uniforms, and re-march the horizon map when the sun's azimuth has moved.
  update(encoder, sunDir, time) {
    const u = this.data, hx = Math.hypot(sunDir[0], sunDir[2]) || 1e-4;
    u[3] = sunDir[1] / hx; u[4] = sunDir[0] / hx; u[5] = sunDir[2] / hx; u[10] = time;
    gpu.device.queue.writeBuffer(this.ubo, 0, u);
    const az = Math.atan2(sunDir[2], sunDir[0]);
    if (this.dirty || Math.abs(az - this._az) > 0.0005) {
      this._az = az; this.dirty = false;
      drawFullscreen(encoder, this.pHor, [this.horizonView], [this.gHor], 'sun-horizon', [0, 0, 0, 0]);
    }
  }

  // CPU twin of the far tier: is the sun clear of distant terrain at this point? 0..1
  sunLit(x, y, z, sunDir) {
    const hx = Math.hypot(sunDir[0], sunDir[2]);
    if (hx < 1e-4) return sunDir[1] > 0 ? 1 : 0;
    const T = TERRAIN, far = this.tex.cpu.farH, res = T.farRes, k = res / T.farSize;
    const dx = sunDir[0] / hx, dz = sunDir[2] / hx, tanS = sunDir[1] / hx;
    let t = 550, mx = -1;
    for (let i = 0; i < 44; i++) {
      const px = Math.floor((x + dx * t - T.farOrigin[0]) * k), pz = Math.floor((z + dz * t - T.farOrigin[1]) * k);
      if (px < 0 || pz < 0 || px >= res || pz >= res) break;
      const tn = (far[pz * res + px] - y) / t;
      if (tn > mx) mx = tn;
      t += t * 0.07 + 20;
    }
    return smoothstep(-0.011, 0.011, tanS - mx);
  }
}

export { WGSL_FAR_U, WGSL_TERRAIN_SUN, wgslFarTrace, WGSL_FARFIELD, FarField };
