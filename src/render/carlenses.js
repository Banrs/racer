// The forward pass reflects the sky from the optical surfaces. Scene colour
// supplies the light transmitted from the cabin and headlight reflectors.
import { WGSL_VIEW, WGSL_COMMON, WGSL_GBUFFER } from './common.js';
import { ZONE } from '../world/carslot.js';

const WGSL_CAR_LENSES = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_GBUFFER}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var sky: texture_cube<f32>;
@group(0) @binding(2) var opticalSampler: sampler;
struct LensIn {
  @location(0) pos: vec3f, @location(1) normal: vec4f,
  @location(3) color: vec4f,
  @location(4) m0: vec4f, @location(5) m1: vec4f, @location(6) m2: vec4f,
  @location(7) p0: vec4f, @location(8) p1: vec4f, @location(9) p2: vec4f,
}
struct LensV {
  @builtin(position) pos: vec4f, @location(0) world: vec3f, @location(1) n: vec3f,
  @location(2) cur: vec4f, @location(3) prev: vec4f,
  @location(4) @interpolate(flat) zone: u32,
}
@vertex fn vs(v: LensIn) -> LensV {
  let p = vec4f(v.pos, 1.0);
  let wp = vec3f(dot(v.m0, p), dot(v.m1, p), dot(v.m2, p));
  let pp = vec3f(dot(v.p0, p), dot(v.p1, p), dot(v.p2, p));
  let n = vec3f(dot(v.m0.xyz, v.normal.xyz), dot(v.m1.xyz, v.normal.xyz), dot(v.m2.xyz, v.normal.xyz));
  return LensV(view.viewProj * vec4f(wp, 1), wp, n, view.viewProjNJ * vec4f(wp, 1), view.prevViewProjNJ * vec4f(pp, 1), u32(round(v.color.g * 255.0)));
}
struct LensOut { @location(0) color: vec4f, @location(1) velocity: vec4f, @location(2) mask: vec4f }
@fragment fn fs(v: LensV) -> LensOut {
  let eye = normalize(view.camPos.xyz - v.world);
  let n = normalize(v.n);
  let r = reflect(-eye, n);
  let nv = clamp(dot(n, eye), 0.0, 1.0);
  let isCanopy = v.zone == ${ZONE.GLASS}u;
  let f0 = select(0.0387, 0.0426, isCanopy); // polycarbonate and laminated glass against air
  let f = f0 + (1.0 - f0) * pow(1.0 - nv, 5.0);
  let env = textureSampleLevel(sky, opticalSampler, r, 0.35).rgb;
  let sun = pow(max(0.0, dot(r, view.sunDir.xyz)), 1700.0) * view.sunDir.w;
  let colour = (env + view.sunColor.rgb * (sun * 0.012)) * f;
  let transmission = select(1.0, pow(0.81, 1.0 / max(nv, 0.25)), isCanopy);
  let opacity = 1.0 - (1.0 - f) * transmission;
  // FSR's transparency & composition mask: the sky reflected in a curved lens or canopy slides over it as the car
  // turns, a change the surface's own motion does not explain (by how much of the pixel the reflection makes up)
  return LensOut(vec4f(hdr3(colour * view.preExp.x), opacity), vec4f(velocityFrom(v.cur, v.prev), 0.0, opacity), vec4f(0.0, sat(f * 1.4) * 0.55, 0.0, 0.0));
}`;

export { WGSL_CAR_LENSES };
