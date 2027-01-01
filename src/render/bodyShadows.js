// Visibility of a car's own body to local lamps. Follow the object-space
// approach of Zhou et al. (Precomputed Shadow Fields for Dynamic Scenes).
// Store directional depth, so the same field works on the surfaces *inside*
// the object. Thirty-seven views per model fit in a third projector layer.
import { ZONE } from '../world/carslot.js';

const FIELD_VIEWS = 37, FIELD_MODELS = 5;
const FIELD_WIDTH = 1536, FIELD_HEIGHT = 1024;

// Unit light direction L, right X, up Y. Fit an orthographic image of
// the body in 128 × 64 pixels. The frame's fourth components carry the
// texel footprint in metres, used to bias receivers off their own faces.
function fieldViews() {
  const data = new Float32Array(FIELD_VIEWS * 12);
  let i = 0;
  for (const [n, b] of [[16, 0], [12, Math.PI/6], [8, Math.PI/3], [1, Math.PI/2]]) {
    const c = Math.cos(b), s = Math.sin(b);
    for (let j = 0; j < n; j++) {
      const phi = j * 2 * Math.PI / n;
      const x = Math.sin(phi), z = Math.cos(phi);
      const w = 2 * (1.245 * Math.abs(z) + 2.975 * Math.abs(x));
      const h = 2 * (0.837 * c + s * (1.245 * Math.abs(x) + 2.975 * Math.abs(z)));
      data.set([z/w, 0, -x/w, w/128, -x*s/h, c/h, -z*s/h, h/64, x*c, s, z*c, Math.max(w/128, h/64)], i);
      i += 12;
    }
  }
  return data;
}

const WGSL_FIELD = /* wgsl */`
const BODY_CENTRE = vec3f(0.0, 0.75, -0.17);
const BODY_COUNT = ${FIELD_VIEWS}u;
fn fieldPoint(frame: mat3x4f, v: vec3f, tile: u32) -> vec3f {
  // Leave half a texel at each edge so a biased receiver cannot read a neighbouring view.
  let margin = 0.5 / vec2f(128.0, 64.0);
  let uv = clamp(vec2f(dot(frame[0].xyz, v), -dot(frame[1].xyz, v)) + 0.5, margin, 1.0 - margin);
  let corner = vec2f(f32(tile % 12u), f32(tile / 12u));
  return vec3f((corner + uv) / vec2f(12.0, 16.0), 0.5 - 0.125 * dot(frame[2].xyz, v));
}
`;
const FIELD_VS = /* wgsl */`
${WGSL_FIELD}
@group(0) @binding(0) var<uniform> lightU: LightU;
@vertex fn vs_body(@location(0) p: vec3f, @location(3) tags: vec4f, @builtin(instance_index) tile: u32) -> @builtin(position) vec4f {
  // Glass passes the light. A whole triangle shares a material tag.
  if (i32(tags.g * 255.0 + 0.5) == ${ZONE.GLASS}) { return vec4f(0, 0, -1, 1); }
  let frame = lightU.body[tile % BODY_COUNT];
  let a = fieldPoint(frame, p - BODY_CENTRE, tile);
  return vec4f((a.xy - 0.5) * vec2f(2,-2), a.z, 1.0);
}
`;

const BODY_LIGHT = /* wgsl */`
${WGSL_FIELD}
fn bodyTest(origin: u32, v: vec3f, n: vec3f, i: u32) -> vec2f {
  let frame = lightU.body[i];
  let cosine = dot(n, frame[2].xyz);
  let step = frame[2].w;
  let a = fieldPoint(frame, v + n * (0.45 * step), origin + i);
  let open = textureSampleCompareLevel(beamDepth, shadowCmp, a.xy, 2, a.z - (0.15 / 8.0) * step);
  let w = sat((cosine + 0.07) / 0.17);
  return vec2f(open, 1.0) * w;
}
// One receiver per fragment. A convoy often illuminates it from the same
// two directions. Reuse only exact darkness on the lowest ring. When
// blending rings the weights of even the fully occluded taps still matter.
var<private> darkRim: u32;
fn bodyBand(origin: u32, v: vec3f, n: vec3f, phi: f32, ring: u32, rim: bool) -> vec2f {
  if (ring == 3u) { return bodyTest(origin, v, n, 36u); }
  let count = 16u - 4u * ring;
  let start = (18u - 2u * ring) * ring;
  let angle = phi * f32(count);
  let i = u32(angle) % count;
  let j = (i + 1u) % count;
  let x = 1u << i; let y = 1u << j;
  if (rim && ((x | y) & ~darkRim) == 0u) { return vec2f(0.0); }
  let a = bodyTest(origin, v, n, start + i);
  let b = bodyTest(origin, v, n, start + j);
  if (rim) { darkRim |= select(0u, x, a.x == 0.0) | select(0u, y, b.x == 0.0); }
  return mix(a, b, fract(angle));
}
// The local lights share one receiver for the duration of the two lamp loops.
var<private> bodyAxes: mat3x3f;
var<private> bodyP: vec3f;
var<private> bodyN: vec3f;
var<private> bodyModel: u32;
fn prepareBody(p: vec3f, normal: vec3f) {
  let car = carU.cars[gOwnCar];
  bodyModel = carModel(car);
  bodyAxes = carAxes(car);
  bodyP = (p - car.origin) * bodyAxes - BODY_CENTRE;
  bodyN = normal * bodyAxes;
}
// Blend adjacent directions, excluding backfacing neighbours at grazing angles.
fn bodyOpen(toLamp: vec3f) -> f32 {
  if (bodyModel >= ${FIELD_MODELS}u) { return 1.0; }
  let v = bodyP; let n = bodyN;
  let dir = normalize(toLamp * bodyAxes);
  let phi = fract(atan2(dir.x, select(dir.z, 1.0, all(dir.xz == vec2f(0)))) / TAU + 1.0);
  let origin = bodyModel * BODY_COUNT;
  var visible: vec2f;
  if (dir.y <= 0.06975647) { // sin(4°). Most headlights only need the lowest ring.
    visible = bodyBand(origin, v, n, phi, 0u, true);
  } else {
    let alt = clamp((degrees(asin(sat(dir.y))) - 4.0) * (3.0 / 86.0), 0.0, 3.0);
    let j = min(2u, u32(alt));
    let lower = bodyBand(origin, v, n, phi, j, false);
    visible = mix(lower, bodyBand(origin, v, n, phi, j + 1u, false), alt - f32(j));
  }
  return visible.x / max(visible.y, 0.05);
}
`;

export { FIELD_VIEWS, FIELD_MODELS, FIELD_WIDTH, FIELD_HEIGHT, fieldViews, FIELD_VS, BODY_LIGHT };
