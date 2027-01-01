// A camera focused down the road sees a finite patch of the visor through its
// entrance pupil (PBRT, Projective Camera Models). Each droplet images a wide
// field of view. Fit its transmitted radiance in the vertex stage, then integrate
// the fit over the part of the aperture covered by that drop.
import { bindings, tex2d, texCube, read, uniform } from './bindings.js';

const CAP_OPTICS = /* wgsl */`
// Trace from the eye through the parallel plate. Its index cancels out,
// so t is the direction in the water. Use both Fresnel polarizations on
// exit. Trapped rays see the dark cabin or housing.
fn waterExit(t: vec3f, n: vec3f) -> vec4f {
  let ct = dot(t, n);
  let s = (16.0 / 9.0) * (1.0 - ct * ct);
  if (s >= 1.0 || ct <= 0.0) { return vec4f(0.0); }
  let w = sqrt(1.0 - s);
  let ray = t * (4.0 / 3.0) - n * (ct * (4.0 / 3.0) - w);
  let F = 0.5 * (sq((4.0*ct - 3.0*w) / (4.0*ct + 3.0*w)) + sq((3.0*ct - 4.0*w) / (3.0*ct + 4.0*w)));
  return vec4f(ray, 1.0 - F);
}

// A spherical cap of height 0.8 has unit footprint radius and R = 1.025.
fn capExit(p: vec2f, t: vec3f) -> vec4f {
  let c = vec3f(p, 0.225);
  let z = dot(c, t);
  let n = (c + (sqrt(max(0.0, z*z + 1.050625 - dot(c, c))) - z) * t) / 1.025;
  return waterExit(t, n);
}
fn wetProjection(ray: vec3f) -> vec2f {
  let screen = vec2f(dot(ray, view.camRight.xyz), -dot(ray, view.camUp.xyz));
  return screen / (max(0.04, dot(ray, view.camFwd.xyz)) * view.misc.xy);
}

// Intersect the unit footprint with a pupil of radius b. The two segments'
// first moments about their own centres cancel, leaving only the displaced
// pupil's share. Return aperture fraction, centroid/distance and area / pi.
fn footprint(p: vec2f, b: f32) -> vec3f {
  let d = length(p);
  if (d >= 1.0 + b) { return vec3f(0.0); }
  if (d <= abs(1.0 - b)) { return vec3f(min(1.0, 1.0/(b*b)), select(0.0, 1.0, b < 1.0), min(1.0, b*b)); }
  let x = clamp((1.0 - b*b + d*d) / (2.0*d), -1.0, 1.0);
  let h = sqrt(max(0.0, 1.0 - x*x));
  let y = d - x;
  let a = max(0.0, acos(x) - h*x);
  let e = max(0.0, b*b * acos(clamp(y/b, -1.0, 1.0)) - h*y);
  let area = (a + e) / PI;
  return vec3f(sat(area / (b*b)), e / max(a + e, 1e-6), area);
}
`;
// Sample the transmitted pupil once. In coordinates about the incident ray its radius r
// gives sin(i) = r/n and sin(o) = r. The exit angle is o − i. Its solid angle per unit
// disk area is sin(o−i)/r times d(o−i)/dr. Rotate this table into each drop's frame.
const SAMPLES = 32;
function lensRays() {
  const data = new Float32Array(SAMPLES * 8);
  for (let i = 0; i < SAMPLES; i++) {
    const r2 = (i + 0.5) / SAMPLES, phi = i * Math.PI * (3 - Math.sqrt(5));
    const x = Math.sqrt(r2) * Math.cos(phi), y = Math.sqrt(r2) * Math.sin(phi);
    const a = Math.sqrt(1 - 0.5625 * r2), b = Math.sqrt(1 - r2), k = a - 0.75 * b;
    const F = 0.5 * (((4*a - 3*b) / (4*a + 3*b)) ** 2 + ((3*a - 4*b) / (3*a + 4*b)) ** 2);
    const omega = Math.PI / SAMPLES * k*k / (a*b);
    data.set([-x*k, -y*k, 0.75*r2 + a*b, 1 - F, x, y, r2 - 0.5, omega], 8 * i);
  }
  return data;
}

const LENS_OPTICS = /* wgsl */`
struct CapSample { ray: vec4f, fit: vec4f }
${bindings({
  view: uniform('View'), U: uniform('GlassSimU'), drops: read('array<WDrop>'),
  coarseTex: tex2d, lin: 'sampler', skyTex: texCube,
  rays: uniform(`array<CapSample, ${SAMPLES}>`), trailTex: tex2d, sceneTex: tex2d,
})}

${CAP_OPTICS}
fn wetRay(ray: vec3f, area: f32) -> vec3f {
  // The pinhole projects a solid angle to an area proportional to sec³(theta).
  let z = max(0.04, dot(ray, view.camFwd.xyz));
  let mip = 0.5 * log2(area / (z*z*z));
  let q = wetProjection(ray);
  let edge = max(abs(q.x), abs(q.y));
  var scene = textureSampleLevel(coarseTex, lin, 0.5 + q * 0.5, mip).rgb;
  if (edge > 0.93) {
    let sky = textureSampleLevel(skyTex, lin, ray, 1.25).rgb * view.preExp.x;
    scene = mix(scene, sky, smoothstep(0.93, 1.32, edge) * smoothstep(0.0, 0.36, ray.y));
  }
  return scene;
}

struct DropOut {
  @builtin(position) pos: vec4f,
  @location(0) offset: vec2f,
  @location(1) @interpolate(flat) axis: vec3f,
  @location(2) @interpolate(flat) blur2: f32,
  @location(3) @interpolate(flat) mean: vec3f,
  @location(4) @interpolate(flat) gx: vec3f,
  @location(5) @interpolate(flat) gy: vec3f,
  @location(6) @interpolate(flat) curve: vec3f,
  @location(7) @interpolate(flat) passband: vec3f,
}
@vertex fn vs_drop(@builtin(instance_index) i: u32, @builtin(vertex_index) corner: u32) -> DropOut {
  var o: DropOut;
  o.pos = vec4f(2, 2, 0, 1);
  let d = drops[i];
  if (d.v.z < 1e-6) { return o; }
  let b = U.inlet.w;
  let velocity = d.v.xy * U.dims.xy;
  let speed = length(velocity);
  let travel = speed * U.frame0.w;
  // Stretch the trailing half only. Hold volume fixed as it lengthens.
  let r = d.v.z * pow(2.0 / (1.0 + d.v.w), 1.0/3.0);
  // Disk variance b²/4 plus shutter variance travel²/12. The tail
  // transform also stretches this filter along the direction of travel.
  let radius2 = b * sqrt(b*b + travel*travel/3.0);
  let halfWidth = r * d.v.w + sqrt(radius2 * d.v.w);
  let center = d.p.xy - 0.5 * d.v.xy * U.frame0.w;
  let ndc = (center - 0.5) * 2.0 / U.frame0.z;
  let size = (2.0 * halfWidth / U.frame0.z) / U.dims.xy;
  if (any(abs(ndc) > 1.0 + size)) { return o; }
  let xy = vec2f(f32(corner & 1u), f32(corner >> 1u)) * 2.0 - 1.0;
  o.pos = vec4f(ndc + xy * size, 0.0, 1.0);
  o.offset = xy * (halfWidth / r);
  o.axis = vec3f(velocity / max(speed, 1e-7), 1.0 / d.v.w);
  o.blur2 = radius2 / (r*r);

  // The helmet wraps partway around the eye. The camera port is flat.
  let eye = normalize(viewRayUV(ndcToUv(ndc), vec2f(0)));
  let f = normalize(mix(view.camFwd.xyz, eye, select(0.0, 0.54, U.env.w < 1.5)));
  let right = normalize(view.camRight.xyz - f * dot(f, view.camRight.xyz));
  let axes = mat3x3f(right, cross(right, f), f);
  let t = refract(transpose(axes) * eye, vec3f(0, 0, -1), 0.75);
  // Exit is possible when the ray passes within R/n of the centre. Sample
  // the ellipse on the cover. Its equal-area circle serves the overlap test.
  let offset = 0.225 * t.xy / t.z;
  let a = 1.025 * 0.75;
  o.passband = vec3f(offset, a * inverseSqrt(t.z));
  // Rotate the tangent disk from +Z to the incident direction inside the water.
  let v = vec3f(t.xy / (1.0 + t.z), 1.0);
  let frame = axes * mat3x3f(vec3f(1,0,0) - t.x * v, vec3f(0,1,0) - t.y * v, t);
  let focal = 0.5 * vec2f(textureDimensions(coarseTex)) / view.misc.xy;
  const N = ${SAMPLES}u;
  for (var j = 0u; j < N; j++) {
    let s = rays[j];
    let col = wetRay(frame * s.ray.xyz, s.fit.w * focal.x * focal.y) * s.ray.w;
    o.mean += col;
    o.gx += col * s.fit.x;
    o.gy += col * s.fit.y;
    o.curve += col * s.fit.z;
  }
  // Orthogonal modes on the disk. Var(x) = 1/4 and Var(r²) = 1/12.
  o.mean /= f32(N);
  o.gx *= 4.0 / f32(N);
  o.gy *= 4.0 / f32(N);
  o.curve *= 12.0 / f32(N);
  return o;
}
@fragment fn fs_drop(d: DropOut) -> @location(0) vec4f {
  let along = dot(d.offset, d.axis.xy);
  let scale = select(1.0, d.axis.z, along < 0.0);
  let p = d.offset + d.axis.xy * (along * (scale - 1.0));
  let radius = sqrt(d.blur2 * scale);
  let cover = footprint(p, radius).x;
  if (cover < 1e-5) { return vec4f(0.0); }
  let pupil = (p - d.passband.xy) / d.passband.z;
  let z = footprint(pupil, radius / d.passband.z);
  let m = pupil * z.y;
  let light = d.mean + m.x * d.gx + m.y * d.gy + d.curve * (dot(m, m) + 0.5 * z.z - 0.5);
  return vec4f(hdr3(max(light, vec3f(0)) * min(cover, z.x)), cover) * U.env.z;
}

// Average the trail's gradient over the pupil using the boundary
// integral: mean(grad h) = 2/b mean(h*n) around the rim of radius b.
@fragment fn fs_trail(in: FsOut) -> @location(0) vec4f {
  let uv = vec2f(0.5) + (vec2f(in.uv.x,1.0-in.uv.y) - 0.5) * U.frame0.z;
  let b = U.inlet.w;
  var axis = vec2f(1,0);
  var height = 0.0;
  var slope = vec2f(0.0);
  for (var i = 0; i < 4; i++) {
    let delta = b * axis / U.dims.xy;
    let a = textureSampleLevel(trailTex, lin, uv + delta, 0.0).r;
    let c = textureSampleLevel(trailTex, lin, uv - delta, 0.0).r;
    height += a + c;
    slope += (a - c) * axis;
    axis = vec2f(axis.x-axis.y,axis.x+axis.y) * 0.70710678;
  }
  if (height < 0.025) { return vec4f(0.0); }
  let wet = min(1.0, 0.58 * height);
  let grad = slope * ((0.001 / 52.0) / (4.0 * b));
  // Linearized refraction for shallow films. Apply it to the
  // intercepted part of the aperture before compositing.
  let path = in.uv + grad * vec2f(1, -1) / (6.0 * view.misc.xy * max(wet, 0.08));
  let alpha = wet * U.env.z;
  let col = textureSampleLevel(sceneTex, lin, path, 0.0).rgb;
  return vec4f(col * alpha, alpha);
}
`;

export { CAP_OPTICS, LENS_OPTICS, lensRays };
