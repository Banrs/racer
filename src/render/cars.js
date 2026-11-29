// Car renderer: the field is drawn as instanced draws (bodies, wheels) per CarModel and level of detail (models live in
// the car slot, src/world/carslot.js), plus a soft contact-occlusion decal under each car.
import { gpu, shader, renderPipeline, buffer, indexBuffer, texture, mipCount, sampler, bindGroup, fullscreenPipeline, downsampleMips, WGSL_DOWN_COLOR } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_GBUFFER, WGSL_FRAME_BINDINGS, frameBindGroupLayout, gbufferTargets, transparentTargets, DEPTH_READ, DEPTH_MAIN, depthShadow, shadowPrimitive, VERTEX_LAYOUT, MODEL, GBUFFER_FORMATS, DEPTH_FORMAT } from './common.js';
import { WGSL_CAR_LENSES } from './carlenses.js';
import { MeshBuilder } from './mesh.js';
import { ZONE, AERO_CHANNELS, RIG_CHANNELS, driverHeadRig } from '../world/carslot.js';
import { sphereInFrustum, clamp, saturate } from '../core/math.js';
import { F1_2030 } from '../sim/params.js';
import { buildCarBlas, CAR_BLAS_LIMIT } from './rtscene.js';

const IF = 48;                 // floats per instance: 3x4 world rows, 3x4 previous rows, two parameter vectors, aero channels, three rig vectors
const DISPLAY_SIZE = [512, 304];
const LOD_FULL_PX = 250, LOD_MID_PX = 85, LOD_SHADOW_FULL_PX = 480;
const CAR_DATA_FLOATS = 28;   // four linear colours, tyre compound, head/halo flags, previous head pose
const HEAD_OFFSET = 20, PREV_HEAD_OFFSET = 24;
const DEFAULT_TYRE = [0.8, 0.025, 0.018];
// WGSL literals from JS numbers: integers keep a decimal point so they stay f32
const num = (x) => (Number.isInteger(x) ? x.toFixed(1) : String(x));
const vec3 = (a) => `vec3f(${a.map(num).join(', ')})`;

// Rigged parts (CarModel.articulations, see carslot.js): each is a rotation of the vertices tagged with its part id about
// a pivot and axis by mix(angle[0], angle[1], channel), or a slide by offset * channel (channel^2 with power: 2; faded in
// along from -> to when given: the suspension members), applied in the vertex shader. Generated per model, so a model with no rigging pays
// nothing.
function articulationWgsl(model, head) {
  const arts = model.articulations || [];
  let body = '';
  for (const a of arts) {
    // the channel's value: an aero channel (ch) or a rig channel (r0, r1, r2: RIG_CHANNELS in fours)
    const ai = AERO_CHANNELS.indexOf(a.channel), ri = RIG_CHANNELS.indexOf(a.channel);
    const val = ai >= 0 ? `ch[${ai}]` : ri >= 0 ? `r${ri >> 2}[${ri & 3}]` : '';
    if (!val) continue;
    if (a.offset) {
      const d = `${vec3(a.offset)} * ${a.power === 2 ? `${val} * ${val}` : val}`;
      if (a.from && a.to) {
        const e = a.to.map((x, k) => x - a.from[k]), l2 = e[0] * e[0] + e[1] * e[1] + e[2] * e[2] || 1;
        body += `  if (part == ${a.part}) { r = slide(r, ${d}, ${vec3(a.from)}, ${vec3(e.map((x) => x / l2))}); }\n`;
      } else {
        body += `  if (part == ${a.part}) { r.p += ${d}; }\n`;
      }
      continue;
    }
    const ax = a.axis || [1, 0, 0], l = Math.hypot(ax[0], ax[1], ax[2]) || 1;
    body += `  if (part == ${a.part}) { let ang = mix(${num(a.angle[0])}, ${num(a.angle[1])}, ${val}); r = rotAbout(r, ${vec3(a.pivot)}, ${vec3(ax.map((x) => x / l))}, ang); }
`;
  }
  return `
struct Art { p: vec3f, n: vec3f }
fn rotV(v: vec3f, k: vec3f, a: f32) -> vec3f { let c = cos(a); let s = sin(a); return v * c + cross(k, v) * s + k * dot(k, v) * (1.0 - c); }
fn rotAbout(r: Art, pivot: vec3f, k: vec3f, a: f32) -> Art { return Art(pivot + rotV(r.p - pivot, k, a), rotV(r.n, k, a)); }
// Move by d * w, w = saturate(dot(p - o, g)) rising from 0 at o to 1 at o + g / |g|^2 (a shear inside the ramp).
fn slide(r: Art, d: vec3f, o: vec3f, g: vec3f) -> Art {
  let s = dot(r.p - o, g);
  let n = select(r.n, normalize(r.n - g * (dot(d, r.n) / max(1.0 + dot(d, g), 0.1))), s > 0.0 && s < 1.0);
  return Art(r.p + d * saturate(s), n);
}
fn articulate(p: vec3f, n: vec3f, part: i32, ch: vec4f, r0: vec4f, r1: vec4f, r2: vec4f) -> Art {
  var r = Art(p, n);
${body}  return r;
}
${head ? `fn poseHead(a: Art, pose: vec3f) -> Art {
  let neck = ${vec3(head.neck)};
  let roll = rotAbout(a, neck, vec3f(0.0, 0.0, 1.0), pose.z);
  let pitch = rotAbout(roll, neck, vec3f(1.0, 0.0, 0.0), pose.y);
  return rotAbout(pitch, neck, vec3f(0.0, 1.0, 0.0), pose.x);
}` : ''}`;
}

// The steering wheel's screen and shift lights, from the model's anchors (see carslot.js): where the display image
// maps onto ZONE.DISPLAY triangles (uv from the un-rigged model position, so the image turns with the wheel).
function displayWgsl(model) {
  const A = model.anchors || {}, D = A.wheelDisplay, L = A.shiftLights || [-0.12, 0.12];
  const inv = (a) => { const l2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] || 1; return a.map((x) => x / l2); };
  return `
const DISP_C = ${vec3(D ? D.centre : [0, -100, 0])};
const DISP_R = ${vec3(D ? inv(D.right) : [1, 0, 0])};
const DISP_U = ${vec3(D ? inv(D.up) : [0, 1, 0])};
const LED_X0 = ${num(L[0])}; const LED_X1 = ${num(L[1])};
fn displayUV(lp: vec3f) -> vec2f { let d = lp - DISP_C; return vec2f(dot(d, DISP_R), -dot(d, DISP_U)) * 0.5 + 0.5; }`;
}

// Shared by the car passes and reflection tracer. The storage layout matches the Cars setters.
const WGSL_CAR_MATERIAL = /* wgsl */`
struct CarLivery {
  c0: vec4f, c1: vec4f, c2: vec4f, c3: vec4f, tyre: vec4f,
  head: vec4f,        // yaw, pitch, roll (rad), hide halo in cockpit
  prevHead: vec4f,
}
fn lampLevel(c1w: f32) -> f32 { return fract(c1w) * 2.0; }
// FIA rear safety lights (main light + both endplate LEDs show the same pattern): 1 steady, 2 rapid flashing
// (full-throttle recharge), 3 one flash per second (MGU-K below its permitted power), 4 two flashes per second
// (MGU-K neither deploying nor recharging). The fraction of the state is this car's phase: each car's controller
// starts its pattern on its own, so the field doesn't blink in unison.
fn rainLed(state: f32, time: f32) -> f32 {
  let t = time + fract(state);
  switch i32(floor(state)) {
    case 1: { return 1.0; }
    case 2: { return 1.0 - step(0.5, fract(t * 5.0)); }
    case 3: { return 1.0 - step(0.12, fract(t)); }
    case 4: { let c = fract(t); return 1.0 - step(0.10, c) + step(0.22, c) - step(0.32, c); }
    default: { return 0.0; }
  }
}
fn mirrorLed(state: f32, time: f32) -> f32 { return step(0.5, state) * (1.0 - step(0.5, fract(time * 2.0))); }
fn safetyLedNits(exposure: f32) -> f32 { return clamp(1.2 / max(exposure, 1e-6), 6.0, 9500.0); }
`;

const WGSL_CAR_PATTERN = /* wgsl */`
fn liveryPattern(c1w: f32) -> i32 { return i32(c1w); }
// Livery: where the accent colour replaces the body colour, by pattern id.
fn livery(lp: vec3f, pat: i32) -> f32 {
  let sill = smoothstep(0.2, 0.17, lp.y);
  if (pat == 0) { return max(sill, smoothstep(-1.72, -1.8, lp.z)); }                                  // accent nose
  if (pat == 1) { return max(sill, smoothstep(0.0, 0.03, lp.y - 0.34 - (lp.z + 0.6) * 0.105)); }         // rising sweep
  if (pat == 2) { return 1.0 - smoothstep(0.17, 0.19, abs(lp.x)); }                                    // centre stripe
  if (pat == 3) { return max(sill, smoothstep(1.2, 1.28, lp.z)); }                                     // accent tail
  if (pat == 4) { return smoothstep(0.0, 0.03, abs(lp.x) - 0.62) * smoothstep(0.3, 0.33, lp.y); }      // accent pods
  if (pat == 5) { return 0.0; }                                                                         // clean factory paint
  return sill;
}`;

const CAR_WGSL = (model, head, halo) => /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_GBUFFER}
${WGSL_FRAME_BINDINGS}
struct VIn {
  @builtin(instance_index) instance: u32,
  @location(0) pos: vec3f, @location(1) normal: vec4f, @location(2) uv: vec2f, @location(3) color: vec4f,
  @location(4) m0: vec4f, @location(5) m1: vec4f, @location(6) m2: vec4f,
  @location(7) p0: vec4f, @location(8) p1: vec4f, @location(9) p2: vec4f,
  @location(10) c0: vec4f, @location(11) c1: vec4f, @location(12) aero: vec4f,
  @location(13) rig0: vec4f, @location(14) rig1: vec4f, @location(15) rig2: vec4f,
}
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) local: vec3f, @location(1) normal: vec3f,
  @location(2) @interpolate(flat) zone: f32, @location(3) ao: f32,
  @location(4) cur: vec4f, @location(5) prev: vec4f,
  @location(6) @interpolate(flat) c0: vec4f, @location(7) @interpolate(flat) c1: vec4f,
  @location(8) @interpolate(flat) rig: vec4f,       // steer, rpm / redline, interior (the cockpit camera's car), lamp
  @location(9) uv: vec2f,
  @location(10) @interpolate(flat) car: u32,
  @location(11) @interpolate(flat) flags: vec3f,    // has UVs, hide in cockpit, mirror hazard state
}
@group(1) @binding(0) var displayTex: texture_2d<f32>;
@group(1) @binding(1) var carSamp: sampler;
@group(1) @binding(2) var liveryTex: texture_2d<f32>;
@group(1) @binding(3) var detailTex: texture_2d<f32>;
@group(1) @binding(4) var<storage, read> liveries: array<CarLivery>;
fn xf(r0: vec4f, r1: vec4f, r2: vec4f, p: vec3f) -> vec3f { return vec3f(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w); }
${articulationWgsl(model, head)}
@vertex fn vs(v: VIn) -> VOut {
  var o: VOut;
  let part = i32(v.color.b * 255.0 + 0.5);
  let car = select(v.instance, v.instance / 2u, v.c0.z > 0.5);
  var art = articulate(v.pos, v.normal.xyz, part, v.aero, v.rig0, v.rig1, v.rig2);
  var prevP = art.p;
${head ? `  if (part == ${head.part}) {
    prevP = poseHead(art, liveries[car].prevHead.xyz).p;
    art = poseHead(art, liveries[car].head.xyz);
  }
` : ''}
  let wp = xf(v.m0, v.m1, v.m2, art.p);
  let pp = xf(v.p0, v.p1, v.p2, prevP);
  let n = art.n;
  o.normal = vec3f(dot(v.m0.xyz, n), dot(v.m1.xyz, n), dot(v.m2.xyz, n));
  o.local = v.pos; o.zone = v.color.g * 255.0; o.ao = v.color.r;
  o.pos = view.viewProj * vec4f(wp, 1.0);
  o.cur = view.viewProjNJ * vec4f(wp, 1.0);
  o.prev = view.prevViewProjNJ * vec4f(pp, 1.0);
  o.c0 = v.c0; o.c1 = v.c1; o.rig = v.rig0;
  o.uv = v.uv;
  o.car = car;
  let hide = ${(model.interiorHide || []).map((p) => `part == ${p}`).concat(halo ? ['hideHalo(part, v.rig0.z, car)'] : []).join(' || ') || 'false'};
  o.flags = vec3f(v.color.a, select(0.0, 1.0, hide), v.rig2.z);
  return o;
}
@vertex fn vs_shadow(v: VIn) -> @builtin(position) vec4f {
  let part = i32(v.color.b * 255.0 + 0.5);
  var art = articulate(v.pos, v.normal.xyz, part, v.aero, v.rig0, v.rig1, v.rig2);
${head || halo ? `  let car = select(v.instance, v.instance / 2u, v.c0.z > 0.5);
` : ''}${halo ? `  if (hideHalo(part, v.rig0.z, car)) { return vec4f(2.0, 2.0, 0.0, 1.0); }
` : ''}${head ? `  if (part == ${head.part}) { art = poseHead(art, liveries[car].head.xyz); }
` : ''}
  return view.viewProj * vec4f(xf(v.m0, v.m1, v.m2, art.p), 1.0);
}
@fragment fn fs_shadow() {}
${halo ? `fn hideHalo(part: i32, interior: f32, car: u32) -> bool {
  if (part != ${halo} || interior < 0.5) { return false; }
  return liveries[car].head.w > 0.5;
}` : ''}

${WGSL_CAR_MATERIAL}
${WGSL_CAR_PATTERN}
${displayWgsl(model)}

@fragment fn fs_gbuffer(in: VOut, @builtin(front_facing) front: bool) -> GOut {
  var s = surfaceDefault();
  let zone = i32(in.zone + 0.5);
  let lp = in.local;
  // Derivatives are taken before discard or material branches.
  let duv = displayUV(lp);
  let dux = dpdx(duv); let duy = dpdy(duv);
  let uvx = dpdx(in.uv); let uvy = dpdy(in.uv);
  let interior = in.rig.z > 0.5;
  if (interior && in.flags.y > 0.5) { discard; }
${model.interiorCut ? `  if (interior && zone == ${ZONE.GLASS}) { discard; }      // seen from the driver's seat: no canopy in the way
` : ''}  s.N = normalize(in.normal);
  s.ao = in.ao;
  let lights = lampLevel(in.c1.w);
  let palette = liveries[in.car];
  if (zone == ${ZONE.PAINT} || zone == ${ZONE.ACCENT}) {
    var k = 1.0;
    if (zone == ${ZONE.PAINT}) { k = livery(lp, liveryPattern(in.c1.w)); }
    var paint = mix(palette.c0, palette.c1, k);
${model.textures?.livery ? `    if (zone == ${ZONE.PAINT} && in.flags.x > 0.5) {
      let w = textureSampleGrad(liveryTex, carSamp, in.uv, uvx, uvy);
      let total = dot(w, vec4f(1.0));
      paint = (w.x * palette.c0 + w.y * palette.c1 + w.z * palette.c2 + w.w * palette.c3) / max(total, 1e-5);
      if (total <= 1e-5) { paint = palette.c0; }
    }
` : ''}    s.albedo = paint.rgb;
    // solid race paint under clear lacquer: a nearly dielectric, satin base (a metallic base mirrored the sky as a
    // broad tinted sheen that bleached the livery), with the sharp gloss left to the coat
    s.roughness = 0.5; s.metallic = 0.03; s.model = ${MODEL.CLEARCOAT}.0; s.param = paint.w;
  } else if (zone == ${ZONE.TEX} || zone == ${ZONE.TEXMETAL}) {
    s.albedo = textureSampleGrad(detailTex, carSamp, in.uv, uvx, uvy).rgb;
    s.roughness = 0.55;
    if (zone == ${ZONE.TEXMETAL}) { s.metallic = 1.0; s.roughness = 0.3; }
  } else if (zone == ${ZONE.CHROME}) {
    s.albedo = vec3f(0.76); s.metallic = 1.0; s.roughness = 0.08;
  } else if (zone == ${ZONE.HELMET}) {
    var tint = 1.0;
${model.textures?.detail ? `    if (in.flags.x > 0.5) {
      let detail = textureSampleGrad(detailTex, carSamp, in.uv, uvx, uvy).rgb;
      tint = dot(detail, vec3f(0.2126, 0.7152, 0.0722));
    }
` : ''}    s.albedo = palette.c0.rgb * tint; s.roughness = 0.35;
  } else if (zone == ${ZONE.RAINLIGHT} || zone == ${ZONE.MIRRORLIGHT} || zone == ${ZONE.STATUSLED}) {
    let now = view.camPos.w;
    var col = vec3f(1.0, 0.007, 0.004);
    var on = rainLed(in.rig.w, now);
    var strength = 1.0;
    if (zone == ${ZONE.MIRRORLIGHT}) { col = vec3f(1.0, 0.32, 0.015); on = mirrorLed(in.flags.z, now); strength = 0.65; }
    if (zone == ${ZONE.STATUSLED}) { col = vec3f(0.025, 1.0, 0.12); on = 1.0; strength = 0.3; }
    s.albedo = mix(col * 0.026 + 0.004, col, on); s.roughness = 0.32;
    s.emissive = safetyLedNits(view.sunColor.w) * strength * on;
  } else if (zone == ${ZONE.TOWSTRAP}) {
    s.albedo = vec3f(0.46, 0.013, 0.009); s.roughness = 0.77;
  } else if (zone == ${ZONE.MACHINED}) {
    s.albedo = vec3f(0.72, 0.74, 0.76); s.metallic = 1.0; s.roughness = 0.31;
  } else if (zone == ${ZONE.CARBON}) {
    let weave = 0.8 + 0.2 * step(0.5, fract((lp.x + lp.z) * 55.0)) * step(0.5, fract((lp.x - lp.z) * 55.0));
    s.albedo = vec3f(0.018) * weave; s.roughness = 0.4; s.model = ${MODEL.CLEARCOAT}.0; s.param = 0.4;
  } else if (zone == ${ZONE.GLASS}) {
    s.albedo = vec3f(0.005, 0.007, 0.009); s.roughness = 0.04; s.model = ${MODEL.CLEARCOAT}.0; s.param = 1.0;
  } else if (zone == ${ZONE.HEADLIGHT}) {
    // Endurance LED matrix behind a clear lens
    let cell = step(0.22, fract(lp.x * 38.0)) * step(0.26, fract(lp.z * 30.0 + lp.y * 30.0));
    s.albedo = vec3f(0.9, 0.95, 1.0); s.roughness = 0.12;
    s.emissive = mix(1500.0, 65000.0, lights * lights) * (0.45 + 0.55 * cell);
  } else if (zone == ${ZONE.TAILLIGHT}) {
    s.albedo = vec3f(1.0, 0.03, 0.015); s.roughness = 0.25;
    s.emissive = mix(mix(200.0, 2200.0, lights), 32000.0, in.c0.w);
  } else if (zone == ${ZONE.DISPLAY}) {
    // steering-wheel screen: the live image inside its rectangle, a dark bezel around it. It lights itself to a
    // steady level on screen (an auto-brightness panel), whatever the hour.
    var img = vec3f(0.0);
    if (all(duv >= vec2f(0.0)) && all(duv <= vec2f(1.0))) { img = textureSampleGrad(displayTex, carSamp, duv, dux, duy).rgb; }
    s.albedo = max(img, vec3f(0.006)); s.roughness = 0.42;
    s.emissive = 0.62 / view.sunColor.w;
  } else if (zone == ${ZONE.SHIFTLED}) {
    // Five green, five red and five blue LEDs. All flash at the shift point.
    let u = min(sat((lp.x - LED_X0) / max(LED_X1 - LED_X0, 1e-5)) * 15.0, 14.999);
    let k = min(floor(u), 14.0); let cell = fract(u);
    let lamp = step(0.2, cell) * step(cell, 0.8);
    var col = vec3f(0.12, 1.0, 0.3);
    if (k >= 5.0) { col = vec3f(1.0, 0.08, 0.05); }
    if (k >= 10.0) { col = vec3f(0.22, 0.4, 1.0); }
    let rpm = in.rig.y;
    let shift = in.c1.y;
    var on = step(shift * mix(0.815, 0.993, (k + 0.5) / 15.0), rpm);
    if (rpm >= shift) { on = 1.0 - step(0.5, fract(view.camPos.w * 7.0)); }
    on *= lamp;
    s.albedo = mix(vec3f(0.01), col, on); s.roughness = 0.3;
    s.emissive = on * 2.2 / view.sunColor.w;
  } else if (zone == ${ZONE.TRIM}) {
    s.albedo = vec3f(0.02); s.roughness = 0.85;
  } else if (zone == ${ZONE.TYRE}) {
    let r = length(lp.yz);
${model.class === 'f1' ? `    let radial = r / max(in.c0.x, 1e-3);
    let tread = smoothstep(0.92, 0.972, radial);
` : `    let tread = smoothstep(0.325, 0.345, r);
`}
    s.albedo = vec3f(0.017) + vec3f(0.01) * tread; s.roughness = mix(0.72, 0.9, tread);
${model.class === 'f1' ? `    let band = smoothstep(0.84, 0.848, radial) * (1.0 - smoothstep(0.872, 0.88, radial));
    let outside = smoothstep(0.35, 0.72, lp.x / max(in.c0.y, 1e-3));
    s.albedo = mix(s.albedo, palette.tyre.rgb, band * outside * 0.85);
` : ''}
  } else if (zone == ${ZONE.RIM}) {
    let r = length(lp.yz);
    s.albedo = vec3f(0.3, 0.31, 0.33); s.metallic = 1.0; s.roughness = 0.34;
    if (r > 0.066 && r < 0.212) {
      let t = fract(atan2(lp.y, lp.z) / TAU * 10.0);
      var sp = smoothstep(0.42, 0.58, abs(t - 0.5) * 2.0);
      sp = mix(sp, 0.42, in.c1.w);                       // spokes smear into a disc at speed
      let glow = in.c0.w;
      let gap = mix(vec3f(0.012), vec3f(1.0, 0.2, 0.025), sat(glow * 1.6));
      s.albedo = mix(gap, s.albedo, sp);
      s.metallic = sp; s.roughness = mix(0.7, 0.34, sp);
      s.emissive = glow * glow * 5200.0 * (1.0 - sp);
      s.ao *= mix(0.45, 1.0, sp);
    }
  } else if (zone == ${ZONE.DISC}) {
    let glow = in.c0.w;
    s.albedo = mix(vec3f(0.04, 0.04, 0.045), vec3f(1.0, 0.22, 0.025), sat(glow * 1.6));
    s.metallic = mix(0.45, 0.05, sat(glow * 1.4)); s.roughness = mix(0.52, 0.72, sat(glow));
    s.emissive = glow * glow * 6800.0;
  } else if (zone == ${ZONE.ALLOY}) {
    s.albedo = vec3f(0.34, 0.34, 0.36); s.metallic = 0.94; s.roughness = 0.28;
  } else {
    s.albedo = vec3f(0.045); s.metallic = 0.9; s.roughness = 0.5;
  }
${model.interiorCut ? `  // the shell seen from inside the cabin: lit as an inner surface, bodywork lined in dark trim
  if (interior && !front) {
    s.N = -s.N;
    if (zone == ${ZONE.PAINT} || zone == ${ZONE.ACCENT} || zone == ${ZONE.CARBON}) { s.albedo = vec3f(0.022); s.roughness = 0.85; s.metallic = 0.0; s.model = 0.0; s.param = 0.0; }
  }
` : ''}  return packG(s, velocityFrom(in.cur, in.prev));
}

// ---- contact occlusion under the car: multiplies the ambient-occlusion channel of whatever lies beneath
struct DOut { @builtin(position) pos: vec4f, @location(0) lp: vec2f, @location(1) @interpolate(flat) box: vec2f }
@vertex fn vs_decal(@builtin(vertex_index) vi: u32, @location(4) m0: vec4f, @location(5) m1: vec4f, @location(6) m2: vec4f, @location(11) c1: vec4f) -> DOut {
  var c = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0));
  let hx = select(1.0, c1.x, c1.x > 0.1); let hz = select(2.5, c1.z, c1.z > 0.1);
  let q = c[vi] * vec2f(hx + 0.75, hz + 0.7);
  var wp = xf(m0, m1, m2, vec3f(q.x, 0.02, q.y));
  wp += normalize(view.camPos.xyz - wp) * 0.14;          // lift toward the eye so it never z-fights the road
  var o: DOut;
  o.pos = view.viewProj * vec4f(wp, 1.0);
  o.lp = q;
  o.box = vec2f(hx * 0.8, hz * 0.88);
  return o;
}
@fragment fn fs_decal(in: DOut) -> @location(2) vec4f {
  let q = abs(in.lp) - in.box;
  let d = length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0);
  let k = 1.0 - smoothstep(-0.3, 0.7, d);
  return vec4f(1.0, 1.0, 1.0 - 0.78 * k * k, 1.0);
}`;

// Batch short, connected edge collapses. Keeping an existing endpoint preserves its exact attributes.
// Open edges include UV seams, split normals and material boundaries in indexed meshes. Only relax
// open-edge locking when the interior alone cannot meet the budget.
function collapseCarEdges(mesh, indices, target, allowBoundary, fixed) {
  const { positions: p, normals: n, zones, parts, uvs } = mesh;
  const size = zones.length;
  const head = new Int32Array(size).fill(-1), next = new Int32Array(indices.length);
  for (let j = 0; j < indices.length; j++) {
    const v = indices[j];
    next[j] = head[v]; head[v] = j;
  }

  const stamp = new Int32Array(size), edgeCount = new Uint8Array(size), balance = new Int16Array(size);
  const choices = new Int32Array(size), bucketNext = new Int32Array(size);
  const buckets = new Int32Array(128).fill(-1), neighbors = [];
  for (let a = 0; a < size; a++) {
    if (head[a] < 0 || fixed[a]) continue;
    const mark = a + 1;
    let neighborCount = 0;
    for (let j = head[a]; j >= 0; j = next[j]) {
      const corner = j % 3;
      const u = indices[corner === 2 ? j - 2 : j + 1], v = indices[corner === 0 ? j + 2 : j - 1];
      if (stamp[u] !== mark) {
        stamp[u] = mark; edgeCount[u] = 0; balance[u] = 0; neighbors[neighborCount++] = u;
      }
      if (stamp[v] !== mark) {
        stamp[v] = mark; edgeCount[v] = 0; balance[v] = 0; neighbors[neighborCount++] = v;
      }
      edgeCount[u]++; balance[u]++;
      edgeCount[v]++; balance[v]--;
    }

    let boundary = false, irregular = false;
    for (let j = 0; j < neighborCount; j++) {
      const b = neighbors[j];
      if (edgeCount[b] === 1) boundary = true;
      else if (edgeCount[b] !== 2 || balance[b]) irregular = true;
    }
    if (irregular || (boundary && (!allowBoundary || neighborCount < 3))) continue;

    let best = -1, cost = Infinity;
    const textureCoords = uvs && usesCarUV(zones[a]);
    for (let j = 0; j < neighborCount; j++) {
      const b = neighbors[j];
      if (a === b || zones[a] !== zones[b] || (parts && parts[a] !== parts[b])) continue;
      if (boundary && edgeCount[b] !== 1) continue;
      const i = a * 3, k = b * 3;
      const dx = p[i] - p[k], dy = p[i + 1] - p[k + 1], dz = p[i + 2] - p[k + 2];
      const facing = n[i] * n[k] + n[i + 1] * n[k + 1] + n[i + 2] * n[k + 2];
      if (facing < 0.2) continue;
      let err = (dx * dx + dy * dy + dz * dz) * (1 + 8 * (1 - Math.min(1, facing)));
      if (textureCoords) {
        const du = uvs[a * 2] - uvs[b * 2], dv = uvs[a * 2 + 1] - uvs[b * 2 + 1];
        err += 0.25 * (du * du + dv * dv);
      }
      if (err < cost) { cost = err; best = b; }
    }
    if (best < 0) continue;
    const bin = Math.min(127, Math.floor(Math.sqrt(cost) * 2048));
    choices[a] = best; bucketNext[a] = buckets[bin]; buckets[bin] = a;
  }

  const moved = new Int32Array(size).fill(-1), locked = new Uint8Array(size);
  let remaining = indices.length / 3;
  for (const first of buckets) {
    if (remaining <= target) break;
    for (let a = first; a >= 0 && remaining > target; a = bucketNext[a]) {
      const b = choices[a];
      if (locked[a] || locked[b]) continue;
      const textureCoords = uvs && usesCarUV(zones[a]);
      let removed = 0, valid = true;
      for (let j = head[a]; j >= 0; j = next[j]) {
        const corner = j % 3;
        let u = indices[corner === 2 ? j - 2 : j + 1], v = indices[corner === 0 ? j + 2 : j - 1];
        if (moved[u] >= 0) u = moved[u];
        if (moved[v] >= 0) v = moved[v];
        if (u === v) continue;             // already removed by this batch
        if (u === b || v === b) { removed++; continue; }
        if (!keepsCarFace(p, 3, a, b, u, v) || (textureCoords && !keepsCarFace(uvs, 2, a, b, u, v))) {
          valid = false;
          break;
        }
      }
      if (!valid || !removed) continue;
      moved[a] = b; locked[a] = 1; locked[b] = 1;
      remaining -= removed;
    }
  }
  if (remaining === indices.length / 3) return indices;

  const out = new Uint32Array(remaining * 3);
  let j = 0;
  for (let t = 0; t < indices.length; t += 3) {
    let a = indices[t], b = indices[t + 1], c = indices[t + 2];
    if (moved[a] >= 0) a = moved[a];
    if (moved[b] >= 0) b = moved[b];
    if (moved[c] >= 0) c = moved[c];
    if (a !== b && b !== c && a !== c) { out[j++] = a; out[j++] = b; out[j++] = c; }
  }
  return out.subarray(0, j);
}

// The opposite edge is fixed. Compare the old and new cross products to reject flips and thin slivers.
function keepsCarFace(data, stride, a, b, u, v) {
  a *= stride; b *= stride; u *= stride; v *= stride;
  const ex = data[v] - data[u], ey = data[v + 1] - data[u + 1];
  const ax = data[a] - data[u], ay = data[a + 1] - data[u + 1];
  const bx = data[b] - data[u], by = data[b + 1] - data[u + 1];
  const nz = ex * ay - ey * ax, mz = ex * by - ey * bx;
  let dot = nz * mz, area = nz * nz;
  if (stride === 3) {
    const ez = data[v + 2] - data[u + 2], az = data[a + 2] - data[u + 2], bz = data[b + 2] - data[u + 2];
    const nx = ey * az - ez * ay, ny = ez * ax - ex * az;
    dot += nx * (ey * bz - ez * by) + ny * (ez * bx - ex * bz);
    area += nx * nx + ny * ny;
  }
  return dot >= area * 0.08;
}

function carFaceAreas(mesh, indices) {
  const p = mesh.positions, area = new Float32Array(indices.length / 3), keep = new Map();
  const counts = new Uint32Array(65536);
  for (let i = 0; i < area.length; i++) {
    const v = indices[i * 3], a = v * 3, b = indices[i * 3 + 1] * 3, c = indices[i * 3 + 2] * 3;
    const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
    const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
    area[i] = (uy * vz - uz * vy) ** 2 + (uz * vx - ux * vz) ** 2 + (ux * vy - uy * vx) ** 2;
    const key = (mesh.parts?.[v] || 0) * 256 + mesh.zones[v], prev = keep.get(key);
    counts[key]++;
    if (prev === undefined || area[i] > area[prev]) keep.set(key, i);
  }
  return { area, keep, counts };
}

const usesCarUV = (z) => z === ZONE.PAINT || z === ZONE.TEX || z === ZONE.TEXMETAL || z === ZONE.HELMET;
const fixtureZone = (zone) => zone === ZONE.HEADLIGHT || zone === ZONE.TAILLIGHT ||
  zone === ZONE.DISPLAY || zone === ZONE.SHIFTLED || zone === ZONE.RAINLIGHT ||
  zone === ZONE.STATUSLED || zone === ZONE.MIRRORLIGHT;
// a lamp or instrument vertex of a small part/material group (counts from carFaceAreas): kept through simplification
const smallFixture = (mesh, counts, v) => { const z = mesh.zones[v]; return fixtureZone(z) && counts[(mesh.parts?.[v] || 0) * 256 + z] <= 256; };

// A budget fallback for disconnected faces or dense seams. Give each part/material a representative
// triangle, then prioritise lamp, instrument and large surface triangles.
function capCarTriangles(mesh, indices, target) {
  const { area, keep, counts } = carFaceAreas(mesh, indices);
  const order = new Uint32Array(area.length);
  for (let i = 0; i < area.length; i++) {
    if (smallFixture(mesh, counts, indices[i * 3])) area[i] += 1;
    order[i] = i;
  }
  for (const i of keep.values()) area[i] = Infinity;
  order.sort((a, b) => area[b] - area[a] || a - b);
  const out = new Uint32Array(target * 3);
  const selected = order.subarray(0, target).sort();
  for (let i = 0; i < target; i++) {
    const t = selected[i] * 3;
    out[i * 3] = indices[t]; out[i * 3 + 1] = indices[t + 1]; out[i * 3 + 2] = indices[t + 2];
  }
  return out;
}

function simplifyCarMesh(mesh, target) {
  if (mesh.indices.length <= target * 3) return mesh;
  let indices = mesh.indices;
  const { keep, counts } = carFaceAreas(mesh, indices);
  const fixed = Uint8Array.from(mesh.zones, (z, i) => smallFixture(mesh, counts, i) ? 1 : 0);
  for (const t of keep.values()) {
    for (let j = t * 3; j < t * 3 + 3; j++) fixed[indices[j]] = 1;
  }
  let relaxed = false;
  for (let pass = 0; pass < 12 && indices.length > target * 3; pass++) {
    const next = collapseCarEdges(mesh, indices, target, relaxed, fixed);
    if (next.length > indices.length * (relaxed ? 0.95 : 0.82)) {
      if (relaxed) { indices = next; break; }
      relaxed = true;
    }
    indices = next;
  }
  if (indices.length > target * 3) indices = capCarTriangles(mesh, indices, target);
  return { ...mesh, indices };
}

function buildCarLods(mesh, mid = 45000, far = 12000) {
  const medium = simplifyCarMesh(mesh, mid);
  // Avoid reducing already light legacy meshes.
  return [mesh, medium, mesh.indices.length <= far * 3 * 1.33 ? mesh : simplifyCarMesh(medium, far)];
}

function toMesh(part, label) {
  const mb = new MeshBuilder(part.zones.length + 16, part.indices.length + 16);
  const p = part.positions, n = part.normals, uv = part.uvs;
  for (let i = 0; i < part.zones.length; i++) {
    mb.vertex(p[i * 3], p[i * 3 + 1], p[i * 3 + 2], n[i * 3], n[i * 3 + 1], n[i * 3 + 2],
      uv ? uv[i * 2] : 0, uv ? uv[i * 2 + 1] : 0, part.ao ? part.ao[i] : 1, part.zones[i] / 255, part.parts ? part.parts[i] / 255 : 0, uv ? 1 : 0);
  }
  for (let i = 0; i < part.indices.length; i += 3) mb.tri(part.indices[i], part.indices[i + 1], part.indices[i + 2]);
  return mb.upload(label);
}

function uploadCarLods(lods, label) {
  const mesh = toMesh(lods[0], label);
  const mid = lods[1] === lods[0] ? mesh : { ...mesh, ib: indexBuffer(label + '-mid', lods[1].indices), indexCount: lods[1].indices.length };
  const far = lods[2] === lods[1] ? mid : { ...mesh, ib: indexBuffer(label + '-far', lods[2].indices), indexCount: lods[2].indices.length };
  return [mesh, mid, far];
}

function wheelCylinder(mesh, fallbackRadius) {
  const p = mesh.positions;
  let radius2 = 0, halfWidth = 0;
  for (let i = 0; i < mesh.zones.length; i++) {
    if (mesh.zones[i] !== ZONE.TYRE) continue;
    const j = i * 3;
    const x = p[j], y = p[j + 1], z = p[j + 2];
    radius2 = Math.max(radius2, y * y + z * z);
    halfWidth = Math.max(halfWidth, Math.abs(x));
  }
  return [Math.sqrt(radius2) || fallbackRadius || 0.35, halfWidth || 0.16];
}

async function carTexture(label, format, image, fallback) {
  const d = gpu.device, width = image?.width || 1, height = image?.height || 1;
  const mips = mipCount(width, height);
  const tex = texture(label, format, width, height, {
    mips, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  if (image) {
    d.queue.copyExternalImageToTexture({ source: image }, { texture: tex, premultipliedAlpha: false }, [width, height]);
    if (mips > 1) {
      const pipeline = await fullscreenPipeline('car-texture-mip', WGSL_DOWN_COLOR, [{ format }]);
      const enc = d.createCommandEncoder({ label });
      downsampleMips(enc, tex, pipeline, 0, label);
      d.queue.submit([enc.finish()]);
    }
  } else {
    d.queue.writeTexture({ texture: tex }, new Uint8Array(fallback), { bytesPerRow: 4 }, [1, 1]);
  }
  return tex.createView();
}

class Cars {
  // models: one CarModel or a list of them (each car picks one with setModel; all share the instance buffers)
  constructor(models, count) {
    this.models = Array.isArray(models) ? models : [models];
    this.model = this.models[0]; this.count = count;
    this.modelIndex = new Uint8Array(count);
    this.body = new Float32Array(count * IF);
    this.wheels = new Float32Array(count * 4 * IF);
    this.liveries = new Float32Array(count * CAR_DATA_FLOATS);
    this.wheelShapes = this.models.map((m) => {
      const front = wheelCylinder(m.wheel, m.dims.wheelRadius);
      return [front, m.wheelRear ? wheelCylinder(m.wheelRear, m.dims.wheelRadiusR ?? m.dims.wheelRadius) : front];
    });
    this.wheelSpin = new Float32Array(count * 4);
    this.fresh = new Uint8Array(count).fill(1);
    this.visible = count;
    this.interior = -1;            // index of the car the cockpit camera sits in (-1: none); set by the game each frame
    this.hideHalo = false;
    for (let i = 0; i < count; i++) {
      this.liveries.set(DEFAULT_TYRE, i * CAR_DATA_FLOATS + 16);
      this.setLivery(i, [0.5, 0.5, 0.5], [0.05, 0.05, 0.05], 0);
    }
  }

  async init() {
    const d = gpu.device;
    const usage = GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE;      // the reflection tracer reads the poses
    this.bodyBuf = buffer('car-instances', this.body.byteLength, usage);
    this.wheelBuf = buffer('wheel-instances', this.wheels.byteLength, usage);
    this.liveryBuf = buffer('car-liveries', this.liveries.byteLength, GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE);
    const layout = d.createPipelineLayout({ bindGroupLayouts: [frameBindGroupLayout()] });
    const tex = (binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } });
    const materialLayout = d.createBindGroupLayout({ label: 'car-materials', entries: [
      tex(0), { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } }, tex(2), tex(3),
      { binding: 4, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
    ] });
    const layoutG = d.createPipelineLayout({ bindGroupLayouts: [frameBindGroupLayout(), materialLayout] });
    this.displayTex = texture('car-display', 'rgba8unorm-srgb', DISPLAY_SIZE[0], DISPLAY_SIZE[1], { mips: 3, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
    const maskFormat = 'rgba8unorm', detailFormat = 'rgba8unorm-srgb';
    const [defaultMask, defaultDetail] = await Promise.all([
      carTexture('car-livery-default', maskFormat, null, [255, 0, 0, 0]),
      carTexture('car-detail-default', detailFormat, null, [129, 129, 129, 255]),
    ]);
    const display = this.displayTex.createView(), linear = sampler('linear');
    const inst = {
      arrayStride: IF * 4, stepMode: 'instance',
      attributes: [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15].map((loc, i) => ({ shaderLocation: loc, offset: i * 16, format: 'float32x4' })),
    };
    const buffers = [VERTEX_LAYOUT, inst];
    if (this.models.some(m => m.lampCovers?.indices.length || m.glazing?.indices.length)) {
      const module = shader('car-glazing', WGSL_CAR_LENSES);
      this.lensPipeline = await renderPipeline({
        label: 'car-glazing', layout: 'auto', vertex: { module, entryPoint: 'vs', buffers },
        fragment: { module, entryPoint: 'fs', targets: transparentTargets() },
        primitive: { topology: 'triangle-list', cullMode: 'back' }, depthStencil: DEPTH_READ,
      });
    }
    const decalTargets = GBUFFER_FORMATS.map((format, i) => (i === 2
      ? { format, writeMask: GPUColorWrite.BLUE, blend: { color: { srcFactor: 'zero', dstFactor: 'src' }, alpha: { srcFactor: 'zero', dstFactor: 'one' } } }
      : { format, writeMask: 0 }));
    // One slot per model. Each LOD shares its original vertex buffer and replaces only indices.
    this.slots = await Promise.all(this.models.map(async (m, idx) => {
      // Keep each model's CPU geometry work in its own event-loop task during loading.
      if (idx > 0) await new Promise((resolve) => setTimeout(resolve, 0));
      const tag = m.id || String(idx);
      const bodyLods = buildCarLods(m.body, Math.min(45000, CAR_BLAS_LIMIT));
      const body = uploadCarLods(bodyLods, `car-body-${tag}`);
      const front = uploadCarLods(buildCarLods(m.wheel, 6500, 2400), `car-front-${tag}`);
      const rear = m.wheelRear ? uploadCarLods(buildCarLods(m.wheelRear, 6500, 2400), `car-rear-${tag}`) : front;
      const [mask, detail] = await Promise.all([
        m.textures?.livery ? carTexture(`car-livery-${tag}`, maskFormat, m.textures.livery) : defaultMask,
        m.textures?.detail ? carTexture(`car-detail-${tag}`, detailFormat, m.textures.detail) : defaultDetail,
      ]);
      const materialGroup = d.createBindGroup({ label: `car-materials-${tag}`, layout: materialLayout, entries: [
        { binding: 0, resource: display }, { binding: 1, resource: linear }, { binding: 2, resource: mask },
        { binding: 3, resource: detail }, { binding: 4, resource: { buffer: this.liveryBuf } },
      ] });
      const head = driverHeadRig(m), halo = m.class === 'f1' ? (m.haloPart ?? 5) : 0;
      const shadowMaterial = !!(head || halo);
      const module = shader(`cars-${tag}`, CAR_WGSL(m, head, halo));
      const [pipeG, pipeS] = await Promise.all([
        renderPipeline({
          label: `cars-gbuffer-${tag}`, layout: layoutG, vertex: { module, entryPoint: 'vs', buffers },
          fragment: { module, entryPoint: 'fs_gbuffer', targets: gbufferTargets() },
          primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: DEPTH_MAIN,
        }),
        renderPipeline({
          label: `cars-shadow-${tag}`, layout: shadowMaterial ? layoutG : layout, vertex: { module, entryPoint: 'vs_shadow', buffers },
          fragment: { module, entryPoint: 'fs_shadow', targets: [] },
          primitive: shadowPrimitive('none'), depthStencil: depthShadow(2, 2.2),
        }),
      ]);
      const { min, max } = body[0];
      const radius = Math.max(3.2, Math.hypot(Math.max(-min[0], max[0]), Math.max(0.55 - min[1], max[1] - 0.55), Math.max(-min[2], max[2])));
      const optics = [m.glazing, m.lampCovers].filter(p => p?.indices.length).map((p, i) => toMesh(p, tag + '-glass-' + i));
      return { radius, pipeG, pipeS, module, materialGroup, shadowMaterial, optics, lods: body.map((b, l) => [b, front[l], rear[l]]), reflectionBody: bodyLods[1] };
    }));
    const s0 = this.slots[0];
    this.blas = buildCarBlas(this.slots.map((slot) => slot.reflectionBody));
    for (const slot of this.slots) delete slot.reflectionBody;
    this.pipeD = await renderPipeline({
      label: 'cars-decal', layout,
      vertex: { module: s0.module, entryPoint: 'vs_decal', buffers: [{ ...inst, attributes: inst.attributes.filter((a) => [4, 5, 6, 11].includes(a.shaderLocation)) }] },
      fragment: { module: s0.module, entryPoint: 'fs_decal', targets: decalTargets },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: 'greater' },
    });
  }

  setModel(i, idx) { this.modelIndex[i] = clamp(idx | 0, 0, this.models.length - 1); }
  // Legacy game hook. Every model now stays in the reflection atlas, so switching the lead car needs no rebind.
  setActiveBlas(idx) {
    this.model = this.models[clamp(idx | 0, 0, this.models.length - 1)];
    return false;
  }

  // Linear RGB colours; an optional fourth component sets clearcoat strength (defaults to 1).
  setLiveryColors(i, colors4, tyreColor) {
    const offset = i * CAR_DATA_FLOATS, data = this.liveries;
    for (let k = 0; k < 4; k++) {
      const c = colors4[k], j = offset + k * 4;
      data[j] = c[0]; data[j + 1] = c[1]; data[j + 2] = c[2]; data[j + 3] = c[3] ?? 1;
    }
    if (tyreColor) {
      data[offset + 16] = tyreColor[0]; data[offset + 17] = tyreColor[1]; data[offset + 18] = tyreColor[2];
    }
    this.liveryDirty = true;
  }

  // primary / accent: linear RGB; pattern: livery id 0..5
  setLivery(i, primary, accent, pattern) {
    this.setLiveryColors(i, [primary, accent, primary.map((c) => c * 0.45), accent.map((c, k) => c * 0.8 + primary[k] * 0.2)]);
    this.body[i * IF + 31] = pattern;
  }

  // The steering wheel's display image: `levels` are canvases (or bitmaps) for mip 0, 1, 2 at DISPLAY_SIZE, half and
  // a quarter of it (ui/onboard.js keeps them; drawn at the HUD's rate, uploaded only when they changed).
  updateDisplay(levels) {
    if (!this.displayTex) return;
    for (let m = 0; m < 3 && m < levels.length; m++) {
      gpu.device.queue.copyExternalImageToTexture({ source: levels[m] }, { texture: this.displayTex, mipLevel: m }, [DISPLAY_SIZE[0] >> m, DISPLAY_SIZE[1] >> m]);
    }
  }
  // Called before set(), while the previous body pose and the reset flag are still intact.
  setHead(i, yaw, pitch, roll) {
    const data = this.liveries, offset = i * CAR_DATA_FLOATS;
    const head = offset + HEAD_OFFSET, prev = offset + PREV_HEAD_OFFSET;
    const changed = data[head] !== Math.fround(yaw) || data[head + 1] !== Math.fround(pitch) || data[head + 2] !== Math.fround(roll);
    if (!changed && data[prev] === data[head] && data[prev + 1] === data[head + 1] && data[prev + 2] === data[head + 2]) return;
    if (!this.fresh[i]) data.copyWithin(prev, head, head + 3);
    data[head] = yaw; data[head + 1] = pitch; data[head + 2] = roll;
    if (this.fresh[i]) data.copyWithin(prev, head, head + 3);
    this.liveryDirty = true;
  }

  // Forget the previous pose (after a teleport) so motion vectors do not streak.
  resetMotion(i) { this.fresh[i] = 1; }

  // rs: render state from Car.sampleRender(); brake 0..1 (tail lamps), lights 0..1 (headlamps), glow[4] brake discs 0..1
  set(i, rs, brake, lights, glow) {
    const b = this.body, o = i * IF, q = rs.quat, x = q[0], y = q[1], z = q[2], w = q[3];
    const r00 = 1 - 2 * (y * y + z * z), r01 = 2 * (x * y - w * z), r02 = 2 * (x * z + w * y);
    const r10 = 2 * (x * y + w * z), r11 = 1 - 2 * (x * x + z * z), r12 = 2 * (y * z - w * x);
    const r20 = 2 * (x * z - w * y), r21 = 2 * (y * z + w * x), r22 = 1 - 2 * (x * x + y * y);
    const fresh = this.fresh[i];
    if (!fresh) b.copyWithin(o + 12, o, o + 12);
    b[o] = r00; b[o + 1] = r01; b[o + 2] = r02; b[o + 3] = rs.pos[0];
    b[o + 4] = r10; b[o + 5] = r11; b[o + 6] = r12; b[o + 7] = rs.pos[1];
    b[o + 8] = r20; b[o + 9] = r21; b[o + 10] = r22; b[o + 11] = rs.pos[2];
    if (fresh) b.copyWithin(o + 12, o, o + 12);
    const mi = this.modelIndex[i], dims = this.models[mi].dims;
    b[o + 24] = this.blas?.roots[mi] ?? 0;
    b[o + 25] = this.slots?.[mi].radius ?? 3.2;
    b[o + 27] = brake;
    b[o + 28] = (dims.width || 2) * 0.5;
    const defaultShift = this.models[mi].class === 'f1' ? F1_2030.shiftUpRpm / F1_2030.redline : 0.982;
    b[o + 29] = rs.rpmShiftN > 0 ? rs.rpmShiftN : defaultShift;
    b[o + 30] = (dims.length || 5) * 0.5;
    // active aero channels for the rigged parts (AERO_CHANNELS order); the stand-in's rear wing uses rearWing / airBrake
    const ae = rs.aero;
    if (ae) { b[o + 32] = ae.frontFlap; b[o + 33] = ae.rearWing; b[o + 34] = ae.airBrake; b[o + 35] = ae.lowDrag; }
    // rig channels (RIG_CHANNELS order): steer, rpm, interior, lamp; suspension compressions; mode ([45] hide: left 0)
    b[o + 36] = rs.wheels[0].steer; b[o + 37] = rs.rpmN || 0; b[o + 38] = i === this.interior ? 1 : 0; b[o + 39] = rs.lamp ? rs.lamp + (rs.lampPhase || 0) * 0.999 : 0;
    const halo = i === this.interior && this.hideHalo ? 1 : 0, haloOffset = i * CAR_DATA_FLOATS + HEAD_OFFSET + 3;
    if (this.liveries[haloOffset] !== halo) { this.liveries[haloOffset] = halo; this.liveryDirty = true; }
    for (let k = 0; k < 4; k++) b[o + 40 + k] = rs.wheels[k].comp || 0;
    b[o + 44] = rs.mode || 0;
    b[o + 46] = rs.x0 ?? rs.hazard ?? 0;
    b[o + 47] = rs.door || 0;
    b[o + 31] = Math.floor(b[o + 31]) + clamp(lights, 0, 0.99) * 0.5;
    const wb = this.wheels, shape = this.wheelShapes[mi];
    for (let k = 0; k < 4; k++) {
      // Front instances occupy one contiguous block, with rear instances in the second block.
      const axle = k >> 1, left = (k & 1) === 0;
      const wh = rs.wheels[k], wo = ((axle * this.count + i) * 2 + (k & 1)) * IF;
      const phi = -wh.steer + (left ? Math.PI : 0), a = left ? wh.spin : -wh.spin;
      const last = this.wheelSpin[i * 4 + k];
      let da = fresh ? 0 : a - last;
      this.wheelSpin[i * 4 + k] = a;
      const rate = Math.abs(da);
      // Spokes repeat every 2pi/10: past half of that per frame the true rotation can no longer be reprojected
      // (wagon-wheel aliasing), so the rim is drawn smeared (below) and its motion vector stays within that limit.
      da = clamp(da, -0.3, 0.3);
      if (!fresh) wb.copyWithin(wo + 12, wo, wo + 12);
      const cp = Math.cos(phi), sp = Math.sin(phi);
      const ca = Math.cos(a), sa = Math.sin(a);
      const l00 = cp, l01 = sp * sa, l02 = sp * ca, l11 = ca, l12 = -sa, l20 = -sp, l21 = cp * sa, l22 = cp * ca;
      wb[wo] = r00 * l00 + r02 * l20; wb[wo + 1] = r00 * l01 + r01 * l11 + r02 * l21; wb[wo + 2] = r00 * l02 + r01 * l12 + r02 * l22;
      wb[wo + 4] = r10 * l00 + r12 * l20; wb[wo + 5] = r10 * l01 + r11 * l11 + r12 * l21; wb[wo + 6] = r10 * l02 + r11 * l12 + r12 * l22;
      wb[wo + 8] = r20 * l00 + r22 * l20; wb[wo + 9] = r20 * l01 + r21 * l11 + r22 * l21; wb[wo + 10] = r20 * l02 + r21 * l12 + r22 * l22;
      wb[wo + 3] = wh.pos[0]; wb[wo + 7] = wh.pos[1]; wb[wo + 11] = wh.pos[2];
      if (fresh) {
        wb.copyWithin(wo + 12, wo, wo + 12);
      } else if (rate > 0.3) {
        // High-speed spin clamp: rebuild previous wheel orientation from previous body rotation with clamped spin step
        const ang = a - da, ca0 = Math.cos(ang), sa0 = Math.sin(ang);
        const m01 = sp * sa0, m02 = sp * ca0, m11 = ca0, m12 = -sa0, m21 = cp * sa0, m22 = cp * ca0;
        const p00 = b[o + 12], p01 = b[o + 13], p02 = b[o + 14], p10 = b[o + 16], p11 = b[o + 17], p12 = b[o + 18], p20 = b[o + 20], p21 = b[o + 21], p22 = b[o + 22];
        const t = wo + 12;
        wb[t] = p00 * l00 + p02 * l20; wb[t + 1] = p00 * m01 + p01 * m11 + p02 * m21; wb[t + 2] = p00 * m02 + p01 * m12 + p02 * m22;
        wb[t + 4] = p10 * l00 + p12 * l20; wb[t + 5] = p10 * m01 + p11 * m11 + p12 * m21; wb[t + 6] = p10 * m02 + p11 * m12 + p12 * m22;
        wb[t + 8] = p20 * l00 + p22 * l20; wb[t + 9] = p20 * m01 + p21 * m11 + p22 * m21; wb[t + 10] = p20 * m02 + p21 * m12 + p22 * m22;
      }
      wb[wo + 24] = shape[axle][0]; wb[wo + 25] = shape[axle][1]; wb[wo + 26] = 1;
      wb[wo + 27] = glow ? glow[k] : 0;
      wb[wo + 31] = saturate((rate - 0.16) / 0.3);
    }
    this.fresh[i] = 0;
  }

  get dynamicShadow() { return true; }       // drawn every frame over the cached far shadow cascades

  prepare(renderer, view) {
    const q = gpu.device.queue;
    q.writeBuffer(this.bodyBuf, 0, this.body);
    q.writeBuffer(this.wheelBuf, 0, this.wheels);
    if (this.liveryDirty) {
      q.writeBuffer(this.liveryBuf, 0, this.liveries);
      this.liveryDirty = false;
    }
    // Screen-space radius selects the body and wheel LODs. Shadow silhouettes use at least the mid LOD.
    const lod = this.lod || (this.lod = new Uint8Array(this.count * 2));
    const px = view.proj[5] * 0.5 * view.height, cx = view.pos[0], cy = view.pos[1], cz = view.pos[2];
    for (let i = 0; i < this.visible; i++) {
      const o = i * IF, d = Math.hypot(this.body[o + 3] - cx, this.body[o + 7] - cy, this.body[o + 11] - cz) || 1e-3;
      const r = px * this.body[o + 25] / d;
      lod[i * 2] = r >= LOD_FULL_PX ? 0 : r >= LOD_MID_PX ? 1 : 2;
      lod[i * 2 + 1] = r >= LOD_SHADOW_FULL_PX ? 0 : 1;
    }
    // Per-view culling and runs of consecutive cars with the same model and LOD.
    const views = [view, ...renderer.shadows.views];
    if (!this.runs) this.runs = views.map(() => []);
    for (let v = 0; v < views.length; v++) {
      const V = views[v], runs = this.runs[v], pl = V.planes, pc = V.planeCount, sh = v > 0 ? 1 : 0;
      runs.length = 0;
      for (let i = 0; i < this.visible; i++) {
        const o = i * IF;
        if (!sphereInFrustum(pl, pc, this.body[o + 3], this.body[o + 7] + 0.55, this.body[o + 11], this.body[o + 25])) continue;
        const key = this.modelIndex[i] * 3 + lod[i * 2 + sh], L = runs.length;
        if (L && runs[L - 3] === key && runs[L - 2] + runs[L - 1] === i) runs[L - 1]++;
        else runs.push(key, i, 1);
      }
    }
  }

  drawGlazing(pass, renderer) {
    const runs = this.runs?.[0];
    if (!this.lensPipeline || !runs?.length) return;
    if (this.lensSky !== renderer.atmo.cubeView || this.lensView !== renderer.main.ubo) {
      this.lensSky = renderer.atmo.cubeView;
      this.lensView = renderer.main.ubo;
      this.lensGroup = bindGroup(this.lensPipeline, 0, [this.lensView, this.lensSky, sampler('linear')], 'car-glazing');
    }
    for (let r = 0; r < runs.length; r += 3) {
      const optics = this.slots[Math.floor(runs[r] / 3)].optics;
      if (!optics.length) continue;
      pass.setPipeline(this.lensPipeline);
      pass.setBindGroup(0, this.lensGroup);
      pass.setVertexBuffer(1, this.bodyBuf);
      for (const mesh of optics) {
        pass.setVertexBuffer(0, mesh.vb);
        pass.setIndexBuffer(mesh.ib, 'uint32');
        pass.drawIndexed(mesh.indexCount, runs[r + 2], 0, 0, runs[r + 1]);
      }
    }
  }

  draw(pass, kind, viewIndex = 0) {
    const runs = this.runs ? this.runs[viewIndex] : null;
    if (!runs || !runs.length) return;
    if (kind === 'gbuffer') {
      pass.setPipeline(this.pipeD);
      pass.setVertexBuffer(0, this.bodyBuf);
      for (let r = 0; r < runs.length; r += 3) pass.draw(6, runs[r + 2], 0, runs[r + 1]);
    }
    const shadow = kind === 'shadow';
    for (let mi = 0; mi < this.slots.length; mi++) {
      const slot = this.slots[mi];
      let bound = false;
      for (let l = 0; l < 3; l++) {
        const key = mi * 3 + l, lm = slot.lods[l];
        for (let part = 0; part < 3; part++) {
          const mesh = lm[part], buf = part ? this.wheelBuf : this.bodyBuf, mul = part ? 2 : 1;
          const offset = part === 2 ? this.count * 2 * IF * 4 : 0;
          let set = false;
          for (let r = 0; r < runs.length; r += 3) {
            if (runs[r] !== key) continue;
            if (!bound) {
              pass.setPipeline(shadow ? slot.pipeS : slot.pipeG);
              if (!shadow || slot.shadowMaterial) pass.setBindGroup(1, slot.materialGroup);
              bound = true;
            }
            if (!set) { pass.setVertexBuffer(0, mesh.vb); pass.setVertexBuffer(1, buf, offset); pass.setIndexBuffer(mesh.ib, 'uint32'); set = true; }
            pass.drawIndexed(mesh.indexCount, runs[r + 2] * mul, 0, 0, runs[r + 1] * mul);
          }
          if (!set) break;
        }
      }
    }
  }
}

export { DISPLAY_SIZE, WGSL_CAR_MATERIAL, Cars };
