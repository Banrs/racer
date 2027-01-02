// Car renderer: the field is drawn as instanced draws (bodies, wheels) per CarModel and level of detail (models live in
// the car slot, src/world/carslot.js). The deferred pass applies each model's contact field (carshade.js).
import { bindings, tex2d, read, uniform } from './bindings.js';
import { layoutGroup, gpu, shader, renderPipeline, buffer, vertexBuffer, texture, imageTexture, readTexture, sampler, bindGroup, entryBindGroup, storageBuffer, bindLayout, pipelineLayout } from '../gpu/device.js';
import { V, WGSL_GBUFFER, frameBindGroupLayout, gbufferPipeline, transparentTargets, DEPTH_READ, shadowPipelines, VERTEX_LAYOUT, MODEL, WGSL_WET, WGSL_RAIN_EXPOSURE, MeshBuilder, uploadIndices, WGSL_SHARED, WGSL_GEOMETRY } from './common.js';
import { DISPLAY_SIZE, ATLAS_HEIGHT, PANELS } from '../world/instruments.js';
import { ZONE, AERO_CHANNELS, RIG_CHANNELS } from '../world/carslot.js';
import { sphereInFrustum, clamp, lerp, saturate, smoothstep } from '../core/math.js';
import { buildCarBlas } from './rtscene.js';
import { MAX_CAR_OCC, WGSL_CAR_U } from './carProfile.js';
import { WGSL_SURROUNDINGS } from './surroundings.js';
import { tyreMarks } from './tyremarks.js';
import { wgslHeatTint, heatTint } from './heattint.js';
import { LIVERIES, liveryInk, liveryMarks, liveryWgsl } from './carlivery.js';
import { WGSL_CAR_SURFACE, WGSL_INSTRUMENTS, WGSL_GRILLE } from './carsurface.js';
import { WIPER, cabinMotionWgsl } from './cabinMotion.js';
import { drawFiltered, CarCoverage, canFilterBody, partitionBody, cabinIndices, cabinFits } from './coverage.js';
import { TYRE_REST, WGSL_TYRE } from './tyreshape.js';
import { LOD_COUNT, PACK_LOD, carLevel, carLod, shadowIndices, wheelCylinder, LodFades } from './carlod.js';
import { MIRROR_RGB, MIRROR_RUNS } from './mirrors.js';
import { wiperPeriod, wiperProfileWgsl } from './windscreen.js';
import { BodyWater, WGSL_BODY_WATER, PIN, AIR } from './bodyWater.js';

// Reproject blade contact radii into exterior glazing. Use swept area for distant cars and the fluid solver in
// the cockpit.
function outerWipe(w) {
  if (!w?.reach) return 'fn swept(lp: vec3f, pose: f32, activity: f32) -> f32 { return 0.0; }';
  return `
const contactRadii = array<vec2f,${w.cols}>(${w.reach.map(a => 'vec2f('+a.map(num).join(',')+')').join(',')});
fn swept(lp: vec3f, pose: f32, activity: f32) -> f32 {
  let d = lp - ${vec3(w.pivot)};
  let p = vec2f(d.x, dot(d, ${vec3([0, -w.axis[2], w.axis[1]])}));
  let r = length(p);
  if (p.y < 0.01 || r < 0.05 || abs(activity) < 0.001) { return 0.0; }
  let a = atan2(p.x, p.y) / ${num(w.max)};
  let u = min(abs(a), 1.0) * ${num(w.cols-1)};
  let k = min(u32(u), ${w.cols-2}u);
  let reach = mix(contactRadii[k], contactRadii[k + 1u], u - f32(k));
  let gap = min(min(r - reach.x, reach.y - r), (1.0 - abs(a))*r*${num(w.max)});
  let along = (pose - a) * sign(activity);
  // Distance since contact on the outgoing or returning stroke.
  let age = select(2.0 + sign(activity)*(pose + a), along, along >= 0.0);
  return smoothstep(-0.004, 0.004, gap) * abs(activity) * exp(-0.36 * age);
}`;
}
const WGSL_CAR_LENSES = (rig, wiper, screens) => /* wgsl */`
${WGSL_SHARED}
${WGSL_GBUFFER}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var sky: texture_cube<f32>;
@group(0) @binding(2) var opticalSampler: sampler;
${WGSL_CAR_DATA}
@group(0) @binding(3) var<storage, read> data: array<CarLivery>;
@group(0) @binding(4) var rainOcc: texture_depth_2d;
${WGSL_CAR_U}
@group(0) @binding(5) var<uniform> carU: CarU;
@group(0) @binding(6) var<storage, read> around: array<vec4f>;
${WGSL_SURROUNDINGS}
// The light the pane at p mirrors from direction r. The sky's cube knows only open road in the sun under it: in the shade
// of a stand, and under a rain cloud, that stood as a brown rim round every windscreen. What is below the horizon
// therefore comes from the rays traced about this car, where there are any.
fn mirrored(p: vec3f, r: vec3f, blur: f32, slot: i32) -> vec3f {
  let open = textureSampleLevel(sky, opticalSampler, r, blur).rgb;
  let below = 1.0 - smoothstep(-0.06, 0.08, r.y);
  if (below <= 0.0 || slot < 0) { return open; }
  let car = carU.cars[slot];
  let near = aroundLobe(u32(slot), aroundFrom(p, r, car.origin, car.up));
  return mix(open, near.rgb, below * step(0.5, near.a));
}
${WGSL_RAIN_EXPOSURE}
${wgslCarWater(0, 7, 'opticalSampler')}
${outerWipe(wiper)}
${screens ? WGSL_GRILLE : ''}
${rig}
struct LensIn {
  @builtin(instance_index) id: u32,
  @location(0) pos: vec3f, @location(1) normal: vec4f,
  @location(3) color: vec4f,
  @location(12) aero: vec4f, @location(13) rig0: vec4f,
  @location(14) rig1: vec4f, @location(15) rig2: vec4f,
  @location(4) m0: vec4f, @location(5) m1: vec4f, @location(6) m2: vec4f,
  @location(7) p0: vec4f, @location(8) p1: vec4f, @location(9) p2: vec4f,
}
struct LensV {
  @builtin(position) pos: vec4f, @location(0) world: vec3f, @location(1) n: vec3f,
  @location(2) cur: vec4f, @location(3) prev: vec4f,
  @location(4) @interpolate(flat) zone: u32,
  @location(5) local: vec4f, @location(6) @interpolate(flat) flow: vec4f,
  @location(7) @interpolate(flat) ry: vec3f, @location(8) @interpolate(flat) rz: vec3f,
  @location(9) @interpolate(flat) slot: i32,        // the car's place in CarU, or -1
  @location(10) @interpolate(flat) id: u32,
}
@vertex fn vs(v: LensIn) -> LensV {
  let art = articulate(v.pos, v.normal.xyz, i32(round(v.color.b * 255.0)), v.aero, v.rig0, v.rig1, v.rig2);
  let rp = localPoint(v.m0, v.m1, v.m2, art.p, view.camPos.xyz, view.eyeLo.xyz);
  let pp = localPoint(v.p0, v.p1, v.p2, art.p, view.prevEye.xyz, view.prevEyeLo.xyz);
  let n = vec3f(dot(v.m0.xyz, art.n), dot(v.m1.xyz, art.n), dot(v.m2.xyz, art.n));
  let slot = carSlot(i32(v.id));
  return LensV(projectLocal(view.viewProj, rp), rp + view.camPos.xyz, n, projectLocal(view.viewProjNJ, rp), projectLocal(view.prevViewProjNJ, pp), u32(round(v.color.g * 255.0)),
    vec4f(v.pos, v.rig2.y), data[v.id].flow, vec3f(v.m0.y, v.m1.y, v.m2.y), vec3f(v.m0.z, v.m1.z, v.m2.z), slot, v.id);
}
// What laminated glass passes, along the path the light takes within it
fn throughPane(nv: f32) -> f32 { return pow(0.86, inverseSqrt(1.0 - (1.0 - nv * nv) * 0.444)); }
struct LensOut { @location(0) color: vec4f, @location(1) velocity: vec4f, @location(2) mask: vec4f }
@fragment fn fs(v: LensV) -> LensOut {
  let eye = normalize(view.camPos.xyz - v.world);
  let n0 = normalize(v.n);
  let isCanopy = v.zone == ${ZONE.GLASS}u;
  let f0 = select(0.0387, 0.0426, isCanopy);
  let lp = v.local.xyz;
  let dx = dpdx(lp); let dy = dpdy(lp);
  let fw = max(length(dx), length(dy));
${screens ? `  if (v.zone == ${ZONE.GRILLE}u) {
    let mu = abs(dot(n0, eye));
    let wire = grille(lp, dx, dy, mu);
    // Paint on the expanded metal, lit by the sky and the track. The
    // secondary illumination of the recessed duct is aperture-limited.
    let env = mirrored(v.world, reflect(-eye, n0), 4.0, v.slot);
    let f = 0.066 + 0.3 * pow(1.0 - mu, 5.0);
    let alpha = 1.0 - 0.27 * (1.0 - wire);
    let c = env * f * wire;
    return LensOut(vec4f(hdr3(c * view.preExp.x), alpha), vec4f(velocityFrom(v.cur, v.prev), 0.0, alpha),
                   vec4f(0.0, 0.14 * wire, 0.0, 0.0));
  }
` : ''}
  var n = n0;
  var micro = 0.0;
  var cap = 0.0;
  let onCar = carWater();
  if (onCar > 0.001 && n.y > -0.3) {
    let wet = onCar * smoothstep(-0.3, 0.16, n.y) * rainExposure(v.world, n);
    let water = wet * (1.0 - 0.97 * swept(lp, v.local.w, v.flow.w));
    let axes = mat3x3f(cross(v.ry, v.rz), v.ry, v.rz);
    let w = bodyWater(lp, n0 * axes, fw, i32(v.id), v.flow.z, v.flow.x, water, view.camPos.w);
    let gradient = axes * w.tilt * (0.8 * smoothstep(0.02, 0.2, water));
    n = normalize(n0 + gradient - n0 * dot(n0, gradient));
    micro = w.fine * (1.0 - w.cap);
    cap = w.cap;
  }
  let r = reflect(-eye, n);
  let nv = clamp(dot(n, eye), 0.0, 1.0);
  let fresnel = mix(f0, 0.0204, cap);
  let f = fresnel + (1.0 - fresnel) * pow(1.0 - nv, 5.0);
  let env = mirrored(v.world, r, 0.35 + 2.0 * micro, v.slot);
  let sun = pow(max(0.0, dot(r, view.sunDir.xyz)), 1700.0) * view.sunDir.w;
  var colour = (env + view.sunColor.rgb * (sun * 0.012)) * f;
  if (micro > 0.002) {
    // An unresolved population reflects a broad range of sky directions.
    let wide = textureSampleLevel(sky, opticalSampler, reflect(-eye, n0), 4.6).rgb;
    colour = mix(colour, wide * (0.075 + 0.65 * f), micro);
  }
  let opacity = 1.0 - (1.0 - f) * select(1.0, throughPane(nv), isCanopy);
  return LensOut(vec4f(hdr3(colour * view.preExp.x), opacity), vec4f(velocityFrom(v.cur, v.prev), 0.0, opacity), vec4f(0.0, sat(f * 1.4) * 0.55, 0.0, 0.0));
}

// The same panes from the driver's seat. They mirror the cabin: the dashboard and its lit screens in the windscreen, the
// far door and the driver's arms in the side windows. What of it is on screen is found there, in this frame's light;
// what is behind the seat is as dark as a lined roof.
@group(0) @binding(12) var litTex: texture_2d<f32>;      // the lit surfaces, before the air and the glass
@group(0) @binding(13) var depthTex: texture_depth_2d;
@group(0) @binding(14) var normalTex: texture_2d<f32>;
const CABIN_REACH = 1.7;
fn screenDepth(at: vec2i) -> f32 { return view.camRight.w / max(textureLoad(depthTex, at, 0), 1e-7); }
// The ray from p along r, in the picture: it is walked in even steps across the pixels, from where it starts to where it
// leaves the picture or its reach ends. (Even steps along the ray itself pass half the screen at once near the eye.)
fn cabinSeen(p: vec3f, r: vec3f) -> vec4f {
  let a = view.viewProj * vec4f(p + r * 0.012, 1.0);
  var b = view.viewProj * vec4f(p + r * CABIN_REACH, 1.0);
  let low = view.camRight.w * 1.5;
  if (a.w <= low) { return vec4f(0.0); }
  var cut = 1.0;
  let da = vec4f(a.w - a.x, a.w + a.x, a.w - a.y, a.w + a.y); let db = vec4f(b.w - b.x, b.w + b.x, b.w - b.y, b.w + b.y);
  for (var k = 0; k < 4; k++) { if (db[k] < 0.0) { cut = min(cut, max(da[k], 0.0) / max(da[k] - db[k], 1e-6)); } }
  if (b.w < low) { cut = min(cut, (a.w - low) / (a.w - b.w)); }
  b = mix(a, b, cut);
  let dims = vec2f(textureDimensions(depthTex)); let last = vec2i(dims) - 1;
  // (1/w runs straight across the picture, as depth does)
  let start = vec3f(ndcToUv(a.xy / a.w) * dims, 1.0 / a.w); let span = vec3f(ndcToUv(b.xy / b.w) * dims, 1.0 / b.w) - start;
  let steps = clamp(i32(length(span.xy) / 8.0), 6, 40);
  var before = 0.0; var front = true; var best = vec4f(0.0); var sure = 0.0;
  for (var i = 1; i <= steps; i++) {
    let u = f32(i) / f32(steps);
    let q = start + span * u;
    let behind = 1.0 / q.z - screenDepth(clamp(vec2i(q.xy), vec2i(0), last)) > 0.0;
    // Where the ray goes from before the picture to behind it, it met a surface or slipped past an edge.
    if (front && behind) {
      var lo = before; var hi = u;
      for (var k = 0; k < 5; k++) {
        let m = 0.5 * (lo + hi); let g = start + span * m;
        if (1.0 / g.z - screenDepth(clamp(vec2i(g.xy), vec2i(0), last)) > 0.0) { hi = m; } else { lo = m; }
      }
      let h = start + span * hi; let px = clamp(vec2i(h.xy), vec2i(0), last);
      let z = screenDepth(px);
      // (a dashboard seen at a shallow angle falls away by centimetres from one row of pixels to the next)
      let fall = min(abs(screenDepth(px + vec2i(0, 1)) - z), abs(screenDepth(px - vec2i(0, 1)) - z))
        + min(abs(screenDepth(px + vec2i(1, 0)) - z), abs(screenDepth(px - vec2i(1, 0)) - z));
      let along = abs(1.0 / h.z - 1.0 / (start.z + span.z * lo));
      // What lies past an edge is hidden from the eye. Just behind it, it is more of the same dashboard or the same glove, and
      // the edge stands for it. The further behind, the less is known, and the next crossing may know better.
      let gap = max(1.0 / h.z - z - 0.015 - along - min(1.5 * fall, 0.15), 0.0);
      // (one that looks the other way hides what the ray would show)
      let faces = smoothstep(0.7, 0.3, dot(r, surfaceNormal(textureLoad(normalTex, px, 0))));
      let known = faces * (1.0 - smoothstep(0.02, 0.3, gap));
      if (known > best.a) {
        let at = h.xy / dims; let d = (3.0 + 120.0 * gap) / dims;          // (the less it is known, the softer)
        let edge = min(min(at.x, 1.0 - at.x), min(at.y, 1.0 - at.y));
        // (two faces a few millimetres apart mirror side by side, and a pane is never quite flat)
        let c = textureSampleLevel(litTex, opticalSampler, at + d * vec2f(0.4, 1.0), 0.0).rgb + textureSampleLevel(litTex, opticalSampler, at + d * vec2f(-1.0, 0.4), 0.0).rgb
          + textureSampleLevel(litTex, opticalSampler, at - d * vec2f(0.4, 1.0), 0.0).rgb + textureSampleLevel(litTex, opticalSampler, at - d * vec2f(-1.0, 0.4), 0.0).rgb;
        best = vec4f(c * 0.25, known);
        sure = smoothstep(0.0, 0.07, edge) * (1.0 - smoothstep(0.85, 1.0, hi * cut));
      }
      if (gap <= 0.0 && faces > 0.9) { break; }
    }
    front = !behind;
    before = u;
  }
  return vec4f(best.rgb, best.a * sure);
}
@fragment fn fs_inside(v: LensV) -> LensOut {
  let eye = normalize(view.camPos.xyz - v.world);
  let g = normalize(v.n);
  let n = g * select(-1.0, 1.0, dot(g, eye) > 0.0);
  let nv = clamp(dot(n, eye), 0.0, 1.0);
  // (both faces of the pane mirror)
  let f1 = 0.0426 + 0.9574 * pow(1.0 - nv, 5.0);
  let f = 2.0 * f1 / (1.0 + f1);
  let lining = textureSampleLevel(sky, opticalSampler, vec3f(0.0, 1.0, 0.0), 7.0).rgb * (0.02 * view.preExp.x);
  let seen = cabinSeen(v.world, reflect(-eye, n));
  let c = mix(lining, seen.rgb, seen.a) * f;
  return LensOut(vec4f(hdr3(c), 1.0 - (1.0 - f) * throughPane(nv)), vec4f(0.0), vec4f(0.0, sat(f * 1.4) * 0.55, 0.0, 0.0));
}`;

// A whole reset of the picture's history. A mere step of the render scale also sets resetHistory, but leaves misc2.z at 0.
const isReset = (renderer, view) => !!renderer.resetHistory && view.data?.[V.misc2 + 2] !== 0;

const IF = 48;                 // floats per instance: 3x4 world rows, 3x4 previous rows, two parameter vectors, aero channels, three rig vectors
const WARNING = { YELLOW: 2, 'DOUBLE YELLOW': 3, BLUE: 4 };
const AUX_DISPLAY = 255;       // upload-only tag for secondary display faces, outside the baked material IDs
const PIGMENT = 0.871;
// A pigment that returns one third of the spectrum only (a strong red, green or blue) cannot be that bright, nor is any
// other third quite black: traffic red, RAL 3020, is about 0.53, 0.01, 0.01 (linear).
const ONE_BAND = 0.53;
const FLOW_OFFSET = 44, CAR_DATA_FLOATS = 48;   // keep in sync with WGSL_CAR_DATA, including the reflection pass
const CABIN_OFFSET = 20, PREV_CABIN_OFFSET = 24, DIRT_OFFSET = 27, PREV_ART_OFFSET = 28;
const DEFAULT_TYRE = [0.53, 0.018, 0.013];
// WGSL literals from JS numbers: integers keep a decimal point so they stay f32
const num = (x) => (Number.isInteger(x) ? x.toFixed(1) : String(x));
const vec3 = (a) => `vec3f(${a.map(num).join(', ')})`;

// Sample displacement and pitch along the blade and across the sweep.
// The same small table is used by the standalone inspection viewer.
function wiperWgsl(w) {
  if (!w) return '';
  return `
const contact = array<vec4f, ${w.table.length}>(${w.table.map(row => 'vec4f(' + row.map(num).join(',') + ')').join(',')});
const bladeRest = array<vec2f, ${w.count}>(${w.sections.map(row => 'vec2f(' + row.map(num).join(',') + ')').join(',')});
const wiperYaw = array<f32, ${w.cols}>(${w.yaw.map(num).join(',')});
const lift = array<f32, ${w.cols}>(${w.arms.map(num).join(',')});
fn wipe(r: Art, blade: bool, t: f32) -> Art {
  let pin = ${vec3(w.pivot)};
  let v = abs(t) * ${num(w.cols-1)};
  let row = clamp(i32(v + 0.5), 1, ${w.cols-2});
  let f = v - f32(row);
  let k = vec3f(f*(f-1.0)*0.5, 1.0 - f*f, f*(f+1.0)*0.5);
  var a = r;
  var angle = t * ${num(w.max)};
  if (blade) {
    // Find the foot of this vertex on the parked contact line.
    // The crown, lip and rib all rotate about that same foot.
    let base = ${num(w.start)};
    let spacing = ${num(w.step)};
    let guess = clamp((r.p.z - base) / spacing, 0.0, ${num(w.count-1)});
    let g = min(i32(guess), ${w.count-2});
    let anchor = mix(bladeRest[g], bladeRest[g+1], guess - f32(g));
    let offset = (r.p.y - anchor.x) * 0.5 * sin(2.0 * anchor.y);
    let u = clamp((r.p.z + offset - base) / spacing, 0.0, ${num(w.count-1)});
    let j = min(i32(u), ${w.count-2});
    let i = j + row * ${w.count};
    let l = i - ${w.count};
    let h = i + ${w.count};
    let a0 = contact[l]*k.x + contact[i]*k.y + contact[h]*k.z;
    let a1 = contact[l+1]*k.x + contact[i+1]*k.y + contact[h+1]*k.z;
    let d = mix(a0, a1, u-f32(j));
    let sec = mix(bladeRest[j], bladeRest[j+1], u-f32(j));
    // Rotate both the cross-section and its normals, centred on the
    // contact line. Roll mirrors on the opposite half of the screen.
    let x = vec3f(1,0,0);
    let origin = vec3f(0, sec.x, base + spacing*u);
    a = rotAbout(a, origin, x, sec.y);
    a = rotAbout(a, origin, vec3f(0,0,1), -sign(t)*d.w);
    a = rotAbout(a, origin, x, -sec.y-d.z);
    a.p += vec3f(0, d.y, d.x);
  } else {
    a = rotAbout(r, pin, vec3f(1,0,0), dot(k, vec3f(lift[row-1], lift[row], lift[row+1])));
    angle += sign(t)*dot(k, vec3f(wiperYaw[row-1], wiperYaw[row], wiperYaw[row+1]));
  }
  return rotAbout(a, pin, ${vec3(w.axis)}, angle);
}`;
}

// Unlabelled vertices are normally rigid. A custom model may bind part 0.
function fixedBody(model) {
  return !model.articulations?.some(a => a.part === 0) && model.wiper?.arm !== 0 && model.wiper?.blade !== 0;
}

// Group rig channels once when loading the model. A vertex visits only
// the transforms for its own part, in their original order (e.g. the two
// rear flap hinges and the three slide terms of a front suspension link).
function articulationWgsl(model) {
  const arts = model.articulations || [];
  const w = model.wiper, parts = new Map();
  const append = (part, code) => parts.set(part, (parts.get(part) || '') + '      { ' + code + ' }\n');
  let body = w ? `  if ((part == ${w.arm} || part == ${w.blade}) && r2.y != 0.0) { return wipe(r, part == ${w.blade}, r2.y); }
` : '';
  for (const a of arts) {
    // the channel's value: an aero channel (ch) or a rig channel (r0, r1, r2: RIG_CHANNELS in fours)
    const ai = AERO_CHANNELS.indexOf(a.channel), ri = a.channel === 'wiper' ? -1 : RIG_CHANNELS.indexOf(a.channel);
    const val = a.channel === 'interior' ? 'min(1.0, r0.z)' : ai >= 0 ? `ch[${ai}]` : ri >= 0 ? `r${ri >> 2}[${ri & 3}]` : '';
    if (!val) continue;
    if (a.offset) {
      const d = `${vec3(a.offset)} * ${a.power === 2 ? `${val} * ${val}` : val}`;
      if (a.from && a.to) {
        const e = a.to.map((x, k) => x - a.from[k]), l2 = e[0] * e[0] + e[1] * e[1] + e[2] * e[2] || 1;
        append(a.part, `r = slide(r, ${d}, ${vec3(a.from)}, ${vec3(e.map((x) => x / l2))});`);
      } else {
        append(a.part, `r.p += ${d};`);
      }
      continue;
    }
    const ax = a.axis || [1, 0, 0], l = Math.hypot(ax[0], ax[1], ax[2]) || 1;
    append(a.part, `let ang = mix(${num(a.angle[0])}, ${num(a.angle[1])}, ${val}); r = rotAbout(r, ${vec3(a.pivot)}, ${vec3(ax.map((x) => x / l))}, ang);`);
  }
  if (parts.size) {
    body += '  switch part {\n';
    for (const [part, code] of parts) body += `    case ${part}: {\n${code}    }\n`;
    body += '    default: {}\n  }\n';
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
${wiperWgsl(model.wiper)}
fn articulate(p: vec3f, n: vec3f, part: i32, ch: vec4f, r0: vec4f, r1: vec4f, r2: vec4f) -> Art {
  var r = Art(p, n);
${body && fixedBody(model) ? '  if (part == 0) { return r; }\n' : ''}${body}  return r;
}`;
}

// The steering wheel's screen and shift lights, from the model's anchors (see carslot.js): where the display image
// The same rest-frame anchors that place the LCD locate the printed
// radial graduations on its carbon surround. Distances below are mm.
function dialWgsl(dials) {
  if (!dials?.length) return '';
  return `
fn wheelScale(p: vec3f, footprint: f32) -> f32 {
  let q = 1000.0 * (p - DISP_C);
  let y = normalize(DISP_U); let x = normalize(DISP_R);
  let z = dot(q, cross(x, y));
  if (abs(z + 4.0) > 1.25 || footprint > 0.0035) { return 0.0; }
  let xy = vec2f(abs(dot(x, q)), dot(y, q));
  let centres = array<vec2f, ${dials.length}>(${dials.map(([a,b]) => 'vec2f(' + num(a) + ',' + num(b) + ')').join(', ')});
  var d = xy - centres[0];
  for (var i = 1; i < ${dials.length}; i++) { let e = xy - centres[i]; if (dot(e, e) < dot(d, d)) { d = e; } }
  let radius = length(d);
  if (radius < 14.2 || radius > 17.2) { return 0.0; }
  let pitch = PI / 6.0;
  let a = atan2(d.x, d.y);
  let index = round(a / pitch);
  let tick = abs(a - pitch * index) * radius;
  let major = abs(index) % 3.0 == 0.0;
  let end = select(15.8, 16.6, major);
  let edge = max(tick - select(0.45, 0.8, major), max(14.5 - radius, radius - end));
  let aa = max(0.19, footprint * 475.0);
  return (1.0 - smoothstep(-aa, aa, edge)) * (1.0 - smoothstep(0.0018, 0.0035, footprint));
}`;
}

// maps onto ZONE.DISPLAY triangles (uv from the un-rigged model position, so the image turns with the wheel).
function displayWgsl(model) {
  const A = model.anchors || {}, D = A.wheelDisplay, L = A.shiftLights || [-0.12, 0.12];
  const inv = (a) => { const l2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] || 1; return a.map((x) => x / l2); };
  return `
const DISP_C = ${vec3(D ? D.centre : [0, -100, 0])};
const DISP_R = ${vec3(D ? inv(D.right) : [1, 0, 0])};
const DISP_U = ${vec3(D ? inv(D.up) : [0, 1, 0])};
const LED_X0 = ${num(L[0])}; const LED_X1 = ${num(L[1])}; const LEDS = ${num(A.shiftLamps ?? 15)};
${dialWgsl(D?.dials)}
fn displayUV(lp: vec3f) -> vec2f { let d = lp - DISP_C; return vec2f(dot(d, DISP_R), -dot(d, DISP_U)) * 0.5 + 0.5; }`;
}

// Scanned blacks can fall below 0.1% reflectance. Restore matt trim to 2–5%.
function cabinLight(model) {
  const eye = model.anchors?.driverEye ?? model.anchors?.cockpit;
  const scan = !!model.textures?.detail;
  if (!eye || !(scan || model.id === 'ferrari_296gt3')) return '';
  return `  if (interior && distance(lp, ${vec3(eye)}) < 1.4) {
    // (the carbon and rubber a driver holds are matt: they scatter what the lacquer of the bodywork mirrors)
    if (carbon) { s.albedo *= 0.75; s.roughness = max(s.roughness, 0.52); s.model = 0.0; s.param = 0.0; }
${scan ? `    if (zone == ${ZONE.TRIM}) { s.albedo += 0.026; }
` : ''}  }
`;
}

// The grain of moulded, napped and woven surfaces, as relief. What a pixel cannot show of it is left to the roughness.
const WGSL_GRAIN = /* wgsl */`
struct GrainAxes { q: vec2f, u: vec3f, v: vec3f }
fn grainAxes(lp: vec3f, n: vec3f) -> GrainAxes {
  let a = abs(n);
  if (a.y > max(a.x, a.z)) { return GrainAxes(lp.xz, vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0)); }
  if (a.z > a.x) { return GrainAxes(lp.xy, vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0)); }
  return GrainAxes(lp.zy, vec3f(0.0, 0.0, 1.0), vec3f(0.0, 1.0, 0.0));
}
fn leaned(N: vec3f, toWorld: mat3x3f, g: GrainAxes, slope: vec2f) -> vec3f {
  let t = toWorld * (g.u * slope.x + g.v * slope.y);
  return normalize(N - (t - N * dot(t, N)));
}
// tiles: of the noise per metre; depth: of the relief (m); px: a pixel's footprint (m). The slope and the height
fn grain(g: GrainAxes, tiles: f32, depth: f32, pick: vec4f, px: f32) -> vec3f {
  let mip = log2(max(1.0, px * tiles * 1024.0));
  let e = exp2(mip) / 1024.0;
  let h = dot(textureSampleLevel(noiseTex, sampAniso, g.q * tiles, mip), pick);
  let hu = dot(textureSampleLevel(noiseTex, sampAniso, g.q * tiles + vec2f(e, 0.0), mip), pick);
  let hv = dot(textureSampleLevel(noiseTex, sampAniso, g.q * tiles + vec2f(0.0, e), mip), pick);
  return vec3f(vec2f(hu - h, hv - h) * (depth * tiles / e), h);
}`;

// Shared by the car passes and reflection tracer. The storage layout matches the Cars setters.
const WGSL_CAR_DATA = /* wgsl */`
struct CarLivery {
  c0: vec4f, c1: vec4f, c2: vec4f, c3: vec4f, tyre: vec4f,
  cabin: vec4f,       // brake, throttle and cabin travel (people/cabin.js); hide the halo from the cockpit
  prevCabin: vec3f, grime: f32,
  // last frame's articulation channels (the instance's aero and rig vectors), for the rigged parts' motion vectors
  prevAero: vec4f, prevRig0: vec4f, prevRig1: vec4f, prevRig2: vec4f,
  flow: vec4f,        // how far a runner has come (m), gravity's share of it, the car's speed (m/s), signed wipe strength
}`;
const WGSL_CAR_MATERIAL = /* wgsl */`
${WGSL_CAR_DATA}
fn lampLevel(c1w: f32) -> f32 { return fract(c1w) * 2.0; }
// Lamp luminance in nits, tinted by the lamp's colour, at lamp level l: a lit headlamp matrix cell, the tail lamp, braking.
fn headlampNits(l: f32) -> f32 { return select(0.0, mix(1500.0, 65000.0, l * l), l > 0.0); }
fn tailNits(l: f32) -> f32 { return select(0.0, mix(200.0, 2200.0, l), l > 0.0); }
const BRAKE_NITS = 32000.0;
// FIA rear safety lights (main light + both endplate LEDs show the same pattern, set by vehicle.js _rearLights): 1 steady,
// 3 one flash per second (MGU-K below its permitted power), 4 two flashes per second (MGU-K not deploying). The fraction of the state is this car's phase: each car's controller
// starts its pattern on its own, so the field doesn't blink in unison.
fn rainLed(state: f32, time: f32) -> f32 {
  let t = time + fract(state);
  switch i32(floor(state)) {
    case 1: { return 1.0; }
    case 3: { return 1.0 - step(0.12, fract(t)); }
    case 4: { let c = fract(t); return 1.0 - step(0.10, c) + step(0.22, c) - step(0.32, c); }
    default: { return 0.0; }
  }
}
// FIA F1 C8.12 and B1.8.4. The six warning lamps are normally dark. Blue
// addresses the driver being lapped. Pulse a double yellow twice per second.
fn marshalLed(state: f32, time: f32) -> vec3f {
  if (state > 3.5) { return vec3f(0.025, 0.18, 1.0); }
  if (state > 1.5) { return vec3f(1.0, 0.68, 0.005) * select(1.0, 0.12, state > 2.5 && fract(time * 2.0) >= 0.5); }
  return vec3f(0.0);
}
fn mirrorLed(state: f32, time: f32) -> f32 { return step(0.5, state) * (1.0 - step(0.5, fract(time * 2.0))); }
// The continuous diffuser dims at dusk. Keep its contribution below the cores' bloom shoulder.
fn runningLightNits(level: f32, exposure: f32) -> f32 {
  return smoothstep(0.0, 0.35, level) * clamp(0.30 / max(exposure, 1e-6), 4.0, 8000.0);
}
fn safetyLedNits(exposure: f32) -> f32 { return clamp(1.2 / max(exposure, 1e-6), 6.0, 9500.0); }
`;

const WGSL_CAR_PATTERN = /* wgsl */`
const FACTORY_METAL = 5;      // the pattern of a car in its maker's metallic paint, all in the first colour
fn liveryPattern(c1w: f32) -> i32 { return i32(c1w); }
// Livery: where the accent colour replaces the body colour, by pattern id.
fn livery(lp: vec3f, pat: i32) -> f32 {
  let sill = smoothstep(0.2, 0.17, lp.y);
  if (pat == 0) { return max(sill, smoothstep(-1.72, -1.8, lp.z)); }                                  // accent nose
  if (pat == 1) { return max(sill, smoothstep(0.0, 0.03, lp.y - 0.34 - (lp.z + 0.6) * 0.105)); }         // rising sweep
  if (pat == 2) { return 1.0 - smoothstep(0.17, 0.19, abs(lp.x)); }                                    // centre stripe
  if (pat == 3) { return max(sill, smoothstep(1.2, 1.28, lp.z)); }                                     // accent tail
  if (pat == 4) { return smoothstep(0.0, 0.03, abs(lp.x) - 0.62) * smoothstep(0.3, 0.33, lp.y); }      // accent pods
  if (pat == FACTORY_METAL) { return 0.0; }
  return sill;
}`;

// The water a car carries (bodyWater.js), as the car passes and the glazing bind it.
const wgslCarWater = (group, first, samp) => /* wgsl */`
${bindings({ bw: uniform('BodyWaterU'), bwSurf: tex2d, bwFilm: tex2d, bwCells: read('array<u32>'), bwDrops: read('array<vec4f>') }, first, group)}
${WGSL_BODY_WATER.replaceAll('bwSampler', samp)}
// The weather on a car: the rain falling now, as much as a soaked track carries, and a little road spray while the track is wet.
fn carWater() -> f32 { return max(0.85 * smoothstep(0.0, 0.25, view.misc.z), 0.3 * view.misc.w); }
`;

function wetCarWgsl(model, cabin) {
  const closed = !!(model.interiorCut && cabin);
  const eye = model.anchors?.cockpit ?? model.anchors?.driverEye ?? [0, 0.75, 0.0];
  const clo = closed ? cabin.lo : [0, 0, 0];
  const chi = closed ? cabin.hi : [0, 0, 0];
  const ccut = closed ? cabin.cut : [0, 0, 0, -1];
  return /* wgsl */`
const WET_CLOSED = ${closed ? 'true' : 'false'};
const WET_CAB_LO = vec3f(${num(clo[0] - 0.14)}, ${num(clo[1] - 0.15)}, ${num(clo[2] - 0.08)});
const WET_CAB_HI = vec3f(${num(chi[0] + 0.14)}, ${num(chi[1] + 0.12)}, ${num(chi[2] + 0.25)});
const WET_CAB_CUT = vec4f(${num(ccut[0])}, ${num(ccut[1])}, ${num(ccut[2])}, ${num(ccut[3] - 0.06)});
const WET_EYE = vec3f(${num(eye[0])}, ${num(eye[1])}, ${num(eye[2])});

${WGSL_GRAIN}
${wgslCarWater(1, 8, 'sampClamp')}
fn wetCar(s0: Surface, wp: vec3f, flow: vec4f, lp: vec3f, n0: vec3f, lfw: vec3f, toWorld: mat3x3f, zone: i32, interior: bool, car: i32) -> Surface {
  var s = s0;
  // Never wet interior screens, mirrors, LEDs, gauges, or cockpit hardware
  if (zone == ${ZONE.REARVIEW} || zone == ${ZONE.DISPLAY} || zone == ${ZONE.SHIFTLED} || zone == ${ZONE.MIRROR} || zone == ${ZONE.MIRRORLIGHT} || zone == ${ZONE.STATUSLED}) { return s; }
  if (WET_CLOSED) {
    if (interior && length(lp - WET_EYE) < 1.15 && dot(WET_CAB_CUT.xyz, lp) + WET_CAB_CUT.w < 0.0) { return s; }
  } else if (interior) {
    // Open cockpit: keep the wheel, the recessed tub and its inward-facing walls dry
    let dEye = lp - WET_EYE;
    if (abs(dEye.x) < 0.34 && dEye.y < 0.05 && dEye.z > -0.75 && dEye.z < 0.45) { return s; }
    if (length(dEye) < 0.95 && dot(n0, normalize(vec3f(1e-5) - dEye)) > 0.35) { return s; }
  }
  let wet = wetAmount(s0, wp, true) * carWater() / max(view.misc.w, 0.001);     // (wetAmount carries the track's water)
  if (wet <= 0.001) { return s; }
  let w = bodyWater(lp, n0, max(lfw.x, max(lfw.y, lfw.z)), car, flow.z, flow.x, wet, view.camPos.w);
  // What no rain finds stays dry: the cabin's lining, ducts and arches
  let boxed = WET_CLOSED && all(lp >= WET_CAB_LO) && all(lp <= WET_CAB_HI) && dot(WET_CAB_CUT.xyz, lp) + WET_CAB_CUT.w < 0.0;
  if (w.open <= 0.0 || (boxed && bwPlace(lp, n0).x < 0.5)) { return s; }
  let cap = w.cap;
  let damp = wet * w.open * smoothstep(-0.3, 0.15, n0.y);
  if (s.model != ${MODEL.CLEARCOAT}.0) {
    // Bare and matt parts take the film in: darker, and as smooth as the water over them.
    let rough = smoothstep(0.3, 0.75, s.roughness) * (1.0 - s.metallic);
    s.albedo *= 1.0 - 0.2 * rough * damp;
    s.roughness = mix(s.roughness, mix(0.10, 0.3, rough), damp * 0.65);
  } else {
    // (lacquered or laminate: the water lies over it as a second, flawless coat)
    s.param = max(s.param, max(cap, 0.92 * w.film));
  }
  // A cap is a lens: its own face mirrors the sky, its rim bends the view out to the dark and its middle looks straight down.
  let g = toWorld * w.tilt * 0.62;
  let rim = min(1.0, 0.3 * dot(w.tilt, w.tilt));
  s.N = normalize(s.N + g - s.N * dot(s.N, g));
  s.albedo *= 1.0 - 0.45 * rim * cap;
  s.roughness = mix(s.roughness, min(s.roughness, 0.16), cap * (1.0 - s.metallic));
  // Caps under a pixel throw light every way: the paint under them greys, and the mirror goes out of its coat.
  let fine = w.fine * (1.0 - cap);
  s.albedo = mix(s.albedo, s.albedo * 0.86 + 0.018, fine);
  if (s.model == ${MODEL.CLEARCOAT}.0) { s.param *= 1.0 - 0.75 * fine; }
  return s;
}`;
}

const CAR_WGSL = (model, halo, wiper, cabin) => /* wgsl */`
${WGSL_GEOMETRY}
${WGSL_WET}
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
  @location(2) uvAO: vec3f,
  @location(3) prev: vec3f,                    // previous clip x, y, w
  @location(4) @interpolate(flat) tag: u32,    // zone, flags and car index
  @location(5) @interpolate(flat) state: vec4f, // brake or disc glow, paint/lights or wheel blur, safety LED or tyre data, fade
  @location(6) @interpolate(flat) dial: vec2f,  // wheel radius and half-width, or fraction of shift strip lit
  @location(7) @interpolate(flat) ry: vec3f,
  @location(8) @interpolate(flat) rz: vec3f,
}
${bindings({
  displayTex: tex2d, carSamp: 'sampler', liveryTex: tex2d, detailTex: tex2d,
  liveries: read('array<CarLivery>'),
  tyreTex: tex2d,  // tyremarks.js
  marksTex: tex2d,  // carlivery.js
  displayWas: tex2d,  // the wheel's screen a frame ago
}, 0, 1)}
fn xf(r0: vec4f, r1: vec4f, r2: vec4f, p: vec3f) -> vec3f { return vec3f(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w); }
${articulationWgsl(model)}
${cabinMotionWgsl(model)}
${WGSL_TYRE}
${wiper ? WGSL_WIPER(wiper, cabin) : ''}
// A vertex as its car's rig poses it: by this frame's channels, or (prev) by last frame's, for its motion vector. Posed
// alike in both, a turning steering wheel or a moving flap reads as still and its history ghosts. A wheel's instance
// carries the road under it and the load on its tyre (tyreshape.js) in place of channels.
fn pose(v: VIn, part: i32, car: u32, prev: bool) -> Art {
  if (v.c0.z > 0.5) {
    let plane = select(v.rig1, v.rig2, prev); let load = select(v.aero, v.rig0, prev);
    let q = tyreShape(v.pos, plane, load);
    return Art(q, tyreNormal(v.normal.xyz, v.pos, q, plane, load));
  }
  var art: Art;
  if (prev) {
    let pl = liveries[car];
    art = articulate(v.pos, v.normal.xyz, part, pl.prevAero, pl.prevRig0, pl.prevRig1, pl.prevRig2);
  } else { art = articulate(v.pos, v.normal.xyz, part, v.aero, v.rig0, v.rig1, v.rig2); }
${wiper ? `  if (part == ${WIPER}) {
    let wa = wiperAngle(select(v.rig2.y, liveries[car].prevRig2.y, prev));
    art = Art(wiperTurn(art.p, wa, true), wiperTurn(art.n, wa, false));
  }
` : ''}${model.driverRig ? `  if (cabinPart(part)) { art = cabinMotion(art, part, select(liveries[car].cabin.xyz, liveries[car].prevCabin.xyz, prev)); }
` : ''}  return art;
}
@vertex fn vs(v: VIn) -> VOut {
  let part = i32(v.color.b * 255.0 + 0.5);
  let car = select(v.instance, v.instance / 2u, v.c0.z > 0.5);
  let art = pose(v, part, car, false);
  var prevP = art.p;
  if (${fixedBody(model) ? 'part != 0 || v.c0.z > 0.5' : 'true'}) { prevP = pose(v, part, car, true).p; }
  return projectCar(v, art, prevP, part, car);
}
// The fixed shell has no deformation channels or previous-pose palette lookup.
@vertex fn vs_fixed(v: VIn) -> VOut {
  return projectCar(v, Art(v.pos, v.normal.xyz), v.pos, 0, v.instance);
}
fn projectCar(v: VIn, art: Art, prevP: vec3f, part: i32, car: u32) -> VOut {
  var o: VOut;
  let rp = localPoint(v.m0, v.m1, v.m2, art.p, view.camPos.xyz, view.eyeLo.xyz);
  let pp = localPoint(v.p0, v.p1, v.p2, prevP, view.prevEye.xyz, view.prevEyeLo.xyz);
  let n = art.n;
  o.normal = vec3f(dot(v.m0.xyz, n), dot(v.m1.xyz, n), dot(v.m2.xyz, n));
  o.local = v.pos; o.uvAO = vec3f(v.uv, v.color.r);
  o.pos = projectLocal(view.viewProj, rp);
  o.ry = normalize(vec3f(v.m0.y, v.m1.y, v.m2.y)); o.rz = normalize(vec3f(v.m0.z, v.m1.z, v.m2.z));
  o.prev = projectLocal(view.prevViewProjNJ, pp).xyw;
  let hide = ${halo ? 'hideHalo(part, v.rig0.z, car)' : 'false'};
  // LOD cross-fade (Cars.prepare): c0.z carries the share, scaled by 0.4, about 0 for a body and 2 for a wheel
  let fadeCode = (v.c0.z - select(0.0, 2.0, v.c0.z > 0.5)) * 2.5;
  // These rates and dimensions never coexist on the same draw. Keep the vertex
  // payload small on the very dense cars, including wheels and moving parts.
  o.tag = (car << 13u) | u32(v.color.g * 255.0 + 0.5)
        | select(0u, 256u, v.color.a > 0.5) | select(0u, 512u, hide)
        | select(0u, 1024u, v.rig0.z > 0.5) | select(0u, 2048u, v.rig2.z > 0.5)
        | select(0u, 4096u, part == ${model.articulations?.find(a => a.channel === 'steer')?.part ?? -1});
  o.state = vec4f(v.c0.w, v.c1.w, select(v.rig0.w, v.c1.x, v.c0.z > 0.5), fadeCode);
  o.dial = select(vec2f(v.c1.y, v.rig0.z), v.c0.xy, v.c0.z > 0.5);
  return o;
}
@vertex fn vs_shadow(v: VIn) -> @builtin(position) vec4f {
  let part = i32(v.color.b * 255.0 + 0.5);
  let car = select(v.instance, v.instance / 2u, v.c0.z > 0.5);
${halo ? `  if (hideHalo(part, v.rig0.z, car)) { return vec4f(2.0, 2.0, 0.0, 1.0); }
` : ''}${model.interiorCut ? `  // (the sun shines in through the windows)
  if (i32(v.color.g * 255.0 + 0.5) == ${ZONE.GLASS}) { return vec4f(2.0, 2.0, 0.0, 1.0); }
` : ''}  return view.viewProj * vec4f(xf(v.m0, v.m1, v.m2, pose(v, part, car, false).p), 1.0);
}
${halo ? `fn hideHalo(part: i32, interior: f32, car: u32) -> bool {
  if (part != ${halo} || interior < 0.5) { return false; }
  return liveries[car].cabin.w > 0.5;
}` : ''}

${WGSL_CAR_MATERIAL}
${WGSL_CAR_PATTERN}
// Carbon discs brighten about 90× from 1100 to 1400 K. Tint by glow relative to daylight, retaining the base
// albedo's luminance and the disc's pixel coverage.
fn glowing(s0: Surface, glow: f32, share: f32) -> Surface {
  var s = s0;
  let nits = 6800.0 * exp(16.57 - 23200.0 / (1100.0 + 300.0 * glow)) * smoothstep(0.0, 0.08, glow) * share;
  let base = s.albedo.r;
  let lit = 0.03 * base * view.sunColor.r;
  s.albedo = mix(s.albedo, base * vec3f(1.0, mix(0.037, 0.112, glow), 0.0), nits / (nits + lit + 1.0));
  s.emissive = nits / max(base, 0.02);
  return s;
}
// Fraction of the pixel covered by a tyre groove.
fn grooveCoverage(d: f32, width: f32, span: f32) -> f32 {
  let h = max(0.0005, span) * 0.5;
  return sat((min(d + h, width) - max(d - h, -width)) / (2.0 * h));
}
${WGSL_CAR_SURFACE}
${WGSL_INSTRUMENTS}
${LIVERIES[model.id] ? liveryWgsl(model.id) : ''}${wgslHeatTint(model.id)}
${wetCarWgsl(model, cabin)}
${displayWgsl(model)}

@fragment fn fs_gbuffer(in: VOut, @builtin(front_facing) front: bool) -> GOut {
  var s = surfaceDefault();
  var zone = i32(in.tag & 255u);
  let lp = in.local;
  let localDx = dpdx(lp); let localDy = dpdy(lp);
  // Mips follow the output pixel footprint when upscaling, and the finer scene footprint when supersampling.
  let duv = displayUV(lp);
  let gradScale = min(view.size.xy * view.outSize.zw, vec2f(1.0));
  let dux = dpdx(duv) * gradScale.x; let duy = dpdy(duv) * gradScale.y;
  let uvx = dpdx(in.uvAO.xy) * gradScale.x; let uvy = dpdy(in.uvAO.xy) * gradScale.y;
  let lfw = max(abs(localDx), abs(localDy));                                 // (for the water on the panel, taken before any branch)
  let interior = (in.tag & 1024u) != 0u;
  if (interior && (in.tag & 512u) != 0u) { discard; }
${model.id === 'ferrari_sf26' ? `  // The imported wheel's baked status bars are meshes laid on top
  // of the LCD. Sample the live image continuously across them. Only
  // the bank above the display is the rev strip.
  if (zone == ${ZONE.STATUSLED} || zone == ${ZONE.SHIFTLED}) {
    if (all(abs(duv - 0.5) < vec2f(0.5))) { zone = ${ZONE.DISPLAY}; }
    else if (duv.y < 0.0) { zone = ${ZONE.SHIFTLED}; }
    else if (zone == ${ZONE.SHIFTLED}) { zone = ${ZONE.TRIM}; }
  }
` : ''}
${PANELS[model.id] ? `  let auxiliary = zone == ${AUX_DISPLAY};
  if (auxiliary) { zone = select(${ZONE.TRIM}, ${ZONE.DISPLAY}, interior); }
` : ''}
  // a car changing LOD: the two meshes share the pixels by complementary dither for a moment
  // (carlod.js LodFades, common.js lodFadeKeep)
  // Mirrors select their own mesh independently of the main camera.
  if (view.pad.z < 0.5 && !lodFadeKeep(in.pos.xy, in.state.w)) { discard; }
${model.interiorCut ? `  if (interior && zone == ${ZONE.GLASS}) { discard; }      // seen from the driver's seat: no canopy in the way
` : ''}  s.N = normalize(in.normal);
  s.ao = in.uvAO.z;
  // The fragment has this sample's jittered place on the screen and, in pos.w, one over its depth: its place in the world follows.
  let ndc = uvToNdc(in.pos.xy * view.size.zw) - view.jitter.xy;
  let ray = view.camRight.xyz * (ndc.x * view.misc.x) + view.camUp.xyz * (ndc.y * view.misc.y) + view.camFwd.xyz;
  let toEye = -normalize(ray);
  let toWorld = mat3x3f(cross(in.ry, in.rz), in.ry, in.rz);
  let n0 = s.N * toWorld;                              // the mesh's normal in its own frame
  let lights = lampLevel(in.state.y);
  let palette = liveries[in.tag >> 13u];
  let painted = zone == ${ZONE.PAINT} || zone == ${ZONE.ACCENT};
  let carbon = zone == ${ZONE.CARBON};
${LIVERIES[model.id] ? `  var art = Paintwork(vec4f(0.0, 1.0, 0.0, 0.0), 0.0, 0.0, 0.0);
  if (zone == ${ZONE.PAINT}${LIVERIES[model.id].carbonFrom != null ? ` || (carbon && lp.z > ${num(LIVERIES[model.id].carbonFrom)})` : ''}) { art = paintwork(lp, localDx, localDy, n0, palette.tyre.w); }
` : ''}  if (painted) {
    var k = 1.0;
    if (zone == ${ZONE.PAINT}) { k = livery(lp, liveryPattern(in.state.y)); }
    var paint = mix(palette.c0, palette.c1, k);
${LIVERIES[model.id]?.regions ? `    if (zone == ${ZONE.PAINT}) {
      paint = art.ink.x * palette.c0 + art.ink.y * palette.c1 + art.ink.z * palette.c2 + art.ink.w * palette.c3;
      // (the dark parts are bare or satin black laminate, not lacquered)
      paint.w *= 1.0 - 0.7 * art.ink.x;
    }${LIVERIES[model.id].accent != null ? ` else { paint = palette.c${LIVERIES[model.id].accent}; }` : ''}
` : model.textures?.livery ? `    if (zone == ${ZONE.PAINT} && (in.tag & 256u) != 0u) {
      let w = textureSampleGrad(liveryTex, carSamp, in.uvAO.xy, uvx, uvy);
      let total = dot(w, vec4f(1.0));
      paint = (w.x * palette.c0 + w.y * palette.c1 + w.z * palette.c2 + w.w * palette.c3) / max(total, 1e-5);
      if (total <= 1e-5) { paint = palette.c0; }
    }
` : ''}${LIVERIES[model.id] ? `    if (zone == ${ZONE.PAINT}) { paint = vec4f(lettered(paint.rgb, art, palette.c1.rgb), paint.w); }
` : ''}    s.albedo = paint.rgb;
    // Factory silver: aluminium flakes in a clear binder under the lacquer. The flakes carry the colour, so nearly all of
    // the light is a broad metal lobe that goes dark where the panel faces the dark; there is no chalky white beneath.
    // A team's colours are pigment with a share of mica in it, which deepens them where a panel turns away; white has none.
    let flake = select(0.38 * (1.0 - smoothstep(0.3, 0.6, luma(paint.rgb))), 0.94, zone == ${ZONE.PAINT} && liveryPattern(in.state.y) == FACTORY_METAL);
    s.roughness = 0.42; s.metallic = flake;
    s.model = ${MODEL.CLEARCOAT}.0; s.param = paint.w;
  } else if (zone == ${ZONE.TEX} || zone == ${ZONE.TEXMETAL}) {
    s = pictured(s, textureSampleGrad(detailTex, carSamp, in.uvAO.xy, uvx, uvy).rgb, zone == ${ZONE.TEXMETAL});
    if (interior && zone == ${ZONE.TEX} && (in.tag & 4096u) != 0u) {
      // Pale legends transmit a fraction of the instrument backlight.
      let lo = min(s.albedo.r, min(s.albedo.g, s.albedo.b));
      let hi = max(s.albedo.r, max(s.albedo.g, s.albedo.b));
      let print = smoothstep(0.04, 0.18, lo) * smoothstep(0.50, 0.85, lo / max(0.001, hi));
      s.emissive = print * min(2.0, 0.044 / view.sunColor.w);
    }
  } else if (zone == ${ZONE.CHROME}) {
    s.albedo = vec3f(0.76); s.metallic = 1.0; s.roughness = 0.08;
  } else if (zone == ${ZONE.MIRROR}) {
    // silvered glass, as a polished metal of the mirror's reflectance (mirrors.js): what every car but the one with
    // the camera shows; the followed car's mirrors on screen are drawn over this from their own views
    s.albedo = ${vec3(MIRROR_RGB)}; s.metallic = 1.0; s.roughness = 0.02;
  } else if (zone == ${ZONE.REARVIEW}) {
    // the rear-view camera's screen, dark behind its cover glass (lit from its camera by mirrors.js)
    s.albedo = vec3f(0.008); s.roughness = 0.05; s.model = ${MODEL.CLEARCOAT}.0; s.param = 1.0;
  } else if (zone == ${ZONE.RAINLIGHT} || zone == ${ZONE.MIRRORLIGHT} || zone == ${ZONE.STATUSLED}) {
    let now = view.camPos.w;
    var col = vec3f(1.0, 0.007, 0.004);
    var on = rainLed(in.state.z, now);
    var strength = 1.0;
    if (zone == ${ZONE.MIRRORLIGHT}) { col = vec3f(1.0, 0.32, 0.015); on = mirrorLed(f32((in.tag >> 11u) & 1u), now); strength = 0.65; }
    if (zone == ${ZONE.STATUSLED}) {
      col = marshalLed(in.dial.y, now);
      on = step(0.01, col.r + col.b); strength = 0.55;
      s.param = 0.35 * on;
    }
    s.albedo = mix(col * 0.026 + 0.004, col, on); s.roughness = 0.32;
    s.emissive = safetyLedNits(view.sunColor.w) * strength * on;
  } else if (zone == ${ZONE.MARKER}) {
    s.albedo = vec3f(0.42); s.roughness = 0.74;
  } else if (zone == ${ZONE.TOWSTRAP}) {
    s.albedo = vec3f(0.46, 0.013, 0.009); s.roughness = 0.77;
  } else if (zone == ${ZONE.MACHINED}) {
    s.albedo = vec3f(0.72, 0.74, 0.76); s.metallic = 1.0; s.roughness = 0.31;
${model.anchors?.wheelDisplay?.dials ? `    // Pale index inlays on the real switch meshes.
    if (interior && distance(lp, DISP_C) < 0.13) {
      s.metallic = 0.35; s.roughness = 0.37;
      s.emissive = 0.074 / view.sunColor.w;
    }` : ''}
  } else if (carbon) {
    s = laminate(s, lp, localDx, localDy, n0, normalize(toEye + normalize(view.sunDir.xyz + vec3f(0.0, 1.0, 0.0))) * toWorld, toWorld);
${LIVERIES[model.id]?.carbonFrom != null ? '    s.albedo = lettered(s.albedo, art, palette.c1.rgb); s.metallic *= 1.0 - max(art.white, max(art.body, art.plain));\n' : ''}  } else if (zone == ${ZONE.GLASS}) {
    s.albedo = vec3f(0.005, 0.007, 0.009); s.roughness = 0.04; s.model = ${MODEL.CLEARCOAT}.0; s.param = 1.0;
  } else if (zone == ${ZONE.HEADLIGHT}) {
    // Endurance LED matrix behind a clear lens. The RB17's projectors and the 296's LEDs are
    // modelled one by one: each takes the matrix's mean.
    let cell = ${model.lampsModelled || model.id === 'redbull_rb17' ? '0.65' : 'step(0.22, fract(lp.x * 38.0)) * step(0.26, fract(lp.z * 30.0 + lp.y * 30.0))'};
    s.albedo = mix(vec3f(0.055, 0.068, 0.095), vec3f(0.92, 0.97, 1.0), smoothstep(0.0, 0.35, lights));
    s.roughness = 0.12; s.model = ${MODEL.CLEARCOAT}.0; s.param = 1.0;
    s.emissive = headlampNits(lights) * (0.45 + 0.55 * cell);
  } else if (zone == ${ZONE.DRL}) {
    s.albedo = mix(vec3f(0.08, 0.10, 0.13), vec3f(0.67, 0.83, 1.0), smoothstep(0.0, 0.35, lights));
    s.roughness = 0.31;
    s.emissive = runningLightNits(lights, view.sunColor.w);
  } else if (zone == ${ZONE.TAILLIGHT}) {
    s.albedo = vec3f(1.0, 0.019, 0.008); s.roughness = 0.24;
    let tail = tailNits(lights);
    // A continuous thin strip across the trailing edge needs a bright daylight core
    // against the red paint. Keep the braking jump and the night setting independent.
    s.emissive = mix(${model.id === 'ferrari_499p' ? 'max(tail, 0.92 * runningLightNits(lights, view.sunColor.w))' : 'tail'}, BRAKE_NITS, in.state.x);
  } else if (zone == ${ZONE.DISPLAY}) {
    let scale = vec2f(1.0, ${num(DISPLAY_SIZE[1] / ATLAS_HEIGHT)});
    var uv = duv * scale;
    var dx = dux * scale; var dy = duy * scale;
    var lit = all(abs(duv - 0.5) <= vec2f(0.5));
${PANELS[model.id] ? `    if (auxiliary) { uv = in.uvAO.xy; dx = uvx; dy = uvy; lit = true; }
` : ''}    var img = vec3f(0.0);
    if (lit) { img = textureSampleGrad(displayTex, carSamp, uv, dx, dy).rgb; }
    // 600:1 contrast. Store the transmitted image here. The lighting pass uses
    // a separate, dark reflector for the polariser and cover glass.
    s.albedo = max(img, vec3f(1.0 / 600.0)); s.roughness = 0.35;
    s.emissive = screenNits();
    // Where the picture has just changed (a figure counting), the upscaler must drop what it holds: no motion vector tells
    // it. In the model's parameter, below 0.5, for the lighting pass (its mask's alpha). A coarse level spreads it a little.
    let was = textureSampleLevel(displayWas, carSamp, uv, 0.0).rgb; let now = textureSampleLevel(displayTex, carSamp, uv, 2.0).rgb;
    s.param = 0.04 + 0.36 * smoothstep(0.004, 0.03, dot(abs(now - was), vec3f(0.3333)));
  } else if (zone == ${ZONE.SHIFTLED}) {
    // Count real lenses from left to right. Ferrari GT / LMH wheels use amber before red.
    let u = sat(${model.id === 'ferrari_sf26' ? '(duv.x - 0.0199) / 0.9609' : '(lp.x - LED_X0) / max(LED_X1 - LED_X0, 1e-5)'}) * LEDS;
    let k = min(floor(u), LEDS - 1.0); let cell = fract(u);
${model.id === 'ferrari_sf26' ? `    // The import's lamps are 4 mm squares, in two layers a third of a millimetre apart. The real ones are round, 3.5 mm
    // across at a pitch of 6 mm; what is left of the square is the dark housing.
    let row = select(-0.0885, -0.1, i32(in.tag & 255u) == ${ZONE.SHIFTLED});
    let off = length(vec2f((cell - 0.5) * 5.97, (duv.y - row) * 53.8));
    let soft = max(500.0 * max(lfw.x, lfw.y), 0.05);
    let lamp = 1.0 - smoothstep(1.75 - soft, 1.75 + soft, off);
` : model.anchors?.shiftLamps ? '    let lamp = 1.0;\n' : '    let lamp = step(0.2, cell) * step(cell, 0.8);\n'}    let col = ${model.id === 'ferrari_296gt3' || model.id === 'ferrari_499p'
      ? 'select(select(LED_GREEN, LED_YELLOW, k * 3.0 >= LEDS), LED_RED, k * 3.0 >= LEDS * 2.0 || in.dial.x < 0.0)'
      : 'select(select(LED_GREEN, LED_RED, k * 3.0 >= LEDS), LED_BLUE, k * 3.0 >= LEDS * 2.0)'};
    let on = lamp * step(k + 0.5, LEDS * ${model.id === 'ferrari_296gt3' || model.id === 'ferrari_499p' ? 'abs(in.dial.x)' : 'shiftBar(in.dial.x, view.camPos.w)'});
    s.albedo = mix(vec3f(mix(0.026, ${model.id === 'ferrari_sf26' ? '0.45' : '0.009'}, lamp)), col, step(0.02, on));  // milky white F1 lenses
    s.roughness = mix(0.6, 0.3, lamp);
    s.emissive = on * shiftNits();
    s.param = 0.35 * on;      // limit temporal history on bright, fast-changing lamps
  } else if (zone == ${ZONE.SUEDE}) {
    // Brushed microfibre: the nap lies this way and that in patches a few centimetres across, over a fine grain.
    let mip = log2(max(1.0, length(lfw) * 2048.0));
    let nap = textureSampleLevel(noiseTex, sampAniso, (lp.zy + lp.x * vec2f(0.61, 0.37)) * 3.1, mip).r - 0.5;
    let g = grainAxes(lp, n0); let px = length(lfw);
    let pile = grain(g, 62.0, 0.00022, vec4f(0.0, 0.0, 1.0, 0.0), px);
    s.N = leaned(s.N, toWorld, g, pile.xy);
    // (the fibres' ends catch the light where the cloth turns away)
    let rim = pow(1.0 - sat(dot(s.N, normalize(toEye))), 3.0);
    s.albedo = vec3f(0.019, 0.035, 0.07) * (1.0 + 0.4 * nap + 0.5 * (pile.z - 0.5)) * (1.0 + 1.7 * rim); s.roughness = 0.95;
  } else if (zone == ${ZONE.CAGE}) {
    // Steel tube under a coat of paint, a little uneven from the gun.
    let g = grainAxes(lp, n0); let orange = grain(g, 9.0, 0.00006, vec4f(0.0, 1.0, 0.0, 0.0), length(lfw));
    s.N = leaned(s.N, toWorld, g, orange.xy);
    s.albedo = vec3f(0.34, 0.345, 0.35) * (0.97 + 0.06 * orange.z); s.roughness = 0.55;
  } else if (zone == ${ZONE.FLOCK}) {
    s.albedo = vec3f(0.013) * (1.0 + 0.9 * pow(1.0 - sat(dot(s.N, normalize(toEye))), 4.0)); s.roughness = 1.0;
  } else if (zone == ${ZONE.WEBBING}) {
    // Plain weave: every thread rises over its neighbour and dives under the next.
    let g = grainAxes(lp, n0); let px = length(lfw);
    let w = g.q / 0.0015; let over = (i32(floor(w.x)) + i32(floor(w.y))) % 2 == 0;
    let bend = (fract(w) - 0.5) * (0.9 * (1.0 - smoothstep(0.0004, 0.0012, px)));
    s.N = leaned(s.N, toWorld, g, -select(vec2f(0.35 * bend.x, bend.y), vec2f(bend.x, 0.35 * bend.y), over));
    s.albedo = vec3f(0.014, 0.015, 0.019); s.roughness = 0.58 + 0.16 * smoothstep(0.0004, 0.0012, px);
  } else if (zone >= ${ZONE.SWITCH_BLUE} && zone <= ${ZONE.SWITCH_RED}) {
    var tint = vec3f(0.025, 0.079, 0.82);
    if (zone == ${ZONE.SWITCH_YELLOW}) { tint = vec3f(0.94, 0.83, 0.023); }
    if (zone == ${ZONE.SWITCH_GREEN}) { tint = vec3f(0.018, 0.72, 0.35); }
    if (zone == ${ZONE.SWITCH_CYAN}) { tint = vec3f(0.015, 0.42, 0.94); }
    if (zone == ${ZONE.SWITCH_RED}) { tint = vec3f(0.95, 0.028, 0.036); }
    // The steering wheel's translucent colour collars are lit from underneath, far dimmer than the shift strip beside them.
    // The same colours elsewhere in the cabin are plain plastic.
    let daylight = smoothstep(-0.09, 0.14, view.fog.w);
    s.albedo = mix(tint, vec3f(0.28), 0.105);
    s.roughness = 0.43;
    s.emissive = select(0.0, mix(0.088, 0.16, daylight) / view.sunColor.w, distance(lp, DISP_C) < 0.25);
${model.id === 'ferrari_296gt3' ? `  } else if (zone == ${ZONE.GRILLE}) {
    // Single-layer mirrors keep the area average. The main view
    // composites the strands over the actual engine bay in the lens pass.
    if (front && view.pad.z < 0.5) { discard; }
    s.albedo = vec3f(0.015); s.metallic = 0.84; s.roughness = 0.64; s.ao *= 0.6;
` : ''}  } else if (zone == ${ZONE.TRIM}) {
    // Moulded plastic: a fine pebble grain with a soft sheen, polished here and there by hands and dulled by dust where
    // it lies flat.
    let px = length(lfw); let g = grainAxes(lp, n0);
    let pebble = grain(g, 31.0, 0.00009, vec4f(0.0, 1.0, 0.0, 0.0), px);
    let wear = textureSampleLevel(noiseTex, sampAniso, g.q * 2.3 + 0.17, log2(max(1.0, px * 2355.0)));
    s.N = leaned(s.N, toWorld, g, pebble.xy);
    let dusty = smoothstep(0.55, 0.98, n0.y) * (0.35 + 0.65 * wear.a);
    s.albedo = vec3f(0.027, 0.028, 0.031) * (0.9 + 0.2 * pebble.z) + vec3f(0.010, 0.009, 0.008) * dusty;
    s.roughness = 0.52 + 0.28 * (wear.r - 0.5) + 0.16 * dusty + 0.07 * smoothstep(0.0003, 0.0012, px);
${model.id === 'ferrari_296gt3' ? `    // The imported Bosch bezel has a flat face in place of the two banks of
    // five indicators. Measure in millimetres on that face, outside the LCD.
    let m = (duv - 0.5) * vec2f(152.64, 91.62);
    if (interior && abs(abs(m.x) - 90.0) < 5.0 && abs(m.y + 27.5) < 22.0
      && abs(dot(lp - DISP_C, vec3f(-0.001, 0.169, 0.986))) < 0.001) {
      let slot = round((m.y + 45.7) / 9.1);
      let offset = abs(vec2f(abs(m.x) - 90.0, m.y + 45.7 - slot * 9.1)) - vec2f(2.8, 0.86);
      let edge = max(500.0 * max(lfw.x, lfw.y), 0.04);
      let mask = 1.0 - smoothstep(-edge, edge, max(offset.x, offset.y));
      let bit = u32(m.x > 0.0) + select(0u, 2u, slot == 4.0);
      let on = (slot == 0.0 || slot == 4.0) && ((u32(16.0 * fract(in.state.z)) >> bit) & 1u) != 0u;
      let light = select(vec3f(0.95, 0.012, 1.0), vec3f(0.012, 0.92, 1.0), slot == 4.0);
      s.albedo = mix(s.albedo, select(vec3f(0.006), light, on), mask);
      s.roughness = mix(s.roughness, 0.31, mask);
      s.emissive = select(0.0, shiftNits() * mask, on);
      s.param = select(0.0, 0.35 * mask, on);
    }
` : ''}
  } else if (zone == ${ZONE.TYRE}) {
    let r = length(lp.yz);
    let radial = r / max(in.dial.x, 1e-3);
    let lateral = lp.x / max(in.dial.y, 1e-3);
    // Scrub lines survive rotation, coarse pick-up streaks converge to
    // their ring average as the wheel gains speed. The shoulders collect
    // more dust and are rougher than the polished centre of the slick.
    let rolling = in.state.y;
    let tyre = u32(abs(in.state.z));
    let worn = f32((tyre >> 8u) & 255u) / 255.0;
    let soil = f32(tyre & 255u) / 255.0;
    let design = tyre >> 16u;
    let span = max(length(lfw), 0.0001);
    let slip = textureSampleLevel(noiseTex, sampAniso, vec2f(lp.x * 1.71 + 0.37, 0.617), log2(max(1.0, lfw.x * 1560.0)));
    let pickup = textureSampleLevel(noiseTex, sampAniso, lp.xy * vec2f(2.87, 0.86) + lp.z * vec2f(0.023, 0.975), log2(max(1.0, span * 1780.0)));
    // The tread ends at the corner of the shoulder. Past it the wall is as it left the mould.
    let tread = smoothstep(0.936, 0.95, radial);
    let wear = (slip.g - 0.38) + 0.67 * (slip.r - 0.5) + (pickup.r + pickup.a - 1.1) * (1.0 - rolling);
    let dust = smoothstep(0.48, 0.86, abs(lateral)) * (1.0 - view.misc.w);
    let rubber = vec3f(0.019, 0.0185, 0.019) * (1.0 + 0.5 * wear) + vec3f(0.006, 0.0055, 0.005) * dust;
    s.albedo = mix(vec3f(0.017), rubber, tread);
    // (ground rubber is matt: at 0.64 the sun drew a sheen three times as bright as the rubber itself and the tyres went grey. The
    // wall keeps the satin of its mould.)
    s.roughness = mix(0.66, 0.82 + 0.14 * wear + dust * 0.06, tread);
    // The sidewall: ribs and lettering moulded into the rubber and, on a racing tyre, painted. On a turning wheel they
    // run together into rings. (The RB17's plain sidewall is modelled.)
${model.id === 'redbull_rb17' ? '' : `    let wall = (radial - ${model.class === 'f1' ? '0.655' : '0.7'}) / 0.22;${model.class === 'f1' ? '         // (inside its colour band)' : ''}
    if (tread < 1.0 && wall > 0.0 && wall < 1.0 && abs(lateral) > 0.5) {
      let handed = -sign(lateral);
      let at = vec2f(0.5 + handed * atan2(lp.z, lp.y) / TAU, wall);
      let per = vec2f(1.0 / (TAU * r), 1.0 / (0.22 * in.dial.x));
      let g = vec2f(span * per.x, span * per.y);
      let marks = textureSampleGrad(tyreTex, carSamp, at, vec2f(g.x, 0.0), vec2f(0.0, g.y));
      let ahead = textureSampleGrad(tyreTex, carSamp, at + vec2f(1.0 / 2048.0, 0.0), vec2f(g.x, 0.0), vec2f(0.0, g.y));
      let above = textureSampleGrad(tyreTex, carSamp, at + vec2f(0.0, 1.0 / 64.0), vec2f(g.x, 0.0), vec2f(0.0, g.y));
      let k = 1.0 - tread;
      // (0.9 mm of relief, over the millimetre or so of one texel)
      let rise = vec2f(mix(ahead.r - marks.r, 0.0, rolling) * handed, mix(above.r - marks.r, above.b - marks.b, rolling)) * vec2f(1.0, 0.75) * k;
      s.N = normalize(s.N - rise.x * (lp.y * in.rz - lp.z * in.ry) / max(0.01, r) - rise.y * (lp.y * in.ry + lp.z * in.rz) / max(0.01, r));
      s.roughness += 0.08 * mix(marks.r, marks.b, rolling) * k;
      let paint = mix(marks.g, marks.a, rolling) * k * (1.0 - 0.7 * soil);
      s.albedo = mix(s.albedo, ${model.class === 'f1' ? 'palette.tyre.rgb' : 'vec3f(0.17, 0.165, 0.155)'}, paint * 0.9);
    }`}
    // Rounded edges of longitudinal gutters and swept drainage cuts.
    // The fixed channels remain sharp at speed. Integrate the repeating
    // cuts towards their ring average as the tread crosses the shutter.
    var groove = 0.0;
    if (design >= 2u && tread > 0.0) {
      let fullWet = design == 3u;
      let w = select(0.021, 0.032, fullWet);
      let ax = abs(lateral);
      let px = max(lfw.x / max(in.dial.y, 0.01), 0.006);
      let d = ax - select(0.39, select(0.215, 0.629, ax > 0.422), fullWet);
      let chan = grooveCoverage(d, w, px);
      let lip = (grooveCoverage(d - w, 0.012, px) - grooveCoverage(d + w, 0.012, px)) * sign(lateral);
      let width = select(0.053, 0.078, fullWet);
      var cut = 2.0 * width; var edge = 0.0;
      if (rolling < 1.0 && span < 0.035) {
        let handed = sign(in.state.z);
        let arcs = select(52.0, 44.0, fullWet);
        let phase = atan2(lp.z, lp.y) * (handed * arcs / TAU);
        let wave = fract(phase - ax * (2.2 - 1.2 * ax) + select(0.0, 0.44, lateral < 0.0)) - 0.5;
        let footprint = max(span * arcs / max(TAU * r, 0.1) + abs(2.2 - 2.4 * ax) * px, 0.025);
        let resolve = (1.0 - rolling) * (1.0 - smoothstep(0.43, 0.86, footprint));
        cut = mix(cut, grooveCoverage(wave, width, footprint), resolve);
        edge = (grooveCoverage(wave - width, 0.04, footprint) - grooveCoverage(wave + width, 0.04, footprint)) * resolve * handed;
      }
      let half = smoothstep(0.032, 0.082, ax);
      let block = tread * (1.0 - 0.44 * worn);
      groove = max(chan, cut * half) * block;
      let tangent = (lp.y * in.rz - lp.z * in.ry) / max(0.01, r);
      let bank = cross(in.ry, in.rz) * (lip * (1.0 - cut)) + tangent * (edge * half * (1.0 - chan));
      s.N = normalize(s.N - 0.72 * bank * block);
    }
    // Water on the running surface, independent of the wheel's rotating
    // local up vector. Each corner carries its own rubber wear and dirt.
    let water = view.misc.w;
    let lumps = (pickup.g - 0.414 + pickup.b - 0.5) * (1.0 - rolling);
    let grime = sat(soil * tread * (0.55 + 0.56 * wear + 0.26 * abs(lateral) + lumps * 1.45));
    let film = water * (0.41 + 0.59 * tread);
    let sand = mix(vec3f(0.168,0.126,0.078), vec3f(0.051,0.034,0.021), water);
    s.albedo = mix(s.albedo * (1.0 + 0.31 * worn * tread), sand, grime) * (1.0 - 0.73 * groove) * (1.0 - 0.34 * film);
    s.roughness = mix(s.roughness - 0.082 * worn * tread, 0.336, film) + 0.17 * groove + 0.09 * grime;
    s.fine = 1.0 - 0.58 * groove;
${model.class === 'f1' ? `    let band = smoothstep(0.84, 0.848, radial) * (1.0 - smoothstep(0.872, 0.88, radial));
    let outside = smoothstep(0.35, 0.72, lateral);
    s.albedo = mix(s.albedo, palette.tyre.rgb, band * outside * 0.9);
` : ''}
  } else if (zone == ${ZONE.RIM}) {
    let r = length(lp.yz);
    s.albedo = vec3f(0.3, 0.31, 0.33); s.metallic = 1.0; s.roughness = 0.34;
    if (r > 0.066 && r < 0.212) {
      let t = fract(atan2(lp.y, lp.z) / TAU * 10.0);
      var sp = smoothstep(0.42, 0.58, abs(t - 0.5) * 2.0);
      sp = mix(sp, 0.42, in.state.y);                    // spokes smear into a disc at speed
      s.albedo = mix(vec3f(0.022), s.albedo, sp);
      s.metallic = sp; s.roughness = mix(0.7, 0.34, sp);
      s = glowing(s, in.state.x, 0.76 * (1.0 - sp));
      s.fine = mix(0.45, 1.0, sp);
    }
  } else if (zone == ${ZONE.DISC}) {
    s.albedo = vec3f(0.04, 0.04, 0.045); s.metallic = 0.2; s.roughness = 0.56;
    s = glowing(s, in.state.x, 1.0);
  } else if (zone == ${ZONE.ALLOY}) {
    s.albedo = vec3f(0.34, 0.34, 0.36); s.metallic = 0.94; s.roughness = 0.28;
  } else {
    // dark anodised aluminium
    s.albedo = vec3f(0.105, 0.107, 0.112); s.metallic = 0.85; s.roughness = 0.44;
  }
${heatTint(model.id)}
${model.interiorCut ? `  // the shell seen from inside the cabin: lit as an inner surface, bodywork lined in dark trim
  // (and through its own openings: the back of the paint is bare and dark)
  if (!front && (interior || zone == ${ZONE.PAINT} || zone == ${ZONE.ACCENT})) {
    s.N = -s.N;
    if (zone == ${ZONE.PAINT} || zone == ${ZONE.ACCENT} || zone == ${ZONE.CARBON}) { s.albedo = vec3f(0.022); s.roughness = 0.85; s.metallic = 0.0; s.model = 0.0; s.param = 0.0; }
  }
` : ''}${cabinLight(model)}${model.anchors?.wheelDisplay?.dials ? `
  if (interior && zone == ${ZONE.CARBON}) {
    let ink = wheelScale(lp, length(lfw));
    s.albedo = mix(s.albedo, vec3f(0.68, 0.71, 0.69), ink);
    s.roughness = mix(s.roughness, 0.55, ink); s.metallic *= 1.0 - ink;
    s.emissive = 0.045 * ink / view.sunColor.w;
  }
` : ''}  // Dust accumulates on lower panels and behind the wheel arches.
  let x = abs(lp.x);
  let footprint = max(lfw.x, max(lfw.y, lfw.z));
  if ((painted || (carbon && x > 0.59)) && front && footprint < 0.16 &&
      palette.grime > 0.01 && lp.y < 0.84 && in.pos.w > 0.028) {
    let lower = 1.0 - smoothstep(0.05, 0.84, lp.y);
    let behind = smoothstep(-1.54, -0.9, lp.z);
    let sideRun = smoothstep(0.31, 0.82, x) * behind;
    let frontFace = sat(-dot(s.N, in.rz));
    let t = vec2f(lp.x + lp.z * 0.12, lp.y + lp.z * 0.075) + f32(in.tag >> 13u) * vec2f(0.21, 0.45);
    let mip = log2(max(1.0, footprint * 1030.0));
    let grit = textureSampleLevel(noiseTex, sampAniso, t * vec2f(1.36, 1.79), mip);
    let fleck = 1.0 - smoothstep(0.045, 0.17, grit.g);
    let dirt = sat((palette.grime - 0.01) * (0.22 + 0.92 * sideRun + 0.64 * frontFace) * lower
                  * (0.21 + 0.82 * grit.a + fleck * 3.7)) * smoothstep(0.028, 0.071, in.pos.w);
    let dust = mix(vec3f(0.108, 0.088, 0.065), vec3f(0.027, 0.022, 0.019), view.misc.w);
    s.albedo = mix(s.albedo, dust * (0.45 + 0.95 * grit.r), dirt);
    s.roughness = mix(s.roughness, 0.76, dirt);
    s.metallic *= 1.0 - dirt;
    s.param *= 1.0 - dirt;
  }
  // Rain lies on the outside of the shell. A back face is the shell seen from within (a camera that has passed into
  // the bodywork, or the cabin from the driver's seat), which no rain reaches.
  if (view.misc.w > 0.001 && front && zone != ${ZONE.TYRE} && zone != ${ZONE.GRILLE}) {
    s = wetCar(s, view.camPos.xyz + ray / in.pos.w, palette.flow, lp, n0, lfw, toWorld, zone, interior, i32(in.tag >> 13u));
  }
  return packSurface(s, velocityFrom(vec4f(ndc + view.shift.xy, 0.0, 1.0), vec4f(in.prev.xy, 0.0, in.prev.z)), i32(in.tag >> 13u));
}`;

// One optical draw per visible run. Keep the canopy vertices first in
// their original order so the cockpit rain mask can index the same buffer.
// Cooling screens live in the opaque mesh too for shadows and mirrors.
function lensMesh({ glazing, lampCovers, body }) {
  const screens = body.zones.includes(ZONE.GRILLE);
  if (!glazing?.indices.length && !lampCovers?.indices.length && !screens) return null;
  const mesh = new MeshBuilder();
  for (const part of [glazing, lampCovers, screens ? body : null]) {
    if (!part?.indices.length) continue;
    const { positions: p, normals: n, indices: I, zones, parts } = part;
    const base = mesh.vcount, grid = part === body ? new Map() : null;
    for (let i = 0; i < zones.length; i++) {
      if (grid && zones[i] !== ZONE.GRILLE) continue;
      grid?.set(i, mesh.vcount);
      const j = i * 3;
      mesh.vertex(p[j], p[j+1], p[j+2], n[j], n[j+1], n[j+2], 0, 0, 1, zones[i] / 255, (parts?.[i] || 0) / 255);
    }
    for (let t = 0; t < I.length; t += 3) {
      if (!grid) mesh.tri(base + I[t], base + I[t+1], base + I[t+2]);
      else if (zones[I[t]] === ZONE.GRILLE) mesh.tri(grid.get(I[t]), grid.get(I[t+1]), grid.get(I[t+2]));
    }
  }
  return { mesh, screens, canopy: glazing?.indices.length || 0 };
}

function storageIndices(label, indices) {
  return { ib: buffer(label, new Uint32Array(indices), GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE), indexCount: indices.length, indexFormat: 'uint32' };
}
function toMesh(part, label, bodyModel, storage = false) {
  const vertices = part.zones.length;
  const mb = new MeshBuilder(vertices, 0);
  const p = part.positions, n = part.normals, uv = part.uvs;
  const screens = PANELS[bodyModel?.id], coords = [0, 0];
  // The RB17's six indicator lenses are the only alloy above the screen on the wheel.
  const wheel = bodyModel?.id === 'redbull_rb17' ? bodyModel.articulations.find(a => a.channel === 'steer').part : -1;
  for (let i = 0; i < vertices; i++) {
    let zone = part.zones[i], u = uv ? uv[i * 2] : 0, v = uv ? uv[i * 2 + 1] : 0;
    if (wheel >= 0 && zone === ZONE.ALLOY && part.parts[i] === wheel && p[3 * i + 1] > bodyModel.anchors.wheelDisplay.centre[1] + 0.028) zone = ZONE.STATUSLED;
    if (screens && zone === ZONE.TRIM && !part.parts[i]) {
      const k = 3 * i;
      for (const project of screens) {
        const face = project(coords, p[k], p[k + 1], p[k + 2], n, k);
        if (!face) continue;
        u = coords[0]; v = coords[1];
        if (face === 2) zone = AUX_DISPLAY;
        break;
      }
    }
    mb.vertex(p[i * 3], p[i * 3 + 1], p[i * 3 + 2], n[i * 3], n[i * 3 + 1], n[i * 3 + 2],
      u, v, part.ao ? part.ao[i] : 1, zone / 255, part.parts ? part.parts[i] / 255 : 0, uv ? 1 : 0);
  }
  if (bodyModel && gpu.features.has('indirect-first-instance') && canFilterBody(bodyModel, part, mb.vertexData.byteLength, gpu.limits)) {
    const { indices, rigidCount } = partitionBody(part);
    const seat = cabinIndices(bodyModel.anchors?.driverEye, p, indices, rigidCount);
    const cabinCount = seat?.length || 0;
    const ib = buffer(label + '-ib', (indices.length + cabinCount) * 4, GPUBufferUsage.INDEX | GPUBufferUsage.STORAGE, mapped => {
      const data = new Uint32Array(mapped);
      data.set(indices);
      if (seat) data.set(seat, indices.length);
    });
    return {
      coverageSource: rigidCount > 0, rigidCount, ib, cabinCount,
      vb: buffer(label + '-vb', mb.vertexData, GPUBufferUsage.VERTEX | GPUBufferUsage.STORAGE),
      min: mb.min, max: mb.max, indexCount: part.indices.length, indexFormat: 'uint32',
    };
  }
  if (storage) {
    return {
      coverable: true, min: mb.min, max: mb.max,
      vb: buffer(label + '-vb', mb.vertexData, GPUBufferUsage.VERTEX | GPUBufferUsage.STORAGE),
      ...storageIndices(label + '-ib', part.indices),
    };
  }
  return {
    vb: vertexBuffer(label + '-vb', mb.vertexData), min: mb.min, max: mb.max,
    ...uploadIndices(label + '-ib', part.indices, vertices),
  };
}

// Continuous-phase wiper swing with curved-glass surface projection (hugs curved wraparound canopies).
// Phase (rad) is monotonically integrated on CPU in Cars.prepare() so rain-intensity changes never jump the blade
// and previous-frame motion vectors stay exact (eliminating wiper TAA ghosting).
const WGSL_WIPER = (w, cabin) => {
  const c = cabin?.curve || [0, 0, 0, 0, 0];
  const g = cabin?.glass || [0, 0, 0, 1, -0.5, 0.5, 1, 1];
  return /* wgsl */`
const WIPER_P = vec3f(${w.pivot.map(num).join(', ')});
const WIPER_S = vec3f(${w.s.map(num).join(', ')});
const WIPER_N = vec3f(${w.n.map(num).join(', ')});
const WIPER_GB = vec2f(${num(g[0])}, ${num(g[1])});
const WIPER_C0 = vec4f(${num(c[0])}, ${num(c[1])}, ${num(c[2])}, ${num(c[3])});
const WIPER_C4 = ${num(c[4])};
fn wiperGlassH(u: f32, v: f32) -> f32 {
  let u2 = u * u;
  return WIPER_C0.x + WIPER_C0.y * u2 + WIPER_C0.z * v + WIPER_C0.w * v * v + WIPER_C4 * u2 * v;
}
fn wiperAngle(phase: f32) -> f32 {
  if (phase <= 0.0) { return 0.0; }
  return ${num(w.amp)} * ${wiperProfileWgsl('phase')};
}
// Rotated by d in the glass frame about the pivot, following the curved canopy surface along WIPER_N
fn wiperTurn(p: vec3f, d: f32, pivot: bool) -> vec3f {
  let q = p - select(vec3f(0.0), WIPER_P, pivot);
  let u = q.x; let v = dot(q, WIPER_S); let h = dot(q, WIPER_N);
  let c = cos(d); let s = sin(d);
  let ur = u * c + v * s; let vr = v * c - u * s;
  var dh = 0.0;
  if (pivot) {
    let base = vec3f(0.0, WIPER_GB.x, WIPER_GB.y);
    let po = p - base;
    let u0 = po.x; let v0 = dot(po, WIPER_S);
    let pr = WIPER_P + vec3f(ur, 0.0, 0.0) + WIPER_S * vr - base;
    let u1 = pr.x; let v1 = dot(pr, WIPER_S);
    // Keep spindle end anchored at pivot; apply curved glass offset smoothly along the arm/blade
    let armW = smoothstep(0.04, 0.22, length(vec2f(u, v)));
    dh = clamp(wiperGlassH(u1, v1) - wiperGlassH(u0, v0), -0.14, 0.04) * armW;
  }
  return select(vec3f(0.0), WIPER_P, pivot) + vec3f(ur, 0.0, 0.0) + WIPER_S * vr + WIPER_N * (h + dh);
}`;
};

// A mesh and its coarser levels (carassets.js), which draw the same vertices: [full, medium, far] and, of a dense body, the pack's.
function uploadCarLods(source, label, bodyModel, storage = false) {
  const mesh = toMesh(source, label, bodyModel, storage), out = [mesh];
  source.levels.forEach((indices, l) => {
    const name = label + ['-mid', '-far', '-pack'][l];
    if (!indices) { out.push(out.at(-1)); return; }
    if (!mesh.coverageSource) { out.push({ ...mesh, ...(storage ? storageIndices(name, indices) : uploadIndices(name, indices, source.zones.length)) }); return; }
    const part = partitionBody({ indices, parts: source.parts });
    out.push({ ...mesh, ...storageIndices(name, part.indices), rigidCount: part.rigidCount, cabinCount: 0 });
  });
  return out;
}

// The unspun axle follows the steering and camber. Spin only turns the two columns normal to it.
// Wheel instances hold in rig1 and rig2 the road in wheel space, now and a frame ago, in aero and rig0 the tyre's load.
function wheelPose(wb, wo, body, o, yaw, camber, spin, height) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cc = Math.cos(camber), sc = -Math.sin(camber);
  const ca = Math.cos(spin), sa = Math.sin(spin);
  for (let k = 0; k < 12; k += 4) {
    const i = o + k, j = wo + k;
    const x = body[i] * cy - body[i + 2] * sy, z = body[i] * sy + body[i + 2] * cy;
    const y = body[i + 1] * cc - x * sc;
    wb[j] = x * cc + body[i + 1] * sc;
    wb[j + 1] = y * ca + z * sa;
    wb[j + 2] = z * ca - y * sa;
  }
  wb[wo + 40] = sc; wb[wo + 41] = cc * ca; wb[wo + 42] = -cc * sa; wb[wo + 43] = height;
}

// The two near body meshes use the same full-resolution tyres.
const wheelLevel = l => l === PACK_LOD ? 0 : l;

// The mip level of a car's image that is about 256 texels wide, back on the CPU: { w, h, data (RGBA8) }.
async function smallCopy(tex) {
  const mip = Math.max(0, Math.round(Math.log2(tex.width / 256)));
  return { w: Math.max(1, tex.width >> mip), h: Math.max(1, tex.height >> mip), data: await readTexture(tex, 4, Uint8Array, mip) };
}

class Cars {
  // models: one CarModel or a list of them (each car picks one with setModel; all share the instance buffers)
  constructor(models, count) {
    this.models = Array.isArray(models) ? models : [models];
    this.model = this.models[0]; this.count = count;
    this.modelIndex = new Uint8Array(count);
    this.lod = new Uint8Array(count * 2).fill(2);
    this.forceLod = -1;            // (developer: every car drawn at this LOD; -1 = selected by projected size)
    // body LOD per car with its cross-fade (carlod.js LodFades, common.js lodFadeKeep); snap: settle at the selected
    // LOD without a fade
    this.fades = new LodFades(count, 2, 0.3);
    this.lodSnap = new Uint8Array(count).fill(1);
    this.fadeList = [];            // visible outgoing runs [key, car, 1]
    this.runs = [];
    this.firstDrawRun = new Int32Array(this.models.length * LOD_COUNT);
    this.nextDrawRun = new Int32Array(count);
    // Poses in draw order, then both front wheels per car, then both rears.
    // One transfer and one storage binding for visibility and ray traversal.
    this.poses = new Float32Array(count * 5 * IF);
    this.body = this.poses.subarray(0, count * IF);
    this.wheels = this.poses.subarray(count * IF);
    this.liveries = new Float32Array(count * CAR_DATA_FLOATS);
    this.runoff = new Float64Array(count * 2);
    this.water = new BodyWater();
    this.wind = [0, 0, 0];         // world m/s, and the water thrown up ahead of the followed car (main.js)
    this.spray = 0;
    this.wheelShapes = this.models.map((m) => {
      const front = wheelCylinder(m.wheel, m.dims.wheelRadius);
      return [front, m.wheelRear ? wheelCylinder(m.wheelRear, m.dims.wheelRadiusR ?? m.dims.wheelRadius) : front];
    });
    this.wheelSpin = new Float32Array(count * 4);
    this.wheelTurn = new Float32Array(count * 4);       // how far each turned in the last frame (rad): the motion blur's
    this.fresh = new Uint8Array(count).fill(1);
    this.velocities = Array(count).fill(null);  // world m/s for the rear radar, null for ghosts
    this.yawRates = new Float32Array(count);
    this.visible = count;
    this.cabinCar = -1;            // camera subject in every view, including chase and orbit (game.js)
    this.interior = -1;            // index of the car the cockpit camera sits in (-1: none); set by the game each frame
    this.hideHalo = false;
    this._wiperPhase = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      this.liveries.set(DEFAULT_TYRE, i * CAR_DATA_FLOATS + 16);
      this.setLivery(i, [0.5, 0.5, 0.5], [0.05, 0.05, 0.05], 0);
    }
  }

  async init() {
    const usage = GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE;      // the reflection tracer reads the poses
    this.bodyBuf = buffer('car-instances', this.poses.byteLength, usage);
    this.fading = new Float32Array(this.poses.length);
    this.bodyFade = this.fading.subarray(0, this.body.length);
    this.wheelFade = this.fading.subarray(this.body.length);
    this.bodyFadeBuf = buffer('car-instances-fade', this.fading.byteLength, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    // SSR addresses only the first MAX_CAR_OCC cars. A uniform view leaves a storage slot for panel visibility.
    const paletteSize = Math.max(this.liveries.byteLength, MAX_CAR_OCC * CAR_DATA_FLOATS * 4);
    this.liveryBuf = buffer('car-liveries', paletteSize, GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE | GPUBufferUsage.UNIFORM);
    const tex = (binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } });
    const materialLayout = bindLayout({ label: 'car-materials', entries: [
      tex(0), { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } }, tex(2), tex(3),
      { binding: 4, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } }, tex(5), tex(6), tex(7),
      { binding: 8, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }, tex(9), tex(10),
      ...[11, 12].map((binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } })),
    ] });
    await this.water.init();
    const layoutG = pipelineLayout(frameBindGroupLayout(), materialLayout);
    const lcdUsage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST;
    this.displayTex = texture('car-display', 'rgba8unorm-srgb', DISPLAY_SIZE[0], ATLAS_HEIGHT,
      { mips: 3, usage: lcdUsage | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    this.displayWas = texture('car-display-was', 'rgba8unorm-srgb', DISPLAY_SIZE[0] >> 2, ATLAS_HEIGHT >> 2, { usage: lcdUsage });
    this.displayRows = 0;
    const maskFormat = 'rgba8unorm', detailFormat = 'rgba8unorm-srgb';
    const [defaultMask, defaultDetail, tyres, marks] = await Promise.all([
      imageTexture('car-livery-default', maskFormat, null, [255, 0, 0, 0]),
      imageTexture('car-detail-default', detailFormat, null, [129, 129, 129, 255]),
      imageTexture('tyre-marks', maskFormat, tyreMarks()),
      imageTexture('livery-marks', maskFormat, liveryMarks()),
    ]);
    const display = this.displayTex.createView(), displayWas = this.displayWas.createView(), materialSampler = sampler('anisoClamp');
    const inst = {
      arrayStride: IF * 4, stepMode: 'instance',
      attributes: [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15].map((loc, i) => ({ shaderLocation: loc, offset: i * 16, format: 'float32x4' })),
    };
    const buffers = [VERTEX_LAYOUT, inst];
    // One slot per model. Each LOD shares its original vertex buffer and replaces only indices.
    this.slots = await Promise.all(this.models.map(async (m, idx) => {
      // Keep each model's CPU geometry work in its own event-loop task during loading.
      if (idx > 0) await new Promise((resolve) => setTimeout(resolve, 0));
      const tag = m.id || String(idx);
      const cabin = m.cabin, wiper = cabin?.wiper, body = uploadCarLods(m.body, `car-body-${tag}`, m);
      const wheelStorage = gpu.features.has('indirect-first-instance') && fixedBody(m);
      const front = uploadCarLods(m.wheel, `car-front-${tag}`, null, wheelStorage);
      const rear = m.wheelRear ? uploadCarLods(m.wheelRear, `car-rear-${tag}`, null, wheelStorage) : front;
      const liveryImg = m.textures?.livery, detailImg = m.textures?.detail;
      const [mask, detail] = await Promise.all([
        liveryImg?.width ? imageTexture(`car-livery-${tag}`, maskFormat, liveryImg) : defaultMask,
        detailImg?.width ? imageTexture(`car-detail-${tag}`, detailFormat, detailImg) : defaultDetail,
      ]);
      const colours = await Promise.all([liveryImg?.width ? smallCopy(mask) : null, detailImg?.width ? smallCopy(detail) : null]);
      // Release uploaded ImageBitmap references while keeping truthy flags for shader generation and livery checks.
      if (liveryImg?.close) m.textures.livery = true;
      if (detailImg?.close) m.textures.detail = true;
      // (one for each of the film's two textures, and again once the model's shape is known)
      const materials = (surf) => this.water.filmViews.map((film) => layoutGroup(materialLayout,
        [display, materialSampler, mask, detail, this.liveryBuf, tyres, marks, displayWas, this.water.ubo, surf, film, this.water.cells, this.water.drops], `car-materials-${tag}`));
      const halo = m.class === 'f1' ? (m.haloPart ?? 5) : 0;
      const module = shader(`cars-${tag}`, CAR_WGSL(m, halo, wiper, cabin));
      const geometry = (label, vs) => gbufferPipeline(label, layoutG, module, { vs, buffers });
      const [pipeG, pipeFixed, pipeS] = await Promise.all([
        geometry(`cars-gbuffer-${tag}`, 'vs'),
        body[0].coverageSource ? geometry(`cars-gbuffer-fixed-${tag}`, 'vs_fixed') : null,
        shadowPipelines(`cars-shadow-${tag}`, layoutG, { module, entryPoint: 'vs_shadow', buffers }),
      ]);
      const { min, max } = body[0];
      const radius = Math.max(3.2, Math.hypot(Math.max(-min[0], max[0]), Math.max(0.55 - min[1], max[1] - 0.55), Math.max(-min[2], max[2])));
      const lenses = lensMesh(m), mesh = lenses?.mesh;
      const optics = lenses && { canopy: lenses.canopy, vb: vertexBuffer(tag + '-glass-vb', mesh.vertexData),
        ...uploadIndices(tag + '-glass-ib', mesh.indexData, mesh.vcount) };
      // Exclude instrument and mirror cover glass from the cockpit rain mask.
      let cockpitGlass = null;
      if (m.interiorCut && cabin?.glass) {
        const [by, bz, sy, sz] = cabin.glass;
        const eye = m.anchors?.cockpit ?? m.anchors?.driverEye ?? [0, 0.75, 0];
        const disp = m.anchors?.wheelDisplay?.centre;
        const mBoxes = (m.mirrorOptics || []).map((o) => o.box).filter(Boolean);
        const isExteriorGlass = (cx, cy, cz) => {
          if (cy < by - 0.04) return false;
          if (disp && Math.hypot(cx - disp[0], cy - disp[1], cz - disp[2]) < 0.28) return false;
          for (let b = 0; b < mBoxes.length; b++) {
            const lo = mBoxes[b][0], hi = mBoxes[b][1];
            if (cx >= lo[0] - 0.04 && cx <= hi[0] + 0.04 && cy >= lo[1] - 0.04 && cy <= hi[1] + 0.04 && cz >= lo[2] - 0.04 && cz <= hi[2] + 0.04) return false;
          }
          // Reject any interior instrument glass sitting behind the front windscreen close to the driver
          const h = sz * (cy - by) - sy * (cz - bz);
          if (h < -0.14 && Math.abs(cx) < 0.42 && cz > eye[2] - 0.62) return false;
          return true;
        };
        const glazed = m.glazing?.indices?.length > 0;
        const { positions: P, zones: Z, indices: I } = glazed ? m.glazing : m.body, gi = [];
        for (let t = 0; t < I.length; t += 3) {
          if (!glazed && Z[I[t]] !== ZONE.GLASS && Z[I[t + 1]] !== ZONE.GLASS && Z[I[t + 2]] !== ZONE.GLASS) continue;
          const a = I[t] * 3, b = I[t + 1] * 3, c = I[t + 2] * 3;
          const cx = (P[a] + P[b] + P[c]) / 3, cy = (P[a + 1] + P[b + 1] + P[c + 1]) / 3, cz = (P[a + 2] + P[b + 2] + P[c + 2]) / 3;
          if (isExteriorGlass(cx, cy, cz)) gi.push(I[t], I[t + 1], I[t + 2]);
        }
        if (gi.length) cockpitGlass = { vb: glazed ? optics.vb : body[0].vb, ...uploadIndices(`car-cockpit-glass-${tag}`, new Uint32Array(gi), P.length / 3) };
      }
      let lensPipeline, insidePipeline = null;
      if (optics) {
        const articulations = m.articulations?.filter((a) => m.glazing?.parts?.includes(a.part) || m.lampCovers?.parts?.includes(a.part));
        const module = shader('car-glazing', WGSL_CAR_LENSES(articulationWgsl({ articulations }), m.wiper, lenses.screens));
        lensPipeline = await renderPipeline({
          label: `car-glazing-${tag}`, layout: 'auto', vertex: { module, entryPoint: 'vs', buffers },
          fragment: { module, entryPoint: 'fs', targets: transparentTargets() },
          primitive: { topology: 'triangle-list', cullMode: 'back' }, depthStencil: DEPTH_READ,
        });
        if (optics.canopy && m.interiorCut) insidePipeline = await renderPipeline({
          label: `car-glazing-inside-${tag}`, layout: 'auto', vertex: { module, entryPoint: 'vs', buffers },
          fragment: { module, entryPoint: 'fs_inside', targets: transparentTargets() },
          primitive: { topology: 'triangle-list', cullMode: 'front' }, depthStencil: DEPTH_READ,
        });
      }
      const lods = body.map((b, l) => [b, front[wheelLevel(l)], rear[wheelLevel(l)]]);
      // Same articulated vertices, coarser indices in the outer sun maps.
      const parts = [m.body, m.wheel, m.wheelRear || m.wheel];
      const caster = (bodyCell, tyreCell) => parts.map((mesh, k) => {
        const indices = shadowIndices(mesh, k ? tyreCell : bodyCell, k > 0, !k && m.interiorCut);
        return { vb: lods[0][k].vb, ...uploadIndices(`caster-${tag}-${bodyCell}-${k}`, indices, mesh.zones.length) };
      });
      const mid = caster(0.026, 0.032), far = caster(0.10, 0.066);
      const casters = [lods[1], mid, far, mid];
      const reflection = {
        body: { ...m.body, indices: m.body.levels[0] ?? m.body.indices }, tree: m.tree,
        articulations: m.articulations, livery: colours[0], detail: colours[1],
        ink: LIVERIES[m.id]?.regions ? (x, y, z) => liveryInk(m.id, x, y, z) : null,
      };
      return { radius, lensPipeline, insidePipeline, pipeG, pipeFixed, pipeS, materials, materialGroups: materials(this.water.noShape), optics, cockpitGlass, lods, casters, reflection };
    }));
    this.coverage = await CarCoverage.create(this);
    this.blas = buildCarBlas(this.slots.map((slot) => slot.reflection));
    this.shadeBuf = storageBuffer('car-shades', Float32Array.from(this.models.flatMap((m) => [...m.shade])));
    for (const slot of this.slots) delete slot.reflection;
  }

  setModel(i, idx) { this.modelIndex[i] = clamp(idx | 0, 0, this.models.length - 1); }

  // Linear RGB colours; an optional fourth component sets clearcoat strength (defaults to 1). No pigment returns more than
  // PIGMENT of the light (Filament's upper bound for anything but metal, 240 in sRGB): a colour beyond it keeps its hue.
  setLiveryColors(i, colors4, tyreColor) {
    const offset = i * CAR_DATA_FLOATS, data = this.liveries;
    const paint = (c, j) => {
      const [, mid, high] = [c[0], c[1], c[2]].sort((a, b) => a - b);
      const most = lerp(ONE_BAND, PIGMENT, smoothstep(0.08, 0.6, mid / Math.max(high, 1e-6))), tone = Math.min(1, most / Math.max(high, 1e-6));
      for (let n = 0; n < 3; n++) data[j + n] = Math.max(c[n] * tone, high * tone * 0.015);
    };
    colors4.forEach((c, k) => { paint(c, offset + k * 4); data[offset + k * 4 + 3] = c[3] ?? 1; });
    if (tyreColor) paint(tyreColor, offset + 16);
    this.liveryDirty = true;
  }

  // The race number lettered on the car (carlivery.js).
  setNumber(i, number) { this.liveries[i * CAR_DATA_FLOATS + 19] = number; this.liveryDirty = true; }

  // primary / accent: linear RGB; pattern: livery id 0..5
  setLivery(i, primary, accent, pattern) {
    this.liveries[i * CAR_DATA_FLOATS + DIRT_OFFSET] = 0;
    this.setLiveryColors(i, [primary, accent, primary.map((c) => c * 0.45), accent.map((c, k) => c * 0.8 + primary[k] * 0.2)]);
    this.body[i * IF + 31] = pattern;
  }

  // Upload only the main rows on cars without auxiliary screens.
  updateDisplay(levels, rows = DISPLAY_SIZE[1]) {
    if (!levels || !this.displayTex) return;
    for (let m = 0; m < levels.length; m++) {
      gpu.device.queue.copyExternalImageToTexture({ source: levels[m] }, { texture: this.displayTex, mipLevel: m }, [DISPLAY_SIZE[0] >> m, rows >> m]);
    }
    this.displayRows = rows;
  }

  // After the final view has read both frames, keep just the mip the temporal change mask samples.
  saveDisplay(enc) {
    if (!this.displayRows) return;
    enc.copyTextureToTexture({ texture: this.displayTex, mipLevel: 2 }, { texture: this.displayWas }, [DISPLAY_SIZE[0] >> 2, this.displayRows >> 2]);
    this.displayRows = 0;
  }

  // Called before set(), while the previous body pose and the reset flag are still intact.
  setCabin(i, x, y, z) {
    const data = this.liveries, offset = i * CAR_DATA_FLOATS;
    const now = offset + CABIN_OFFSET, prev = offset + PREV_CABIN_OFFSET;
    const changed = data[now] !== Math.fround(x) || data[now + 1] !== Math.fround(y) || data[now + 2] !== Math.fround(z);
    if (!changed && data[prev] === data[now] && data[prev + 1] === data[now + 1] && data[prev + 2] === data[now + 2]) return;
    if (!this.fresh[i]) data.copyWithin(prev, now, now + 3);
    data[now] = x; data[now + 1] = y; data[now + 2] = z;
    if (this.fresh[i]) data.copyWithin(prev, now, now + 3);
    this.liveryDirty = true;
  }

  // A film of brake dust over a stint, much faster pickup when a tyre
  // leaves the road. Rain washes loose dust off the lower panels. The
  // solution for constant rates over this interval is frame-independent.
  advanceGrime(i, distance, offWheels, wet) {
    if (!(distance > 0)) return;
    const j = i * CAR_DATA_FLOATS + DIRT_OFFSET;
    const pickup = 1 / 16000 + (offWheels || 0) / 290;
    const rate = pickup + wet / 1750;
    const current = this.liveries[j];
    this.liveries[j] = current + (pickup / rate - current) * -Math.expm1(-distance * rate);
    this.liveryDirty = true;
  }

  // Forget the previous pose (after a teleport) so motion vectors do not streak.
  resetMotion(i) { this.fresh[i] = 1; this.lodSnap[i] = 1; }

  // How far a millimetre drop has run in the air of this speed: nothing until the drag breaks its hold (bodyWater.js).
  advanceWater(i, speed, dt) {
    if (!(dt > 0)) return;
    const lv = this.liveries, a = i * CAR_DATA_FLOATS, j = a + FLOW_OFFSET, r = 0.001, air = 0.5 * Math.abs(speed);
    lv[j] = this.runoff[2*i] += dt * Math.min(5.6, Math.max(0, AIR * air * air / r - 0.63 * PIN / (r * r)) * 17400 * r * r);
    lv[j+1] = this.runoff[2*i+1] += dt * 0.022;
    lv[j+2] = Math.abs(speed);
    const delta = this.body[i * IF + 45] - lv[a + PREV_ART_OFFSET + 13];
    lv[j+3] = Math.abs(delta) > 1e-5 ? Math.sign(delta) : lv[j+3] * Math.exp(-dt / 0.48);
    this.liveryDirty = true;
  }

  // Car.sampleRender pose, normalized brake and headlamps, and four disc glow levels (0–1).
  set(i, rs, brake, lights, glow, tyres = null) {
    this.velocities[i] = rs.velocity;
    this.yawRates[i] = rs.yawRate || 0;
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
    // Resolve the fractional strip once per car so illumination matches
    // the discrete count on this wheel. A negative fill marks the shift point.
    const lamps = this.models[mi].anchors?.shiftLamps ?? 15;
    const rpm = (rs.rpmN || 0) / (rs.rpmShiftN > 0 ? rs.rpmShiftN : 0.98);
    b[o + 29] = rpm >= 1 ? -1 : Math.min(1, Math.max(0, Math.round(lamps * (rpm - 0.815) / 0.178) / lamps));
    b[o + 30] = (dims.length || 5) * 0.5;
    // last frame's articulation channels (32-47) kept for the rigged parts' motion vectors (CarLivery.prevAero..prevRig2):
    // copied before this frame's are written, or after them when the pose was reset
    if (!fresh) this._keepArt(i);
    // active aero channels for the rigged parts (AERO_CHANNELS order)
    const ae = rs.aero;
    if (ae) { b[o + 32] = ae.frontFlap; b[o + 33] = ae.rearWing; b[o + 34] = ae.airBrake; b[o + 35] = ae.lowDrag; }
    // rig channels (RIG_CHANNELS order): steer, rpm, interior, lamp; suspension compressions; right door; wiper; hazard; left door
    b[o + 36] = rs.wheels[0].steer; b[o + 37] = rs.rpmN || 0; b[o + 38] = i === this.interior ? WARNING[rs.marshal] ?? 1 : 0;
    b[o + 39] = (rs.lamp || 0) + (rs.lockMask ? rs.lockMask / 16 : (rs.lampPhase || 0) * 0.999);
    const halo = i === this.interior && this.hideHalo ? 1 : 0, haloOffset = i * CAR_DATA_FLOATS + CABIN_OFFSET + 3;
    if (this.liveries[haloOffset] !== halo) { this.liveries[haloOffset] = halo; this.liveryDirty = true; }
    for (let k = 0; k < 4; k++) b[o + 40 + k] = rs.wheels[k].comp || 0;
    b[o + 44] = rs.passengerDoor || 0;
    b[o + 45] = this.models[mi].wiper ? rs.wiper || 0 : rs.mode || 0;
    b[o + 46] = rs.hazard || 0;
    b[o + 47] = rs.door || 0;
    if (fresh) this._keepArt(i);
    b[o + 31] = Math.floor(b[o + 31]) + clamp(lights, 0, 0.99) * 0.5;
    const wb = this.wheels, shape = this.wheelShapes[mi];
    const compound = tyres?.compound.id;
    const tread = compound === 'wet' ? 2 : compound === 'inter' ? 1 : 0;
    for (let k = 0; k < 4; k++) {
      // Front instances occupy one contiguous block, with rear instances in the second block.
      const axle = k >> 1, left = (k & 1) === 0;
      const wh = rs.wheels[k], wo = this.wheelAt(i, k);
      const phi = -wh.steer + (left ? Math.PI : 0), a = left ? wh.spin : -wh.spin;
      const last = this.wheelSpin[i * 4 + k];
      let da = fresh ? 0 : a - last;
      this.wheelSpin[i * 4 + k] = a;
      const rate = this.wheelTurn[i * 4 + k] = Math.abs(da);
      // Spokes repeat every 2pi/10: past half of that per frame the true rotation can no longer be reprojected
      // (wagon-wheel aliasing), so the rim is drawn smeared (below) and its motion vector stays within that limit.
      da = clamp(da, -0.3, 0.3);
      if (!fresh) {
        wb.copyWithin(wo + 12, wo, wo + 12); wb.copyWithin(wo + 44, wo + 40, wo + 44); wb.copyWithin(wo + 36, wo + 32, wo + 36);
      }
      const camber = (axle ? dims.camberR : dims.camberF) ?? 0;
      const radius = axle ? dims.wheelRadiusR ?? dims.wheelRadius : dims.wheelRadius;
      const press = clamp(wh.press || 0, -TYRE_REST, 0.04), side = clamp(wh.side || 0, -0.05, 0.05);
      wheelPose(wb, wo, b, o, phi, camber, a, radius - press);
      wb[wo + 32] = TYRE_REST + press; wb[wo + 33] = left ? -side : side; wb[wo + 34] = shape[axle][2]; wb[wo + 35] = shape[axle][0];
      wb[wo + 3] = wh.pos[0]; wb[wo + 7] = wh.pos[1]; wb[wo + 11] = wh.pos[2];
      if (fresh) {
        wb.copyWithin(wo + 12, wo, wo + 12); wb.copyWithin(wo + 44, wo + 40, wo + 44); wb.copyWithin(wo + 36, wo + 32, wo + 36);
      } else if (rate > 0.3) {
        // Advance only the spin in the previous frame, preserving its steer, camber and body pose.
        const angle = a - da - last, c = Math.cos(angle), s = Math.sin(angle);
        for (const row of [wo + 12, wo + 16, wo + 20, wo + 44]) {      // the pose's three rows, and the road with them
          const y = wb[row + 1], z = wb[row + 2];
          wb[row + 1] = y * c + z * s;
          wb[row + 2] = z * c - y * s;
        }
      }
      wb[wo + 24] = shape[axle][0]; wb[wo + 25] = shape[axle][1]; wb[wo + 26] = 2;     // (> 0.5: a wheel; 2 +- 0.4 share: its LOD fade)
      wb[wo + 27] = glow ? glow[k] : 0;
      // Wheel instances have no body half-width (c1.x). All fields fit
      // exactly in a float. The sign reverses the spin on the left axle end.
      const condition = tyres?.wear ? Math.round(tyres.wear[k] * 255) * 256 + Math.round(tyres.dirt[k] * 255) : 0;
      wb[wo + 28] = (left ? -1 : 1) * ((1 + tread) * 65536 + condition);
      wb[wo + 31] = saturate((rate - 0.16) / 0.3);
    }
    this.fresh[i] = 0;
  }

  wheelAt(i, k) { return (((k >> 1) * this.count + i) * 2 + (k & 1)) * IF; }      // where wheel k of car i starts in `wheels`

  // Keep car i's articulation channels (instance floats 32-47) as last frame's in its livery data.
  _keepArt(i) {
    const lv = this.liveries, b = this.body, pa = i * CAR_DATA_FLOATS + PREV_ART_OFFSET, o = i * IF;
    for (let k = 0; k < 16; k++) if (lv[pa + k] !== b[o + 32 + k]) { lv[pa + k] = b[o + 32 + k]; this.liveryDirty = true; }
  }

  get dynamicShadow() { return true; }       // drawn every frame over the cached far shadow cascades
  // Bounding spheres (x, y, z, r, pushed onto out) of every car as the shadow passes draw it: about the point 0.55 m
  // up the car's own axis, the body's radius and room for the wheels and moving aero (renderer._dynamicSpheres)
  shadowSpheres(out) {
    const B = this.body;
    for (let i = 0; i < this.visible; i++) {
      const o = i * IF, r = (this.slots?.[this.modelIndex[i]]?.radius ?? 3.2) + 0.75;
      out.push(B[o + 3] + B[o + 1] * 0.55, B[o + 7] + B[o + 5] * 0.55, B[o + 11] + B[o + 9] * 0.55, r);
    }
  }

  // Cross-fade projected body and wheel LODs. Instance float 26 (c0.z) and the outgoing copy hold complementary
  // dither shares. Shadow LOD is independent.
  _selectLods(renderer, view) {
    const lod = this.lod, camera = view.world, F = this.fades, B = this.body, WB = this.wheels, n = this.count;
    // Bodies and wheels share a projected radius, at the output resolution (the upscaler restores its detail).
    const focal = view.proj[5] * 0.5;
    const visualPx = focal * Math.max(renderer.outH, view.height), shadowScale = focal * view.height / 480;
    const cx = view.pos[0], cy = view.pos[1], cz = view.pos[2];
    const dt = Number.isFinite(renderer.dt) ? renderer.dt : view.data[V.camFwd + 3], snapAll = isReset(renderer, view);
    this.fadeList.length = 0;
    for (let i = 0; i < this.visible; i++) {
      const o = i * IF, radius = B[o + 25];
      const dx = B[o + 3] - cx, dy = B[o + 7] - cy, dz = B[o + 11] - cz;
      const distance = Math.sqrt(dx * dx + dy * dy + dz * dz);
      const depth = -(dx * camera[8] + dy * camera[9] + dz * camera[10]);
      const pack = this.slots?.[this.modelIndex[i]]?.lods?.[PACK_LOD];
      // Taking control or changing the followed car must cancel even an in-flight opponent fade.
      const subject = i === this.cabinCar;
      const target = this.forceLod >= 0 ? this.forceLod : subject ? 0 : carLevel(distance, depth, radius, visualPx, F.cur[i], !!pack);
      if (subject || snapAll || this.lodSnap[i]) { F.reset(i, target); this.lodSnap[i] = 0; } else F.update(i, target, dt);
      const samples = F.samples(i);
      lod[i * 2] = F.cur[i];
      lod[i * 2 + 1] = subject ? 0 : distance <= shadowScale * radius ? (pack ? PACK_LOD : 0) : 1;
      // the share codes: +share on the incoming draw, -share on the outgoing copy (never 0 while fading: 0 = no fade)
      const fading = samples > 0 && samples < 16, share = fading ? samples / 16 : 0;
      B[o + 26] = share * 0.4;
      const w0 = (i * 2) * IF, w1 = ((n + i) * 2) * IF;
      const sameWheels = fading && wheelLevel(F.cur[i]) === wheelLevel(F.prev[i]);
      WB[w0 + 26] = WB[w0 + IF + 26] = WB[w1 + 26] = WB[w1 + IF + 26] = sameWheels ? 2 : 2 + share * 0.4;
      if (!fading) continue;
      this.bodyFade.set(B.subarray(o, o + IF), o); this.bodyFade[o + 26] = -share * 0.4;
      if (sameWheels) continue;
      for (let k = 0; k < 4; k++) {
        const wo = (k & 2 ? w1 : w0) + (k & 1) * IF;
        this.wheelFade.set(WB.subarray(wo, wo + IF), wo); this.wheelFade[wo + 26] = 2 - share * 0.4;
      }
    }
  }

  // The water on the followed car moves on before its panels are drawn.
  _wet(renderer, enc) {
    const i = this.cabinCar, W = this.water, slot = i >= 0 && i < this.visible ? this.slots[this.modelIndex[i]] : null;
    const velocity = this.velocities[i], rate = renderer.rainRate || 0;
    if (!slot || !velocity || renderer.room || renderer.wetness <= 0.001 || !W.enabled) W.stop();
    else {
      W.set({ car: i, key: this.modelIndex[i] + ':' + i, shape: this._shapeOf(slot), rows: this.body.subarray(i * IF, i * IF + 12),
        velocity, wind: this.wind, rate, spray: this.spray, dt: renderer.simDt ?? renderer.dt });
    }
    W.run(enc);
  }

  // The unfolded bodywork of a model, from its full mesh and its glass, the first time it stands in the rain.
  _shapeOf(slot) {
    if (slot.shape) return slot.shape;
    const body = slot.lods[0][0];
    slot.shape = this.water.unfold([body, ...(slot.optics ? [slot.optics] : [])], body.min, body.max, String(this.slots.indexOf(slot)));
    slot.materialGroups = slot.materials(slot.shape.view);
    slot.lensSky = null;                         // (its glazing binds the shape too)
    return slot.shape;
  }

  prepare(renderer, view, enc) {
    const q = gpu.device.queue;
    if (renderer.wetness > 0.001) for (let i = 0; i < this.visible; i++) this._shapeOf(this.slots[this.modelIndex[i]]);
    this._wet(renderer, enc);
    // Smooth continuous per-car wiper phase integration, on game time (frozen in a paused race, as the beads it wipes),
    // snapping prev = cur on a history reset (a mere step of the render scale is none)
    const rain = renderer.rain || 0, gameDt = renderer.simDt ?? renderer.dt;
    const rawDt = Number.isFinite(gameDt) ? gameDt : view.data[V.camFwd + 3];
    const dt = Number.isFinite(rawDt) ? Math.min(Math.max(rawDt, 0), 0.05) : 1 / 60;
    const omega = (2 * Math.PI) / wiperPeriod(rain), run = rain >= 0.02;
    const snap = isReset(renderer, view);
    const B = this.body, lv = this.liveries, TAU = Math.PI * 2;
    for (let i = 0; i < this.visible; i++) {
      const m = this.models[this.modelIndex[i]];
      if (!m.cabin?.wiper || m.wiper) continue;   // authored sweep is in channel 9 already
      // (the phase stays > 0 while the wipers run; 0 is parked. They start from the park pose, or from a seeded phase
      // on a reset, and finish their half-stroke when the rain ends: the blade passes the park pose at pi and 2 pi)
      let prev = this._wiperPhase[i], cur = 0;
      if (run) {
        if (!(prev > 0)) { cur = (snap ? ((i * 0.618) % 1) * TAU : 0) + 1e-4; prev = cur; }
        else { cur = prev + omega * dt; if (cur >= TAU) cur -= TAU; if (cur <= 0) cur = 1e-4; }
        if (snap) prev = cur;
      } else if (prev > 0 && !snap) {
        cur = prev + omega * dt;
        if (cur >= (prev < Math.PI ? Math.PI : TAU)) cur = 0;
      } else prev = 0;
      this._wiperPhase[i] = cur;
      const o = i * IF, pa = i * CAR_DATA_FLOATS + PREV_ART_OFFSET + 13;
      if (lv[pa] !== prev) { lv[pa] = prev; this.liveryDirty = true; }
      B[o + 45] = cur;
    }
    this._selectLods(renderer, view);
    q.writeBuffer(this.bodyBuf, 0, this.poses);
    if (this.liveryDirty) {
      q.writeBuffer(this.liveryBuf, 0, this.liveries);
      this.liveryDirty = false;
    }
    const lod = this.lod, fades = this.fades;
    const seat = this.interior, mi = this.modelIndex[seat];
    this.seatDraw = seat === this.cabinCar && lod[2 * seat] === 0 && this.coverage?.meshes[mi]?.cabinCount
      && cabinFits(this.models[mi].anchors.driverEye, view, B, seat * IF) ? seat : -1;
    this._cull(0, view, (i) => {
      // Skip submitting a mesh while the entire tile belongs to the
      // other one. Keep the continuous blend clock for reversals.
      const samples = fades.samples(i);
      if (!samples) return fades.prev[i];
      if (samples < 16) this.fadeList.push(this.modelIndex[i] * LOD_COUNT + fades.prev[i], i, 1);
      return lod[i * 2];
    });
    // Far shadow cascades (v >= 3: cascades 2-3, 150-750 m) use LOD 2; near cascades use the close or medium mesh.
    const shadows = renderer.shadows.views, sunUp = view.data[V.sunDir + 3];
    for (let v = 1; v <= shadows.length; v++) {
      if (sunUp) this._cull(v, shadows[v - 1], (i) => (v >= 3 ? 2 : lod[i * 2 + 1]));
      else this.runs[v] = [];
    }
    if (this.fadeList.length) {
      q.writeBuffer(this.bodyFadeBuf, 0, this.fading);
    }
    this.cover(enc, view);
  }

  cover(enc, view, v = 0) {
    this.coverage?.prepare(enc, view, this.runs[v], v ? undefined : this.fadeList);
  }

  // The cars in view v's frustum, as runs [key, first car, count] of consecutive cars with the same model and level(i).
  _cull(v, view, level, exclude = -1) {
    const runs = this.runs[v] ??= [], B = this.body;
    runs.length = 0;
    for (let i = 0; i < this.visible; i++) {
      const o = i * IF, L = runs.length;
      if (i === exclude || !sphereInFrustum(view.planes, view.planeCount, B[o + 3], B[o + 7] + 0.55, B[o + 11], B[o + 25])) continue;
      const key = this.modelIndex[i] * LOD_COUNT + level(i);
      const split = !v && (i === this.seatDraw || i - 1 === this.seatDraw);
      if (L && !split && runs[L - 3] === key && runs[L - 2] + runs[L - 1] === i) runs[L - 1]++;
      else runs.push(key, i, 1);
    }
  }

  // The light starts inside the lens. Exclude its own shell, including the splitter below it.
  // This temporary run list is consumed before the mirrors build theirs.
  drawLamp(pass, view, owner) {
    // The five-tap shadow filter resolves the body silhouette at medium LOD. Keep a
    // neighbouring hypercar's million-triangle cockpit out of both depth passes.
    this.cullView(view, MIRROR_RUNS, view.width * view.projNJ[0] / 2, 110, owner);
    this.draw(pass, 'lamp', MIRROR_RUNS);
  }

  // Use projected size capped at the mirror half-diagonal. Start hysteresis at main LOD and omit the 16 m
  // full-detail override, even for the car carrying this mirror.
  cullView(view, v, pxRad, pxMax, exclude) {
    const B = this.body, P = view.pos;
    this._cull(v, view, (i) => {
      if (this.forceLod >= 0) return this.forceLod;
      const o = i * IF, prev = this.lod[i * 2];
      const dist = Math.hypot(B[o + 3] - P[0], B[o + 7] - P[1], B[o + 11] - P[2]);
      const level = carLod(Infinity, Math.min(pxRad * B[o + 25] / Math.max(dist, 0.01), pxMax), prev === PACK_LOD ? 0 : prev);
      return level || !this.slots[this.modelIndex[i]].lods[PACK_LOD] ? level : PACK_LOD;
    }, exclude);
  }

  // Rain exclusion hull from cabin glass. Rows 0..11 map world to car. Low/high bounds start at 12/16, 15 flags
  // a closed cabin, and 20..23 is the windscreen plane (negative inside).
  cabinOf(i, out) {
    out[15] = 0;
    if (i < 0 || i >= this.count) return false;
    const c = this.models[this.modelIndex[i]].cabin;
    if (!c) return false;
    const b = this.body, o = i * IF;
    for (let a = 0; a < 3; a++) {
      const x = b[o + a], y = b[o + 4 + a], z = b[o + 8 + a];
      out[a * 4] = x; out[a * 4 + 1] = y; out[a * 4 + 2] = z;
      out[a * 4 + 3] = -(x * b[o + 3] + y * b[o + 7] + z * b[o + 11]);
    }
    out.set(c.lo, 12); out[15] = 1; out.set(c.hi, 16); out.set(c.cut, 20);
    return true;
  }

  // For closed cabins, keep the cabinOf transform. Glass foot and slope (yz) at 12..15, u range, length and
  // valid flag at 16..19. Blade pivot, length, swing and park angle (+u from vertical) at 20..24. Slot 25
  // selects fitted phase (1) or authored pose (2) for 26..27 (current, previous). Radius at 28, then
  // inner/outer pairs at sweep start and midpoint.
  glassOf(i, out) {
    if (!this.cabinOf(i, out) || !this.models[this.modelIndex[i]].cabin.glass) return false;
    const c = this.models[this.modelIndex[i]].cabin, w = c.wiper;
    out.set(c.glass, 12);
    const rig = this.models[this.modelIndex[i]].wiper;
    out[26] = this.body[i * IF + 45];
    out[27] = this.liveries[i * CAR_DATA_FLOATS + PREV_ART_OFFSET + 13];
    out[28] = 0;
    if (rig?.reach) {
      // Same quadratic interpolation as wipe() in the vertex shader. Both poses
      // come from the animation, including manual On, the return to park and pause.
      const current = out[26], previous = out[27];
      const reach = (pose, inner, outer) => {
        const v = Math.abs(pose) * (rig.cols - 1);
        const j = clamp(Math.round(v), 1, rig.cols - 2), t = v - j;
        for (let k = 0; k < 2; k++) {
          out[k === 0 ? inner : outer] = rig.reach[j - 1][k] * t * (t - 1) * 0.5
            + rig.reach[j][k] * (1 - t * t) + rig.reach[j + 1][k] * t * (t + 1) * 0.5;
        }
      };
      reach(current, 28, 22);
      reach(previous, 29, 30);
      reach((current + previous) * 0.5, 31, 32);
      out[20] = rig.pivot[0];
      out[21] = (rig.pivot[1] - out[12]) * out[14] + (rig.pivot[2] - out[13]) * out[15];
      out[23] = rig.max; out[24] = 0; out[25] = 2;
    } else if (w) {
      out[20] = w.u; out[21] = w.v; out[22] = w.len; out[23] = w.amp; out[24] = w.park; out[25] = 1;
    } else {
      out.fill(0, 20);
    }
    return true;
  }
  cockpitGlassOf(i) {
    if (i < 0 || i >= this.count || !this.slots) return null;
    const mi = this.modelIndex[i], slot = this.slots[mi], c = this.models[mi].cabin;
    if (!slot?.cockpitGlass || !c?.glass) return null;
    return { mesh: slot.cockpitGlass, bodyBuf: this.bodyBuf, instance: i, glass: c.glass, windows: c.windows, curve: c.curve, rigged: !!this.models[mi].wiper };
  }

  hasGlazing() {
    const runs = this.runs?.[0];
    if (!runs?.length) return false;
    for (let r = 0; r < runs.length; r += 3) {
      const slot = this.slots[Math.floor(runs[r] / LOD_COUNT)];
      if (slot.lensPipeline) return true;
    }
    return false;
  }

  drawGlazing(pass, renderer) {
    const runs = this.runs?.[0];
    if (!runs?.length) return;
    for (let r = 0; r < runs.length; r += 3) {
      const mi = Math.floor(runs[r] / LOD_COUNT), slot = this.slots[mi], { lensPipeline, optics } = slot;
      if (!lensPipeline) continue;
      if (slot.lensSky !== renderer.atmo.cubeView || slot.lensView !== renderer.main.ubo || slot.lensRain !== renderer.textures.rainOccView) {
        slot.lensSky = renderer.atmo.cubeView;
        slot.lensView = renderer.main.ubo;
        slot.lensRain = renderer.textures.rainOccView;
        const W = this.water;
        slot.lensGroups = W.filmViews.map((film) => bindGroup(lensPipeline, 0, [slot.lensView, slot.lensSky, sampler('linear'), this.liveryBuf, slot.lensRain, renderer.carUbo,
          renderer.ssr.surroundings.buffer, W.ubo, slot.shape?.view ?? W.noShape, film, W.cells, W.drops], 'car-glazing'));
      }
      pass.setPipeline(lensPipeline);
      pass.setBindGroup(0, slot.lensGroups[this.water.flip]);
      pass.setVertexBuffer(1, this.bodyBuf);
      const start = runs[r + 1], count = runs[r + 2];
      const cutInterior = this.interior >= start && this.interior < start + count && this.models[mi].interiorCut;
      const { vb, ib, indexFormat, canopy, indexCount } = optics;
      pass.setVertexBuffer(0, vb);
      pass.setIndexBuffer(ib, indexFormat);
      if (!canopy || !cutInterior) pass.drawIndexed(indexCount, count, 0, 0, start);
      else {
        const before = this.interior - start, after = count - before - 1;
        if (before) pass.drawIndexed(indexCount, before, 0, 0, start);
        if (indexCount > canopy) pass.drawIndexed(indexCount - canopy, 1, canopy, 0, this.interior);
        if (after) pass.drawIndexed(indexCount, after, 0, 0, this.interior + 1);
        if (slot.insidePipeline) this._drawInside(pass, renderer, slot, canopy);
      }
    }
  }

  // The followed car's own panes, from its seat.
  _drawInside(pass, renderer, slot, canopy) {
    const pipe = slot.insidePipeline, W = this.water;
    const key = [renderer.litView, renderer.depthView, renderer.main.ubo, renderer.atmo.cubeView];
    if (!slot.insideKey || key.some((k, i) => k !== slot.insideKey[i])) {
      slot.insideKey = key;
      slot.insideGroup = entryBindGroup(pipe, [renderer.main.ubo, renderer.atmo.cubeView, sampler('linear'), this.liveryBuf, renderer.textures.rainOccView, renderer.carUbo,
        renderer.ssr.surroundings.buffer, W.ubo, W.noShape, W.filmViews[0], W.cells, W.drops, renderer.litView, renderer.depthView, renderer.gViews[1]], 'car-glazing-inside');
    }
    pass.setPipeline(pipe);
    pass.setBindGroup(0, slot.insideGroup);
    pass.drawIndexed(canopy, 1, 0, 0, this.interior);
  }

  _drawBody(pass, slot, mesh, start, count, outgoing, cabin) {
    pass.setPipeline(slot.pipeFixed);
    if (cabin) pass.drawIndexed(mesh.cabinCount, 1, mesh.indexCount, 0, start);
    else this.coverage.draw(pass, mesh, start, count, outgoing);
    pass.setPipeline(slot.pipeG);
    if (mesh.rigidCount < mesh.indexCount) {
      pass.setIndexBuffer(mesh.ib, mesh.indexFormat);
      pass.drawIndexed(mesh.indexCount - mesh.rigidCount, count, mesh.rigidCount, 0, start);
    }
  }

  // The body and wheels of the cars in run r and the runs linked after it, from the live or the fading-out instances.
  _drawParts(pass, mi, lm, runs, r, next, raster, outgoing = false, parts = 3) {
    const axles = raster && (outgoing ? this.coverage?.outWheels : this.coverage?.wheels);
    for (let part = 0; part < parts; part++) {
      const mesh = lm[part], mul = part ? 2 : 1, body = !part && raster && this.coverage?.meshes[mi];
      const wheels = part && axles?.[part - 1];
      const buf = outgoing ? this.bodyFadeBuf : this.bodyBuf;
      pass.setVertexBuffer(0, mesh.vb);
      pass.setVertexBuffer(1, buf, (part === 2 ? 3 : part) * this.body.byteLength);
      pass.setIndexBuffer(mesh.ib, mesh.indexFormat);
      for (let q = r; q >= 0; q = next[q / 3]) {
        const start = runs[q + 1] * mul, count = runs[q + 2] * mul;
        if (body) this._drawBody(pass, this.slots[mi], mesh, start, count, outgoing, start === this.seatDraw && runs === this.runs[0]);
        else if (wheels) drawFiltered(pass, mesh, start, count, wheels);
        else pass.drawIndexed(mesh.indexCount, count, 0, 0, start);
      }
    }
  }

  draw(pass, kind, viewIndex = 0) {
    const runs = this.runs[viewIndex];
    if (!runs?.length) return;
    const shadow = kind === 'shadow' || kind === 'lamp', main = kind === 'gbuffer' && !viewIndex;
    // Link runs with the same model and LOD, backwards to retain their original draw order.
    // Each car starts at most one run, so the scratch arrays serve every view and pass.
    const first = this.firstDrawRun, next = this.nextDrawRun;
    first.fill(-1);
    for (let r = runs.length - 3; r >= 0; r -= 3) {
      const key = runs[r];
      // Put cockpit depth in place before the rest of the field.
      if (main && runs[r + 1] === this.seatDraw) {
        const mi = this.modelIndex[this.seatDraw], slot = this.slots[mi];
        next[r / 3] = -1;
        pass.setPipeline(slot.pipeG);
        pass.setBindGroup(1, slot.materialGroups[this.water.flip]);
        this._drawParts(pass, mi, slot.lods[0], runs, r, next, true);
        continue;
      }
      next[r / 3] = first[key];
      first[key] = r;
    }
    for (let mi = 0; mi < this.slots.length; mi++) {
      const slot = this.slots[mi];
      // The closest sun layer, headlights and mirrors keep their own detail.
      const levels = shadow && viewIndex > 1 && viewIndex < MIRROR_RUNS ? slot.casters : slot.lods;
      let bound = false;
      for (let l = 0; l < slot.lods.length; l++) {
        const start = first[mi * LOD_COUNT + l], lm = levels[l];
        if (start < 0) continue;
        if (!bound) {
          pass.setPipeline(shadow ? slot.pipeS[kind] : slot.pipeG);
          pass.setBindGroup(1, slot.materialGroups[this.water.flip]);
          bound = true;
        }
        this._drawParts(pass, mi, lm, runs, start, next, kind === 'gbuffer');
      }
    }
    // Outgoing main-view mesh. Its visible pose is the same, with complementary dither.
    if (!main) return;
    const fl = this.fadeList;
    for (let f = 0; f < fl.length; f += 3) {
      const mi = Math.floor(fl[f] / LOD_COUNT), slot = this.slots[mi], l = fl[f] % LOD_COUNT;
      const sameWheels = wheelLevel(l) === wheelLevel(this.lod[fl[f + 1] * 2]);
      pass.setPipeline(slot.pipeG);
      pass.setBindGroup(1, slot.materialGroups[this.water.flip]);
      this._drawParts(pass, mi, slot.lods[l], fl, f, [], main, true, sameWheels ? 1 : 3);
    }
  }
}

export { DISPLAY_SIZE, WGSL_CAR_MATERIAL, WGSL_CAR_PATTERN, CAR_WGSL, Cars, lensMesh };
