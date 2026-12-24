// Car renderer: the field is drawn as instanced draws (bodies, wheels) per CarModel and level of detail (models live in
// the car slot, src/world/carslot.js), plus a soft contact-occlusion decal under each car.
import { gpu, shader, renderPipeline, buffer, vertexBuffer, texture, imageTexture, readTexture, sampler, bindGroup, storageBuffer } from '../gpu/device.js';
import { V, WGSL_VIEW, WGSL_COMMON, WGSL_GBUFFER, WGSL_FRAME_BINDINGS, frameBindGroupLayout, gbufferTargets, transparentTargets, DEPTH_READ, DEPTH_MAIN, depthShadow, shadowPrimitive, VERTEX_LAYOUT, MODEL, GBUFFER_FORMATS, DEPTH_FORMAT, WGSL_WET, WGSL_RAIN_EXPOSURE, MeshBuilder, uploadIndices } from './common.js';
import { ZONE, AERO_CHANNELS, RIG_CHANNELS } from '../world/carslot.js';
import { sphereInFrustum, clamp, lerp, saturate, smoothstep } from '../core/math.js';
import { buildCarBlas } from './rtscene.js';
import { bakeCarShade } from './carshade.js';
import { WGSL_CAR_U } from './carProfile.js';
import { WGSL_SURROUNDINGS } from './surroundings.js';
import { tyreMarks } from './tyremarks.js';
import { wgslHeatTint, heatTint } from './heattint.js';
import { LIVERIES, liveryInk, liveryMarks, liveryWgsl } from './carlivery.js';
import { cabinParts, cabinMotionWgsl } from './cabinMotion.js';
import { drawFiltered, CarCoverage, WheelCoverage, canFilterBody, partitionBody } from './coverage.js';
import { LOD_COUNT, PACK_LOD, carLevel, carLod, buildModelLods, wheelCylinder, LodFades } from './carlod.js';
import { MIRROR_RGB, MIRROR_RUNS } from './mirrors.js';
import { wiperPeriod, wiperProfileWgsl } from './windscreen.js';

// Forward optical pass for exterior glazing canopies and polycarbonate lamp covers.
// Reproject the rubber's measured contact radii into the exterior pane.
// The player still sees the full fluid solve from the seat. Other cars
// need only the area integral of water left behind their last pass.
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
const WGSL_CAR_LENSES = (rig, wiper) => /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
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
  let k = u32(slot) * 4u;
  let near = aroundLobe(u32(slot), aroundFrom(p, r, carU.cars[k].xyz, carU.cars[k + 2u].xyz));
  return mix(open, near.rgb, below * step(0.5, near.a));
}
${WGSL_RAIN_EXPOSURE}
${WGSL_WATER_BEADS}
${outerWipe(wiper)}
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
}
@vertex fn vs(v: LensIn) -> LensV {
  let art = articulate(v.pos, v.normal.xyz, i32(round(v.color.b * 255.0)), v.aero, v.rig0, v.rig1, v.rig2);
  let p = vec4f(art.p, 1.0);
  let wp = vec3f(dot(v.m0, p), dot(v.m1, p), dot(v.m2, p));
  let pp = vec3f(dot(v.p0, p), dot(v.p1, p), dot(v.p2, p));
  let n = vec3f(dot(v.m0.xyz, art.n), dot(v.m1.xyz, art.n), dot(v.m2.xyz, art.n));
  var slot = -1;
  for (var k = 0; k < i32(carU.head.x); k++) { if (distance(carU.cars[k * 4].xz, vec2f(v.m0.w, v.m2.w)) < 0.5) { slot = k; } }
  return LensV(view.viewProj * vec4f(wp, 1), wp, n, view.viewProjNJ * vec4f(wp, 1), view.prevViewProjNJ * vec4f(pp, 1), u32(round(v.color.g * 255.0)),
    vec4f(v.pos, v.rig2.y), data[v.id].flow, vec3f(v.m0.y, v.m1.y, v.m2.y), vec3f(v.m0.z, v.m1.z, v.m2.z), slot);
}
struct LensOut { @location(0) color: vec4f, @location(1) velocity: vec4f, @location(2) mask: vec4f }
@fragment fn fs(v: LensV) -> LensOut {
  let eye = normalize(view.camPos.xyz - v.world);
  let n0 = normalize(v.n);
  let isCanopy = v.zone == ${ZONE.GLASS}u;
  let f0 = select(0.0387, 0.0426, isCanopy);
  let lp = v.local.xyz;
  let fw = max(length(dpdx(lp)), length(dpdy(lp)));
  var n = n0;
  var micro = 0.0;
  var cap = 0.0;
  let onCar = carWater();
  if (onCar > 0.001 && n.y > -0.3) {
    let wet = onCar * smoothstep(-0.3, 0.16, n.y) * rainExposure(v.world, n);
    let water = wet * (1.0 - 0.97 * swept(lp, v.local.w, v.flow.w));
    let fast = v.flow.z;
    let xAxis = cross(v.ry, v.rz);
    let sidePane = abs(dot(n, xAxis)) > 0.72;
    let slope = vec2f(0.38, 0.925);
    let pane = select(vec2f(lp.x, dot(lp.yz, slope)), vec2f(-lp.y, lp.z), sidePane);
    let flow = vec2f(0,1);
    let offset = select(vec2f(0, v.flow.x - v.flow.y * slope.x), v.flow.yx, sidePane);
    let rolling = beadLayer(pane - offset, 0.0105, flow, 1.0 + fast * 1.85, water * 0.73, 7.0, fw);
    let pinned = beadLayer(pane, 0.0049, flow, 1.0, water * 0.76, 27.5, fw);
    let tail = streakLayer(pane, flow, fast, water, fw, v.flow.x);
    let d = select(rolling, pinned, pinned.z > rolling.z);
    let tilt = d.xy * 0.61 + tail.xy;
    let gradient = select(xAxis * tilt.x + (v.ry * slope.x + v.rz * slope.y) * tilt.y,
                          -v.ry * tilt.x + v.rz * tilt.y, sidePane);
    n = normalize(n0 + gradient - n0 * dot(n0, gradient));
    micro = pinned.w + rolling.w;
    cap = max(d.z, tail.z);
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
  let transmission = select(1.0, pow(0.81, 1.0 / max(nv, 0.25)), isCanopy);
  let opacity = 1.0 - (1.0 - f) * transmission;
  return LensOut(vec4f(hdr3(colour * view.preExp.x), opacity), vec4f(velocityFrom(v.cur, v.prev), 0.0, opacity), vec4f(0.0, sat(f * 1.4) * 0.55, 0.0, 0.0));
}`;

// A whole reset of the picture's history. A mere step of the render scale also sets resetHistory, but leaves misc2.z at 0.
const isReset = (renderer, view) => !!renderer.resetHistory && view.data?.[V.misc2 + 2] !== 0;

const IF = 48;                 // floats per instance: 3x4 world rows, 3x4 previous rows, two parameter vectors, aero channels, three rig vectors
const DISPLAY_SIZE = [512, 304];
const PIGMENT = 0.871;
// A pigment that returns one third of the spectrum only (a strong red, green or blue) cannot be that bright, nor is any
// other third quite black: traffic red, RAL 3020, is about 0.53, 0.01, 0.01 (linear).
const ONE_BAND = 0.53;
const FLOW_OFFSET = 44, CAR_DATA_FLOATS = 48;   // keep in sync with WGSL_CAR_DATA, including the reflection pass
const CABIN_OFFSET = 20, PREV_CABIN_OFFSET = 24, DIRT_OFFSET = 27, PREV_ART_OFFSET = 28;
const DEFAULT_TYRE = [0.8, 0.025, 0.018];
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
    const val = ai >= 0 ? `ch[${ai}]` : ri >= 0 ? `r${ri >> 2}[${ri & 3}]` : '';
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

// The driver's surroundings, seen from the driver's seat. The scanned cars' pictures hold blacks that no material has:
// half of the 499P's cabin reflects under 0.9 % of the light, a tenth of it 0.05 %, where carbon, flock and matt plastic
// reflect 2 to 5 %. They start from there instead. And daylight that has come in through the windows of a closed cabin
// goes round it several times before it is lost, which no pass here follows: what lies behind the windscreen, inside the
// glass (cabinFromGlass), answers to that much more light. (Not the screen and lamps, which are emissive.)
function cabinLight(model, cabin) {
  const eye = model.anchors?.driverEye ?? model.anchors?.cockpit;
  if (!eye) return '';
  const closed = model.interiorCut && cabin, scanned = !!model.textures?.detail;
  return `  if (interior && distance(lp, ${vec3(eye)}) < 1.4) {
${scanned ? `    if (zone == ${ZONE.TEX}) { s.albedo = 0.026 + 0.974 * s.albedo; }
    // (the carbon and rubber a driver holds are matt: they scatter what the lacquer of the bodywork mirrors)
    if (carbon || zone == ${ZONE.TRIM}) { s.albedo += 0.026; s.roughness = max(s.roughness, 0.52); s.model = 0.0; s.param = 0.0; }
` : ''}${closed ? `    let screen = dot(vec3f(${cabin.cut.slice(0, 3).map(num).join(', ')}), lp) + ${num(cabin.cut[3])};
    if (screen < 0.0 && !(painted && front) && abs(lp.x) < ${num(cabin.hi[0])} && lp.y < ${num(cabin.hi[1])}) {
      // (least on what faces the roof or the ground: the one is in the sun, the other sees only the dark floor)
      s.albedo *= 1.0 + (1.0 - s.metallic) * (1.0 - smoothstep(0.25, 0.8, abs(s.N.y)));
    }
` : ''}  }
`;
}

// Shared by the car passes and reflection tracer. The storage layout matches the Cars setters.
const WGSL_CAR_DATA = /* wgsl */`
struct CarLivery {
  c0: vec4f, c1: vec4f, c2: vec4f, c3: vec4f, tyre: vec4f,
  cabin: vec4f,       // brake, throttle and cabin travel (people/cabin.js); hide the halo from the cockpit
  prevCabin: vec3f, grime: f32,
  // last frame's articulation channels (the instance's aero and rig vectors), for the rigged parts' motion vectors
  prevAero: vec4f, prevRig0: vec4f, prevRig1: vec4f, prevRig2: vec4f,
  flow: vec4f,        // integrated rearward and gravity runoff (m), airflow, signed wipe strength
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

// Exterior-only triplanar bodywork water: fine clear dielectric micro-beads, medium beads, and speed-elongated
// rivulet streaks on upward/outward exterior clearcoat panels, plus subtle darkening/gloss on wet exterior trim.
// Strictly excluded from closed-cockpit interiors, cockpit displays/mirrors/rear-view LCDs, and downward-facing
// surfaces (such as the F1 halo underside or recessed ducts).
const WGSL_WATER_BEADS = /* wgsl */`
// Water on a car: the rain falling now, as much as a soaked track carries, and a little road spray while the track is wet.
fn carWater() -> f32 { return max(0.85 * smoothstep(0.0, 0.25, view.misc.z), 0.3 * view.misc.w); }
// hash22(...).x, without the second component's multiply/fract (exact same value).
fn beadHashX(p: vec2f) -> f32 {
  var p3 = fract(vec3f(p.xyx) * vec3f(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
// Smooth clear water bead layer in 2D plane coordinates: xy = cap slope, z = resolved bead coverage, w = micro-sheen
fn beadLayer(p: vec2f, cell: f32, dir: vec2f, stretch: f32, cover: f32, seed: f32, fw: f32) -> vec4f {
  if (cover <= 0.0) { return vec4f(0.0); }
  // Integrate a filtered cap edge while its projected diameter spans
  // part of a pixel, transfer the missing coverage to the broad lobe.
  let k = smoothstep(0.26, 1.25, 0.46 * cell / max(fw, 1e-6));
  let unres = cover * 0.164 * (1.0 - k);
  let edge = clamp(0.45 * fw / cell, 0.012, 0.25);
  if (k <= 0.001) { return vec4f(0.0, 0.0, 0.0, unres); }
  let q = p / cell; let b = floor(q);
  var best = vec3f(0.0); var bh = 0.0;
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) {
      let c = b + vec2f(f32(i), f32(j));
      if (beadHashX(c + seed + 19.7) > cover) { continue; }
      let h = hash22(c + seed);
      let r = mix(0.16, 0.34, h.x * h.x);
      var d = q - (c + 0.5 + (h - 0.5) * 0.42);
      // Elongated trailing tail along airflow/gravity direction
      let a = dot(d, dir);
      d += dir * (select(a, a / stretch, a < 0.0) - a);
      let dl = length(d);
      if (dl >= r + edge) { continue; }
      let weight = (1.0 - smoothstep(r - edge, r + edge, dl)) * min(1.0, r / edge);
      if (weight > bh) { bh = weight; best = vec3f(d / max(r, dl) * weight, weight); }
    }
  }
  return vec4f(best.xy * k, best.z * k, unres);
}

// Continuous elongated rivulet streak ridges running along airflow at speed
fn streakLayer(p: vec2f, dir: vec2f, fast: f32, wet: f32, fw: f32, travel: f32) -> vec3f {
  let k = smoothstep(0.5, 2.0, 0.003 / max(fw, 1e-6)) * fast * wet;
  if (k <= 0.001) { return vec3f(0.0); }
  let perp = vec2f(-dir.y, dir.x);
  let u = dot(p, perp) / 0.022;
  let v = (dot(p, dir) - travel) / 0.14;
  let cell = floor(u);
  let f = fract(u) - 0.5;
  let h = hash11(cell * 13.7 + 4.1);
  if (h > 0.42 * wet) { return vec3f(0.0); }
  let wob = 0.18 * sin(v * 2.3 + h * 19.0) + 0.09 * sin(v * 5.1 + h * 7.0);
  let x = (f - wob) / 0.14;
  let pulse = smoothstep(0.25, 0.85, sin(v * 1.4 + h * 29.0) * 0.5 + 0.5);
  let profile = exp(-x * x * 2.5) * pulse * k;
  let slope = -x * profile * 0.45;
  return vec3f(perp * slope, profile);
}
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

${WGSL_WATER_BEADS}
fn wetCar(s0: Surface, wp: vec3f, flow: vec4f, lp: vec3f, lfw: vec3f, ry: vec3f, rz: vec3f, zone: i32, interior: bool, skin: bool) -> Surface {
  var s = s0;
  // Never wet interior screens, mirrors, LEDs, gauges, or cockpit hardware
  if (zone == ${ZONE.REARVIEW} || zone == ${ZONE.DISPLAY} || zone == ${ZONE.SHIFTLED} || zone == ${ZONE.MIRROR} || zone == ${ZONE.MIRRORLIGHT} || zone == ${ZONE.STATUSLED}) { return s; }
  // Closed-cockpit exclusion: keep entire cabin interior (dash, consoles, sills, wheel, pillars) 100% dry. (skin: painted
  // bodywork seen from outside. It stands in the rain wherever it is: the box round the glass also holds the doors and the
  // deck behind them, and drew a straight dry edge across the paint. The rest gets wet over the last hand of the box.)
  var open = 1.0;
  if (WET_CLOSED && !skin) {
    let inCabBox = all(lp >= WET_CAB_LO) && all(lp <= WET_CAB_HI) && (dot(WET_CAB_CUT.xyz, lp) + WET_CAB_CUT.w < 0.0);
    if (inCabBox) { open = smoothstep(WET_CAB_HI.z - 0.22, WET_CAB_HI.z, lp.z); }
    if (open <= 0.0) { return s; }
    if (interior && length(lp - WET_EYE) < 1.15) { return s; }
  } else if (interior) {
    // Open-cockpit (SF-26): keep steering wheel, recessed cockpit tub interior, and inward-facing cockpit walls dry
    let dEye = lp - WET_EYE;
    if (abs(dEye.x) < 0.34 && dEye.y < 0.05 && dEye.z > -0.75 && dEye.z < 0.45) { return s; }
  }
  let wet = wetAmount(s0, wp, true) * open * carWater() / max(view.misc.w, 0.001);     // (wetAmount carries the track's water)
  if (wet <= 0.001) { return s; }
  let N = s.N;
  let rx = cross(ry, rz);
  let lN = vec3f(dot(N, rx), dot(N, ry), dot(N, rz));
  // Open-cockpit inward-facing tub walls stay dry
  if (!WET_CLOSED && interior && dot(lN, normalize(WET_EYE - lp + vec3f(1e-5))) > 0.35 && length(lp - WET_EYE) < 0.95) { return s; }
  // Downward-facing undersides (e.g., F1 halo underside, overhanging aero ducts) stay free of beads
  let upMask = smoothstep(0.06, 0.28, lN.y);
  if (!(s.model == ${MODEL.CLEARCOAT}.0 && s.param > 0.3)) {
    let rough = smoothstep(0.3, 0.75, s.roughness) * (1.0 - s.metallic);
    let filmW = wet * smoothstep(-0.15, 0.25, lN.y);
    s.albedo *= mix(1.0, 0.82, rough * filmW);
    s.roughness = mix(s.roughness, mix(0.10, 0.28, rough), filmW * 0.65);
    return s;
  }
  // Smooth triplanar weights so beads wrap smoothly across curved fenders/sidepods with zero 45-deg dry seams
  var tw = pow(abs(lN), vec3f(4.0));
  tw /= max(tw.x + tw.y + tw.z, 1e-5);
  let fast = flow.z;
  let cover = wet * mix(0.62, 0.34, fast) * upMask;
  var gw = vec3f(0.0);
  var cov = 0.0;
  var unr = 0.0;
  var stk = 0.0;

  // Top projection (xz): air flows toward +z (rearward)
  if (tw.y > 0.02 && lN.y > 0.0) {
    let fw = max(max(lfw.x, lfw.z), 1e-6);
    let dir = vec2f(0.0, 1.0);
    let st = 1.0 + 2.2 * fast;
    let q = lp.xz - dir * flow.x;
    let a = beadLayer(q, 0.0095, dir, st, cover, 0.0, fw);
    let b = beadLayer(lp.xz, 0.0048, dir, 1.0 + 0.8 * fast, cover * 0.75, 11.3, fw);
    let L = select(b, a, a.z >= b.z);
    let sk = streakLayer(lp.xz, dir, fast, wet * upMask, fw, flow.x);
    let ta = normalize(rx - N * dot(N, rx) + vec3f(1e-6));
    let tb = normalize(rz - N * dot(N, rz) + vec3f(1e-6));
    gw += (ta * (L.x + sk.x) + tb * (L.y + sk.y)) * tw.y;
    cov += L.z * tw.y; unr += (a.w + b.w) * tw.y; stk += sk.z * tw.y;
  }
  // Side projection (zy): air flows rearward (+z), gravity down (-y)
  if (tw.x > 0.02) {
    let fw = max(max(lfw.z, lfw.y), 1e-6);
    let dir = normalize(vec2f(fast * 1.4 + 0.02, -(1.0 - fast * 0.85)));
    let st = 1.0 + 2.4 * fast + 0.35 * (1.0 - fast);
    let q = lp.zy - vec2f(flow.x * 1.22, -flow.y);
    let sideCov = wet * mix(0.52, 0.30, fast) * smoothstep(-0.08, 0.18, lN.y);
    let a = beadLayer(q, 0.010, dir, st, sideCov, 3.7, fw);
    let b = beadLayer(lp.zy, 0.005, dir, 1.0 + 0.7 * fast, sideCov * 0.7, 17.1, fw);
    let L = select(b, a, a.z >= b.z);
    let sk = streakLayer(lp.zy, vec2f(1, 0), fast, wet * smoothstep(-0.08, 0.18, lN.y), fw, flow.x * 1.22);
    let ta = normalize(rz - N * dot(N, rz) + vec3f(1e-6));
    let tb = normalize(ry - N * dot(N, ry) + vec3f(1e-6));
    gw += (ta * (L.x + sk.x) + tb * (L.y + sk.y)) * tw.x;
    cov += L.z * tw.x; unr += (a.w + b.w) * tw.x; stk += sk.z * tw.x;
  }
  // Front/rear projection (xy): gentle upward/outward flow or gravity
  if (tw.z > 0.02) {
    let fw = max(max(lfw.x, lfw.y), 1e-6);
    let dir = normalize(vec2f(sign(lp.x) * 0.35 * fast + 0.001, select(-1.0, -1.0 + 1.75 * fast, lN.z < 0.0)));
    let st = 1.0 + 1.5 * fast;
    let q = lp.xy - vec2f(sign(lp.x) * 0.22 * flow.x, select(-0.18, 0.72, lN.z < 0.0) * flow.x - flow.y);
    let a = beadLayer(q, 0.009, dir, st, cover * 0.85, 7.9, fw);
    let ta = normalize(rx - N * dot(N, rx) + vec3f(1e-6));
    let tb = normalize(ry - N * dot(N, ry) + vec3f(1e-6));
    gw += (ta * a.x + tb * a.y) * tw.z;
    cov += a.z * tw.z; unr += a.w * tw.z;
  }

  // Clear transparent dielectric beads: subtle optical normal tilt (avoids specAA chalkiness and cartoon dark rings)
  let dropMask = sat(max(cov, stk));
  let g = gw * mix(0.18, 0.36, dropMask);
  let g2 = min(dot(g, g), 0.35);
  s.N = normalize(N * sqrt(1.0 - g2) + g);
  // Subtle contact-edge optical shadow (max 12% — NEVER black bubble-wrap rings!)
  let edge = smoothstep(0.55, 0.92, length(gw)) * cov;
  s.albedo *= 1.0 - 0.12 * edge;
  // Wet clearcoat is sleek and ultra-glossy; micro-beads soften gloss slightly without turning matte
  let wetFilm = wet * smoothstep(-0.15, 0.2, lN.y);
  s.param = mix(s.param, 1.0, max(wetFilm * 0.85, dropMask));
  let unres = min(unr, 1.0) * smoothstep(-0.1, 0.2, lN.y);
  s.roughness = mix(s.roughness, mix(0.08, 0.22, unres), wetFilm * 0.65);
  return s;
}`;
}

const CAR_WGSL = (model, halo, wiper, cabin) => /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_GBUFFER}
${WGSL_FRAME_BINDINGS}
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
  @location(6) @interpolate(flat) dial: vec2f,  // wheel radius and half-width, or shift threshold and rpm
  @location(7) @interpolate(flat) ry: vec3f,
  @location(8) @interpolate(flat) rz: vec3f,
}
@group(1) @binding(0) var displayTex: texture_2d<f32>;
@group(1) @binding(1) var carSamp: sampler;
@group(1) @binding(2) var liveryTex: texture_2d<f32>;
@group(1) @binding(3) var detailTex: texture_2d<f32>;
@group(1) @binding(4) var<storage, read> liveries: array<CarLivery>;
@group(1) @binding(5) var tyreTex: texture_2d<f32>;       // tyremarks.js
@group(1) @binding(6) var marksTex: texture_2d<f32>;      // carlivery.js
@group(1) @binding(7) var displayWas: texture_2d<f32>;    // the wheel's screen a frame ago
fn xf(r0: vec4f, r1: vec4f, r2: vec4f, p: vec3f) -> vec3f { return vec3f(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w); }
${articulationWgsl(model)}
${cabinMotionWgsl(model)}
${model.dims.tyreContact ? `// Plane of the contact patch in spinning wheel coordinates. Round the
// transition from flat to free tread over +/-2 mm, with inverse-transpose normals.
fn loadTyre(a: Art, plane: vec4f) -> Art {
  let up = plane.xyz;
  let h = dot(a.p, up) + plane.w;
  if (h >= 0.002) { return a; }
  let t = max(0.0, (h + 0.002) * 250.0);
  let n = mix(up * dot(a.n, up), a.n, t);
  return Art(a.p + up * (0.002 * t * t - h), normalize(n));
}
` : ''}
${wiper ? WGSL_WIPER(wiper, cabin) : ''}
// A vertex as its car's rig poses it: by this frame's channels, or (prev) by last frame's, for its motion vector. Posed
// alike in both, a turning steering wheel or a moving flap reads as still and its history ghosts. A wheel's instance
// carries the planes of its contact patch in place of channels.
fn pose(v: VIn, part: i32, car: u32, prev: bool) -> Art {
  let wheel = v.c0.z > 0.5;
  var art: Art;
  if (prev && !wheel) {
    let pl = liveries[car];
    art = articulate(v.pos, v.normal.xyz, part, pl.prevAero, pl.prevRig0, pl.prevRig1, pl.prevRig2);
  } else { art = articulate(v.pos, v.normal.xyz, part, v.aero, v.rig0, v.rig1, v.rig2); }
${model.dims.tyreContact ? `  if (wheel) { art = loadTyre(art, select(v.rig1, v.rig2, prev)); }
` : ''}${wiper ? `  if (part == ${WIPER_PART}) {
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
  let wp = xf(v.m0, v.m1, v.m2, art.p);
  let pp = xf(v.p0, v.p1, v.p2, prevP);
  let n = art.n;
  o.normal = vec3f(dot(v.m0.xyz, n), dot(v.m1.xyz, n), dot(v.m2.xyz, n));
  o.local = v.pos; o.uvAO = vec3f(v.uv, v.color.r);
  o.pos = view.viewProj * vec4f(wp, 1.0);
  o.ry = normalize(vec3f(v.m0.y, v.m1.y, v.m2.y)); o.rz = normalize(vec3f(v.m0.z, v.m1.z, v.m2.z));
  o.prev = (view.prevViewProjNJ * vec4f(pp, 1.0)).xyw;
  let hide = ${halo ? 'hideHalo(part, v.rig0.z, car)' : 'false'};
  // LOD cross-fade (Cars.prepare): c0.z carries the share, scaled by 0.4, about 0 for a body and 2 for a wheel
  let fadeCode = (v.c0.z - select(0.0, 2.0, v.c0.z > 0.5)) * 2.5;
  // These rates and dimensions never coexist on the same draw. Keep the vertex
  // payload small on the very dense cars, including wheels and moving parts.
  o.tag = (car << 12u) | u32(v.color.g * 255.0 + 0.5)
        | select(0u, 256u, v.color.a > 0.5) | select(0u, 512u, hide)
        | select(0u, 1024u, v.rig0.z > 0.5) | select(0u, 2048u, v.rig2.z > 0.5);
  o.state = vec4f(v.c0.w, v.c1.w, select(v.rig0.w, v.c1.x, v.c0.z > 0.5), fadeCode);
  o.dial = select(vec2f(v.c1.y, v.rig0.y), v.c0.xy, v.c0.z > 0.5);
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
// A brake disc's own light, on the share of the pixel it fills. The hottest bands of its face run from about 1100 K (glow 0)
// to 1400 K (glow 1), over which a black body brightens some ninetyfold and turns from deep red to orange. A surface's light
// takes its albedo's colour, so the albedo keeps its brightness (the disc stays dark carbon in the sun, not orange paint) and
// takes the hue only as far as the glow outshines the daylight on it.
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
// Same 2/2 twill and tow width as the offline surface viewer.
fn twill(p: vec2f) -> f32 {
  let cell = floor(p);
  let f = fract(p) - 0.5;
  let warp = step(0.5, fract((cell.x - cell.y) * 0.25));
  let across = mix(f.x, f.y, warp);
  return (0.52 + 0.92 * warp) * (1.0 - 4.0 * across * across) - 0.65;
}
fn carbonCloth(lp: vec3f, dx: vec3f, dy: vec3f) -> f32 {
  let pitch = 0.00235;
  let span = (abs(dx) + abs(dy)) / pitch;
  let vis = 1.0 - smoothstep(0.26, 1.05, max(span.x, max(span.y, span.z)));
  if (vis <= 0.0) { return 0.0; }
  let p = lp / pitch;
  let n = cross(dx / pitch, dy / pitch);
  let n2 = n * n;
  let weight = n2 * n2;
  let bundle = vec3f(twill(p.zy), twill(p.zx), twill(p.xy));
  return vis * dot(weight, bundle) / max(dot(weight, vec3f(1.0)), 1e-30);
}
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
  let lfw = max(abs(localDx), abs(localDy));                                 // (for the rain's beads, taken before any branch)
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
  // a car changing LOD: the two meshes share the pixels by complementary dither for a moment
  // (carlod.js LodFades, common.js lodFadeKeep)
  // Mirrors select their own mesh independently of the main camera.
  if (view.pad.z < 0.5 && !lodFadeKeep(in.pos.xy, in.state.w)) { discard; }
${model.interiorCut ? `  if (interior && zone == ${ZONE.GLASS}) { discard; }      // seen from the driver's seat: no canopy in the way
` : ''}  s.N = normalize(in.normal);
  s.ao = in.uvAO.z;
  let lights = lampLevel(in.state.y);
  let palette = liveries[in.tag >> 12u];
  let painted = zone == ${ZONE.PAINT} || zone == ${ZONE.ACCENT};
  let carbon = zone == ${ZONE.CARBON};
${LIVERIES[model.id] ? `  var art = Paintwork(vec4f(0.0, 1.0, 0.0, 0.0), 0.0, 0.0, 0.0);
  if (zone == ${ZONE.PAINT}${LIVERIES[model.id].carbon ? ' || carbon' : ''}) { art = paintwork(lp, localDx, localDy, vec3f(dot(s.N, cross(in.ry, in.rz)), dot(s.N, in.ry), dot(s.N, in.rz)), palette.tyre.w); }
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
    // The solid team liveries have the same lacquer over a pigment, which scatters evenly.
    let flake = select(0.0, 1.0, zone == ${ZONE.PAINT} && liveryPattern(in.state.y) == FACTORY_METAL);
    s.roughness = mix(0.357, 0.42, flake); s.metallic = mix(0.0, 0.94, flake);
    s.model = ${MODEL.CLEARCOAT}.0; s.param = paint.w;
  } else if (zone == ${ZONE.TEX} || zone == ${ZONE.TEXMETAL}) {
    s.albedo = textureSampleGrad(detailTex, carSamp, in.uvAO.xy, uvx, uvy).rgb;
    s.roughness = 0.55;
    if (zone == ${ZONE.TEXMETAL}) { s.metallic = 1.0; s.roughness = 0.3; }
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
    if (zone == ${ZONE.STATUSLED}) { col = vec3f(0.025, 1.0, 0.12); on = 1.0; strength = 0.3; }
    s.albedo = mix(col * 0.026 + 0.004, col, on); s.roughness = 0.32;
    s.emissive = safetyLedNits(view.sunColor.w) * strength * on;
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
    let fibre = carbonCloth(lp, localDx, localDy);
    s.albedo = vec3f(0.015, 0.017, 0.02) * (1.0 + 0.5 * fibre);
    s.roughness = 0.396 - 0.075 * fibre; s.model = ${MODEL.CLEARCOAT}.0; s.param = 0.285;
${LIVERIES[model.id]?.carbon ? '    s.albedo = lettered(s.albedo, art, palette.c1.rgb);\n' : ''}  } else if (zone == ${ZONE.GLASS}) {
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
    // steering-wheel screen: the live image inside its rectangle, a dark bezel around it. It lights itself to a
    // steady level on screen (an auto-brightness panel), whatever the hour.
    var img = vec3f(0.0);
    if (all(duv >= vec2f(0.0)) && all(duv <= vec2f(1.0))) { img = textureSampleGrad(displayTex, carSamp, duv, dux, duy).rgb; }
    s.albedo = max(img, vec3f(0.006)); s.roughness = 0.42;
    s.emissive = 0.62 / view.sunColor.w;
    // Where the picture has just changed (a figure counting), the upscaler must drop what it holds: no motion vector tells
    // it. In the model's parameter, below 0.5, for the lighting pass (its mask's alpha). A coarse level spreads it a little.
    let was = textureSampleLevel(displayWas, carSamp, duv, 2.0).rgb; let now = textureSampleLevel(displayTex, carSamp, duv, 2.0).rgb;
    s.param = 0.4 * smoothstep(0.004, 0.03, dot(abs(now - was), vec3f(0.3333)));
  } else if (zone == ${ZONE.SHIFTLED}) {
    // A third of the LEDs green, a third red, a third blue. All flash at the shift point.
    let u = sat(${model.id === 'ferrari_sf26' ? '(duv.x - 0.0199) / 0.9609' : '(lp.x - LED_X0) / max(LED_X1 - LED_X0, 1e-5)'}) * LEDS;
    let k = min(floor(u), LEDS - 1.0); let cell = fract(u);
${model.id === 'ferrari_sf26' ? `    // The import's lamps are 4 mm squares, in two layers a third of a millimetre apart. The real ones are round, 3.5 mm
    // across at a pitch of 6 mm; what is left of the square is the dark housing.
    let row = select(-0.0885, -0.1, i32(in.tag & 255u) == ${ZONE.SHIFTLED});
    let off = length(vec2f((cell - 0.5) * 5.97, (duv.y - row) * 53.8));
    let soft = max(500.0 * max(lfw.x, lfw.y), 0.05);
    let lamp = 1.0 - smoothstep(1.75 - soft, 1.75 + soft, off);
` : model.anchors?.shiftLamps ? '    let lamp = 1.0;\n' : '    let lamp = step(0.2, cell) * step(cell, 0.8);\n'}    var col = vec3f(0.12, 1.0, 0.3);
    if (k * 3.0 >= LEDS) { col = vec3f(1.0, 0.08, 0.05); }
    if (k * 3.0 >= LEDS * 2.0) { col = vec3f(0.02, 0.13, 1.0); }
    let rpm = in.dial.y;
    let shift = in.dial.x;
    var on = step(shift * mix(0.815, 0.993, (k + 0.5) / LEDS), rpm);
    if (rpm >= shift) { on = 1.0 - step(0.5, fract(view.camPos.w * 7.0)); }
    on *= lamp;
    s.albedo = mix(vec3f(mix(0.026, ${model.id === 'ferrari_sf26' ? '0.45' : '0.009'}, lamp)), col, step(0.02, on));      // (off, the F1 car's lenses are a milky white) s.roughness = mix(0.6, 0.3, lamp);
    s.emissive = on * 2.2 / view.sunColor.w;
  } else if (zone == ${ZONE.SUEDE}) {
    // Brushed microfibre: the nap lies this way and that in patches a few centimetres across, over a fine grain.
    let mip = log2(max(1.0, length(lfw) * 2048.0));
    let nap = textureSampleLevel(noiseTex, sampAniso, (lp.zy + lp.x * vec2f(0.61, 0.37)) * 3.1, mip).r - 0.5;
    let pile = textureSampleLevel(noiseTex, sampAniso, (lp.zy + lp.x * vec2f(0.37, 0.61)) * 41.0, mip + 3.7).g - 0.38;
    s.albedo = vec3f(0.019, 0.035, 0.07) * (1.0 + 0.4 * nap + 0.1 * pile); s.roughness = 0.95;
  } else if (zone == ${ZONE.FLOCK}) {
    s.albedo = vec3f(0.013); s.roughness = 1.0;
  } else if (zone == ${ZONE.WEBBING}) {
    s.albedo = vec3f(0.011, 0.012, 0.016); s.roughness = 0.9;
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
  } else if (zone == ${ZONE.TRIM}) {
    // Micrograin of the moulded dashboard, filtered at the local
    // footprint to keep the cockpit stable when looking down the road.
    let px = length(lfw);
    let matUV = lp.xy + lp.z * vec2f(0.34, 0.81);
    let grain = (hash21(floor(matUV * 640.0)) - 0.5) * (1.0 - smoothstep(0.00055, 0.002, px));
    s.albedo = vec3f(0.027, 0.028, 0.031) * (1.0 + 0.32 * grain);
    s.roughness = 0.79 + 0.12 * grain;
  } else if (zone == ${ZONE.TYRE}) {
    let r = length(lp.yz);
    let radial = r / max(in.dial.x, 1e-3);
    let lateral = lp.x / max(in.dial.y, 1e-3);
    let tread = smoothstep(0.92, 0.972, radial);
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
    let wear = (slip.g - 0.38) + 0.67 * (slip.r - 0.5) + (pickup.r + pickup.a - 1.1) * (1.0 - rolling);
    let dust = smoothstep(0.48, 0.86, abs(lateral)) * (1.0 - view.misc.w);
    let rubber = vec3f(0.023, 0.022, 0.022) * (1.0 + 0.86 * wear) + vec3f(0.016, 0.014, 0.012) * dust;
    s.albedo = mix(vec3f(0.014), rubber, tread);
    // (rubber is matt: at 0.64 the sun drew a sheen three times as bright as the rubber itself and the tyres went grey)
    s.roughness = mix(0.84, 0.82 + 0.14 * wear + dust * 0.06, tread);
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
    s.ao *= 1.0 - 0.58 * groove;
${model.class === 'f1' ? `    let band = smoothstep(0.84, 0.848, radial) * (1.0 - smoothstep(0.872, 0.88, radial));
    let outside = smoothstep(0.35, 0.72, lateral);
    s.albedo = mix(s.albedo, palette.tyre.rgb, band * outside * 0.85);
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
      s.ao *= mix(0.45, 1.0, sp);
    }
  } else if (zone == ${ZONE.DISC}) {
    s.albedo = vec3f(0.04, 0.04, 0.045); s.metallic = 0.2; s.roughness = 0.56;
    s = glowing(s, in.state.x, 1.0);
  } else if (zone == ${ZONE.ALLOY}) {
    s.albedo = vec3f(0.34, 0.34, 0.36); s.metallic = 0.94; s.roughness = 0.28;
  } else {
    s.albedo = vec3f(0.045); s.metallic = 0.9; s.roughness = 0.5;
  }
${heatTint(model.id) ? `  let sight = uvToNdc(in.pos.xy * view.size.zw) - view.jitter.xy;
  let toEye = -normalize(view.camRight.xyz * (sight.x * view.misc.x) + view.camUp.xyz * (sight.y * view.misc.y) + view.camFwd.xyz);${heatTint(model.id)}
` : ''}${model.interiorCut ? `  // the shell seen from inside the cabin: lit as an inner surface, bodywork lined in dark trim
  // (and through its own openings: the back of the paint is bare and dark)
  if (!front && (interior || zone == ${ZONE.PAINT} || zone == ${ZONE.ACCENT})) {
    s.N = -s.N;
    if (zone == ${ZONE.PAINT} || zone == ${ZONE.ACCENT} || zone == ${ZONE.CARBON}) { s.albedo = vec3f(0.022); s.roughness = 0.85; s.metallic = 0.0; s.model = 0.0; s.param = 0.0; }
  }
` : ''}${cabinLight(model, cabin)}${model.anchors?.wheelDisplay?.dials ? `
  if (interior && zone == ${ZONE.CARBON}) {
    let ink = wheelScale(lp, length(lfw));
    s.albedo = mix(s.albedo, vec3f(0.68, 0.71, 0.69), ink);
    s.roughness = mix(s.roughness, 0.55, ink);
    s.emissive = 0.045 * ink / view.sunColor.w;
  }
` : ''}${model.class ? `  // Dust accumulates on lower panels and behind the wheel arches.
  let x = abs(lp.x);
  let footprint = max(lfw.x, max(lfw.y, lfw.z));
  if ((painted || (carbon && x > 0.59)) && front && footprint < 0.16 &&
      palette.grime > 0.01 && lp.y < 0.84 && in.pos.w > 0.028) {
    let lower = 1.0 - smoothstep(0.05, 0.84, lp.y);
    let behind = smoothstep(-1.54, -0.9, lp.z);
    let sideRun = smoothstep(0.31, 0.82, x) * behind;
    let frontFace = sat(-dot(s.N, in.rz));
    let t = vec2f(lp.x + lp.z * 0.12, lp.y + lp.z * 0.075) + f32(in.tag >> 12u) * vec2f(0.21, 0.45);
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
` : ''}  // Rain lies on the outside of the shell. A back face is the shell seen from within (a camera that has passed into
  // the bodywork, or the cabin from the driver's seat), which no rain reaches: beads drawn there, tilted about the
  // outer face's normal and darkened at their rims, read as a grid of dark holes punched in the panel.
  // The fragment already has this sample's jittered screen position and
  // reciprocal clip w. Reconstruct its world position only when it can get wet.
  let ndc = uvToNdc(in.pos.xy * view.size.zw) - view.jitter.xy;
  if (view.misc.w > 0.001 && front && zone != ${ZONE.TYRE}) {
    let ray = view.camRight.xyz * (ndc.x * view.misc.x) + view.camUp.xyz * (ndc.y * view.misc.y) + view.camFwd.xyz;
    let wp = view.camPos.xyz + ray / in.pos.w;
    s = wetCar(s, wp, palette.flow, lp, lfw, in.ry, in.rz, zone, interior, painted && front);
  }
  return packG(s, velocityFrom(vec4f(ndc + view.shift.xy, 0.0, 1.0), vec4f(in.prev.xy, 0.0, in.prev.z)));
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

function storageIndices(label, indices) {
  return { ib: buffer(label, new Uint32Array(indices), GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE), indexCount: indices.length, indexFormat: 'uint32' };
}
function toMesh(part, label, bodyModel, storage = false) {
  const vertices = part.zones.length;
  const mb = new MeshBuilder(vertices, 0);
  const p = part.positions, n = part.normals, uv = part.uvs;
  for (let i = 0; i < part.zones.length; i++) {
    mb.vertex(p[i * 3], p[i * 3 + 1], p[i * 3 + 2], n[i * 3], n[i * 3 + 1], n[i * 3 + 2],
      uv ? uv[i * 2] : 0, uv ? uv[i * 2 + 1] : 0, part.ao ? part.ao[i] : 1, part.zones[i] / 255, part.parts ? part.parts[i] / 255 : 0, uv ? 1 : 0);
  }
  if (bodyModel && gpu.features.has('indirect-first-instance') && canFilterBody(bodyModel, part, mb.vertexData.byteLength, gpu.limits)) {
    const { indices, rigidCount } = partitionBody(part);
    return {
      coverageSource: rigidCount > 0, rigidCount,
      vb: buffer(label + '-vb', mb.vertexData, GPUBufferUsage.VERTEX | GPUBufferUsage.STORAGE),
      ib: buffer(label + '-ib', indices, GPUBufferUsage.INDEX | GPUBufferUsage.STORAGE),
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

// The cabin of a closed-cockpit model for Cars.cabinOf, read off its glass (ZONE.GLASS in the body, and the separate
// glazing mesh if it has one): the box from below the driver's eye up to the top of the glass, as wide as the panes or
// the bodywork's inside (the wider), cut at the front by the windscreen: the plane through the front edge of the glass
// on the centreline, at its foot and at its top (the front-most points, so that glass inside the cabin, such as a
// display's, does not count).
function cabinFromGlass(m) {
  const eye = m.anchors?.cockpit ?? m.anchors?.driverEye;
  if (!eye) return null;
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  const mid = [], all = [];
  const take = (p, i) => {
    const x = p[i], y = p[i + 1], z = p[i + 2];
    if (y < eye[1] - 0.5 || Math.abs(x) > 1.1 || Math.abs(z - eye[2]) > 2.2) return;     // lamp glass and the like
    all.push(x, y, z);
    if (x < lo[0]) lo[0] = x; if (y < lo[1]) lo[1] = y; if (z < lo[2]) lo[2] = z;
    if (x > hi[0]) hi[0] = x; if (y > hi[1]) hi[1] = y; if (z > hi[2]) hi[2] = z;
    if (Math.abs(x) < 0.3 && z < eye[2] - 0.2) mid.push(y, z);
  };
  const B = m.body;
  if (B?.zones) for (let v = 0; v < B.zones.length; v++) if (B.zones[v] === ZONE.GLASS) take(B.positions, v * 3);
  const G = m.glazing?.positions;
  if (G) for (let i = 0; i < G.length; i += 3) take(G, i);
  const roof = (m.anchors.tcam?.[1] ?? eye[1] + 0.5) - 0.1;
  const glass = hi[1] > lo[1];
  const inner = (m.dims?.bodyworkWidth || m.dims?.width || 2) * 0.5 - 0.3;
  const box = {
    lo: [Math.min(glass ? lo[0] - 0.02 : 0, -inner), eye[1] - 0.6, glass ? lo[2] - 0.02 : eye[2] - 1.0],
    hi: [Math.max(glass ? hi[0] + 0.02 : 0, inner), glass ? Math.min(hi[1], roof + 0.08) + 0.02 : roof, eye[2] + 0.85],
    cut: [0, 0, 0, -1],
  };
  // the windscreen's foot: its front-most point; its top: the front-most point within 8 cm of its highest
  let base = null, top = null, yMax = -Infinity;
  for (let k = 0; k < mid.length; k += 2) yMax = Math.max(yMax, mid[k]);
  for (let k = 0; k < mid.length; k += 2) {
    const y = mid[k], z = mid[k + 1];
    if (!base || z < base[1]) base = [y, z];
    if (y > yMax - 0.08 && (!top || z < top[1])) top = [y, z];
  }
  if (base && top && top[0] - base[0] > 0.1 && top[1] > base[1]) {
    let a = top[1] - base[1], b = -(top[0] - base[0]);
    const l = Math.hypot(a, b); a /= l; b /= l;
    // Outward normal (0, a, b) with -0.015 m outward margin so rain/spray never pierces behind the curved canopy
    box.cut = [0, a, b, -(a * base[0] + b * base[1]) - 0.015];
    let L = l, xl = 0, xh = 0;
    for (let k = 0; k < all.length; k += 3) {
      const dy = all[k + 1] - base[0], dz = all[k + 2] - base[1], d = Math.abs(a * dy + b * dz), w = -b * dy + a * dz;
      if (d < 0.06) L = Math.max(L, w);
      if (d < 0.22 && w > -0.05 && w < L + 0.12) { xl = Math.min(xl, all[k]); xh = Math.max(xh, all[k]); }
    }
    // Use the spindle's plane for a rigged blade. In this projection the contact
    // points move on radial lines even where the glass curves away under the tip.
    const axis = m.wiper?.axis;
    box.glass = [base[0], base[1], axis ? -axis[2] : -b, axis ? axis[1] : a, xl, xh, Math.min(L, 1.65), 1];
    box.curve = fitGlassCurve(all, box.glass);
    box.windows = doorGlass(m);
  }
  return box;
}

// Fit |x| = a y + b z + c to just the moving door glazing. The two panes
// have opposite outward normals and share one metric simulation atlas.
function doorGlass(m) {
  const hinges = ['door', 'passengerDoor'].map(channel => m.articulations?.find(a => a.channel === channel));
  const left = hinges[0]?.part, right = hinges[1]?.part;
  const g = m.glazing;
  if (!left || !right || !g?.parts) return null;
  let n = 0, y0 = Infinity, y1 = -Infinity, z0 = Infinity, z1 = -Infinity;
  let X = 0, Y = 0, Z = 0, YY = 0, ZZ = 0, YZ = 0, XY = 0, XZ = 0;
  for (let i = 0; i < g.parts.length; i++) {
    if (g.parts[i] !== left && g.parts[i] !== right) continue;
    const x = Math.abs(g.positions[3 * i]), y = g.positions[3 * i + 1], z = g.positions[3 * i + 2];
    y0 = Math.min(y0, y); y1 = Math.max(y1, y);
    z0 = Math.min(z0, z); z1 = Math.max(z1, z);
    n++; X += x; Y += y; Z += z;
    YY += y * y; ZZ += z * z; YZ += y * z; XY += x * y; XZ += x * z;
  }
  if (!n) return null;
  YY -= Y * Y / n; ZZ -= Z * Z / n; YZ -= Y * Z / n;
  XY -= X * Y / n; XZ -= X * Z / n;
  const det = YY * ZZ - YZ * YZ;
  if (det < 1e-8) return null;
  const a = (XY * ZZ - XZ * YZ) / det, b = (XZ * YY - XY * YZ) / det;
  // A dry gap separates the two door edges in the simulation.
  const dz = z1 - z0 + 0.04, dy = y1 - y0;
  return { left, right, hinges, z0: z0 - 0.02, y0, dz, dy, a, b,
    span: 2 * dz * Math.hypot(1, b), height: dy * Math.hypot(1, a) };
}

// Least-squares quadratic fit h(u, v) = c0 + c1*u^2 + c2*v + c3*v^2 + c4*u^2*v of the curved canopy surface
// relative to the tangent glass plane, used to keep the animated wiper blade hugging curved windscreens.
function fitGlassCurve(pts, g) {
  const [by, bz, sy, sz, xlo, xhi, L] = g;
  const A = new Float64Array(25), rhs = new Float64Array(5);
  let cnt = 0;
  for (let k = 0; k < pts.length; k += 3) {
    const u = pts[k], dy = pts[k + 1] - by, dz = pts[k + 2] - bz;
    const v = sy * dy + sz * dz, h = sz * dy - sy * dz;
    if (u < xlo - 0.02 || u > xhi + 0.02 || v < -0.02 || v > L + 0.05 || h < -0.35 || h > 0.12) continue;
    const u2 = u * u, b = [1, u2, v, v * v, u2 * v];
    for (let r = 0; r < 5; r++) {
      rhs[r] += b[r] * h;
      for (let c = 0; c < 5; c++) A[r * 5 + c] += b[r] * b[c];
    }
    cnt++;
  }
  if (cnt < 12) return [0, 0, 0, 0, 0];
  for (let i = 0; i < 5; i++) A[i * 5 + i] += 1e-5; // Tikhonov regularization for flat/low-curvature screens
  // 5x5 Gaussian elimination with partial pivoting
  const M = Array.from({ length: 5 }, (_, r) => [A[r * 5], A[r * 5 + 1], A[r * 5 + 2], A[r * 5 + 3], A[r * 5 + 4], rhs[r]]);
  for (let c = 0; c < 5; c++) {
    let piv = c;
    for (let r = c + 1; r < 5; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    [M[c], M[piv]] = [M[piv], M[c]];
    const div = M[c][c];
    if (Math.abs(div) < 1e-12) return [0, 0, 0, 0, 0];
    for (let j = c; j <= 5; j++) M[c][j] /= div;
    for (let r = 0; r < 5; r++) {
      if (r === c) continue;
      const f = M[r][c];
      for (let j = c; j <= 5; j++) M[r][j] -= f * M[c][j];
    }
  }
  return M.map((row) => clamp(row[5], -2.5, 2.5));
}

// The windscreen's wiper in a model's body, to swing it in the rain (WIPER_PART, the vertex shader's wiperTurn): the
// pieces lying along the glass (up to 10 cm off its plane, and at most 3 cm under it, where the real pane curves
// away from the plane, but for the arm's drop into the cowl to its spindle below the foot of the glass; none of it
// glass) wholly within 2.5 cm of the line of the longest such piece, parked along it. Its pivot:
// just below the lowest of them. Null when the model has none.
const WIPER_PART = 250;
function findWiper(m, g) {
  const B = m.body, P = B.positions, Z = B.zones, I = B.indices, n = Z.length;
  if (!P || !I) return null;
  const [by, bz, sy, sz, xlo, xhi, L] = g;
  const par = new Int32Array(n);
  for (let i = 0; i < n; i++) par[i] = i;
  const root = (x) => { while (par[x] !== x) { par[x] = par[par[x]]; x = par[x]; } return x; };
  for (let t = 0; t < I.length; t += 3) { const a = root(I[t]); par[root(I[t + 1])] = a; par[root(I[t + 2])] = a; }
  const comps = new Map(), uv = new Float32Array(n * 2);
  for (let v = 0; v < n; v++) {
    const r = root(v), dy = P[v * 3 + 1] - by, dz = P[v * 3 + 2] - bz, d = sz * dy - sy * dz, w = sy * dy + sz * dz, u = P[v * 3];
    uv[v * 2] = u; uv[v * 2 + 1] = w;
    let c = comps.get(r);
    if (!c) comps.set(r, c = { ok: true, out: true, u0: 1e9, u1: -1e9, v0: 1e9, v1: -1e9, verts: [] });
    if (d < 0) c.out = false;
    if (Z[v] === ZONE.GLASS || d < -0.05 || d > 0.1 || (d < -0.03 && w > 0.02) || u < xlo - 0.05 || u > xhi + 0.05 || w < -0.25 || w > L + 0.1) c.ok = false;
    if (!c.ok) continue;
    c.u0 = Math.min(c.u0, u); c.u1 = Math.max(c.u1, u); c.v0 = Math.min(c.v0, w); c.v1 = Math.max(c.v1, w); c.verts.push(v);
  }
  const cand = [...comps.values()].filter((c) => c.ok && c.v1 > 0.05);
  if (!cand.length) return null;
  // the longest piece wholly outside the glass (the blade) sets the line, through its ends
  let main = null;
  for (const c of cand) if (c.out && (!main || Math.hypot(c.u1 - c.u0, c.v1 - c.v0) > Math.hypot(main.u1 - main.u0, main.v1 - main.v0))) main = c;
  if (!main || Math.hypot(main.u1 - main.u0, main.v1 - main.v0) < 0.15) return null;
  let e0 = null, e1 = null;
  for (const v of main.verts) { const w = uv[v * 2 + 1]; if (!e0 || w < e0[1]) e0 = [uv[v * 2], w]; if (!e1 || w > e1[1]) e1 = [uv[v * 2], w]; }
  const du = e1[0] - e0[0], dw = e1[1] - e0[1], dl = Math.hypot(du, dw), tu = du / dl, tw = dw / dl;
  // the pieces on that line, each with its span along it; the wiper is the run of them joined to the blade's (gaps
  // under 3 cm), so that a fitting further up the same line is left alone
  const along = (v) => (uv[v * 2] - e0[0]) * tu + (uv[v * 2 + 1] - e0[1]) * tw;
  const onLine = cand.filter((c) => !c.verts.some((v) => Math.abs((uv[v * 2] - e0[0]) * tw - (uv[v * 2 + 1] - e0[1]) * tu) > 0.025))
    .map((c) => { let t0 = Infinity, t1 = -Infinity; for (const v of c.verts) { const t = along(v); t0 = Math.min(t0, t); t1 = Math.max(t1, t); } return { c, t0, t1 }; });
  const seed = onLine.find((p) => p.c === main);
  if (!seed) return null;
  let lo = seed.t0, hi = seed.t1;
  const taken = new Set([seed]);
  for (let grew = true; grew;) {
    grew = false;
    for (const p of onLine) if (!taken.has(p) && p.t0 < hi + 0.03 && p.t1 > lo - 0.03) { taken.add(p); lo = Math.min(lo, p.t0); hi = Math.max(hi, p.t1); grew = true; }
  }
  const verts = [];
  for (const p of taken) for (const v of p.c.verts) verts.push(v);
  // pivot (glass u, v) a little below the lowest piece, on the line; the arm reaches to the highest
  const pu = e0[0] + tu * (lo - 0.02), pv = e0[1] + tw * (lo - 0.02), len = hi - lo + 0.02;
  const half = Math.max(Math.abs(xlo - pu), Math.abs(xhi - pu));
  return {
    verts, pivot: [pu, by + sy * pv, bz + sz * pv], u: pu, v: pv, len, park: Math.atan2(tu, tw),
    amp: Math.min(1.2, Math.asin(Math.min(0.95, half / len))), s: [0, sy, sz], n: [0, sz, -sy],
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

function uploadCarLods(lods, label, bodyModel, storage = false) {
  const mesh = toMesh(lods[0], label, bodyModel, storage);
  const filter = !!mesh.coverageSource;
  const up = (name, list) => {
    if (filter) {
      const part = partitionBody(list);
      return { ...storageIndices(label + name, part.indices), rigidCount: part.rigidCount };
    }
    return storage ? storageIndices(label + name, list.indices) : uploadIndices(label + name, list.indices, lods[0].zones.length);
  };
  const mid = lods[1] === lods[0] ? mesh : { ...mesh, ...up('-mid', lods[1]) };
  const far = lods[2] === lods[1] ? mid : { ...mesh, ...up('-far', lods[2]) };
  const out = [mesh, mid, far];
  if (lods[PACK_LOD]) out.push({ ...mesh, ...up('-pack', lods[PACK_LOD]) });
  return out;
}

// The unspun axle follows the steering and camber. Spin only turns the two columns normal to it.
// Wheel instances reuse rig1 and rig2 for the current and previous contact planes in wheel space.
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
  if (height) {
    wb[wo + 40] = sc; wb[wo + 41] = cc * ca; wb[wo + 42] = -cc * sa; wb[wo + 43] = height;
  }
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
    this.body = new Float32Array(count * IF);
    this.wheels = new Float32Array(count * 4 * IF);
    this.liveries = new Float32Array(count * CAR_DATA_FLOATS);
    this.runoff = new Float64Array(count * 2);
    this.wheelShapes = this.models.map((m) => {
      const front = wheelCylinder(m.wheel, m.dims.wheelRadius);
      return [front, m.wheelRear ? wheelCylinder(m.wheelRear, m.dims.wheelRadiusR ?? m.dims.wheelRadius) : front];
    });
    this.wheelSpin = new Float32Array(count * 4);
    this.wheelTurn = new Float32Array(count * 4);       // how far each turned in the last frame (rad): the motion blur's
    this.fresh = new Uint8Array(count).fill(1);
    this.visible = count;
    this.cabinCar = -1;            // camera subject in every view, including chase and orbit (game.js)
    this.interior = -1;            // index of the car the cockpit camera sits in (-1: none); set by the game each frame
    this.hideHalo = false;
    this._wiperPhase = new Float32Array(count);
    this._cabins = [];             // per model: its closed cabin (cabinFromGlass, filled in init) or null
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
    // copies of the instances of cars fading out of a LOD, drawn with the outgoing mesh (prepare, draw)
    this.bodyFade = new Float32Array(this.body.length); this.wheelFade = new Float32Array(this.wheels.length);
    const fadeUsage = GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST;
    this.bodyFadeBuf = buffer('car-instances-fade', this.body.byteLength, fadeUsage);
    this.wheelFadeBuf = buffer('wheel-instances-fade', this.wheels.byteLength, fadeUsage);
    this.liveryBuf = buffer('car-liveries', this.liveries.byteLength, GPUBufferUsage.COPY_DST | GPUBufferUsage.STORAGE);
    const layout = d.createPipelineLayout({ bindGroupLayouts: [frameBindGroupLayout()] });
    const tex = (binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } });
    const materialLayout = d.createBindGroupLayout({ label: 'car-materials', entries: [
      tex(0), { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } }, tex(2), tex(3),
      { binding: 4, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } }, tex(5), tex(6), tex(7),
    ] });
    const layoutG = d.createPipelineLayout({ bindGroupLayouts: [frameBindGroupLayout(), materialLayout] });
    const screen = (label, usage) => texture(label, 'rgba8unorm-srgb', DISPLAY_SIZE[0], DISPLAY_SIZE[1], { mips: 3, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | usage });
    this.displayTex = screen('car-display', GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC); this.displayWas = screen('car-display-was', 0); this.displayFresh = false;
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
    const decalTargets = GBUFFER_FORMATS.map((format, i) => (i === 2
      ? { format, writeMask: GPUColorWrite.BLUE, blend: { color: { srcFactor: 'zero', dstFactor: 'src' }, alpha: { srcFactor: 'zero', dstFactor: 'one' } } }
      : { format, writeMask: 0 }));
    // One slot per model. Each LOD shares its original vertex buffer and replaces only indices.
    this.slots = await Promise.all(this.models.map(async (m, idx) => {
      // Keep each model's CPU geometry work in its own event-loop task during loading.
      if (idx > 0) await new Promise((resolve) => setTimeout(resolve, 0));
      const tag = m.id || String(idx);
      const lods = m.lods ?? buildModelLods(m);         // (the RB17's come built from its worker)
      delete m.lods;
      const bodyLods = lods.body;
      // Every LOD draws LOD 0's vertices, so new parts go to all of them (LODs that share a mesh still share it).
      const bindParts = (parts) => {
        const bound = new Map(bodyLods.map((src) => [src, { ...src, parts }]));
        bodyLods.forEach((src, l) => { bodyLods[l] = bound.get(src); });
      };
      // a closed cockpit's windscreen wiper, swung in the rain: its vertices take a part of their own
      const cabin = this._cabins[idx] = m.interiorCut ? cabinFromGlass(m) : null;
      const wiper = !m.wiper && cabin?.glass ? findWiper(m, cabin.glass) : null;
      if (cabin) cabin.wiper = wiper;
      if (wiper) {
        const parts = new Uint8Array(m.body.zones.length);
        if (m.body.parts) parts.set(m.body.parts);
        for (const v of wiper.verts) parts[v] = WIPER_PART;
        bindParts(parts);
      }
      if (m.driverRig) bindParts(cabinParts(bodyLods[0], m.driverRig));
      if (lods.pack && lods.pack !== m.body) bodyLods[PACK_LOD] = { ...lods.pack, parts: bodyLods[0].parts };
      const body = uploadCarLods(bodyLods, `car-body-${tag}`, m);
      const wheelStorage = gpu.features.has('indirect-first-instance') && fixedBody(m);
      const front = uploadCarLods(lods.front, `car-front-${tag}`, null, wheelStorage);
      const rear = lods.rear ? uploadCarLods(lods.rear, `car-rear-${tag}`, null, wheelStorage) : front;
      const liveryImg = m.textures?.livery, detailImg = m.textures?.detail;
      const [mask, detail] = await Promise.all([
        liveryImg?.width ? imageTexture(`car-livery-${tag}`, maskFormat, liveryImg) : defaultMask,
        detailImg?.width ? imageTexture(`car-detail-${tag}`, detailFormat, detailImg) : defaultDetail,
      ]);
      const colours = await Promise.all([liveryImg?.width ? smallCopy(mask) : null, detailImg?.width ? smallCopy(detail) : null]);
      // Release uploaded ImageBitmap references while keeping truthy flags for shader generation and livery checks.
      if (liveryImg?.close) m.textures.livery = true;
      if (detailImg?.close) m.textures.detail = true;
      const materialGroup = d.createBindGroup({ label: `car-materials-${tag}`, layout: materialLayout, entries: [
        { binding: 0, resource: display }, { binding: 1, resource: materialSampler }, { binding: 2, resource: mask.createView() },
        { binding: 3, resource: detail.createView() }, { binding: 4, resource: { buffer: this.liveryBuf } }, { binding: 5, resource: tyres.createView() },
        { binding: 6, resource: marks.createView() }, { binding: 7, resource: displayWas },
      ] });
      const halo = m.class === 'f1' ? (m.haloPart ?? 5) : 0;
      const module = shader(`cars-${tag}`, CAR_WGSL(m, halo, wiper, cabin));
      const geometry = (label, entryPoint) => renderPipeline({
        label, layout: layoutG, vertex: { module, entryPoint, buffers },
        fragment: { module, entryPoint: 'fs_gbuffer', targets: gbufferTargets() },
        primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: DEPTH_MAIN,
      });
      const [pipeG, pipeFixed, pipeS] = await Promise.all([
        geometry(`cars-gbuffer-${tag}`, 'vs'),
        body[0].coverageSource ? geometry(`cars-gbuffer-fixed-${tag}`, 'vs_fixed') : null,
        renderPipeline({
          label: `cars-shadow-${tag}`, layout: layoutG, vertex: { module, entryPoint: 'vs_shadow', buffers },
          primitive: shadowPrimitive('none'), depthStencil: depthShadow(2, 2.2),
        }),
      ]);
      const { min, max } = body[0];
      const radius = Math.max(3.2, Math.hypot(Math.max(-min[0], max[0]), Math.max(0.55 - min[1], max[1] - 0.55), Math.max(-min[2], max[2])));
      const optics = [];
      if (m.glazing?.indices.length) optics.push({ ...toMesh(m.glazing, tag + '-glass-0'), canopy: true });
      if (m.lampCovers?.indices.length) optics.push({ ...toMesh(m.lampCovers, tag + '-glass-1'), canopy: false });
      // Index-only cockpit glazing subset (reusing existing vertex buffer — zero car mesh geometry edits)
      // Strictly filter to exterior canopy/windscreen glazing, excluding interior wheel LCD / mirror cover glass!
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
        if (gi.length) cockpitGlass = { vb: (glazed ? optics : body)[0].vb, ...uploadIndices(`car-cockpit-glass-${tag}`, new Uint32Array(gi), P.length / 3) };
      }
      let lensPipeline;
      if (optics.length) {
        const articulations = m.articulations?.filter((a) => m.glazing?.parts?.includes(a.part) || m.lampCovers?.parts?.includes(a.part));
        const module = shader('car-glazing', WGSL_CAR_LENSES(articulationWgsl({ articulations }), m.wiper));
        lensPipeline = await renderPipeline({
          label: `car-glazing-${tag}`, layout: 'auto', vertex: { module, entryPoint: 'vs', buffers },
          fragment: { module, entryPoint: 'fs', targets: transparentTargets() },
          primitive: { topology: 'triangle-list', cullMode: 'back' }, depthStencil: DEPTH_READ,
        });
      }
      return { radius, lensPipeline, pipeG, pipeFixed, pipeS, module, materialGroup, optics, cockpitGlass, lods: body.map((b, l) => [b, front[wheelLevel(l)], rear[wheelLevel(l)]]), reflection: { body: bodyLods[1], livery: colours[0], detail: colours[1], ink: LIVERIES[m.id] ? (x, y, z) => liveryInk(m.id, x, y, z) : null } };
    }));
    const s0 = this.slots[0];
    this.coverage = await CarCoverage.create(this);
    this.wheelCoverage = await WheelCoverage.create(this);
    this.blas = buildCarBlas(this.slots.map((slot) => slot.reflection));
    const shades = this.slots.map((slot, i) => bakeCarShade(slot.reflection.body, this.models[i].dims));
    this.shadeBuf = storageBuffer('car-shades', new Float32Array(shades.flatMap((field) => [...field])));
    for (const slot of this.slots) delete slot.reflection;
    this.pipeD = await renderPipeline({
      label: 'cars-decal', layout,
      vertex: { module: s0.module, entryPoint: 'vs_decal', buffers: [{ ...inst, attributes: inst.attributes.filter((a) => [4, 5, 6, 11].includes(a.shaderLocation)) }] },
      fragment: { module: s0.module, entryPoint: 'fs_decal', targets: decalTargets },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: 'greater' },
    });
  }

  setModel(i, idx) { this.modelIndex[i] = clamp(idx | 0, 0, this.models.length - 1); }

  // Linear RGB colours; an optional fourth component sets clearcoat strength (defaults to 1). No pigment returns more than
  // PIGMENT of the light (Filament's upper bound for anything but metal, 240 in sRGB): a colour beyond it keeps its hue.
  setLiveryColors(i, colors4, tyreColor) {
    const offset = i * CAR_DATA_FLOATS, data = this.liveries;
    for (let k = 0; k < 4; k++) {
      const c = colors4[k], j = offset + k * 4, [low, mid, high] = [c[0], c[1], c[2]].sort((a, b) => a - b);
      const most = lerp(ONE_BAND, PIGMENT, smoothstep(0.08, 0.6, mid / Math.max(high, 1e-6))), tone = Math.min(1, most / Math.max(high, 1e-6));
      for (let n = 0; n < 3; n++) data[j + n] = Math.max(c[n] * tone, high * tone * 0.015);
      data[j + 3] = c[3] ?? 1;
    }
    if (tyreColor) {
      data[offset + 16] = tyreColor[0]; data[offset + 17] = tyreColor[1]; data[offset + 18] = tyreColor[2];
    }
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

  // The steering wheel's display image: `levels` are canvases (or bitmaps) for mip 0, 1, 2 at DISPLAY_SIZE, half and
  // a quarter of it (ui/onboard.js keeps them; drawn at the HUD's rate, uploaded only when they changed); null in a frame
  // that brings no new one. displayWas holds the picture of the frame before, so the two differ only in the frame of a change.
  updateDisplay(levels) {
    if (!this.displayTex) return;
    if (this.displayFresh) {
      const enc = gpu.device.createCommandEncoder({ label: 'car-display-was' });
      for (let m = 0; m < 3; m++) enc.copyTextureToTexture({ texture: this.displayTex, mipLevel: m }, { texture: this.displayWas, mipLevel: m }, [DISPLAY_SIZE[0] >> m, DISPLAY_SIZE[1] >> m]);
      gpu.device.queue.submit([enc.finish()]);
    }
    this.displayFresh = !!levels;
    if (!levels) return;
    for (let m = 0; m < 3 && m < levels.length; m++) {
      gpu.device.queue.copyExternalImageToTexture({ source: levels[m] }, { texture: this.displayTex, mipLevel: m }, [DISPLAY_SIZE[0] >> m, DISPLAY_SIZE[1] >> m]);
    }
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

  // rs: render state from Car.sampleRender(); brake 0..1 (tail lamps), lights 0..1 (headlamps), glow[4] brake discs 0..1
  // Integrate travel on game time. Changing speed steers the next increment,
  // never the entire distance travelled. Double precision keeps a long race's
  // sub-millimetre increments from disappearing into a float32 accumulator.
  advanceWater(i, speed, dt) {
    if (!(dt > 0)) return;
    const lv = this.liveries, a = i * CAR_DATA_FLOATS, j = a + FLOW_OFFSET;
    const t = saturate((Math.abs(speed) - 12) / 40), fast = t*t*(3 - 2*t);
    lv[j] = this.runoff[2*i] += dt * 0.45 * fast;
    lv[j+1] = this.runoff[2*i+1] += dt * 0.022 * (1 - fast * 0.88);
    lv[j+2] = fast;
    const delta = this.body[i * IF + 45] - lv[a + PREV_ART_OFFSET + 13];
    lv[j+3] = Math.abs(delta) > 1e-5 ? Math.sign(delta) : lv[j+3] * Math.exp(-dt / 0.48);
    this.liveryDirty = true;
  }

  set(i, rs, brake, lights, glow, tyres = null, weather = '') {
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
    b[o + 29] = rs.rpmShiftN > 0 ? rs.rpmShiftN : 0.98;      // (the fallback: bare render states in tests)
    b[o + 30] = (dims.length || 5) * 0.5;
    // last frame's articulation channels (32-47) kept for the rigged parts' motion vectors (CarLivery.prevAero..prevRig2):
    // copied before this frame's are written, or after them when the pose was reset
    if (!fresh) this._keepArt(i);
    // active aero channels for the rigged parts (AERO_CHANNELS order); the stand-in's rear wing uses rearWing / airBrake
    const ae = rs.aero;
    if (ae) { b[o + 32] = ae.frontFlap; b[o + 33] = ae.rearWing; b[o + 34] = ae.airBrake; b[o + 35] = ae.lowDrag; }
    // rig channels (RIG_CHANNELS order): steer, rpm, interior, lamp; suspension compressions; right door; wiper; hazard; left door
    b[o + 36] = rs.wheels[0].steer; b[o + 37] = rs.rpmN || 0; b[o + 38] = i === this.interior ? 1 : 0; b[o + 39] = rs.lamp ? rs.lamp + (rs.lampPhase || 0) * 0.999 : 0;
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
    // Time trials and online cars without compound simulation follow the
    // same sidewall convention as tyreColor. Never override a fitted slick.
    const compound = tyres?.compound.id ?? (weather === 'rain' || weather === 'storm' ? 'inter' : '');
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
        wb.copyWithin(wo + 12, wo, wo + 12);
        if (dims.tyreContact) wb.copyWithin(wo + 44, wo + 40, wo + 44);
      }
      const camber = (axle ? dims.camberR : dims.camberF) ?? 0;
      const radius = axle ? dims.wheelRadiusR ?? dims.wheelRadius : dims.wheelRadius;
      wheelPose(wb, wo, b, o, phi, camber, a, dims.tyreContact ? radius : 0);
      wb[wo + 3] = wh.pos[0]; wb[wo + 7] = wh.pos[1]; wb[wo + 11] = wh.pos[2];
      if (fresh) {
        wb.copyWithin(wo + 12, wo, wo + 12);
        if (dims.tyreContact) wb.copyWithin(wo + 44, wo + 40, wo + 44);
      } else if (rate > 0.3) {
        // Advance only the spin in the previous frame, preserving its steer, camber and body pose.
        const angle = a - da - last, c = Math.cos(angle), s = Math.sin(angle);
        for (let j = 0; j < (dims.tyreContact ? 4 : 3); j++) {
          const row = wo + (j === 3 ? 44 : 12 + 4 * j); // the contact plane changes basis with the three pose rows
          const y = wb[row + 1], z = wb[row + 2];
          wb[row + 1] = y * c + z * s;
          wb[row + 2] = z * c - y * s;
        }
      }
      wb[wo + 24] = shape[axle][0]; wb[wo + 25] = shape[axle][1]; wb[wo + 26] = 2;     // (> 0.5: a wheel; 2 +- 0.4 share: its LOD fade)
      wb[wo + 27] = glow ? glow[k] : 0;
      // Wheel instances have no body half-width (c1.x). All fields fit
      // exactly in a float. The sign reverses the spin on the left axle end.
      const condition = tyres ? Math.round(tyres.wear[k] * 255) * 256 + Math.round(tyres.dirt[k] * 255) : 0;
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
  // up the car's own axis, the body's radius and room for the wheels and moving aero (renderer._dynamicFootprints)
  shadowSpheres(out) {
    const B = this.body;
    for (let i = 0; i < this.visible; i++) {
      const o = i * IF, r = (this.slots?.[this.modelIndex[i]]?.radius ?? 3.2) + 0.75;
      out.push(B[o + 3] + B[o + 1] * 0.55, B[o + 7] + B[o + 5] * 0.55, B[o + 11] + B[o + 9] * 0.55, r);
    }
  }

  // Body LOD per car by projected size (carlod.js), changed by a 0.3 s dithered cross-fade (LodFades, common.js
  // lodFadeKeep): the incoming mesh is drawn from the instance buffers with its share in c0.z (instance float 26), the
  // outgoing one from copies of the instances with the complementary share. Shadows keep their own distance rule: the
  // two near LODs cast the same shadow to within a texel, and the far cascades always use LOD 2.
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
      lod[i * 2] = F.cur[i];
      lod[i * 2 + 1] = subject ? 0 : distance <= shadowScale * radius ? (pack ? PACK_LOD : 0) : 1;
      // the share codes: +share on the incoming draw, -share on the outgoing copy (never 0 while fading: 0 = no fade)
      const fading = F.fading(i), share = fading ? Math.max(F.share(i), 0.004) : 0;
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

  prepare(renderer, view, enc) {
    const q = gpu.device.queue;
    // Smooth continuous per-car wiper phase integration, on game time (frozen in a paused race, as the beads it wipes),
    // snapping prev = cur on a history reset (a mere step of the render scale is none)
    const rain = renderer.rain || 0, gameDt = renderer.simDt ?? renderer.dt;
    const rawDt = Number.isFinite(gameDt) ? gameDt : view.data[V.camFwd + 3];
    const dt = Number.isFinite(rawDt) ? Math.min(Math.max(rawDt, 0), 0.05) : 1 / 60;
    const omega = (2 * Math.PI) / wiperPeriod(rain), run = rain >= 0.02;
    const snap = isReset(renderer, view);
    const B = this.body, lv = this.liveries, TAU = Math.PI * 2;
    for (let i = 0; i < this.visible; i++) {
      if (this.models[this.modelIndex[i]].wiper) continue;   // model-specific wiper sweep is in channel 9 already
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
    q.writeBuffer(this.bodyBuf, 0, this.body);
    q.writeBuffer(this.wheelBuf, 0, this.wheels);
    if (this.liveryDirty) {
      q.writeBuffer(this.liveryBuf, 0, this.liveries);
      this.liveryDirty = false;
    }
    const lod = this.lod, fades = this.fades;
    this._cull(0, view, (i) => {
      if (fades.fading(i)) this.fadeList.push(this.modelIndex[i] * LOD_COUNT + fades.prev[i], i, 1);
      return lod[i * 2];
    });
    // Far shadow cascades (v >= 3: cascades 2-3, 150-750 m) use LOD 2; near cascades use the close or medium mesh.
    const shadows = renderer.shadows.views, sunUp = view.data[V.sunDir + 3];
    for (let v = 1; v <= shadows.length; v++) {
      if (sunUp) this._cull(v, shadows[v - 1], (i) => (v >= 3 ? 2 : lod[i * 2 + 1]));
      else this.runs[v] = [];
    }
    if (this.fadeList.length) {
      q.writeBuffer(this.bodyFadeBuf, 0, this.bodyFade);
      q.writeBuffer(this.wheelFadeBuf, 0, this.wheelFade);
    }
    this.coverage?.prepare(enc, view, this.runs[0], this.fadeList);
    this.wheelCoverage?.prepare(enc, view, this.runs[0], this.wheelBuf, this.count);
  }

  // The cars in view v's frustum, as runs [key, first car, count] of consecutive cars with the same model and level(i).
  _cull(v, view, level, exclude = -1) {
    const runs = this.runs[v] ??= [], B = this.body;
    runs.length = 0;
    for (let i = 0; i < this.visible; i++) {
      const o = i * IF, L = runs.length;
      if (i === exclude || !sphereInFrustum(view.planes, view.planeCount, B[o + 3], B[o + 7] + 0.55, B[o + 11], B[o + 25])) continue;
      const key = this.modelIndex[i] * LOD_COUNT + level(i);
      if (L && runs[L - 3] === key && runs[L - 2] + runs[L - 1] === i) runs[L - 1]++;
      else runs.push(key, i, 1);
    }
  }

  // The light starts inside the lens. Exclude its own shell, including the splitter below it.
  // This temporary run list is consumed before the mirrors build theirs.
  drawLamp(pass, view, owner) {
    // The five-tap shadow filter resolves the body silhouette at medium LOD. Keep a
    // neighbouring hypercar's million-triangle cockpit out of both depth passes.
    this.cullView(view, MIRROR_RUNS, view.width * view.projNJ[0] / 2, 110, owner);
    this.draw(pass, 'shadow', MIRROR_RUNS);
  }

  // The cars in a mirror's view v (pxRad: its pixels per radian; pxMax: its half diagonal in pixels), each at the level
  // of detail of its size there (carlod.js, by size alone: the main view's near range, which keeps a car within 16 m at
  // full detail at any resolution, does not apply to a picture a few hundred pixels across), no larger than the picture
  // itself (the car the mirror is on fills part of it: its full mesh, 0.2 to 1.6 million triangles, cost the
  // RB17's mirror 0.2 ms at 1080p for nothing a 46-pixel-high picture can show). The main view's level is the
  // hysteresis' last one.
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

  // The closed cabin of car i, for the rain (render/rain.js): out[0..11] the rows of the world-to-car transform
  // (x, y, z, offset), out[12..14] the cabin box's low corner in the car (w = 1: there is one), out[16..18] its high
  // corner, out[20..23] the windscreen's plane (inside where n.p + d < 0). The cabin is read off the model's own glass:
  // the box its panes enclose from the floor of the cockpit up, cut at the front by the plane of the windscreen.
  // Returns false (and clears the flag) for an open cockpit.
  cabinOf(i, out) {
    out[15] = 0;
    if (i < 0 || i >= this.count) return false;
    const c = this._cabins[this.modelIndex[i]];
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

  // The windscreen of car i's closed cockpit, for the water on it (render/windscreen.js): out[0..11] the world-to-car
  // rows as in cabinOf, out[12..13] the foot of the glass on the centre line (y, z), out[14..15] the direction up it
  // (y, z), out[16..18] its u (x) range and its length up the slope, out[19] = 1; its wiper: out[20..21] the pivot
  // (glass u, v), out[22] the arm's length, out[23] the swing's amplitude, out[24] where it parks (rad from up the
  // glass toward +u). For a fitted blade (25 = 1), 27 holds the integrated phase. For an authored
  // blade (25 = 2), 26 and 27 are the signed current and previous poses. 28 is its inner radius.
  // 29..32 store the inner and outer radii at the start and midpoint of this angular interval.
  // False for an open cockpit.
  glassOf(i, out) {
    if (!this.cabinOf(i, out) || !this._cabins[this.modelIndex[i]].glass) return false;
    const c = this._cabins[this.modelIndex[i]], w = c.wiper;
    out.set(c.glass, 12);
    const rig = this.models[this.modelIndex[i]].wiper;
    out[28] = 0;
    if (rig?.reach) {
      // Same quadratic interpolation as wipe() in the vertex shader. Both poses
      // come from the animation, including manual On, the return to park and pause.
      const current = this.body[i * IF + 45];
      const previous = this.liveries[i * CAR_DATA_FLOATS + PREV_ART_OFFSET + 13];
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
      out[26] = current; out[27] = previous;
    } else if (w) {
      out[20] = w.u; out[21] = w.v; out[22] = w.len; out[23] = w.amp; out[24] = w.park; out[25] = 1;
      out[26] = 0; out[27] = this._wiperPhase[i];
    } else {
      out.fill(0, 20);
    }
    return true;
  }
  cockpitGlassOf(i) {
    if (i < 0 || i >= this.count || !this.slots) return null;
    const mi = this.modelIndex[i], slot = this.slots[mi], c = this._cabins[mi];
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
        slot.lensGroup = bindGroup(lensPipeline, 0, [slot.lensView, slot.lensSky, sampler('linear'), this.liveryBuf, slot.lensRain, renderer.carUbo, renderer.ssr.surroundings.buffer], 'car-glazing');
      }
      pass.setPipeline(lensPipeline);
      pass.setBindGroup(0, slot.lensGroup);
      pass.setVertexBuffer(1, this.bodyBuf);
      const start = runs[r + 1], count = runs[r + 2];
      const cutInterior = this.interior >= start && this.interior < start + count && this.models[mi].interiorCut;
      for (const mesh of optics) {
        pass.setVertexBuffer(0, mesh.vb);
        pass.setIndexBuffer(mesh.ib, mesh.indexFormat);
        // Skip interior car's laminated canopy mesh so its inward-facing inner pane never obscures the cockpit camera.
        if (mesh.canopy && cutInterior) {
          const before = this.interior - start, after = start + count - this.interior - 1;
          if (before > 0) pass.drawIndexed(mesh.indexCount, before, 0, 0, start);
          if (after > 0) pass.drawIndexed(mesh.indexCount, after, 0, 0, this.interior + 1);
        } else {
          pass.drawIndexed(mesh.indexCount, count, 0, 0, start);
        }
      }
    }
  }

  _drawBody(pass, slot, mesh, start, count, outgoing = false) {
    pass.setPipeline(slot.pipeFixed);
    this.coverage.draw(pass, mesh, start, count, outgoing);
    pass.setPipeline(slot.pipeG);
    if (mesh.rigidCount < mesh.indexCount) {
      pass.setIndexBuffer(mesh.ib, mesh.indexFormat);
      pass.drawIndexed(mesh.indexCount - mesh.rigidCount, count, mesh.rigidCount, 0, start);
    }
  }

  // The body and wheels of the cars in run r and the runs linked after it, from the live or the fading-out instances.
  _drawParts(pass, mi, lm, runs, r, next, main, outgoing = false, parts = 3) {
    for (let part = 0; part < parts; part++) {
      const mesh = lm[part], mul = part ? 2 : 1, body = !part && main && this.coverage?.meshes[mi];
      const wheels = part && main && !outgoing && this.wheelCoverage?.frame[part - 1];
      const buf = outgoing ? (part ? this.wheelFadeBuf : this.bodyFadeBuf) : part ? this.wheelBuf : this.bodyBuf;
      pass.setVertexBuffer(0, mesh.vb);
      pass.setVertexBuffer(1, buf, part === 2 ? this.count * 2 * IF * 4 : 0);
      pass.setIndexBuffer(mesh.ib, mesh.indexFormat);
      for (let q = r; q >= 0; q = next[q / 3]) {
        const start = runs[q + 1] * mul, count = runs[q + 2] * mul;
        if (body) this._drawBody(pass, this.slots[mi], mesh, start, count, outgoing);
        else if (wheels) drawFiltered(pass, mesh, start, count, wheels);
        else pass.drawIndexed(mesh.indexCount, count, 0, 0, start);
      }
    }
  }

  draw(pass, kind, viewIndex = 0) {
    const runs = this.runs[viewIndex];
    if (!runs?.length) return;
    if (kind === 'gbuffer') {
      pass.setPipeline(this.pipeD);
      pass.setVertexBuffer(0, this.bodyBuf);
      for (let r = 0; r < runs.length; r += 3) pass.draw(6, runs[r + 2], 0, runs[r + 1]);
    }
    const shadow = kind === 'shadow', main = kind === 'gbuffer' && !viewIndex;
    // Link runs with the same model and LOD, backwards to retain their original draw order.
    // Each car starts at most one run, so the scratch arrays serve every view and pass.
    const first = this.firstDrawRun, next = this.nextDrawRun;
    first.fill(-1);
    for (let r = runs.length - 3; r >= 0; r -= 3) {
      const key = runs[r];
      next[r / 3] = first[key];
      first[key] = r;
    }
    for (let mi = 0; mi < this.slots.length; mi++) {
      const slot = this.slots[mi];
      let bound = false;
      for (let l = 0; l < slot.lods.length; l++) {
        const start = first[mi * LOD_COUNT + l], lm = slot.lods[l];
        if (start < 0) continue;
        if (!bound) {
          pass.setPipeline(shadow ? slot.pipeS : slot.pipeG);
          pass.setBindGroup(1, slot.materialGroup);
          bound = true;
        }
        this._drawParts(pass, mi, lm, runs, start, next, main);
      }
    }
    // Outgoing main-view mesh. Its visible pose is the same, with complementary dither.
    if (!main) return;
    const fl = this.fadeList;
    for (let f = 0; f < fl.length; f += 3) {
      const mi = Math.floor(fl[f] / LOD_COUNT), slot = this.slots[mi], l = fl[f] % LOD_COUNT;
      const sameWheels = wheelLevel(l) === wheelLevel(this.lod[fl[f + 1] * 2]);
      pass.setPipeline(slot.pipeG);
      pass.setBindGroup(1, slot.materialGroup);
      this._drawParts(pass, mi, slot.lods[l], fl, f, [], main, true, sameWheels ? 1 : 3);
    }
  }
}

export { DISPLAY_SIZE, WGSL_CAR_MATERIAL, WGSL_CAR_PATTERN, CAR_WGSL, Cars, cabinFromGlass };
