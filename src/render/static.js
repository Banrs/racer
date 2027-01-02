// Static scenery. The material is chosen per vertex
// (colour.a = material id, colour.rgb = tint, uv = material coordinates, mostly metres).
import { bindings, tex2d, texCube } from './bindings.js';
import { layoutGroup, gpu, shader, renderPipeline, bindLayout, pipelineLayout } from '../gpu/device.js';
import { frameBindGroupLayout, gbufferPipeline, transparentTargets, DEPTH_READ, shadowPipelines, VERTEX_LAYOUT, MODEL, WGSL_TEXTURED, WGSL_VERTEX } from './common.js';
import { MAT, MAT_M } from './textures.js';
import { crowdAtlas, CROWD } from './crowdatlas.js';
import { floorAtlas } from './floor.js';
import { aabbInFrustum } from '../core/math.js';

// Uniform sweep ID in the upper three bits of normal.w. Lower bits carry height in metres.
const GEAR = { TRIM: 0, JACKET: 1, PANTS: 2, SLEEVE: 3, SKIN: 4, SHELL: 5, CAP: 6, RADIO: 7 };
const SM = {
  CONCRETE: 0,   // uv metres; panel joints every 4 m along u
  GALV: 1,       // galvanised steel
  PAINT: 2,      // plain painted surface
  RUBBER: 3,     // belts, tyres
  REFLECTOR: 4, // retroreflective insert on a roadside delineator
  WOOD: 5,
  FENCE: 6,      // wire mesh, uv metres (see-through)
  GLASS: 7,      // glazing with mullions; windows light up at dusk. uv metres
  LAMP: 8,       // emissive: uv.x = nits when on; uv.y = 0 switches on at dusk, 1 always on
  SIGN: 9,       // signage atlas, uv = atlas coordinates; back-lit at dusk
  MEMBRANE: 10,  // coated fabric roof, one skin seen from both sides: the sun glows through it. uv metres (x along, y up the span)
  ROOF: 11,      // standing-seam metal, uv metres
  ASPHALT: 12,
  UNIFORM: 13,   // articulated officials (crew.js)
  CLOTH: 14,     // fixed banners (lit from both sides)
  FLAG: 30,      // cloth on poles, uv.x signed distance along the flag, uv.y down
  MATRIX: 31,    // light panel, tint.r * 255 = id, uv metres across its lit field
  PIT: 32,       // stadium precast units, tint carries the venue stripe
  STUDIO: 34,    // the garage's floor and wall (studioroom.js): the tint is the square root of its paint and of the light it stands in, or 256 steps would show as bands
  APRON: 35,     // pit asphalt and service bays, v in metres from the circuit
  BAY: 38,       // epoxy floor: R/G carry the contact layer and bay width
  BLANKET: 37,   // insulated tyre covers
  DRAWERS: 36,   // tool cabinets in the garages
  SCREEN: 33,    // a team's monitor: uv 0 .. 1 across and down it, tint.r * 255 = its seed, tint.g * 255 = what it shows (monitor())
  // grandstands (src/world/trackside/grandstands.js); seats and figures: uv.x = seat index along the row from the building's
  // start, tint = [row id / 255, row fraction 0 front .. 1 top, seats per row / 4080]
  SEATBACK: 15,  // seat backs on a pedestal, card standing on the tread, uv.y 0 tread .. 1 top of the back
  SEATPAN: 16,   // seat pans, card over the tread, uv.y across
  FIGURE: 17,    // seated (some standing, some waving) spectator per seat, uv.y metres above the tread
  CURTAIN: 18,   // curtain wall with interior rooms behind it, uv metres; tint.g * 10 = storey height, tint.r cell seed
  SOFFIT: 19,    // roof underside: a ceiling of satin metal planks with open joints (uv.x metres along)
  PANE: 20,      // clear laminated screens and balustrades, uv metres: only in chunks added with wire = true (see fs_fence)
  BARRIER: 22,   // coped concrete barrier: uv.x metres along, uv.y metres up the profile from the track-side foot (WALL_PTS, trackside.js)
  WING: 23,      // the smooth skins of the wing roofs (kit.js): satin panels with hairline joints, uv metres (x along, y back from the leading edge)
  BELT: 24,      // energy-absorbing barrier blocks (moulded modules 1.5 m long): uv metres (x along, y up the face and over the top), tint = the colour of the first of its two bands
  RAIL: 25,      // armco rail: uv.x metres along (a lap joint every 4 m), uv.y metres across the profile
  CLAD: 26,      // wall of flat panels (painted metal or precast), uv metres: joints every 1.5 m x 3.2 m, weathered
  DECK: 27,      // profiled metal roof deck seen from below, uv metres (ribs across uv.x)
  SHUTTER: 28,   // sectional garage door, uv metres (panels across uv.y)
  LED: 29,       // LED display board (perimeter boards, grandstand fascia ribbons): uv = atlas coordinates of the artwork
  PERSON: 21,    // one spectator: a quad whose four corners all sit at the seat (the top pair 2 m higher); the vertex
                 // shader stands the figure up toward the viewer. normal.xz faces the track, normal.y = -+1 (top) or
                 // -+0.5 (bottom) for the left / right corner, uv.x = seat index, tint as for FIGURE
};
// The crowd's two levels of detail cross-fade between these distances (metres): single figures (PERSON) inside,
// row cards (FIGURE) outside. Chunks are added with { near } / { far } so the level not needed is not drawn.
const CROWD_LOD = { far: 95, near: 132 };

// Fragments of opaque chunks never discard. Test all vertices once, including mixed-material bridges.
const CUTOUT = new Uint8Array(256);
for (const id of [SM.PERSON, SM.FIGURE, SM.SEATPAN, SM.SEATBACK, SM.FENCE, SM.PANE]) CUTOUT[id] = 1;
function hasCutout(v) {
  for (let i = 31; i < v.length; i += VERTEX_LAYOUT.arrayStride) if (CUTOUT[v[i]]) return true;
  return false;
}

const isAny = (...names) => names.map(k => `m == ${SM[k]}`).join(' || ');
// Barrier blocks: every fourth pair of modules (3 m) wears the venue's colour, so a band ends on a joint.
const WGSL_VENUE_DETAIL = /* wgsl */`
// FIA light panels. Share decoding and flash phase between raster, rear views and traced reflections.
fn panelLight(red: f32) -> vec3f {
  let id = u32(red * 255.0 + 0.5);
  let word = view.signals[id >> 6u][(id >> 4u) & 3u];
  let flag = (word >> (2u * (id & 15u))) & 3u;
  if (flag == 1u) { return vec3f(0.008, 1.0, 0.105); }
  if (flag >= 2u && fract(view.camPos.w * 2.0) < 0.5) { return vec3f(1.0, 0.49, 0.008); }
  return vec3f(0.0);
}
fn beltTint(tint: vec3f, along: f32) -> vec3f {
  return select(vec3f(0.56, 0.565, 0.57), tint, fract(along / 12.0) < 0.25);
}
// Average over both edges of a narrow groove, even below one pixel.
fn groove(d: f32, h: f32, fw: f32) -> f32 {
  let w = max(fw, 0.0005);
  return min(sat((h - d) / w + 0.5), 2.0 * h / w);
}
// Filter the tyres' paths, steel and slots separately. The slots are entirely inside the drain.
fn pitApron(v: f32, fw: f32, base: vec3f, rubber: f32, slots: f32) -> vec4f {
  let track = groove(abs(abs(v - 16.7) - 0.84), 0.39, 0.78 + fw);
  let d = abs(v - 25.65);
  let drain = groove(d, 0.104, fw);
  let steel = drain - 0.95 * slots * groove(d, 0.075, fw);
  return vec4f(base * ((1.0 - 0.41 * track * rubber) * (1.0 - drain)) + steel * vec3f(0.23, 0.22, 0.21), drain);
}`;
const STATIC_WGSL = /* wgsl */`
diagnostic(off, derivative_uniformity);
${WGSL_TEXTURED}
${WGSL_VENUE_DETAIL}
${bindings({
  signTex: tex2d, crowdA: tex2d, crowdB: tex2d, skyCube: texCube,
  bayLight: 'texture_2d_array<f32>',
}, 0, 1)}
${WGSL_VERTEX}
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) world: vec3f, @location(1) normal: vec3f, @location(2) uv: vec2f,
  @location(3) color: vec3f, @location(4) @interpolate(flat) mat: f32,
  @location(5) prev: vec3f,
  @location(6) @interpolate(flat) aux: vec4f,
}
const CROWD_FADE0 = ${CROWD_LOD.far}.0;
const CROWD_FADE1 = ${CROWD_LOD.near}.0;

// ---- spectators: who sits in a seat, and what they wear. Shared by the single figures and the far row cards, so
// the two levels of detail agree seat by seat. seat: index along the row; row: global row id; tint: see SM.FIGURE.
struct Person { on: f32, stand: f32, cell: f32, flip: f32, sc: f32, dx: f32 }
fn personAt(seat: f32, row: f32, tint: vec3f) -> Person {
  var P: Person;
  let L = max(tint.b * 4080.0, 16.0);
  let xc = abs(seat / L - 0.5) * 2.0;
  let h = hash22(vec2f(seat, row * 17.0 + 3.0));
  let h2 = hash22(vec2f(seat * 1.3 + 11.0, row * 5.0));
  let h3 = hash22(vec2f(seat * 0.7 + 5.0, row * 2.3 + 9.0));
  // occupancy: a slowly varying density, fuller in the middle and lower down, with thin blocks and a few empty ones
  let blk = vnoise2(vec2f(seat / 15.0, row / 5.0) + vec2f(tint.b * 913.0, 3.0));
  let blot = hash21(vec2f(floor(seat / 13.0) + 5.0, floor(row / 4.0)));
  let occ = (0.98 - 0.32 * tint.g * tint.g - 0.3 * xc * xc * xc) * mix(0.5, 1.04, smoothstep(0.22, 0.6, blk)) - 0.6 * step(0.94, blot);
  P.on = step(h.x, occ);
  // here and there a group is on its feet
  let ex = vnoise2(vec2f(seat / 7.0 + 40.0, row / 2.5 + tint.b * 517.0));
  P.stand = step(h2.x, 0.02 + 0.5 * smoothstep(0.76, 0.88, ex));
  var cell = floor(h3.x * 47.999);
  if (cell % 16.0 >= 14.0 && ex < 0.62 && h3.y < 0.75) { cell -= 14.0; }      // raised arms mostly where it is lively
  if (P.stand > 0.5) { cell = 48.0 + floor(h3.x * 15.999); }
  P.cell = cell;
  P.flip = select(-1.0, 1.0, h2.y > 0.5);
  P.sc = 0.93 + 0.14 * h3.y;
  P.dx = (h.y - 0.5) * 0.1;
  return P;
}
// Clothing: mostly muted everyday colours, some whites, a share of team colours.
fn cloth(u: f32, v: f32) -> vec3f {
  let k = u * 100.0;
  var c = vec3f(0.6, 0.6, 0.58);
  if (k > 21.0) { c = vec3f(0.03, 0.031, 0.035); }
  if (k > 35.0) { c = vec3f(0.028, 0.042, 0.095); }
  if (k > 49.0) { c = vec3f(0.17, 0.17, 0.175); }
  if (k > 58.0) { c = vec3f(0.09, 0.15, 0.27); }
  if (k > 66.0) { c = vec3f(0.34, 0.28, 0.19); }
  if (k > 72.0) { c = vec3f(0.07, 0.085, 0.05); }
  if (k > 77.0) { c = vec3f(0.15, 0.035, 0.04); }
  if (k > 81.0) { c = vec3f(0.36, 0.055, 0.045); }
  if (k > 87.0) { c = vec3f(0.52, 0.19, 0.1); }
  if (k > 91.0) { c = vec3f(0.48, 0.37, 0.09); }
  if (k > 92.5) { c = vec3f(0.05, 0.2, 0.19); }
  if (k > 95.0) { c = vec3f(0.27, 0.4, 0.55); }
  if (k > 97.5) { c = vec3f(0.42, 0.23, 0.27); }
  if (k > 99.0) { c = vec3f(0.11, 0.24, 0.1); }
  return mix(c, vec3f(luma(c)), 0.13) * (0.5 + 0.44 * v);
}
struct Dress { top: vec3f, legs: vec3f, skin: vec3f, accent: vec3f, hair: vec3f }
fn dress(seat: f32, row: f32) -> Dress {
  var D: Dress;
  let a = hash22(vec2f(seat * 1.9 + 2.0, row * 3.1 + 7.0));
  let b = hash22(vec2f(seat * 0.53 + 9.0, row * 7.7 + 1.0));
  let c = hash22(vec2f(seat * 2.7 + 4.0, row * 1.3 + 5.0));
  // friends and fan groups dress alike: a few neighbouring seats share a shirt
  let g = floor((seat + floor(hash11(row + 0.5) * 3.0)) / 3.0);
  let gh = hash22(vec2f(g * 1.7 + 0.5, row * 9.1 + 2.0));
  var u = a.x;
  if (gh.x > 0.9) { u = 0.81 + 0.11 * gh.y; }
  D.top = cloth(u, a.y);
  let lk = b.x;
  D.legs = vec3f(0.03, 0.042, 0.075);
  if (lk > 0.45) { D.legs = vec3f(0.022, 0.022, 0.026); }
  if (lk > 0.65) { D.legs = vec3f(0.13, 0.18, 0.26); }
  if (lk > 0.77) { D.legs = vec3f(0.3, 0.25, 0.17); }
  if (lk > 0.89) { D.legs = vec3f(0.14, 0.14, 0.14); }
  if (lk > 0.95) { D.legs = vec3f(0.5, 0.5, 0.48); }
  D.legs *= 0.8 + 0.4 * b.y;
  D.skin = mix(vec3f(0.5, 0.31, 0.22), vec3f(0.36, 0.2, 0.125), smoothstep(0.0, 0.7, c.x));
  D.skin = mix(D.skin, vec3f(0.13, 0.072, 0.045), smoothstep(0.78, 0.95, c.x));
  D.accent = cloth(c.y * c.y * 0.97, 0.3 + 0.7 * a.y);
  D.hair = vec3f(0.028, 0.019, 0.012);
  if (b.y > 0.35) { D.hair = vec3f(0.012, 0.011, 0.01); }
  if (b.y > 0.6) { D.hair = vec3f(0.085, 0.05, 0.025); }
  if (b.y > 0.75) { D.hair = vec3f(0.3, 0.21, 0.1); }
  if (b.y > 0.87) { D.hair = vec3f(0.36, 0.36, 0.34); }
  return D;
}

// Cloth displacement and slope along the hem. The anchored edge stays put.
fn flagFold(p: vec3f, uv: vec2f, time: f32) -> vec3f {
  let u = abs(uv.x);
  let phase = dot(p.xz, vec2f(0.22, 0.36)) - u * 5.25 + uv.y * 1.37 + time * 3.95 + 1.35 * (view.wind.w - (view.camPos.w - time) * view.wind.z);
  let ripple = phase * 1.71 - 1.4 * uv.y;
  let gain = (0.071 + 0.026 * view.wind.z) * min(u, 1.5);
  let fold = gain * (sin(phase) + 0.36 * sin(ripple));
  let slope = gain * (cos(phase) + 0.616 * cos(ripple));
  return vec3f(fold, 0.47 * gain * cos(phase * 0.77), slope);
}

// Weight transfers through the hips while a mechanic follows traffic.
// Vertices of each joint have a common phase so feet stay planted.
fn posture(time: f32, phase: f32, lift: f32, turn: f32) -> vec4f {
  // A glance, a hold, then a slower turn. The body follows with a smaller transfer of weight.
  let weight = sin(phase + time * 0.89);
  let glance = smoothstep(-0.43, 0.43, sin(2.17 * phase - time * 1.73) + 0.38 * weight) - 0.5;
  let angle = turn * (0.28 * weight + 0.53 * glance);
  return vec4f(cos(angle), sin(angle), lift * vec2f(0.021 * weight, 0.005 * sin(1.62 * time + phase)));
}
fn yaw(v: vec2f, cs: vec2f) -> vec2f { return cs.x * v + cs.y * vec2f(-v.y, v.x); }

@vertex fn vs(v: VIn) -> VOut { return place(v, false); }
@vertex fn vs_cut(v: VIn) -> VOut { return place(v, true); }
fn place(v: VIn, crowd: bool) -> VOut {
  var o: VOut;
  var wpos = v.pos;
  var movement = vec3f(0.0);
  o.normal = v.normal.xyz; o.uv = v.uv; o.color = v.color.rgb; o.mat = v.color.a * 255.0;
  o.aux = vec4f(0.0, 0.0, 0.0, v.normal.w);     // w: the share of the sky a surface inside a building has lost
  var cull = false;
  if (crowd && i32(o.mat + 0.5) == ${SM.PERSON}) {
    let side = sign(v.normal.y); let topv = step(0.75, abs(v.normal.y));
    let seat = v.uv.x; let row = floor(v.color.r * 255.0 + 0.5);
    let P = personAt(seat, row, v.color.rgb);
    let pivot = v.pos - vec3f(0.0, topv * 2.0, 0.0);
    let toCam = view.camPos.xyz - pivot;
    cull = P.on < 0.5 || dot(toCam, toCam) > (CROWD_FADE1 + 3.0) * (CROWD_FADE1 + 3.0);
    // the figure turns most of the way toward the viewer (people are seen from all sides, cards are not)
    let f0 = normalize(vec3f(v.normal.x, 0.0, v.normal.z));
    let f = normalize(f0 * 0.3 + normalize(vec3f(toCam.x, 0.0, toCam.z) + vec3f(1e-5, 0.0, 0.0)) * 0.7);
    let right = vec3f(f.z, 0.0, -f.x);
    let along = vec3f(f0.z, 0.0, -f0.x);
    let tall = mix(0.78, 1.0, P.stand);
    wpos = pivot + along * P.dx + right * (side * 0.4 * P.sc) + vec3f(0.0, topv * 2.0 * tall * P.sc, 0.0);
    let col = P.cell % ${CROWD.COLS}.0; let rw = floor(P.cell / ${CROWD.COLS}.0);
    o.uv = vec2f((col + 0.5 + side * P.flip * 0.4) / ${CROWD.COLS}.0, (rw + 1.0 - topv * tall) / ${CROWD.ROWS}.0);
    o.normal = f;
    o.aux = vec4f(seat, row, P.flip, 0.0);
  } else if (i32(o.mat + 0.5) == ${SM.UNIFORM} || i32(o.mat + 0.5) == ${SM.BLANKET}) {
    let word = round(v.uv * 0.5);
    let axis = round(word / 64.0);
    let rest = v.uv - 2.0 * word;
    let delta = (word - 64.0 * axis) * (1.0 / 512.0);
    let pitch = 2.0 * view.misc.y / view.size.y;
    let offset = rest + delta * smoothstep(0.034, 0.054, pitch * distance(v.pos, view.camPos.xyz));
    let before = rest + delta * smoothstep(0.034, 0.054, pitch * distance(v.pos, view.prevEye.xyz));
    if (i32(o.mat + 0.5) == ${SM.BLANKET}) {
      wpos += vec3f(offset.x - rest.x, 0.0, offset.y - rest.y);
      movement = vec3f(offset.x - before.x, 0.0, offset.y - before.y);
      o.uv = vec2f(rest.x, v.normal.w * 0.32767); o.aux = vec4f(rest.y, 0.0, 0.0, 0.0);
    } else {
      let u = v.normal.w * (32767.0 / 2048.0);
      let part = floor(u * 0.5);
      let h = u - 2.0 * part;
      let phase = dot(v.pos.xz - rest, vec2f(3.17, -2.23));
      let back = axis * (1.0 / 64.0);
      let side = vec2f(back.y, -back.x);
      let lift = smoothstep(0.22, 1.39, h);
      let neck = select(1.446, 1.19, part == ${GEAR.RADIO}.0);
      let turn = 0.14 * lift + 0.86 * smoothstep(neck, 1.54, h);
      let now = posture(view.camPos.w, phase, lift, turn);
      let old = posture(view.camPos.w - view.camFwd.w, phase, lift, turn);
      let cur = yaw(offset, now.xy) + side * now.z;
      let dv = cur - yaw(before, old.xy) - side * old.z;
      wpos += vec3f(cur.x - rest.x, now.w, cur.y - rest.y);
      movement = vec3f(dv.x, now.w - old.w, dv.y);
      let n = yaw(o.normal.xz, now.xy);
      o.normal = vec3f(n.x, o.normal.y, n.y);
      o.uv = vec2f(dot(rest, side), h);
      o.aux = vec4f(part, dot(rest, back), 0.0, 0.0);
    }
  } else if (i32(o.mat + 0.5) == ${SM.FLAG}) {
    let n = v.normal.xyz;
    let k = flagFold(v.pos, v.uv, view.camPos.w);
    let d = k - flagFold(v.pos, v.uv, view.camPos.w - view.camFwd.w);
    wpos += n * k.x + vec3f(0.0, k.y, 0.0);
    movement = n * d.x + vec3f(0.0, d.y, 0.0);
    o.normal = normalize(n + k.z * (vec3f(n.z, 0.0, -n.x) * (sign(v.uv.x) * 5.25) + vec3f(0.0, 1.37, 0.0)));
  }
  o.world = wpos;
  o.pos = worldClip(wpos);
  o.prev = lastClip(wpos - movement);
  if (cull) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); }
  return o;
}
@vertex fn vs_shadow(v: VIn) -> @builtin(position) vec4f { return view.viewProj * vec4f(v.pos, 1.0); }

fn sideVec(N: vec3f) -> vec3f { return normalize(cross(vec3f(0.0, 1.0, 0.0), N) + vec3f(1e-5, 0.0, 0.0)); }
// Exact analytic box-filtered periodic pulse of duty cycle w (converges to exact average w above Nyquist -> zero moire)
fn wirePulse(u: f32, w: f32, fw: f32) -> f32 {
  let e = max(fw, 1e-4);
  let a = fract(u) - 0.5 * e; let b = a + e;
  let ia = floor(a) * w + min(fract(a), w);
  let ib = floor(b) * w + min(fract(b), w);
  return mix(sat((ib - ia) / e), w, smoothstep(0.42, 1.0, e));
}
// Integrate the projected wire width over a pixel. Keep the pitch in metres all
// the way down the straight. A strand too fine to resolve still absorbs light,
// but it mustn't replace the depth of the people and buildings behind it.
fn meshCoverage(uv: vec2f, travel: vec2f) -> vec2f {
  // (a welded panel mesh, its openings taller than they are wide)
  let fg = uv / vec2f(0.05, 0.1);
  // Integrate thin strands over both the pixel and the exposure. A single
  // velocity cannot describe the transparent grid and the scene behind it.
  let span = dpdx(fg) * travel.x + dpdy(fg) * travel.y;
  let fw = sqrt(fwidth(fg) * fwidth(fg) + span * span);
  let px = wirePulse(fg.x, 0.07, fw.x);
  let py = wirePulse(fg.y, 0.035, fw.y);
  let cable = wirePulse(uv.y / 0.75 + 0.5, 0.011 / 0.75, (fwidth(uv.y) + abs(dpdx(uv.y) * travel.x + dpdy(uv.y) * travel.y)) / 0.75);
  return vec2f(1.0 - (1.0 - px) * (1.0 - py) * (1.0 - cable), cable);
}
struct WireOut {
  @location(0) color: vec4f,
  @location(1) velocity: vec4f,
  @location(2) masks: vec4f,
}
// A clear screen: the sky and the light of the place mirrored in both its faces, and a faint grey-green body. It
// reflects more the flatter it is seen (Schlick, both faces: 2F / (1 + F)), so a long run of screens is clear beside
// the viewer and turns to a mirror down the straight.
fn paneGlass(in: VOut, vel: vec2f, V: vec3f, dist: f32) -> WireOut {
  var N = normalize(in.normal);
  if (dot(N, V) < 0.0) { N = -N; }
  let nv = sat(dot(N, V)); let k = 1.0 - nv; let k2 = k * k;
  let f1 = 0.04 + 0.96 * k2 * k2 * k;
  let fade = 1.0 - smoothstep(190.0, 240.0, dist);
  let mirror = 2.0 * f1 / (1.0 + f1) * 0.86 * fade;
  // (what stands behind the viewer hides much of the low sky)
  let R = reflect(-V, N);
  let env = textureSampleLevel(skyCube, sampClamp, R, 1.0).rgb * mix(0.55, 1.0, smoothstep(0.02, 0.4, R.y));
  let body = 0.07 * fade;
  let a = sat(mirror + body);
  return WireOut(vec4f(hdr3(env * mirror * view.preExp.x), a), vec4f(vel, 0.0, a * a), vec4f(0.35 * a, 0.0, 0.0, 0.0));
}
@fragment fn fs_fence(in: VOut) -> WireOut {
  let vel = pixelVelocity(in.pos, in.prev);
  if (i32(in.mat + 0.5) == ${SM.PANE}) {
    let e = view.camPos.xyz - in.world; let d = length(e);
    return paneGlass(in, vel, e / max(d, 0.01), d);
  }
  let travel = vel * view.size.xy * (view.venue.w / max(60.0 * view.camFwd.w, 0.15));
  let cover = meshCoverage(in.uv, travel);
  let delta = view.camPos.xyz - in.world;
  let dist = length(delta);
  let grazing = 1.0 - abs(dot(normalize(in.normal), delta / max(dist, 0.01)));
  let a = sat(cover.x * (1.0 + 0.48 * grazing * grazing)) * (1.0 - smoothstep(80.0, 240.0, dist));
  // Black coated wire with a slightly brighter tension cable. The ambient
  // term uses the incident-light guide, so an unlit fence stays dark at night.
  let incident = view.preExp.x / max(view.sunColor.w, 1e-9);
  let steel = vec3f(0.021, 0.024, 0.028) * (1.0 + 0.55 * cover.y);
  return WireOut(vec4f(steel * (a * incident), a), vec4f(vel, 0.0, a * a),
                 vec4f(0.28 * a * (1.0 - a), 0.0, 0.0, 0.0));
}
// Box-filtered edge: d is the distance inside it, fw the filter's width.
fn edgeF(d: f32, fw: f32) -> f32 { return sat(d / fw + 0.5); }
// Two perpendicular sets of thin strips, centred at integer periods. Match
// the projected pixel's variance on each axis. Count intersections once.
fn gridCover(p: vec2f, width: vec2f, footprint: vec2f) -> f32 {
  let fw = max(footprint, vec2f(0.0001));
  let d = abs(fract(p + 0.5) - 0.5);
  let cover = clamp((0.5 * width - d) / fw + 0.5, vec2f(0.0), min(vec2f(1.0), width / fw));
  let a = mix(cover, width, smoothstep(vec2f(0.53), vec2f(1.0), fw));
  return a.x + a.y - a.x * a.y;
}
// Emissive colour shares the G-buffer's albedo. Preserve the radiance of
// only the visible part of the pane as it blends into a light or dark frame.
fn paneEmission(albedo: vec3f, glass: vec3f, visibility: f32) -> f32 {
  return visibility * luma(glass) / max(luma(albedo), 1e-5);
}
// What a team's monitor shows, as light: 0 the timing table, 1 telemetry traces, 2 the map of the circuit with its cars,
// 3 a camera. Each part fades to its mean once its strokes are finer than a pixel (fw: uv per pixel).
fn monitor(q: vec2f, fw: vec2f, seed: f32, kind: u32, time: f32) -> vec3f {
  let ground = vec3f(0.006, 0.009, 0.014);
  var c = ground;
  if (kind == 0u) {
    let rows = 13.0; let row = floor(q.y * rows); let y = fract(q.y * rows);
    let ink = smoothstep(0.2, 0.3, y) * smoothstep(0.82, 0.72, y);
    let near = smoothstep(0.045, 0.012, fw.x);
    let h = hash22(vec2f(row, seed));
    let glyph = mix(0.5, step(0.36, hash21(vec2f(floor(q.x * 74.0), row + seed * 3.0))) * step(0.18, fract(q.x * 74.0)), near);
    c += vec3f(0.010, 0.013, 0.018) * step(0.5, fract(row * 0.5));
    c = mix(c, 0.10 + 0.75 * vec3f(h.x, fract(h.x * 7.3), fract(h.x * 13.7)), step(0.02, q.x) * step(q.x, 0.05) * ink);
    c = mix(c, vec3f(0.72), step(0.08, q.x) * step(q.x, 0.2 + 0.14 * h.y) * ink * glyph);
    for (var k = 0; k < 4; k++) {
      let x0 = 0.42 + 0.145 * f32(k); let t = hash21(vec2f(row + f32(k) * 17.0, seed + floor(time * 0.2 + h.y)));
      let col = select(select(vec3f(0.62, 0.50, 0.10), vec3f(0.08, 0.60, 0.20), t > 0.45), vec3f(0.48, 0.14, 0.66), t > 0.9);
      c = mix(c, col, step(x0, q.x) * step(q.x, x0 + 0.1) * ink * glyph);
    }
    if (row < 1.0) { c = mix(vec3f(0.10, 0.012, 0.014), vec3f(0.8), step(0.03, q.x) * step(q.x, 0.4) * ink * glyph); }
  } else if (kind == 1u) {
    let band = floor(q.y * 4.0); let y = 1.0 - fract(q.y * 4.0); let x = q.x * 9.0 + time * 0.12 + seed * 5.0 + band * 31.0;
    let v = 0.12 + 0.72 * sat(vnoise2(vec2f(x, seed)) * 1.5 - 0.25 + 0.12 * vnoise2(vec2f(x * 6.0, band)));
    let w = max(fw.y * 4.0, 0.012);
    let hue = array<vec3f, 4>(vec3f(0.10, 0.62, 0.90), vec3f(0.12, 0.75, 0.25), vec3f(0.90, 0.16, 0.10), vec3f(0.90, 0.66, 0.10))[u32(band) & 3u];
    c += 0.02 * smoothstep(0.96 - fw.x * 10.0, 1.0, fract(q.x * 10.0)) + 0.03 * smoothstep(0.97 - w, 1.0, y);
    c = mix(c, hue, sat((0.02 + w - abs(y - v)) / w) * sat(0.03 / w + 0.2));
    c += hue * 0.05 * step(y, v);
  } else if (kind == 2u) {
    let p = (q - vec2f(0.5)) * vec2f(2.6, 1.0); let a = atan2(p.y, p.x);
    let r = 0.33 + 0.07 * sin(3.0 * a + seed) + 0.045 * sin(5.0 * a - seed * 2.0); let w = max(fw.y, 0.004);
    c = mix(c, vec3f(0.55), sat((0.012 + w - abs(length(p) - r)) / w) * sat(0.016 / w + 0.2));
    for (var k = 0; k < 6; k++) {
      let t = -time * 0.06 - f32(k) * 0.9 - seed; let rr = 0.33 + 0.07 * sin(3.0 * t + seed) + 0.045 * sin(5.0 * t - seed * 2.0);
      let at = atan2(sin(t), cos(t)); let d = length(p - rr * vec2f(cos(at), sin(at)));
      c = mix(c, 0.15 + 0.8 * hash22(vec2f(f32(k), seed)).xyx, sat((0.03 + w - d) / w));
    }
  } else {
    let hill = 0.38 + 0.12 * vnoise2(vec2f(q.x * 4.0 + seed * 3.0, seed)); let road = abs(q.x - 0.5 - 0.25 * (q.y - hill) * sin(seed)) - 0.55 * (q.y - hill);
    c = mix(mix(vec3f(0.035, 0.10, 0.03), vec3f(0.11, 0.115, 0.125), step(road, 0.0)), mix(vec3f(0.20, 0.34, 0.56), vec3f(0.55, 0.62, 0.70), q.y / hill), step(q.y, hill));
    c = mix(c, vec3f(0.7, 0.05, 0.04), step(0.04, q.x) * step(q.x, 0.13) * step(0.06, q.y) * step(q.y, 0.15));
  }
  return max(c, vec3f(0.0));
}
fn safeNorm(v: vec3f, fb: vec3f) -> vec3f { let l2 = dot(v, v); return select(fb, v * inverseSqrt(max(l2, 1e-20)), l2 > 1e-12); }
fn noiseGrad(uv: vec2f, gx: vec2f, gy: vec2f, sc: vec2f) -> vec4f { return textureSampleGrad(noiseTex, sampAniso, uv / sc, gx / sc, gy / sc); }
var<private> layH: f32 = 0.5;      // height (0..1) of the last material layer textured() read: the paving's grain for its puddles
fn textured(layer: i32, uv: vec2f, gx: vec2f, gy: vec2f, tbn: mat3x3f, k: f32) -> Surface {
  var s = surfaceDefault();
  let l = lay(layer, uv, gx, gy);
  layH = l.h;
  s.albedo = l.c; s.roughness = l.r; s.ao = l.ao;
  s.N = normalize(tbn * vec3f(l.n * k, 1.0));
  return s;
}

// One seat-colour graphic per grandstand: navy at the front rising through blue into a coral wave with a pale crest,
// the boundaries dithered seat by seat (see SM.SEATBACK for the tint layout).
fn standSeat(u: f32, tint: vec3f) -> vec3f {
  let seat = floor(u);
  let x = seat / max(tint.b * 4080.0, 16.0);
  let t = tint.g + 0.17 * sin(6.2832 * (x * 1.6 + 0.12)) + 0.05 * sin(6.2832 * x * 5.0)
    + (hash21(vec2f(seat, floor(tint.r * 255.0 + 0.5) * 7.0 + 1.0)) - 0.5) * 0.14;
  var c = vec3f(0.016, 0.03, 0.085);
  if (t > 0.4) { c = vec3f(0.03, 0.075, 0.19); }
  if (t > 0.63) { c = vec3f(0.42, 0.115, 0.065); }
  if (t > 0.88) { c = vec3f(0.5, 0.49, 0.46); }
  return c;
}

@fragment fn fs_gbuffer(in: VOut) -> GOut { return shadeVenue(in, false); }
@fragment fn fs_cut(in: VOut) -> GOut { return shadeVenue(in, true); }
fn shadeVenue(in: VOut, cutout: bool) -> GOut {
  let m = i32(in.mat + 0.5);
  var N = normalize(in.normal);
  let tint = in.color;
  let uv = in.uv;
  let toEye = view.camPos.xyz - in.world;
  let gx = dpdx(uv); let gy = dpdy(uv);
  let fwu = abs(gx) + abs(gy);
  let noise = bayer4(in.pos.xy);          // temporally-stable ordered dither for crowd alpha & LOD cross-fade (zero FSR fizz)
  var s = surfaceDefault();
  s.N = N;
  // The crowd and its seats are most of the pixels of a full stand and are drawn several layers deep: they are
  // shaded here and leave before the texture reads the other materials share. (The material is constant across a
  // triangle, so derivatives stay valid on both sides of this branch: see the diagnostic directive above.)
  if (cutout && (m == ${SM.SEATBACK} || m == ${SM.SEATPAN} || m == ${SM.FIGURE} || m == ${SM.PERSON})) {
    if (m == ${SM.SEATBACK} || m == ${SM.SEATPAN}) {
      // grandstand seats as cut-out cards: one seat per unit of uv.x, each building's seats painted as one graphic
      if (dot(N, toEye) < 0.0) { N = -N; }
      let seatPx = 1.0 / max(fwu.x, 1e-4);
      let sx = fract(uv.x) - 0.5;
      var keep = abs(sx) < 0.43 && uv.y > 0.06 && uv.y < 0.94;
      if (m == ${SM.SEATBACK}) {
        // pedestal under the pan (uv.y < 0.47), then a shell with rounded top corners
        let q = vec2f(abs(sx) - 0.32, uv.y - 0.87);
        keep = (abs(sx) < 0.07 && uv.y <= 0.48) || (abs(sx) < 0.42 && uv.y > 0.46 && uv.y < 0.97 && length(max(q, vec2f(0.0))) < 0.1);
        N = normalize(N + sideVec(N) * sx * 1.4);
      }
      if (!keep && seatPx > 2.5) { discard; }
      let col = standSeat(uv.x, tint);
      s.albedo = select(mix(vec3f(0.12), col, 0.8), col * select(0.75, 1.0, uv.y > 0.47 || m == ${SM.SEATPAN}), keep);
      s.roughness = 0.42; s.N = N; s.ao = select(0.7, 1.0, m == ${SM.SEATPAN});
    } else if (m == ${SM.FIGURE}) {
      // the crowd's far level: one card per row, each seat a block of its spectator's colours (uv.x seat index,
      // uv.y metres above the tread). Fades in where the single figures fade out.
      if (dot(N, toEye) < 0.0) { N = -N; }
      // (a mirror draws no single figures, so the cards stand in for them at every distance)
      if (view.pad.z < 0.5 && smoothstep(CROWD_FADE0, CROWD_FADE1, length(toEye)) <= noise) { discard; }
      let seat = floor(uv.x);
      let row = floor(tint.r * 255.0 + 0.5);
      let P = personAt(seat, row, tint);
      if (P.on < 0.5) { discard; }
      let D = dress(seat, row);
      let y = uv.y / (P.sc * mix(1.0, 1.32, P.stand));
      let fx = abs(fract(uv.x) - 0.5 - P.dx) * 2.0;
      var c = D.top; var w = 0.8;
      if (y < 0.5) { c = D.legs; w = 0.62; } else if (y > 1.05) { c = mix(D.skin, mix(D.hair, D.accent, step(0.6, fract(P.cell * 0.37))), step(1.17, y)); w = 0.34; }
      // several seats to a pixel (the stand seen along its length): the blocks melt into the crowd's average
      let melt = sat((fwu.x - 0.5) / 1.5);
      if (y > 1.3 || (fx > w && noise > melt)) { discard; }
      s.albedo = mix(c, vec3f(0.15, 0.145, 0.15), melt * 0.6) * mix(0.7, 1.0, sat(y)); s.roughness = 0.8; s.N = N; s.ao = 0.55 + 0.45 * sat(y);
    } else {
      // one spectator from the atlas (see crowdatlas.js), dressed by seat
      let ta = textureSampleGrad(crowdA, sampClamp, uv, gx, gy);
      let tb = textureSampleGrad(crowdB, sampClamp, uv, gx, gy);
      if (ta.a < mix(0.3, 0.7, noise) || smoothstep(CROWD_FADE0, CROWD_FADE1, length(toEye)) > noise) { discard; }
      let inv = 1.0 / max(ta.a, 0.04);
      let D = dress(in.aux.x, in.aux.y);
      let hgt = (1.0 - fract(uv.y * ${CROWD.ROWS}.0)) * 2.0;                 // metres up the cell
      let rest = max(ta.a - ta.r - ta.g - ta.b - tb.a, 0.0);
      let dark = select(vec3f(0.018), D.hair, hgt > 0.5);
      let c = (D.top * ta.r + D.skin * ta.g + D.legs * ta.b + D.accent * tb.a + dark * rest) * inv;
      let shade = sat(tb.b * inv * 1.25);
      let nxy = clamp((tb.rg * inv - 0.5) * 2.0, vec2f(-1.0), vec2f(1.0));
      let f = normalize(in.normal);
      // (aux.z: -1 where the card is mirrored, and its baked normal with it)
      s.N = normalize(vec3f(f.z, 0.0, -f.x) * (nxy.x * in.aux.z) + vec3f(0.0, nxy.y, 0.0) + f * sqrt(max(1.0 - dot(nxy, nxy), 0.04)));
      s.albedo = c * mix(1.0, shade, 0.55);
      s.roughness = 0.78; s.ao = shade * mix(0.6, 1.0, smoothstep(0.2, 1.1, hgt));
      if (ta.g * inv > 0.6) { s.roughness = 0.6; }
    }
    s.fine = sqrt(s.ao); s.ao = 1.0;
    return packG(wetten(s, in.world, true), pixelVelocity(in.pos, in.prev));
  }
  let footprint = sqrt(gx * gx + gy * gy);
  let tbn = cotangentFrame(N, in.world, uv);
  let wall = 1.0 - smoothstep(0.3, 0.7, abs(N.y));
  let dusk = smoothstep(0.11, 0.015, view.fog.w);             // lamps come on as the sun gets low (its own elevation, not the moon's)
  // Noise that several materials share: a broad mottle, and runs drawn out down the face.
  var nz = vec4f(0.0); var nz2 = nz;
  if (${isAny('CONCRETE', 'PAINT', 'MEMBRANE', 'BARRIER', 'PIT', 'BELT', 'RAIL', 'CLAD', 'DECK', 'SHUTTER')}) { nz = noiseGrad(uv, gx, gy, vec2f(37.0)); }
  if (${isAny('CONCRETE', 'PAINT', 'CLAD', 'SHUTTER', 'BARRIER', 'PIT', 'BELT')}) { nz2 = noiseGrad(uv, gx, gy, vec2f(3.0, 40.0)); }
  if (m == ${SM.CONCRETE}) {
    s = textured(${MAT.CONCRETE}, uv / 2.6, gx / 2.6, gy / 2.6, tbn, 0.7);
    // pours meet in a joint every 4 m, each with its own tone; formwork ties in a regular grid on upright faces
    let ju = abs(fract(uv.x / 4.0 + 0.5) - 0.5) * 4.0;
    let unit = hash21(vec2f(floor(uv.x / 4.0 + 0.5), 3.0));
    s.albedo *= tint * (0.95 + 0.07 * unit) * (0.96 + 0.08 * nz.r);
    let gap = groove(ju, 0.009, fwu.x + 0.004);
    s.albedo *= 1.0 - 0.6 * gap; s.ao *= 1.0 - 0.5 * gap;
    let tq = fract(uv / vec2f(1.0, 0.75)) - 0.5;
    let tie = smoothstep(0.022 + fwu.x, 0.012, length(tq * vec2f(1.0, 0.75))) * wall * smoothstep(0.08, 0.02, max(fwu.x, fwu.y));
    s.albedo *= 1.0 - 0.45 * tie; s.ao *= 1.0 - 0.4 * tie;
    // fair-faced concrete in good order: of rain and grime only a trace
    let streak = smoothstep(0.42, 0.85, nz2.a) * (0.4 + 0.6 * nz.g);
    s.albedo *= 1.0 - 0.03 * streak * wall;
    s.albedo = mix(s.albedo, s.albedo * vec3f(0.8, 0.76, 0.66), 0.04 * smoothstep(0.5, 0.8, nz.a));
    s.roughness = sat(s.roughness + 0.02 * streak);
  } else if (m == ${SM.GALV}) {
    s = textured(${MAT.GALV}, uv / 1.3, gx / 1.3, gy / 1.3, tbn, 0.5);
    s.albedo *= tint; s.metallic = 0.9;
  } else if (m == ${SM.UNIFORM}) {
    let part = i32(in.aux.x + 0.5);
    let x = abs(uv.x); let y = uv.y; let front = -in.aux.y;
    let fw = max(fwu, vec2f(0.002));
    let face = smoothstep(-0.012, 0.055, front);
    s.albedo = tint; s.roughness = 0.61;
    s.ao = 0.5 + 0.5 * smoothstep(0.0, 0.28, y);
    if (part == ${GEAR.SHELL}) {
      // The visor wraps only as far as the pivots. A recessed gasket follows its curved lower edge.
      let d = abs(y - 1.637 - x * x * 0.6) + max(0.0, 0.076 - front) * 0.72;
      let rim = groove(d, 0.051, fw.y);
      let lens = groove(d, 0.043, fw.y);
      let chin = groove(abs(y - 1.553), 0.009, fw.y) * face * groove(x, 0.042, fw.x);
      let stripe = groove(abs(x - 0.063 + (y - 1.721) * 0.38), 0.012, fw.x);
      s.albedo *= (1.0 - 0.83 * chin) * (1.0 - 0.45 * stripe);
      s.albedo = mix(s.albedo, vec3f(0.006) + vec3f(0.008, 0.019, 0.032) * lens, rim);
      s.roughness = 0.24 - 0.16 * lens + 0.2 * (rim - lens + chin);
      s.metallic = lens * 0.32; s.ao = 1.0 - 0.6 * (rim - lens) - 0.48 * chin;
    } else if (part == ${GEAR.SKIN}) {
      let glasses = groove(abs(y - 1.631), 0.008 + face * 0.012, fw.y) * smoothstep(-0.02, 0.02, front);
      let mouth = groove(abs(y - 1.564 + x * x * 5.0), 0.003, fw.y) * groove(x, 0.024, fw.x) * face;
      s.albedo = mix(tint * (0.63 + 0.37 * smoothstep(1.521, 1.594, y)) * (1.0 - 0.66 * mouth), vec3f(0.012, 0.015, 0.022), glasses);
      s.roughness -= 0.49 * glasses; s.ao = 1.0 - 0.39 * smoothstep(1.607, 1.682, y);
    } else if (part > 0) {
      let weave = noiseGrad(uv, gx, gy, vec2f(0.33, 0.14));
      let knee = part == ${GEAR.PANTS};
      let joint = select(1.14, 0.51, knee);
      let compress = groove(abs(y - joint), 0.17, 0.21 + fw.y);
      let fine = 1.0 - smoothstep(0.012, 0.06, fw.y);
      let wav = (y - joint) * 87.0 + (x + 0.05 * weave.r) * 23.0;
      let ridge = sin(wav) * compress * fine;
      s.N = normalize(N + vec3f(0.0, ridge * 0.24, 0.0));
      s.roughness = 0.72 + 0.12 * weave.g;
      s.ao *= 1.0 - 0.17 * abs(ridge) - 0.18 * groove(abs(y - 1.48), 0.036, 0.07 + fw.y);
      s.albedo *= 0.81 + 0.36 * weave.a - 0.14 * abs(ridge);
      let jacket = part == ${GEAR.JACKET};
      if (jacket || knee) {
        let seam = x - select(0.18, 0.116 + (y - 1.23) * 0.16, jacket);
        let pipe = groove(abs(seam), 0.004, fw.x);
        let zip = groove(x, 0.005, fw.x) * face * select(0.0, 1.0, jacket);
        let badge = groove(abs(x - 0.074), 0.035, fw.x) * groove(abs(y - 1.331), 0.016, fw.y) * face;
        s.albedo *= 1.0 - 0.57 * edgeF(seam, fw.x) - 0.36 * zip;
        s.albedo = mix(s.albedo, vec3f(0.69), 0.59 * pipe + badge * select(0.82, 0.13, uv.x < 0.0));
        s.ao *= 1.0 - 0.41 * zip;
      }
    }
  } else if (m == ${SM.BLANKET}) {
    let y = uv.y; let x = abs(uv.x); let fw = max(fwu, vec2f(0.002));
    let grain = noiseGrad(uv, gx, gy, vec2f(0.52, 0.24));
    let strap = groove(abs(y - 0.156), 0.023, fw.y);
    let lip = groove(abs(abs(y - 0.16) - 0.128), 0.007, fw.y);
    let piping = groove(abs(abs(y - 0.156) - 0.019), 0.002, fw.y);
    let label = groove(abs(y - 0.234), 0.024, fw.y) * groove(x, 0.066, fw.x);
    let panel = groove(abs(x - 0.19), 0.006, fw.x);
    s.albedo = mix(vec3f(0.015, 0.019, 0.024), tint, strap) * (0.84 + 0.31 * grain.r - 0.51 * panel);
    s.albedo += vec3f(0.13 * lip + 0.12 * piping + 0.34 * label);
    s.roughness = 0.74 - 0.25 * strap + 0.08 * grain.g;
    s.ao = (0.43 + 0.57 * smoothstep(0.01, 0.104, y)) * (1.0 - 0.36 * panel);
    s.N = normalize(N + vec3f(0.0, (0.16 * lip + 0.19 * piping) * sign(y - 0.16) + (grain.a - 0.5) * 0.14, 0.0));
  } else if (m == ${SM.PAINT}) {
    // paint is never perfectly even: a little tone and gloss variation, faint runs on upright faces
    s.albedo = tint * (0.94 + 0.1 * nz.r) * (1.0 - 0.1 * smoothstep(0.5, 0.9, nz2.a) * wall);
    s.roughness = 0.42 + 0.16 * nz.g;
  } else if (m == ${SM.STUDIO}) {
    // poured resin on the floor, matt paint up the wall
    // (paint this dark falls between the G-buffer's steps: a grain of one step, new every frame, keeps bands out of it)
    s.albedo = max(tint * tint + (ign(in.pos.xy, view.camUp.w) - 0.5) / 900.0, vec3f(0.0)); s.roughness = mix(0.8, 0.07, smoothstep(0.95, 0.9995, N.y));
  } else if (m == ${SM.REFLECTOR}) {
    s.model = ${MODEL.REFLECTOR}.0;
    s.albedo = tint; s.roughness = 0.54;
  } else if (m == ${SM.RUBBER}) {
    let nz3 = noiseGrad(uv, gx, gy, vec2f(2.2));
    s.albedo = tint * (0.8 + 0.3 * nz3.b); s.roughness = 0.82;
    s.albedo *= mix(0.7, 1.0, smoothstep(0.0, 0.05, abs(fract(uv.x / 6.0) - 0.5) * 6.0 - 0.02));   // belt joints
  } else if (m == ${SM.WOOD}) {
    s = textured(${MAT.WOOD}, uv / 1.6, gx / 1.6, gy / 1.6, tbn, 0.8);
    s.albedo *= tint;
  } else if (cutout && m == ${SM.FENCE}) {
    if (dot(N, toEye) < 0.0) { N = -N; }
    // Secondary views and short spans of mesh on mixed-material bridges.
    // They have no separate transparency pass. Only keep resolved wires.
    let wire = meshCoverage(uv, vec2f(0.0));
    if (wire.x < 0.42) { discard; }
    s.albedo = vec3f(0.03, 0.032, 0.035) * (1.0 + 0.55 * wire.y);
    s.metallic = 0.3; s.roughness = 0.48; s.N = N;
  } else if (m == ${SM.GLASS}) {
    let cell = floor(uv / vec2f(3.0, 3.4));
    let pitch = vec2f(1.5, 3.4);
    let frame = gridCover(uv / pitch, vec2f(0.055, 0.045), footprint / pitch);
    let lit = step(0.42, hash21(cell + tint.rg * 91.0)) * dusk;
    let warm = mix(vec3f(1.0, 0.72, 0.42), vec3f(0.85, 0.9, 1.0), hash21(cell * 1.7 + 3.0));
    // no two panes sit in quite the same plane, so the reflection breaks at every mullion
    let ph = hash22(floor(uv / vec2f(1.5, 3.4)) + tint.rg * 17.0) - 0.5;
    let t0 = safeNorm(tbn[0], sideVec(N)); let t1 = safeNorm(tbn[1], cross(N, t0));
    let glass = mix(vec3f(0.012, 0.016, 0.02), warm * 0.5, lit);
    s.N = normalize(N + (t0 * ph.x + t1 * ph.y) * 0.025 * (1.0 - frame));
    s.albedo = mix(glass, vec3f(0.03), frame);
    s.roughness = mix(0.04, 0.4, frame); s.model = ${MODEL.CLEARCOAT}.0; s.param = 1.0 - frame;
    s.emissive = lit * paneEmission(s.albedo, glass, s.param) * mix(120.0, 420.0, hash21(cell + 7.0));
  } else if (m == ${SM.LAMP}) {
    s.albedo = tint; s.roughness = 0.4;
    s.emissive = uv.x * mix(dusk, 1.0, step(0.5, uv.y));
  } else if (m == ${SM.SCREEN}) {
    s.albedo = monitor(uv, fwu, tint.r * 255.0, u32(tint.g * 255.0 + 0.5), view.camPos.w);
    s.roughness = 0.28; s.emissive = 260.0; s.N = N;
  } else if (m == ${SM.MATRIX}) {
    // Matte black mask between the lenses. Integrate the array to a
    // solid signal once individual diodes are too small to resolve.
    let activeColor = panelLight(tint.r);
    let on = activeColor.g > 0.0;
    let pixel = max(fwu.x, fwu.y) * 62.5;
    let r = length(fract(uv * 62.5) - 0.5);
    let diode = 1.0 - smoothstep(0.38 - 0.4 * pixel, 0.38 + 0.4 * pixel + 0.001, r);
    let fill = mix(diode, 0.454, smoothstep(0.28, 0.93, pixel));
    // (unlit, the lenses are a grey bloom on the black mask)
    s.albedo = select(mix(vec3f(0.012), vec3f(0.05, 0.052, 0.055), fill), mix(vec3f(0.005), activeColor, fill), on);
    s.roughness = select(0.3, 0.38, on);
    s.emissive = select(0.0, mix(14500.0, 3200.0, dusk), on);
  } else if (m == ${SM.SIGN}) {
    let signC = textureSampleGrad(signTex, sampAniso, uv, gx, gy);
    s.albedo = signC.rgb * tint; s.roughness = 0.35;
    s.emissive = dusk * 24.0;                                               // (dimmed for eyes and cameras adapted to an unlit road)
  } else if (m == ${SM.ROOF}) {
    let seam = wirePulse(uv.x / 0.6 + 0.04, 0.08, fwu.x / 0.6);
    s.albedo = tint * (1.0 - 0.25 * seam); s.metallic = 0.1; s.roughness = 0.55;
  } else if (m == ${SM.DRAWERS}) {
    let gap = wirePulse(uv.x / 0.62, 0.031, fwu.x / 0.62);
    let seam = wirePulse(uv.y / 0.19, 0.075, fwu.y / 0.19);
    let pull = wirePulse((uv.y + 0.042) / 0.19, 0.14, fwu.y / 0.19) * (1.0 - gap);
    s.albedo = mix(tint * (1.0 - 0.83 * max(seam, gap)), vec3f(0.35, 0.37, 0.39), pull);
    s.roughness = 0.38; s.metallic = pull * 0.75;
    s.ao = 0.46 + 0.54 * smoothstep(0.0, 0.27, uv.y);
  } else if (m == ${SM.BAY}) {
    // Grey epoxy, alignment tape, tyre marks and the dark contact at the kickboards.
    let x = abs(uv.x);
    let grain = noiseGrad(uv, gx, gy, vec2f(0.84, 1.3));
    let tyre = groove(abs(x - 0.81), 0.18, 0.16 + fwu.x);
    let tape = groove(abs(x - 1.38), 0.04, fwu.x);
    let width = tint.g * 10.0;
    let scale = vec2f(1.0 / width, 0.125);
    let light = textureSampleGrad(bayLight, sampClamp, uv * scale + vec2f(0.5, -3.25), i32(tint.r * 255.0 + 0.5), gx * scale, gy * scale);
    let edge = min(0.5 * width - 0.08 - x, 33.1 - uv.y);
    let rub = smoothstep(0.24, 0.69, grain.g) * (0.1 + 0.35 * tyre);
    let joint = wirePulse(uv.y / 0.92, 0.009, fwu.y / 0.92);
    s.albedo = mix(vec3f(0.27, 0.29, 0.32), vec3f(0.8, 0.8, 0.75), tape) * (1.0 - rub - 0.31 * joint);
    s.roughness = 0.28 + rub * 0.66 + 0.09 * grain.b;
    s.ao = min(light.r, 0.42 + 0.58 * smoothstep(-0.18, 0.63, edge));
    s.model = ${MODEL.FLOOR}.0; s.param = light.g;
  } else if (m == ${SM.ASPHALT} || m == ${SM.APRON}) {
    s = textured(${MAT.ASPHALT}, uv / ${MAT_M.ASPHALT}, gx / ${MAT_M.ASPHALT}, gy / ${MAT_M.ASPHALT}, tbn, 0.6);
    s.albedo *= tint;
    if (m == ${SM.APRON}) {
      let rubber = noiseGrad(uv, gx, gy, vec2f(9.2, 1.3));
      let slots = wirePulse(uv.x / 0.059, 0.48, fwu.x / 0.059);
      let a = pitApron(uv.y, fwu.y, s.albedo * (0.82 + 0.38 * rubber.b), rubber.g, slots);
      s.albedo = a.rgb; s.metallic = a.w * 0.83; s.roughness = mix(s.roughness, 0.48, a.w);
    }
  } else if (m == ${SM.CURTAIN}) {
    // curtain wall with rooms behind it (interior mapping): uv metres; tint.g * 10 = storey height
    let sh = max(tint.g * 10.0, 2.5);
    let cw = 6.0; let dep = 5.0;
    let Vd = -normalize(toEye);
    let t0 = safeNorm(tbn[0], sideVec(N)); let t1 = safeNorm(tbn[1], cross(N, t0));
    let d = vec3f(dot(Vd, t0), dot(Vd, t1), min(dot(Vd, N), -0.05));
    let p = vec2f(fract(uv.x / cw) * cw, fract(uv.y / sh) * sh);
    let tx = select((0.0 - p.x) / min(d.x, -1e-4), (cw - p.x) / max(d.x, 1e-4), d.x > 0.0);
    let ty = select((0.0 - p.y) / min(d.y, -1e-4), (sh - p.y) / max(d.y, 1e-4), d.y > 0.0);
    let tz = dep / -d.z;
    let t = min(tx, min(ty, tz));
    let hp = p + d.xy * t;
    let cell = floor(uv / vec2f(cw, sh)) + tint.rr * 37.0;
    var room = vec3f(0.3, 0.27, 0.23);                                     // back wall
    var glow = 1.0;
    if (t == ty) {
      // floor, or a ceiling with rows of light panels
      let hz = -d.z * t;
      let panel = step(abs(fract(hp.x / 1.5) - 0.5), 0.2) * step(abs(fract(hz / 1.7) - 0.5), 0.12);
      room = select(vec3f(0.06, 0.05, 0.05), vec3f(0.55, 0.54, 0.51), d.y > 0.0); glow = select(0.4, 1.0 + 4.0 * panel, d.y > 0.0);
    } else if (t == tx) { room = vec3f(0.22, 0.2, 0.18); glow = 0.8; }
    else {
      // back wall, with furniture and people dark against it low down
      let low = step(hp.y, 0.75 + 0.75 * hash21(floor(vec2f(hp.x * 1.9, 1.0)) + cell));
      room = mix(room, vec3f(0.045, 0.04, 0.038), 0.85 * low); glow = mix(1.0, 0.5, low);
    }
    room *= mix(vec3f(1.0), vec3f(1.0, 0.82, 0.62), 0.6) * exp(-t * 0.06);
    let lit = step(0.12, hash21(cell)) * dusk;
    let pitch = vec2f(1.5, sh);
    let band = 0.38 / sh;
    let frame = gridCover(uv / pitch - vec2f(0.0, 0.5 * (band - 0.009)), vec2f(0.05, band + 0.009), footprint / pitch);
    let slab = min(frame, wirePulse(uv.y / sh, band, footprint.y / sh));
    // panes 1.5 m wide, each a touch out of true; blinds drawn part of the way down in some rooms
    let ph = hash22(floor(vec2f(uv.x / 1.5, uv.y / sh)) + tint.rr * 53.0);
    // (a room's blinds are drawn together, and not far: picked pane by pane they made a chequerboard of the front)
    let veil = hash22(cell + 11.0);
    let blind = step(0.72, veil.x) * (0.12 + 0.2 * veil.y);
    let drawn = wirePulse(uv.y / sh + blind, blind, footprint.y / sh);
    let slat = 1.0 - 0.18 * wirePulse(uv.y / 0.06, 0.5, footprint.y / 0.06);
    let glass = mix(room * 0.1, vec3f(0.07) * slat, drawn);
    s.albedo = mix(glass, vec3f(0.2, 0.205, 0.215), frame) + vec3f(0.22, 0.215, 0.195) * slab;
    s.N = normalize(N + (t0 * (ph.x - 0.5) + t1 * (ph.y - 0.5)) * 0.012 * (1.0 - frame));
    s.roughness = mix(0.04, 0.5, frame); s.model = ${MODEL.CLEARCOAT}.0; s.param = 1.0 - frame;
    s.emissive = paneEmission(s.albedo, glass, s.param) * mix(glow, 0.5, drawn) * (lit * 1260.0 + 260.0 * (1.0 - dusk));
  } else if (m == ${SM.SOFFIT}) {
    // a ceiling of satin metal planks 0.3 m wide with a thin open joint, in lengths of 3.85 m
    let joint = wirePulse((uv.x + 0.006) / 0.3, 0.012 / 0.3, fwu.x / 0.3);
    let end = groove(abs(fract(uv.y / 3.85 + 0.5) - 0.5) * 3.85, 0.008, fwu.y);
    let gap = max(joint, end);
    s.albedo = tint * (0.97 + 0.05 * hash21(vec2f(floor(uv.x / 0.3), floor(uv.y / 3.85 + 0.5)))) * (1.0 - 0.75 * gap);
    s.roughness = 0.42; s.ao = 1.0 - 0.6 * gap;
    s.model = ${MODEL.SOFFIT}.0;
    s.param = 1.0 - smoothstep(-1.0, 17.0, uv.y);
  } else if (m == ${SM.WING}) {
    // Sandwich panels meet at a recessed expansion joint. The skin
    // bends slightly near the hem and adjacent sheets catch different light.
    let size = vec2f(7.7, 3.2);
    let q = (fract(uv / size + 0.5) - 0.5) * size;
    let seam = gridCover(uv / size, vec2f(0.024, 0.018) / size, footprint / size);
    let hem = sign(q) * (1.0 - smoothstep(vec2f(0.0), vec2f(0.065) + fwu, abs(q))) * (1.0 - smoothstep(vec2f(0.04), vec2f(0.15), fwu));
    let unit = hash21(floor(uv / size));
    s.N = normalize(N + (tbn[0] * hem.x + tbn[1] * hem.y) * 0.12);
    s.albedo = tint * (0.92 + 0.09 * unit) * (1.0 - 0.72 * seam);
    s.ao = 1.0 - 0.34 * seam; s.roughness = 0.42 + 0.3 * seam;
    s.model = ${MODEL.SOFFIT}.0; s.param = 1.0 - smoothstep(-1.0, 17.0, uv.y);
  } else if (m == ${SM.MEMBRANE}) {
    // PTFE-coated glass cloth, about 1 mm of it: white and matt outside, and an eighth of the daylight that falls on it
    // comes out below, spread evenly (makers' data: 10 to 15 %). Strips welded with a hand's overlap,
    // a little darker against the light there.
    let under = dot(in.normal, toEye) * in.normal.y < 0.0;
    if (dot(N, toEye) < 0.0) { N = -N; }
    let weld = edgeF(0.04 - abs(fract(uv.x / 3.85 + 0.5) - 0.5) * 3.85, max(fwu.x, 0.004)) * smoothstep(0.35, 0.1, fwu.x);
    s.N = N; s.roughness = 0.62;
    s.albedo = tint * (0.97 + 0.05 * nz.r) * (1.0 - 0.05 * weld);
    if (under) {
      let day = luma(view.sunColor.rgb) * max(view.sunDir.y, 0.0) * view.sunDir.w;
      let sky = 0.35 / max(view.sunColor.w, 1e-9);                         // (the exposure's own guide to the open daylight)
      s.emissive = (0.125 * day / PI + 0.125 * sky) / max(luma(tint), 0.05) * (1.0 - 0.16 * weld) * (1.0 - dusk);
      s.model = ${MODEL.SOFFIT}.0; s.param = 0.8;
    }
  } else if (cutout && m == ${SM.PANE}) {
    // (a mirror's view draws the see-through chunks as solids: of a clear screen it keeps a thin scatter of pixels)
    if (bayer4(in.pos.xy) > 0.14) { discard; }
    s.albedo = vec3f(0.05, 0.06, 0.065); s.roughness = 0.1; s.N = N;
  } else if (m == ${SM.BARRIER} || m == ${SM.PIT}) {
    // A slip-formed wall in fine pale concrete, sawn every 6 m, under a pearl coping. uv.y: the face to 0.88 m, the
    // shadow gap under the coping to 1.0, the coping's edge to 1.16, its top. PIT: the gap carries the venue's colour,
    // over a graphite foot.
    s = textured(${MAT.CONCRETE}, uv / 2.6, gx / 2.6, gy / 2.6, tbn, 0.32);
    let ju = abs(fract(uv.x / 6.0 + 0.5) - 0.5) * 6.0;
    let unit = hash21(vec2f(floor(uv.x / 6.0), 9.0));
    let stadium = m == ${SM.PIT};
    let ax = max(fwu.x, 0.004); let ay = max(fwu.y, 0.003);
    let front = 1.0 - smoothstep(1.86, 1.9, uv.y);
    let coping = edgeF(uv.y - 1.0, ay) * front;
    let reveal = edgeF(uv.y - 0.885, ay) * edgeF(1.0 - uv.y, ay);
    // Whitewash lets some of the cured aggregate show through.
    var c = vec3f(0.49, 0.488, 0.472) * (0.70 + 0.30 * luma(s.albedo) / 0.35) * (0.89 + 0.18 * unit) * (0.91 + 0.18 * nz.r);
    c = mix(c, vec3f(0.63, 0.63, 0.62) * (0.94 + 0.10 * nz.r), coping);
    c = mix(c, select(vec3f(0.05, 0.053, 0.058), tint, stadium), reveal);
    // (the stadium's: a graphite foot a third of the way up, its edge falling and rising 0.1 m along each 48 m, the same
    // folded line as the parapets of the stands)
    if (stadium) {
      let fold = abs(fract(uv.x / 48.0) - 0.5) * 2.0;
      c = mix(c, vec3f(0.075, 0.079, 0.086), edgeF(0.24 + 0.14 * fold - uv.y, ay));
    }
    c = mix(c, vec3f(0.06, 0.062, 0.067), edgeF(0.07 - uv.y, ay));
    let gap = groove(ju, 0.009, fwu.x) * (1.0 - coping);
    c *= 1.0 - 0.75 * gap;
    s.ao *= (1.0 - 0.5 * gap) * (1.0 - 0.45 * reveal) * smoothstep(-0.2, 0.3, uv.y);
    s.albedo = c;
    s.roughness = mix(0.5 + 0.08 * nz.g, 0.34, coping);
  } else if (m == ${SM.LED}) {
    // LED display (perimeter boards and fascia ribbons of a circuit refurbished for the 2030s): the artwork is
    // light, not paint, behind a matt black louvred face, driven by the boards' light sensors (view.venue.x:
    // renderer.js). Switched off in the settings, the boards show their artwork as printed panels, lit only by the
    // scene.
    // Close up the 10 mm grid of diodes shows; once a pixel covers several, it is their average.
    let signC = textureSampleGrad(signTex, sampAniso, uv, gx, gy).rgb * tint;
    let q = vec2f(dot(in.world, sideVec(N)), in.world.y) / 0.01;
    let fq = max(abs(dpdx(q)) + abs(dpdy(q)), vec2f(1e-4));
    let dq = abs(fract(q) - 0.5) * 2.0;
    let dots = smoothstep(0.72 + fq.x, 0.72 - fq.x, dq.x) * smoothstep(0.72 + fq.y, 0.72 - fq.y, dq.y);
    let fill = mix(dots, 0.52, sat(max(fq.x, fq.y) - 0.5));
    // (the albedo carries the colour of the light; black artwork pixels stay dark matt louvres with zero emission)
    let art = max(signC, vec3f(0.0));
    let lit = smoothstep(0.004, 0.018, max(art.r, max(art.g, art.b)));
    if (view.venue.x > 0.0) {
      s.albedo = max(art * 0.12, vec3f(0.004)); s.roughness = 0.62;
      s.emissive = view.venue.x / 0.12 * (fill / 0.52) * lit;
    } else { s.albedo = max(art * 0.85, vec3f(0.02)); s.roughness = 0.5; }
    s.N = N;
  } else if (m == ${SM.BELT}) {
    let nz3 = noiseGrad(uv, gx, gy, vec2f(2.2));
    // energy-absorbing barrier blocks: moulded polyethylene modules 1.5 m long, butted with a shadow gap, their ends
    // rolled over a hand's breadth, two shallow channels for the straps that tie them, a clean satin skin
    let mx = fract(uv.x / 1.5);
    let jx = (0.5 - abs(mx - 0.5)) * 1.5;                                  // metres from the nearest joint
    let gap = groove(jx, 0.014, max(0.012, fwu.x));
    let roll = (1.0 - smoothstep(0.0, 0.15, jx)) * smoothstep(0.5, 0.12, fwu.x);
    let band = uv.y - select(0.28, 0.68, uv.y > 0.48);
    let strap = groove(abs(band), 0.028, max(0.015, fwu.y)) * wall;
    let skid = edgeF(0.08 - uv.y, max(fwu.y, 0.004)) * wall;
    var c = beltTint(tint, uv.x) * (0.95 + 0.08 * nz.r) * (0.84 + 0.17 * hash21(vec2f(floor(uv.x / 1.5), 5.0)));
    c = mix(c, vec3f(0.03, 0.033, 0.038), skid) * (1.0 - 0.3 * strap) * (1.0 - 0.8 * gap);
    s.N = normalize(N + tbn[0] * (select(-0.8, 0.8, mx < 0.5) * roll * roll)
      - tbn[1] * (11.0 * band * strap * (1.0 - smoothstep(0.01, 0.065, fwu.y))));
    s.albedo = c; s.roughness = 0.42 + 0.1 * nz3.b;
    s.ao = (1.0 - 0.6 * gap) * (1.0 - 0.18 * roll) * (1.0 - 0.3 * strap) * mix(1.0, smoothstep(-0.12, 0.3, uv.y), 0.5 * wall);
  } else if (m == ${SM.RAIL}) {
    s = textured(${MAT.GALV}, uv / 1.3, gx / 1.3, gy / 1.3, tbn, 0.5);
    // galvanised steel kept in good order: bright zinc with a soft sheen that shows the sky and the track in its
    // corrugations; sheets lap every 4 m and are bolted through at the lap
    var c = mix(s.albedo, vec3f(0.58, 0.59, 0.6), 0.55) * tint * (0.9 + 0.14 * nz.r);
    let ju = fract(uv.x / 4.0) * 4.0;
    let lap = edgeF(0.012 - abs(ju - 0.17), max(fwu.x, 0.006)) * (1.0 - smoothstep(0.09, 0.23, fwu.x));
    c *= 1.0 - 0.6 * lap;
    let bq = vec2f((fract(ju / 0.085) - 0.5) * 0.085, (fract(uv.y / 0.14 + 0.25) - 0.5) * 0.14);
    let bolt = smoothstep(0.016 + fwu.x, 0.01, length(bq)) * step(ju, 0.17) * smoothstep(0.05, 0.015, fwu.x);
    c = mix(c, vec3f(0.17, 0.16, 0.15), 0.8 * bolt);
    let recess = 1.0 - smoothstep(0.0, 0.11, abs(uv.y - 0.18));
    let boltN = (tbn[0] * bq.x + tbn[1] * bq.y) * bolt * 28.0;
    s.N = normalize(s.N + sideVec(N) * ((nz.g - 0.5) * 0.15 + lap * 0.25) + boltN);
    s.ao *= 1.0 - 0.33 * recess;
    s.albedo = c * (1.0 - 0.18 * recess);
    s.metallic = 0.84;
    s.roughness = 0.41 + 0.1 * nz.g;
  } else if (m == ${SM.CLAD}) {
    // flat panels 1.5 m x 3.2 m with open joints: each a touch different, the faintest rain mark under a joint,
    // and the even satin sheen of coated metal
    let pq = uv / vec2f(1.5, 3.2);
    let pid = hash22(floor(pq) + tint.rg * 31.0);
    let jd = (0.5 - abs(fract(pq) - 0.5)) * vec2f(1.5, 3.2);              // metres from the nearest joint
    let joint = max(smoothstep(0.012 + fwu.x, 0.004, jd.x), smoothstep(0.012 + fwu.y, 0.004, jd.y)) * smoothstep(0.2, 0.05, max(fwu.x, fwu.y));
    var c = tint * (0.93 + 0.1 * pid.x) * (0.95 + 0.1 * nz.r);
    c *= 1.0 - 0.06 * smoothstep(0.4, 0.85, nz2.a) * wall * (0.3 + 0.7 * smoothstep(0.9, 0.0, fract(pq.y)));
    c *= 1.0 - 0.7 * joint;
    s.N = normalize(N + (sideVec(N) * (pid.x - 0.5) + vec3f(0.0, pid.y - 0.5, 0.0)) * 0.02 * wall);   // panels never sit quite true
    s.albedo = c; s.roughness = 0.3 + 0.1 * nz.g + 0.3 * joint; s.ao = 1.0 - 0.5 * joint;
  } else if (m == ${SM.DECK}) {
    // trapezoidal roof deck from below: ribs every 0.25 m across uv.x
    let r = abs(fract(uv.x / 0.25) - 0.5) * 2.0;
    let res = smoothstep(0.2, 0.05, fwu.x);
    let rib = smoothstep(0.35, 0.55, r);
    s.albedo = tint * (0.95 + 0.08 * nz.r) * mix(1.0, mix(0.74, 1.0, rib), res);
    s.ao = mix(1.0, mix(0.7, 1.0, rib), res);
    s.roughness = 0.65;
    s.model = ${MODEL.SOFFIT}.0; s.param = 1.0 - smoothstep(0.6, 7.0, uv.y);
  } else if (m == ${SM.SHUTTER}) {
    let seam = wirePulse((uv.y + 0.006) / 0.55, 0.012 / 0.55, fwu.y / 0.55);
    let rib = wirePulse(uv.y / 0.11, 0.094, fwu.y / 0.11);
    let seal = 1.0 - smoothstep(0.015, 0.11 + fwu.y, uv.y);
    let band = groove(abs(uv.y - 1.925), 0.161, fwu.y);
    let window = band * wirePulse((uv.x - 0.077) / 1.12, 0.862, fwu.x / 1.12);
    let grime = (1.0 - smoothstep(0.0, 0.31, uv.y)) * nz2.r;
    let panel = tint * (0.93 + 0.14 * nz.r - 0.15 * rib) * (1.0 - 0.89 * max(seam, seal) - 0.1 * grime);
    s.albedo = mix(panel, vec3f(0.012, 0.022, 0.03), window);
    s.roughness = mix(0.38 + 0.3 * seam, 0.09, window);
    s.metallic = 0.25 * (1.0 - window);
    s.N = normalize(N + vec3f(0.0, (hash21(vec2f(floor(uv.y / 0.55), 3.0)) - 0.5) * 0.021 + 0.063 * rib, 0.0));
  } else {
    if (dot(N, toEye) < 0.0) { N = -N; }
    s.albedo = tint; s.roughness = 0.7; s.N = N; s.model = ${MODEL.FOLIAGE}.0; s.param = leafParam(0.35, 1.0, 0.0);
  }
  if (${isAny('BARRIER', 'PIT', 'BELT')}) {
    // Splashes collect at the foot, runoff follows the vertical grain.
    // A tyre leaves narrow, broken rubs along the direction of travel.
    let runoff = smoothstep(0.46, 0.86, nz2.a) * (0.36 + 0.78 * nz.g);
    let soil = 1.0 - smoothstep(0.0, 0.18 + 0.35 * nz2.r, uv.y);
    let smear = noiseGrad(uv, gx, gy, vec2f(14.0, 0.64));
    let contact = groove(abs(uv.y - 0.41 + (nz.r - 0.5) * 0.38), 0.13, 0.10 + fwu.y);
    let rub = smoothstep(0.57, 0.74, smear.r + 0.42 * (nz.r - 0.5) + (smear.g - 0.46) * 0.3) * contact;
    let dirt = (runoff * 0.22 + soil * (0.23 + 0.36 * nz2.g)) * wall;
    s.albedo *= (1.0 - vec3f(0.86, 0.94, 1.0) * dirt) * (1.0 - 0.76 * wall * rub);
    s.roughness = sat(s.roughness + 0.29 * dirt + 0.15 * rub);
  }
  // rooms open on one side (pit garages): the builder marks how little of the sky their surfaces see
  s.fine = s.ao; s.ao = 1.0 - in.aux.w;
  // Rain on the venue's paving (pit lane, paddock, aprons, garage floors). A slab or a laid surface is never quite
  // level: floor tolerances allow some 3 to 10 mm of departure over a 3 m straightedge (ACI 117, "Specification for
  // Tolerances for Concrete Construction"; the F-number survey of ASTM E1155), and rain ponds in those dips as the
  // "birdbaths" of ACI 302.1R, a few millimetres deep and a metre or a few across, with the grain of the surface
  // standing through their edges. The dips are the low places of a 2-octave field (slab-scale settlement and the
  // undulation the screed leaves); the grain is the layer's own height map. wettenPooled (common.js) fills them.
  let paving = (m == ${SM.CONCRETE} || m == ${SM.ASPHALT} || m == ${SM.APRON}) && N.y > 0.9;
  if (paving && view.misc.w > 0.001) {
    let wgx = dpdx(in.world.xz); let wgy = dpdy(in.world.xz);
    let dA = textureSampleGrad(noiseTex, sampAniso, in.world.xz / 9.0 + vec2f(0.31, 0.77), wgx / 9.0, wgy / 9.0).r;
    let dB = textureSampleGrad(noiseTex, sampAniso, in.world.xz / 2.7 + vec2f(0.58, 0.12), wgx / 2.7, wgy / 2.7).r;
    let pool = sat((0.5 - dA) * 3.2 + (0.5 - dB) * 1.3 + 0.05);
    let px = max(length(wgx), length(wgy));
    return packG(wettenPooled(s, in.world, layH, pool, N, 0.0, px), pixelVelocity(in.pos, in.prev));
  }
  return packG(wetten(s, in.world, true), pixelVelocity(in.pos, in.prev));
}`;

class StaticScene {
  // rt: optional RtScene (rtscene.js) that collects the geometry for ray-traced reflections
  constructor(rt = null) { this.chunks = []; this.rt = rt; this.rainCaster = true; this.wires = []; }

  // mb: MeshBuilder holding world-space geometry. shadow: also drawn into the sun shadow cascades.
  // lod: { near: d } draws the chunk only within d metres of the camera, { far: d } only where it reaches beyond d.
  // hidden(view) culls only when an opaque wall covers the whole mesh.
  // { distant: indices } substitutes a shorter triangle list over the very same vertices.
  add(mb, shadow = true, label = 'static', lod = null, wire = false) {
    if (!mb.icount) return;
    // Close detail is already in the screen-space reflection. Keep the world BVH
    // at the same level as the distant and mirror views.
    if (this.rt && !lod?.near) this.rt.addMesh(mb);
    // Keep the occupied ranges until init() packs them. Builders may reuse their backing arrays.
    const mesh = { v: mb.vertexData.slice(), i: mb.indexData.slice(), indexCount: mb.icount };
    const min = mb.min.slice(), max = mb.max.slice();
    if (lod?.near || lod?.far) for (let i = 0; i < 3; i++) { min[i] -= 0.6; max[i] += 0.6; }     // figures stand wider than their seats
    const size = Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]);
    const chunk = { mesh, label, cutout: wire || hasCutout(mesh.v), hidden: lod?.hidden, shadow, min, max, size, near: lod?.near || 0, far: lod?.far || 0, wire };
    if (lod?.distant?.length) {
      const i = Uint32Array.from(lod.distant);
      chunk.distant = { detail: lod.detail, mesh: { i, indexCount: i.length } };
    }
    this.chunks.push(chunk);
    if (wire) this.wires.push(chunk);
  }

  // Size culling: a chunk whose bounding box would span fewer than ~2.5 pixels (main view) or 2 shadow texels
  // (cascades) is skipped; frustum culling uses the exact box.
  _range(c, view, shadow) {
    if (shadow) {
      const texel = view.sphere ? 2 * view.sphere[3] / view.width : 0;
      if (c.size < 2 * texel) return null;
      return c.distant && texel > 0.25 ? c.distant : c;
    }
    if (c.hidden?.(view)) return null;
    const P = view.pos, focal = view.height * 0.5 * Math.abs(view.proj[5]);
    const dx = Math.max(c.min[0] - P[0], 0, P[0] - c.max[0]), dy = Math.max(c.min[1] - P[1], 0, P[1] - c.max[1]), dz = Math.max(c.min[2] - P[2], 0, P[2] - c.max[2]);
    const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
    if (c.wire && dist > 240) return null;
    if (c.near && dist > c.near) return null;
    if (c.far && !view.isMirror && Math.hypot(Math.max(P[0] - c.min[0], c.max[0] - P[0]), Math.max(P[1] - c.min[1], c.max[1] - P[1]), Math.max(P[2] - c.min[2], c.max[2] - P[2])) < c.far) return null;
    if (c.size * focal < 2.5 * dist) return null;
    return c.distant && dist > (c.distant.detail ? c.distant.detail * focal : Math.max(view.isMirror ? 12 : 175, 0.23 * focal)) ? c.distant : c;
  }

  // Pool-relative indices let adjacent visible chunks share one draw.
  _pack() {
    const device = gpu.device, maxBytes = device.limits.maxBufferSize;
    const maxVertexBytes = Math.min(128 << 20, maxBytes), stride = VERTEX_LAYOUT.arrayStride;
    const pools = []; let cur = null;
    // Stable ranges per pipeline let adjacent chunks merge, including the late wire pass.
    this.chunks.sort((a, b) => (+a.wire - +b.wire) || (+a.cutout - +b.cutout));
    for (const c of this.chunks) {
      const vb = c.mesh.v.byteLength, icount = c.mesh.i.length, extra = c.distant?.mesh.indexCount || 0;
      if (!cur || cur.vbytes + vb > maxVertexBytes || (cur.icount + cur.extra + icount + extra) * 4 > maxBytes) {
        cur = { vbytes: 0, icount: 0, extra: 0, list: [] };
        pools.push(cur);
      }
      c.pool = pools.length - 1; c.firstIndex = cur.icount;
      // (by the length of the index array, not the draw count: a chunk may start hidden with a count of zero and
      // still needs its range in the pool)
      cur.vbytes += vb; cur.icount += icount; cur.extra += extra; cur.list.push(c);
    }
    for (const P of pools) {
      P.vb = device.createBuffer({ label: 'static-pool-vb', size: P.vbytes, usage: GPUBufferUsage.VERTEX, mappedAtCreation: true });
      P.ib = device.createBuffer({ label: 'static-pool-ib', size: (P.icount + P.extra) * 4, usage: GPUBufferUsage.INDEX, mappedAtCreation: true });
      const vertices = new Uint8Array(P.vb.getMappedRange()), indices = new Uint32Array(P.ib.getMappedRange());
      let vertexOffset = 0, tail = P.icount;
      for (const c of P.list) {
        const { v, i: localIndices } = c.mesh;
        vertices.set(v, vertexOffset);
        const baseVertex = vertexOffset / stride;
        if (baseVertex === 0) {
          indices.set(localIndices, c.firstIndex);
        } else {
          for (let i = 0; i < localIndices.length; i++) indices[c.firstIndex + i] = localIndices[i] + baseVertex;
        }
        if (c.distant) {
          // Keep each LOD contiguous so long runs still merge into a single draw.
          const q = c.distant;
          q.firstIndex = tail; q.pool = c.pool;
          for (const id of q.mesh.i) indices[tail++] = id + baseVertex;
          q.mesh.i = null;
        }
        vertexOffset += v.byteLength;
        c.mesh.v = c.mesh.i = null;
      }
      P.vb.unmap(); P.ib.unmap();
      P.list = null;
    }
    this.pools = pools;
  }

  // skyCube: a view of the environment probe's radiance cube (atmosphere.js), mirrored in the clear screens
  async init(signTexture, skyCube) {
    this._pack();
    const crowd = await crowdAtlas(), tex = (binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, texture: {} });
    this.layout = bindLayout({ label: 'static', entries: [tex(0), tex(1), tex(2), { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { viewDimension: 'cube' } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { viewDimension: '2d-array' } }] });
    this.signTex = signTexture;
    this.group = layoutGroup(this.layout, [signTexture, crowd.a, crowd.b, skyCube, await floorAtlas(this.bays || [])]);
    this.bays = null;
    const module = shader('static', STATIC_WGSL);
    const layout = pipelineLayout(frameBindGroupLayout(), this.layout);
    [this.pipeG, this.pipeCut, this.pipeS, this.pipeWire] = await Promise.all([
      gbufferPipeline('static-gbuffer', layout, module),
      this.chunks.some(c => c.cutout) && gbufferPipeline('static-cutout', layout, module, { vs: 'vs_cut', fs: 'fs_cut' }),
      shadowPipelines('static-shadow', layout, { module, entryPoint: 'vs_shadow', buffers: [VERTEX_LAYOUT] }),
      renderPipeline({
        label: 'static-wire', layout, vertex: { module, entryPoint: 'vs', buffers: [VERTEX_LAYOUT] },
        fragment: { module, entryPoint: 'fs_fence', targets: transparentTargets() },
        primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: DEPTH_READ,
      }),
    ]);
  }

  drawLamp(pass, view) { this.draw(pass, 'lamp', 0, view); }

  draw(pass, kind, viewIndex, view) {
    const shadow = kind === 'shadow' || kind === 'lamp', mirror = !shadow && view.isMirror, wire = kind === 'wire';
    const shared = wire ? this.pipeWire : shadow ? this.pipeS[kind] : null;
    let pool = -1, first = 0, count = 0, active;
    for (let c of wire ? this.wires : this.chunks) {
      if (!c.mesh.indexCount || (shadow && !c.shadow) || (mirror && c.near) || (c.wire && !mirror && !wire)) continue;
      if (!aabbInFrustum(view.planes, view.planeCount, c.min[0], c.min[1], c.min[2], c.max[0], c.max[1], c.max[2])) continue;
      const pipe = shared || (c.cutout ? this.pipeCut : this.pipeG);
      c = this._range(c, view, shadow);
      if (!c) continue;
      if (active === pipe && pool === c.pool && first + count === c.firstIndex) {
        count += c.mesh.indexCount;
        continue;
      }
      if (count) pass.drawIndexed(count, 1, first);
      if (active !== pipe) {
        pass.setPipeline(pipe);
        if (!active) {
          if (wire) pass.setBindGroup(0, view.group);
          pass.setBindGroup(1, this.group);
        }
        active = pipe;
      }
      if (c.pool !== pool) {
        pool = c.pool;
        pass.setVertexBuffer(0, this.pools[pool].vb);
        pass.setIndexBuffer(this.pools[pool].ib, 'uint32');
      }
      first = c.firstIndex; count = c.mesh.indexCount;
    }
    if (count) pass.drawIndexed(count, 1, first);
  }
}

export { SM, GEAR, CROWD_LOD, WGSL_VENUE_DETAIL, StaticScene };
