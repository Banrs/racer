// Static scenery: barriers, buildings, stands, signage. One shader; the material is chosen per vertex
// (colour.a = material id, colour.rgb = tint, uv = material coordinates, mostly metres).
import { gpu, shader, renderPipeline } from '../gpu/device.js';
import { WGSL_WET, WGSL_RAIN_RINGS, WGSL_PUDDLE_RINGS, WGSL_VIEW, WGSL_COMMON, WGSL_GBUFFER, WGSL_FRAME_BINDINGS, WGSL_LAYERS, frameBindGroupLayout, gbufferTargets, transparentTargets, DEPTH_MAIN, DEPTH_READ, depthShadow, shadowPrimitive, VERTEX_LAYOUT, MODEL } from './common.js';
import { MAT } from './textures.js';
import { crowdAtlas, CROWD } from './crowdatlas.js';
import { aabbInFrustum } from '../core/math.js';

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
  ROOF: 11,      // standing-seam metal, uv metres
  ASPHALT: 12,
  UNIFORM: 13,  // matte workwear and headset trim
  CLOTH: 14,     // fixed banners (lit from both sides)
  FLAG: 30,      // cloth on poles, uv.x signed distance along the flag, uv.y down
  MATRIX: 31,    // marshal signal, normalized UV across the LED matrix
  PIT: 32,       // stadium precast units, tint carries the venue stripe
  // grandstands (src/world/trackside/grandstands.js); seats and figures: uv.x = seat index along the row from the building's
  // start, tint = [row id / 255, row fraction 0 front .. 1 top, seats per row / 4080]
  SEATBACK: 15,  // seat backs on a pedestal, card standing on the tread, uv.y 0 tread .. 1 top of the back
  SEATPAN: 16,   // seat pans, card over the tread, uv.y across
  FIGURE: 17,    // seated (some standing, some waving) spectator per seat, uv.y metres above the tread
  CURTAIN: 18,   // curtain wall with interior rooms behind it, uv metres; tint.g * 10 = storey height, tint.r cell seed
  SOFFIT: 19,    // roof underside with translucent strips (uv.x metres along), glows at night
  SCREENGLASS: 20, // see-through glass screens and balustrades with thin mullions, uv metres
  BARRIER: 22,   // precast concrete barrier units: uv.x metres along, uv.y metres up the profile from the track-side foot
  BOARD: 23,     // sponsor board, printed vinyl on a panel: uv = atlas coordinates (not lit from behind)
  BELT: 24,      // energy-absorbing barrier blocks (moulded modules 1.5 m long): uv metres (x along, y up the face and over the top), tint = the block's colour
  RAIL: 25,      // armco rail: uv.x metres along (a lap joint every 4 m), uv.y metres across the profile
  CLAD: 26,      // wall of flat panels (painted metal or precast), uv metres: joints every 1.5 m x 3.2 m, weathered
  DECK: 27,      // profiled metal roof deck seen from below, uv metres (ribs across uv.x)
  SHUTTER: 28,   // roller shutter door, uv metres (slats across uv.y)
  LED: 29,       // LED display board (perimeter boards, grandstand fascia ribbons): uv = atlas coordinates of the artwork
  PERSON: 21,    // one spectator: a quad whose four corners all sit at the seat (the top pair 2 m higher); the vertex
                 // shader stands the figure up toward the viewer. normal.xz faces the track, normal.y = -+1 (top) or
                 // -+0.5 (bottom) for the left / right corner, uv.x = seat index, tint as for FIGURE
};
// The crowd's two levels of detail cross-fade between these distances (metres): single figures (PERSON) inside,
// row cards (FIGURE) outside. Chunks are added with { near } / { far } so the level not needed is not drawn.
const CROWD_LOD = { far: 95, near: 132 };

const STATIC_WGSL = /* wgsl */`
diagnostic(off, derivative_uniformity);
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_GBUFFER}
${WGSL_FRAME_BINDINGS}
${WGSL_WET}
${WGSL_RAIN_RINGS}
${WGSL_PUDDLE_RINGS}
${WGSL_LAYERS}
@group(1) @binding(0) var signTex: texture_2d<f32>;
@group(1) @binding(1) var crowdA: texture_2d<f32>;
@group(1) @binding(2) var crowdB: texture_2d<f32>;
struct VIn { @location(0) pos: vec3f, @location(1) normal: vec4f, @location(2) uv: vec2f, @location(3) color: vec4f }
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
  let phase = dot(p.xz, vec2f(0.22, 0.36)) - u * 5.25 + uv.y * 1.37 + time * (3.95 + 1.35 * view.wind.z);
  let ripple = phase * 1.71 - 1.4 * uv.y;
  let gain = (0.071 + 0.026 * sat(view.wind.z)) * min(u, 1.5);
  let fold = gain * (sin(phase) + 0.36 * sin(ripple));
  let slope = gain * (cos(phase) + 0.616 * cos(ripple));
  return vec3f(fold, 0.47 * gain * cos(phase * 0.77), slope);
}

@vertex fn vs(v: VIn) -> VOut {
  var o: VOut;
  var wpos = v.pos;
  var movement = vec3f(0.0);
  o.normal = v.normal.xyz; o.uv = v.uv; o.color = v.color.rgb; o.mat = v.color.a * 255.0;
  o.aux = vec4f(0.0, 0.0, 0.0, v.normal.w);     // w: the share of the sky a surface inside a building has lost
  var cull = false;
  if (i32(o.mat + 0.5) == ${SM.PERSON}) {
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
    o.aux = vec4f(seat, row, 0.0, 0.0);
  } else if (i32(o.mat + 0.5) == ${SM.FLAG}) {
    let n = v.normal.xyz;
    let k = flagFold(v.pos, v.uv, view.camPos.w);
    let d = k - flagFold(v.pos, v.uv, view.camPos.w - view.camFwd.w);
    wpos += n * k.x + vec3f(0.0, k.y, 0.0);
    movement = n * d.x + vec3f(0.0, d.y, 0.0);
    o.normal = normalize(n + k.z * (vec3f(n.z, 0.0, -n.x) * (sign(v.uv.x) * 5.25) + vec3f(0.0, 1.37, 0.0)));
  }
  let wp = vec4f(wpos, 1.0);
  o.world = wpos;
  o.pos = view.viewProj * wp;
  o.prev = (view.prevViewProjNJ * vec4f(wpos - movement, 1.0)).xyw;
  if (cull) { o.pos = vec4f(2.0, 2.0, 2.0, 1.0); }
  return o;
}
@vertex fn vs_shadow(v: VIn) -> @builtin(position) vec4f { return view.viewProj * vec4f(v.pos, 1.0); }
@fragment fn fs_shadow() {}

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
  let fg = vec2f(uv.x + uv.y, uv.x - uv.y) / 0.085;
  // Integrate thin strands over both the pixel and the exposure. A single
  // velocity cannot describe the transparent grid and the scene behind it.
  let span = dpdx(fg) * travel.x + dpdy(fg) * travel.y;
  let fw = sqrt(fwidth(fg) * fwidth(fg) + span * span);
  let px = wirePulse(fg.x, 0.055, fw.x);
  let py = wirePulse(fg.y, 0.055, fw.y);
  let cable = wirePulse(uv.y / 0.75 + 0.5, 0.011 / 0.75, (fwidth(uv.y) + abs(dpdx(uv.y) * travel.x + dpdy(uv.y) * travel.y)) / 0.75);
  return vec2f(1.0 - (1.0 - px) * (1.0 - py) * (1.0 - cable), cable);
}
struct WireOut {
  @location(0) color: vec4f,
  @location(1) velocity: vec4f,
  @location(2) masks: vec4f,
}
@fragment fn fs_fence(in: VOut) -> WireOut {
  let vel = pixelVelocity(in.pos, in.prev);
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

@fragment fn fs_gbuffer(in: VOut) -> GOut {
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
  if (m == ${SM.SEATBACK} || m == ${SM.SEATPAN} || m == ${SM.FIGURE} || m == ${SM.PERSON}) {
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
      if (smoothstep(CROWD_FADE0, CROWD_FADE1, length(toEye)) <= noise) { discard; }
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
      s.N = normalize(vec3f(f.z, 0.0, -f.x) * nxy.x + vec3f(0.0, nxy.y, 0.0) + f * sqrt(max(1.0 - dot(nxy, nxy), 0.04)));
      s.albedo = c * mix(1.0, shade, 0.55);
      s.roughness = 0.78; s.ao = shade * mix(0.6, 1.0, smoothstep(0.2, 1.1, hgt));
      if (ta.g * inv > 0.6) { s.roughness = 0.6; }
    }
    return packG(wetten(s, in.world, true), pixelVelocity(in.pos, in.prev));
  }
  let tbn = cotangentFrame(N, in.world, uv);
  let wall = 1.0 - smoothstep(0.3, 0.7, abs(N.y));
  let dusk = smoothstep(0.11, 0.015, view.fog.w);             // lamps come on as the sun gets low (its own elevation, not the moon's)
  if (m == ${SM.CONCRETE}) {
    let nz = noiseGrad(uv, gx, gy, vec2f(37.0));
    let nz2 = noiseGrad(uv, gx, gy, vec2f(3.0, 40.0));
    s = textured(${MAT.CONCRETE}, uv / 2.6, gx / 2.6, gy / 2.6, tbn, 0.7);
    // pours meet in a joint every 4 m, each with its own tone; formwork ties in a regular grid on upright faces
    let ju = abs(fract(uv.x / 4.0 + 0.5) - 0.5) * 4.0;
    let unit = hash21(vec2f(floor(uv.x / 4.0 + 0.5), 3.0));
    s.albedo *= tint * (0.95 + 0.07 * unit) * (0.96 + 0.08 * nz.r);
    let gap = smoothstep(0.014 + fwu.x, 0.004, ju);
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
    s.albedo = tint; s.roughness = 0.79;
  } else if (m == ${SM.PAINT}) {
    let nz = noiseGrad(uv, gx, gy, vec2f(37.0));
    let nz2 = noiseGrad(uv, gx, gy, vec2f(3.0, 40.0));
    // paint is never perfectly even: a little tone and gloss variation, faint runs on upright faces
    s.albedo = tint * (0.94 + 0.1 * nz.r) * (1.0 - 0.1 * smoothstep(0.5, 0.9, nz2.a) * wall);
    s.roughness = 0.42 + 0.16 * nz.g;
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
  } else if (m == ${SM.FENCE}) {
    if (dot(N, toEye) < 0.0) { N = -N; }
    // Secondary views and short spans of mesh on mixed-material bridges.
    // They have no separate transparency pass. Only keep resolved wires.
    let wire = meshCoverage(uv, vec2f(0.0));
    if (wire.x < 0.42) { discard; }
    s.albedo = vec3f(0.03, 0.032, 0.035) * (1.0 + 0.55 * wire.y);
    s.metallic = 0.3; s.roughness = 0.48; s.N = N;
  } else if (m == ${SM.GLASS}) {
    let cell = floor(uv / vec2f(3.0, 3.4));
    let f = fract(uv / vec2f(1.5, 3.4));
    let frame = max(smoothstep(0.035, 0.02, f.x) + smoothstep(0.965, 0.98, f.x), smoothstep(0.03, 0.015, f.y) + smoothstep(0.97, 0.985, f.y));
    let lit = step(0.42, hash21(cell + tint.rg * 91.0)) * dusk;
    let warm = mix(vec3f(1.0, 0.72, 0.42), vec3f(0.85, 0.9, 1.0), hash21(cell * 1.7 + 3.0));
    // no two panes sit in quite the same plane, so the reflection breaks at every mullion
    let ph = hash22(floor(uv / vec2f(1.5, 3.4)) + tint.rg * 17.0) - 0.5;
    let t0 = safeNorm(tbn[0], sideVec(N)); let t1 = safeNorm(tbn[1], cross(N, t0));
    s.N = normalize(N + (t0 * ph.x + t1 * ph.y) * 0.025 * (1.0 - sat(frame)));
    s.albedo = mix(mix(vec3f(0.012, 0.016, 0.02), warm * 0.5, lit), vec3f(0.03), sat(frame));
    s.roughness = mix(0.04, 0.4, sat(frame)); s.model = ${MODEL.CLEARCOAT}.0; s.param = 1.0 - sat(frame);
    s.emissive = lit * (1.0 - sat(frame)) * mix(120.0, 420.0, hash21(cell + 7.0));
  } else if (m == ${SM.LAMP}) {
    s.albedo = tint; s.roughness = 0.4;
    s.emissive = uv.x * mix(dusk, 1.0, step(0.5, uv.y));
  } else if (m == ${SM.MATRIX}) {
    // Matte black mask between the lenses. Integrate the array to a
    // solid signal once individual diodes are too small to resolve.
    let yellow = view.prevDt.y > 0.5;
    let on = !yellow || fract(view.camPos.w * 3.) >= .5;
    let pixel = max(fwu.x, fwu.y)*40.;
    let r = length(fract(uv*40.)-.5);
    let diode = 1.-smoothstep(.38-.4*pixel,.38+.4*pixel+.001,r);
    let fill = mix(diode,.454,smoothstep(.28,.93,pixel));
    let activeColor = select(vec3f(.008,1.,.105), vec3f(1.,.49,.008), yellow);
    s.albedo = select(vec3f(.014),mix(vec3f(.005),activeColor,fill),on);
    s.roughness = .38;
    s.emissive = select(0.,mix(14500.,3200.,dusk),on);
  } else if (m == ${SM.SIGN}) {
    let signC = textureSampleGrad(signTex, sampAniso, uv, gx, gy);
    s.albedo = signC.rgb * tint; s.roughness = 0.35;
    s.emissive = dusk * 150.0;
  } else if (m == ${SM.ROOF}) {
    let seam = smoothstep(0.42, 0.5, abs(fract(uv.x / 0.6) - 0.5));
    s.albedo = tint * (1.0 - 0.25 * seam); s.metallic = 0.1; s.roughness = 0.55;
  } else if (m == ${SM.ASPHALT}) {
    s = textured(${MAT.ASPHALT}, uv / 2.1, gx / 2.1, gy / 2.1, tbn, 0.6);
    s.albedo *= tint;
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
    let f = abs(fract(vec2f(uv.x / 1.5, uv.y / sh)) - 0.5);
    let slab = step(fract(uv.y / sh) * sh, 0.38);
    let frame = max(max(smoothstep(0.47, 0.48, f.x), smoothstep(0.488, 0.494, f.y)), slab);
    // panes 1.5 m wide, each a touch out of true; blinds drawn part of the way down behind some of them
    let ph = hash22(floor(vec2f(uv.x / 1.5, uv.y / sh)) + tint.rr * 53.0);
    let blind = step(0.8, ph.x) * (0.15 + 0.4 * ph.y);
    let drawn = step(1.0 - blind, fract(uv.y / sh)) * (1.0 - frame);
    let slat = 0.82 + 0.18 * step(0.5, fract(uv.y / 0.06));
    s.albedo = mix(mix(room * 0.3, vec3f(0.2, 0.2, 0.19) * slat, drawn), select(vec3f(0.2, 0.205, 0.215), vec3f(0.42, 0.42, 0.41), slab > 0.5), frame);
    s.N = normalize(N + (t0 * (ph.x - 0.5) + t1 * (ph.y - 0.5)) * 0.028 * (1.0 - frame));
    s.roughness = mix(0.04, 0.5, frame); s.model = ${MODEL.CLEARCOAT}.0; s.param = 1.0 - frame;
    s.emissive = (1.0 - frame) * mix(glow, 0.5, drawn) * (lit * 420.0 + 30.0 * (1.0 - dusk));
  } else if (m == ${SM.SOFFIT}) {
    let nz = noiseGrad(uv, gx, gy, vec2f(37.0));
    // roof deck from below: ribs every 0.3 m, translucent strips every structural bay (uv.x metres along)
    let w = fract(uv.x / 15.4);
    let strip = smoothstep(0.38, 0.39, w) * smoothstep(0.52, 0.51, w);
    let res = smoothstep(0.25, 0.06, fwu.x) * (1.0 - strip);
    let rib = smoothstep(0.3, 0.55, abs(fract(uv.x / 0.3) - 0.5) * 2.0);
    s.albedo = tint * (1.0 + 0.15 * strip) * (0.95 + 0.08 * nz.r) * mix(1.0, mix(0.72, 1.0, rib), res);
    s.ao = mix(1.0, mix(0.7, 1.0, rib), res); s.roughness = 0.55;
    // Exposed purlins cast tight contact shadows onto the liner. The
    // translucent roof light sits between two ribs, with a gasket at each edge.
    let bay = abs(fract(uv.x / 7.7 + 0.5) - 0.5) * 7.7;
    let ribAO = smoothstep(0.04, 0.52 + fwu.x, bay);
    let seam = abs(fract((uv.y + 0.2) / 3.25 + 0.5) - 0.5) * 3.25;
    let trim = sat((0.056 - seam) / max(fwu.y, 0.025) + 0.5) * (1.0 - smoothstep(0.2, 0.6, fwu.y));
    let shade = mix(0.54, 1.0, ribAO) * (1.0 - 0.48 * trim);
    s.model = ${MODEL.SOFFIT}.0;
    s.param = 1.0 - smoothstep(-1.0, 17.0, uv.y);
    s.albedo *= shade * mix(0.9, 1.0, s.param);
    s.roughness = 0.66;
    s.emissive = strip * 220.0 * (1.0 - dusk) + (2.8 + 4.0 * strip) * dusk;
  } else if (m == ${SM.SCREENGLASS}) {
    // glass screens and balustrades: screen-door transparency between thin mullions (uv metres)
    if (dot(N, toEye) < 0.0) { N = -N; }
    let f = abs(fract(uv / vec2f(1.5, 2.2)) - 0.5);
    let frame = max(smoothstep(0.47, 0.48, f.x), smoothstep(0.486, 0.492, f.y));
    if (frame < 0.5 && bayer4(in.pos.xy) > 0.45) { discard; }
    s.albedo = mix(vec3f(0.02, 0.035, 0.045), vec3f(0.32, 0.33, 0.34), frame); s.roughness = mix(0.05, 0.4, frame);
    s.model = ${MODEL.CLEARCOAT}.0; s.param = 1.0 - frame; s.N = N;
  } else if (m == ${SM.BARRIER} || m == ${SM.PIT}) {
    let nz = noiseGrad(uv, gx, gy, vec2f(37.0));
    // Satin white concrete, a clean painted stripe and recessed lifting sockets.
    s = textured(${MAT.CONCRETE}, uv / 2.6, gx / 2.6, gy / 2.6, tbn, 0.22);
    let ju = abs(fract(uv.x / 4.0 + 0.5) - 0.5) * 4.0;
    let unit = hash21(vec2f(floor(uv.x / 4.0), 9.0));
    let stadium = m == ${SM.PIT};
    var c = vec3f(0.69, 0.695, 0.70) * select(tint,vec3f(.93),stadium) * (0.975 + 0.04 * unit) * (0.98 + 0.04 * nz.r);
    let face = 1.0 - smoothstep(1.02, 1.12, uv.y);
    let aa = max(fwu.y, 0.002);
    let plinth = sat((0.105 - uv.y) / aa + 0.5);
    c = mix(c, vec3f(0.045, 0.047, 0.052), plinth);
    let line = sat((uv.y - 0.9) / aa + 0.5) * sat((0.975 - uv.y) / aa + 0.5) * face;
    if (stadium) {
      let band = sat((uv.y - .25)/aa + .5) * sat((.86 - uv.y)/aa + .5);
      c = mix(c,vec3f(.036,.05,.067),band);
      c = mix(c,tint,line);
    } else {
      c = mix(c, vec3f(0.78, 0.13, 0.055), line);
    }
    let gap = sat((0.009 - ju) / max(fwu.x, 0.008) + 0.5) * (1.0 - smoothstep(0.07, 0.3, fwu.x));
    let end = (1.0 - smoothstep(0.015, 0.11, ju)) * (1.0 - smoothstep(0.15, 0.45, fwu.x));
    c *= 1.0 - 0.7 * gap;
    // Recessed lifting sockets, one near each end, filtered to their footprint.
    let q = vec2f(ju - 0.265, uv.y - 0.74);
    let rad = length(q);
    let socket = sat((0.029 - rad) / max(max(fwu.x, fwu.y), 0.01) + 0.5) * (1.0 - smoothstep(0.048, 0.13, fwu.x));
    s.ao *= (1.0 - 0.5 * gap) * (1.0 - 0.48 * socket) * smoothstep(-0.16, 0.37, uv.y);
    s.N = normalize(s.N + tbn[0] * ((unit - 0.5) * 0.032 + end * (0.5 - fract(uv.x / 4.0)) * 0.56));
    s.albedo = mix(c, vec3f(0.03), 0.79 * socket);
    s.roughness = 0.4 + 0.08 * nz.g;
  } else if (m == ${SM.BOARD}) {
    let signC = textureSampleGrad(signTex, sampAniso, uv, gx, gy);
    let wuv = vec2f((in.world.x + in.world.z) / 6.0, in.world.y / 2.5);
    let nzw = textureSampleGrad(noiseTex, sampAniso, wuv, dpdx(wuv), dpdy(wuv));
    // printed vinyl on a panel: a slight sheen, never quite flat, dust low down
    let cv = fract(uv.y * 8.0);                                            // 0 top .. 1 bottom of the board's atlas row
    var c = signC.rgb * tint * (0.9 + 0.14 * nzw.r);
    c = mix(c, vec3f(0.3, 0.27, 0.22), 0.3 * smoothstep(0.55, 1.0, cv) * (0.3 + 0.7 * nzw.g));
    s.N = normalize(N + sideVec(N) * (nzw.r - 0.5) * 0.14 + vec3f(0.0, (nzw.a - 0.5) * 0.08, 0.0));
    s.albedo = c; s.roughness = 0.3 + 0.2 * nzw.b;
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
    let nz = noiseGrad(uv, gx, gy, vec2f(37.0));
    let nz3 = noiseGrad(uv, gx, gy, vec2f(2.2));
    // energy-absorbing barrier blocks, as circuits fit them today in place of belted tyre stacks: moulded modules
    // 1.5 m long, butted with a shadow gap, two recessed strap channels round each, a clean satin skin
    let mx = fract(uv.x / 1.5);
    let jx = (0.5 - abs(mx - 0.5)) * 1.5;                                  // metres from the nearest joint
    let res = smoothstep(0.3, 0.08, fwu.x);
    let joint = smoothstep(0.028 + fwu.x, 0.008, jx) * res;
    let round = smoothstep(0.14, 0.02, jx) * res;                          // the rounded edge of a module turns from the light
    let strap = sat(smoothstep(0.04 + fwu.y, 0.022, abs(uv.y - 0.3)) + smoothstep(0.04 + fwu.y, 0.022, abs(uv.y - 0.72))) * smoothstep(0.2, 0.05, fwu.y);
    var c = tint * (0.96 + 0.06 * nz.r);
    // (the straps: black webbing in its channel)
    c = mix(c, vec3f(0.02, 0.02, 0.022), 0.85 * strap) * (1.0 - 0.75 * joint) * (1.0 - 0.12 * round);
    s.albedo = c; s.roughness = 0.4 + 0.1 * nz3.b;
    s.ao = (1.0 - 0.5 * joint) * (1.0 - 0.25 * strap);
  } else if (m == ${SM.RAIL}) {
    let nz = noiseGrad(uv, gx, gy, vec2f(37.0));
    s = textured(${MAT.GALV}, uv / 1.3, gx / 1.3, gy / 1.3, tbn, 0.5);
    // galvanised steel kept in good order: bright zinc with a soft sheen that shows the sky and the track in its
    // corrugations; sheets lap every 4 m and are bolted through at the lap
    var c = mix(s.albedo, vec3f(0.58, 0.59, 0.6), 0.55) * tint * (0.9 + 0.14 * nz.r);
    let ju = fract(uv.x / 4.0) * 4.0;
    let lap = sat((0.012 - abs(ju - 0.17)) / max(fwu.x, 0.006) + 0.5) * (1.0 - smoothstep(0.09, 0.23, fwu.x));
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
    let nz = noiseGrad(uv, gx, gy, vec2f(37.0));
    let nz2 = noiseGrad(uv, gx, gy, vec2f(3.0, 40.0));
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
    let nz = noiseGrad(uv, gx, gy, vec2f(37.0));
    // trapezoidal roof deck from below: ribs every 0.25 m across uv.x
    let r = abs(fract(uv.x / 0.25) - 0.5) * 2.0;
    let res = smoothstep(0.2, 0.05, fwu.x);
    let rib = smoothstep(0.35, 0.55, r);
    s.albedo = tint * (0.95 + 0.08 * nz.r) * mix(1.0, mix(0.74, 1.0, rib), res);
    s.ao = mix(1.0, mix(0.7, 1.0, rib), res);
    s.roughness = 0.65;
    s.model = ${MODEL.SOFFIT}.0; s.param = 1.0 - smoothstep(0.6, 7.0, uv.y);
  } else if (m == ${SM.SHUTTER}) {
    let nz = noiseGrad(uv, gx, gy, vec2f(37.0));
    let nz2 = noiseGrad(uv, gx, gy, vec2f(3.0, 40.0));
    // roller shutter: slats 8 cm high, guides at the sides drawn by geometry
    let sl = fract(uv.y / 0.08);
    let res = smoothstep(0.08, 0.02, fwu.y);
    s.N = normalize(N + vec3f(0.0, (sl - 0.5) * 0.9 * res, 0.0));
    s.albedo = tint * (0.92 + 0.1 * nz.r) * mix(1.0, mix(0.6, 1.0, smoothstep(0.0, 0.18, sl)), res) * (1.0 - 0.12 * smoothstep(0.5, 0.9, nz2.a));
    s.roughness = 0.4; s.metallic = 0.3;
  } else {
    if (dot(N, toEye) < 0.0) { N = -N; }
    s.albedo = tint; s.roughness = 0.7; s.N = N; s.model = ${MODEL.FOLIAGE}.0; s.param = 0.35;
  }
  // rooms open on one side (pit garages): the builder marks how little of the sky their surfaces see
  s.ao *= 1.0 - in.aux.w;
  // Rain on the venue's paving (pit lane, paddock, aprons, garage floors). A slab or a laid surface is never quite
  // level: floor tolerances allow some 3 to 10 mm of departure over a 3 m straightedge (ACI 117, "Specification for
  // Tolerances for Concrete Construction"; the F-number survey of ASTM E1155), and rain ponds in those dips as the
  // "birdbaths" of ACI 302.1R, a few millimetres deep and a metre or a few across, with the grain of the surface
  // standing through their edges. The dips are the low places of a 2-octave field (slab-scale settlement and the
  // undulation the screed leaves); the grain is the layer's own height map. wettenPooled (common.js) fills them.
  let paving = (m == ${SM.CONCRETE} || m == ${SM.ASPHALT}) && N.y > 0.9;
  if (paving && view.misc.w > 0.001) {
    let wgx = dpdx(in.world.xz); let wgy = dpdy(in.world.xz);
    let dA = textureSampleGrad(noiseTex, sampAniso, in.world.xz / 9.0 + vec2f(0.31, 0.77), wgx / 9.0, wgy / 9.0).r;
    let dB = textureSampleGrad(noiseTex, sampAniso, in.world.xz / 2.7 + vec2f(0.58, 0.12), wgx / 2.7, wgy / 2.7).r;
    let pool = sat((0.5 - dA) * 3.2 + (0.5 - dB) * 1.3 + 0.05);
    let sw = wettenPooled(s, in.world, true, layH, pool, N, 0.0);
    let px = max(length(wgx), length(wgy));
    return packG(puddleRings(s, sw, in.world, layH, pool, N, px), pixelVelocity(in.pos, in.prev));
  }
  return packG(wetten(s, in.world, true), pixelVelocity(in.pos, in.prev));
}`;

class StaticScene {
  // rt: optional RtScene (rtscene.js) that collects the geometry for ray-traced reflections
  constructor(rt = null) { this.chunks = []; this.rt = rt; this.rainCaster = true; this.wires = []; this.visibleWires = []; }

  // mb: MeshBuilder holding world-space geometry. shadow: also drawn into the sun shadow cascades.
  // lod: { near: d } draws the chunk only within d metres of the camera, { far: d } only where it reaches beyond d.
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
    const chunk = { mesh, shadow, min, max, size, near: lod?.near || 0, far: lod?.far || 0, wire };
    if (lod?.distant?.length) {
      const i = Uint32Array.from(lod.distant);
      chunk.distant = { mesh: { i, indexCount: i.length } };
    }
    this.chunks.push(chunk);
    if (wire) this.wires.push(chunk);
  }

  // Size culling: a chunk whose bounding box would span fewer than ~2.5 pixels (main view) or 2 shadow texels
  // (cascades) is skipped; frustum culling uses the exact box.
  prepare(renderer, view) {
    this.pxPerRad = (renderer.height / 2) / Math.tan(renderer.fovY / 2);
    this.camPos = view.pos;
    this.visibleWires.length = 0;
    for (const c of this.wires) {
      if (aabbInFrustum(view.planes, view.planeCount, ...c.min, ...c.max) && this._range(c, view, false)) this.visibleWires.push(c);
    }
  }
  _range(c, view, shadow) {
    if (shadow) {
      const texel = view.sphere ? 2 * view.sphere[3] / view.width : 0;
      if (c.size < 2 * texel) return null;
      return c.distant && texel > 0.25 ? c.distant : c;
    }
    const P = this.camPos;
    if (!P) return c;
    const dx = Math.max(c.min[0] - P[0], 0, P[0] - c.max[0]), dy = Math.max(c.min[1] - P[1], 0, P[1] - c.max[1]), dz = Math.max(c.min[2] - P[2], 0, P[2] - c.max[2]);
    const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
    if (c.wire && dist > 240) return null;
    if (c.near && dist > c.near) return null;
    if (c.far && Math.hypot(Math.max(P[0] - c.min[0], c.max[0] - P[0]), Math.max(P[1] - c.min[1], c.max[1] - P[1]), Math.max(P[2] - c.min[2], c.max[2] - P[2])) < c.far) return null;
    if (c.size * this.pxPerRad < 2.5 * dist) return null;
    return c.distant && dist > Math.max(175, 0.23 * this.pxPerRad) ? c.distant : c;
  }

  // Pool-relative indices let adjacent visible chunks share one draw.
  _pack() {
    const device = gpu.device, maxBytes = device.limits.maxBufferSize;
    const maxVertexBytes = Math.min(128 << 20, maxBytes), stride = VERTEX_LAYOUT.arrayStride;
    const pools = []; let cur = null;
    // Keep the wire strips contiguous in the pool too. Otherwise moving them
    // out of opaque geometry would split every run of adjacent barriers.
    for (const c of [...this.chunks.filter(c => !c.wire), ...this.wires]) {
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

  async init(signTexture) {
    const d = gpu.device;
    this._pack();
    const crowd = await crowdAtlas(), tex = (binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, texture: {} });
    this.layout = d.createBindGroupLayout({ label: 'static', entries: [tex(0), tex(1), tex(2)] });
    this.signTex = signTexture;
    this.group = d.createBindGroup({ layout: this.layout, entries: [{ binding: 0, resource: signTexture.createView() }, { binding: 1, resource: crowd.a.createView() }, { binding: 2, resource: crowd.b.createView() }] });
    const module = shader('static', STATIC_WGSL);
    const layout = d.createPipelineLayout({ bindGroupLayouts: [frameBindGroupLayout(), this.layout] });
    [this.pipeG, this.pipeS, this.pipeWire] = await Promise.all([
      renderPipeline({
        label: 'static-gbuffer', layout, vertex: { module, entryPoint: 'vs', buffers: [VERTEX_LAYOUT] },
        fragment: { module, entryPoint: 'fs_gbuffer', targets: gbufferTargets() },
        primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: DEPTH_MAIN,
      }),
      renderPipeline({
        label: 'static-shadow', layout, vertex: { module, entryPoint: 'vs_shadow', buffers: [VERTEX_LAYOUT] },
        fragment: { module, entryPoint: 'fs_shadow', targets: [] },
        primitive: shadowPrimitive('none'), depthStencil: depthShadow(2, 2.2),
      }),
      renderPipeline({
        label: 'static-wire', layout, vertex: { module, entryPoint: 'vs', buffers: [VERTEX_LAYOUT] },
        fragment: { module, entryPoint: 'fs_fence', targets: transparentTargets() },
        primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: DEPTH_READ,
      }),
    ]);
  }

  drawLamp(pass, view) { this.draw(pass, 'shadow', 0, view); }

  draw(pass, kind, viewIndex, view) {
    const shadow = kind === 'shadow', mirror = !shadow && !!(view && view.isMirror);
    const wire = kind === 'wire';
    let pool = -1, first = 0, count = 0;
    for (let c of wire ? this.visibleWires : this.chunks) {
      if (!wire) {
        if (!c.mesh.indexCount || (shadow && !c.shadow) || (mirror && c.near) || (c.wire && !mirror)) continue;
        if (!aabbInFrustum(view.planes, view.planeCount, c.min[0], c.min[1], c.min[2], c.max[0], c.max[1], c.max[2])) continue;
        c = this._range(c, view, shadow);
        if (!c) continue;
      }
      if (pool === c.pool && first + count === c.firstIndex) {
        count += c.mesh.indexCount;
        continue;
      }
      if (count) pass.drawIndexed(count, 1, first);
      if (c.pool !== pool) {
        if (pool < 0) {
          pass.setPipeline(wire ? this.pipeWire : shadow ? this.pipeS : this.pipeG);
          if (wire) pass.setBindGroup(0, view.group);
          pass.setBindGroup(1, this.group);
        }
        pool = c.pool;
        pass.setVertexBuffer(0, this.pools[pool].vb);
        pass.setIndexBuffer(this.pools[pool].ib, 'uint32');
      }
      first = c.firstIndex; count = c.mesh.indexCount;
    }
    if (count) pass.drawIndexed(count, 1, first);
  }
}

export { SM, CROWD_LOD, StaticScene };
