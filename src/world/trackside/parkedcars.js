// The cars in the car parks: a few body types, each a shape lofted once from a road car's proportions, drawn as instances
// from the places venuelife.js finds for them. Glass, pillars, lamps, seams and plates are drawn in the shader, from
// where a point lies on the body, so they stay sharp and cost no triangles.
import { bindings, tex2d, uniform, read, readWrite } from '../../render/bindings.js';
import { gpu, layoutGroup, bindGroup, shader, buffer, computePassPipeline, bindLayout, pipelineLayout } from '../../gpu/device.js';
import { WGSL_FARTHEST } from '../../render/fardepth.js';
import { MODEL, WGSL_VIEW, frameBindGroupLayout, gbufferPipeline, shadowPipelines, WGSL_TEXTURED } from '../../render/common.js';
import { aabbInFrustum } from '../../core/math.js';

// Lengths in metres from the nose. L, W: length and width; top: the outline from the side, [from the nose, height]; belt:
// the height of the shoulder under the side windows, at the nose end and at the tail; cowl, roof, end, deck: where the
// windscreen begins and ends, and the rear window; axles; doors: the seams, front to back; glazed: how far back the side
// windows run.
const TYPES = [
  // hatchback
  { L: 4.28, W: 1.79, belt: [0.84, 0.95], cowl: 1.08, roof: 1.92, end: 3.62, deck: 4.08, axles: [0.86, 3.48], doors: [1.22, 2.28, 3.16], glazed: 3.72,
    top: [[0, 0.62], [0.12, 0.74], [0.5, 0.86], [1.08, 0.97], [1.92, 1.4], [2.5, 1.46], [3.62, 1.38], [4.08, 0.98], [4.22, 0.9], [4.28, 0.78]] },
  // saloon
  { L: 4.72, W: 1.83, belt: [0.82, 0.95], cowl: 1.24, roof: 2.08, end: 3.36, deck: 4.1, axles: [0.86, 3.7], doors: [1.36, 2.4, 3.34], glazed: 3.66,
    top: [[0, 0.6], [0.12, 0.72], [0.6, 0.85], [1.24, 0.95], [2.08, 1.36], [2.6, 1.43], [3.36, 1.34], [4.1, 1.05], [4.62, 1.02], [4.72, 0.84]] },
  // estate
  { L: 4.74, W: 1.84, belt: [0.83, 0.96], cowl: 1.22, roof: 2.06, end: 4.1, deck: 4.54, axles: [0.87, 3.72], doors: [1.36, 2.4, 3.36], glazed: 4.16,
    top: [[0, 0.61], [0.12, 0.73], [0.6, 0.86], [1.22, 0.96], [2.06, 1.38], [2.6, 1.46], [4.1, 1.4], [4.54, 0.99], [4.68, 0.9], [4.74, 0.76]] },
  // SUV
  { L: 4.62, W: 1.89, belt: [0.98, 1.1], cowl: 1.1, roof: 1.88, end: 3.9, deck: 4.42, axles: [0.88, 3.6], doors: [1.24, 2.3, 3.24], glazed: 3.98,
    top: [[0, 0.78], [0.1, 0.92], [0.5, 1.02], [1.1, 1.12], [1.88, 1.58], [2.5, 1.66], [3.9, 1.58], [4.42, 1.12], [4.55, 1.02], [4.62, 0.86]] },
  // coupe
  { L: 4.5, W: 1.87, belt: [0.76, 0.93], cowl: 1.36, roof: 2.16, end: 2.96, deck: 4.02, axles: [0.86, 3.38], doors: [1.5, 2.76, 2.76], glazed: 3.4,
    top: [[0, 0.56], [0.12, 0.67], [0.6, 0.78], [1.36, 0.9], [2.16, 1.22], [2.6, 1.29], [2.96, 1.25], [4.02, 1.0], [4.4, 0.95], [4.5, 0.8]] },
  // van
  { L: 5.0, W: 1.95, belt: [1.02, 1.12], cowl: 0.84, roof: 1.7, end: 4.78, deck: 4.92, axles: [0.94, 3.96], doors: [1.06, 2.14, 3.2], glazed: 2.1,
    top: [[0, 0.8], [0.1, 0.94], [0.4, 1.04], [0.84, 1.16], [1.7, 1.84], [2.4, 1.94], [4.78, 1.9], [4.92, 1.3], [4.97, 1.0], [5.0, 0.8]] },
];
const WHEEL = 0.325, ROWS = 27, HALF = 10, RING = 2 * HALF - 1, SPOKES = 16;
const mix = (a, b, t) => a + (b - a) * t, sat = (v) => Math.min(1, Math.max(0, v));

// the outline's height at x: a monotone cubic (Fritsch and Carlson 1980), which never overshoots the points it is given
function outline(P) {
  const n = P.length, d = [], m = new Array(n);
  for (let i = 0; i + 1 < n; i++) d.push((P[i + 1][1] - P[i][1]) / (P[i + 1][0] - P[i][0]));
  m[0] = d[0]; m[n - 1] = d[n - 2];
  for (let i = 1; i + 1 < n; i++) m[i] = d[i - 1] * d[i] <= 0 ? 0 : 2 / (1 / d[i - 1] + 1 / d[i]);
  return (x) => {
    let i = 0; while (i < n - 2 && x > P[i + 1][0]) i++;
    const h = P[i + 1][0] - P[i][0], t = sat((x - P[i][0]) / h), u = 1 - t;
    return P[i][1] * (1 + 2 * t) * u * u + P[i + 1][1] * t * t * (3 - 2 * t) + h * m[i] * t * u * u - h * m[i + 1] * t * t * u;
  };
}

// One type's points: { v: 8 floats a vertex }: place (forward of the middle, up, to the left), part (0 body, 1 nose and
// tail, 2 wheel, 3 mirror), normal, and how far round the body from the sill (0) by the shoulder (4) and the roof's edge
// (6) to the middle of the roof (9), or on a wheel the distance from its hub.
function shape(C) {
  const v = [], top = outline(C.top), { L, W } = C, put = (p, part, n, w) => { const l = Math.hypot(...n) || 1; v.push(p[0], p[1], p[2], part, n[0] / l, n[1] / l, n[2] / l, w); };
  const spread = (a, b, k) => Array.from({ length: k }, (_, i) => mix(a, b, (i + 1) / k));
  const xs = [0, 0.03, 0.1, 0.24, 0.48, ...spread(0.48, C.cowl, 3), ...spread(C.cowl, C.roof, 4), ...spread(C.roof, C.end, 6), ...spread(C.end, C.deck, 4), ...spread(C.deck, L - 0.03, 4), L];
  const rows = xs.map((x) => {
    const w = W / 2 * (1 - 0.3 * sat(1 - x / 0.62) ** 2.6 - 0.17 * sat(1 - (L - x) / 0.5) ** 2.6), T = top(x), S = Math.min(T - 0.05, mix(C.belt[0], C.belt[1], x / L));
    const h = T - S, k = Math.min(1, h / 0.3), s = w - 0.045, r = s - 0.37 * h, y = 0.2 + 0.1 * sat(1 - (L - x) / 0.7);
    const half = [[w * 0.88, y], [w - 0.02, y + 0.07], [w, 0.54], [w - 0.006, mix(0.54, S, 0.62)], [s, S], [mix(s, r, 0.5), S + 0.52 * (h - 0.1 * k)], [r, T - 0.1 * k], [r - 0.1, T - 0.032 * k], [r * 0.55, T - 0.008 * k], [0, T]];
    return [...half, ...half.slice(0, -1).reverse().map(([l, q]) => [-l, q])].map(([l, q]) => [L / 2 - x, q, l]);
  });
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  for (let i = 0; i < ROWS; i++) for (let j = 0; j < RING; j++) {
    const a = sub(rows[Math.min(ROWS - 1, i + 1)][j], rows[Math.max(0, i - 1)][j]), b = sub(rows[i][Math.min(RING - 1, j + 1)], rows[i][Math.max(0, j - 1)]);
    const n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], p = rows[i][j];
    // (outward: away from a point inside the car at this station)
    const out = n[1] * (p[1] - 0.45) + n[2] * p[2] < 0 ? -1 : 1;
    put(p, 0, n.map((q) => q * out), j < HALF ? j : 2 * HALF - 2 - j);
  }
  // the nose and the tail, closed by a fan each, a little rounded toward their edges
  for (const [i, sg] of [[0, 1], [ROWS - 1, -1]]) {
    const mid = [rows[i][0][0] + sg * 0.05, 0.5, 0];
    put(mid, 1, [sg, 0.05, 0], 0);
    for (const p of rows[i]) put(p, 1, [sg, 0.5 * (p[1] - 0.5), 0.45 * p[2]], 0);
  }
  for (const x of C.axles) for (const sg of [1, -1]) {
    const l = sg * (W / 2 + 0.004), a = L / 2 - x, at = (t, r, q) => [a + r * Math.cos(t), WHEEL + r * Math.sin(t), q];
    put([a, WHEEL, l - sg * 0.02], 2, [0, 0, sg], 0);
    for (let i = 0; i < SPOKES; i++) put(at(i / SPOKES * 2 * Math.PI, WHEEL, l), 2, [0, 0, sg], WHEEL);
    for (const q of [l, l - sg * 0.2]) for (let i = 0; i < SPOKES; i++) { const t = i / SPOKES * 2 * Math.PI; put(at(t, WHEEL, q), 2, [Math.cos(t), Math.sin(t), 0], WHEEL); }
  }
  for (const sg of [1, -1]) {
    const c = [L / 2 - C.doors[0] - 0.24, mix(C.belt[0], C.belt[1], 0.35) + 0.08, sg * (W / 2 + 0.06)];
    for (const n of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) put([c[0] + n[0] * 0.07, c[1] + n[1] * 0.075, c[2] + n[2] * 0.11], 3, n, 0);
  }
  return v;
}

// The triangles, the same for every type: all the points, or every few of them.
function faces(far) {
  const tiny = far === 2;
  const out = [], rows = tiny ? [0, 7, 11, 17, 21, 26] : far ? [0, 2, 4, 7, 9, 11, 14, 17, 19, 21, 24, 26] : Array.from({ length: ROWS }, (_, i) => i);
  const half = tiny ? [0, 4, 6] : far ? [0, 2, 4, 6, 7] : Array.from({ length: HALF - 1 }, (_, i) => i), ring = [...half, HALF - 1, ...half.map((j) => RING - 1 - j).reverse()];
  for (let i = 0; i + 1 < rows.length; i++) for (let j = 0; j + 1 < ring.length; j++) {
    const a = rows[i] * RING + ring[j], b = rows[i + 1] * RING + ring[j], s = ring[j + 1] - ring[j];
    out.push(a, b, b + s, a, b + s, a + s);
  }
  let base = ROWS * RING;
  for (let k = 0; k < 2; k++, base += RING + 1) for (let j = 0; j + 1 < ring.length; j++) out.push(base, base + 1 + ring[j], base + 1 + ring[j + 1]);
  if (tiny) return out;
  for (let k = 0; k < 4; k++, base += 1 + 3 * SPOKES) for (let i = 0; i < SPOKES; i++) {
    const j = (i + 1) % SPOKES, rim = base + 1, a = rim + SPOKES, b = a + SPOKES;
    out.push(base, rim + i, rim + j);
    if (!far) out.push(a + i, b + i, b + j, a + i, b + j, a + j);
  }
  if (!far) for (let k = 0; k < 2; k++, base += 6) for (const [x, y, z] of [[0, 2, 4], [0, 4, 3], [0, 3, 5], [0, 5, 2], [1, 4, 2], [1, 3, 4], [1, 5, 3], [1, 2, 5]]) out.push(base + x, base + y, base + z);
  return out;
}

const f = (v) => v.toFixed(4);
// dir holds the heading in XZ, slope and body type. Keep wheel phase
// with the colour so it survives compaction into any instance slot.
const PARKED = 'struct Parked { at: vec3f, paint: u32, dir: vec4f }';
const CODE = (stride) => /* wgsl */`
diagnostic(off, derivative_uniformity);
${WGSL_TEXTURED}
struct Point { place: vec4f, normal: vec4f }
${PARKED}
@group(1) @binding(0) var<storage, read> points: array<Point>;
@group(1) @binding(1) var<storage, read> parked: array<Parked>;
struct Type { size: vec4f, glass: vec4f, doors: vec4f, more: vec4f }     // more: axles, belt at the nose and the tail
const TYPES = array<Type, ${TYPES.length}>(
${TYPES.map((C) => `  Type(vec4f(${[C.L, C.W, outline(C.top)(0), outline(C.top)(C.L)].map(f)}), vec4f(${[C.cowl, C.roof, C.end, C.deck].map(f)}), vec4f(${[...C.doors, C.glazed].map(f)}), vec4f(${[...C.axles, ...C.belt].map(f)}))`).join(',\n')});
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) world: vec3f,
  @location(1) normal: vec3f,
  @location(2) place: vec3f,                     // from the nose, up, to the left (m)
  @location(3) round: f32,
  @location(4) prev: vec3f,
  @location(5) @interpolate(flat) look: vec4u,   // type, part, colour, a number of its own
}
fn stand(q: Parked, p: vec3f) -> vec3f {
  return q.at + vec3f(q.dir.x, 0.0, q.dir.y) * p.x + vec3f(q.dir.y, 0.0, -q.dir.x) * p.z + vec3f(0.0, p.y + q.dir.z * p.x, 0.0);
}
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> VOut {
  var o: VOut;
  let q = parked[k]; let kind = u32(q.dir.w); let v = points[kind * ${stride}u + i];
  o.world = stand(q, v.place.xyz);
  let n = v.normal.xyz - vec3f(q.dir.z * v.normal.y, 0.0, 0.0);     // (stand() leans the car along the slope)
  o.normal = vec3f(q.dir.x * n.x + q.dir.y * n.z, n.y, q.dir.y * n.x - q.dir.x * n.z);
  o.place = vec3f(TYPES[kind].size.x * 0.5 - v.place.x, v.place.yz); o.round = v.normal.w;
  o.pos = worldClip(o.world);
  o.prev = lastClip(o.world);
  o.look = vec4u(kind, u32(v.place.w), q.paint, q.paint >> 24u);
  return o;
}
@vertex fn vs_shadow(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> @builtin(position) vec4f {
  let q = parked[k];
  return view.viewProj * vec4f(stand(q, points[u32(q.dir.w) * ${stride}u + i].place.xyz), 1.0);
}
// how much of the pixel lies where d > 0
fn within(d: f32) -> f32 { return sat(0.5 + d / max(fwidth(d), 1e-5)); }
// (both edges on their own: a band narrower than the pixel covers just its share of it, so a far seam fades out)
fn band(x: f32, a: f32, b: f32) -> f32 { return max(within(x - a) + within(b - x) - 1.0, 0.0); }

@fragment fn fs(in: VOut) -> GOut {
  let T = TYPES[in.look.x]; let x = in.place.x; let y = in.place.y; let l = abs(in.place.z); let L = T.size.x; let half = T.size.y * 0.5;
  let v = in.round; let part = in.look.y;
  var s = surfaceDefault();
  s.N = normalize(in.normal);
  if (part == 2u) {
    // a tyre, its rim set in it: five spokes with the dark of the brake between them
    let c = vec2f(x - select(T.more.x, T.more.y, x > L * 0.5), y - ${f(WHEEL)}); let r = v;
    let spoke = cos(5.0 * atan2(c.y, c.x) + f32(in.look.w));
    let rim = within(0.225 - r); let open = within(-0.15 - spoke) * band(r, 0.06, 0.2);
    s.albedo = mix(vec3f(0.018), mix(vec3f(0.42, 0.43, 0.44), vec3f(0.012), open), rim);
    s.roughness = mix(0.85, 0.32, rim); s.metallic = 0.7 * rim * (1.0 - open);
    s.ao = mix(0.55, 1.0, smoothstep(0.05, 0.6, y));
    return packG(wetten(s, in.world, true), pixelVelocity(in.pos, in.prev));
  }
  var paint = unpack4x8unorm(in.look.z).rgb; paint *= paint;
  var glass = 0.0; var black = 0.0; var lamp = vec4f(0.0); var plate = 0.0;
  if (part == 0u) {
    let up = sat((v - 4.0) * 0.5);                // 0 at the shoulder, 1 at the roof's edge
    let front = mix(T.glass.x + 0.3, T.glass.y + 0.1, up); let back = mix(T.doors.w + 0.12, T.doors.w - 0.16, up);
    let side = band(v, 4.12, 5.82) * band(x, front, back);
    let pillar = max(band(x, T.doors.y - 0.05, T.doors.y + 0.05), band(x, T.doors.z - 0.035, T.doors.z + 0.035));
    let ends = within(v - 6.35) * max(band(x, T.glass.x + 0.03, T.glass.y - 0.03), band(x, T.glass.z + 0.07, T.glass.w - 0.05));
    glass = max(side * (1.0 - pillar), ends); black = side * pillar;
    // the seams of the doors, the bonnet and the boot, 5 mm wide and fading once they are far below a pixel
    let seam = max(max(band(x, T.doors.x - 0.003, T.doors.x + 0.003), band(x, T.doors.y - 0.003, T.doors.y + 0.003)), band(x, T.doors.z - 0.003, T.doors.z + 0.003)) * band(v, 1.1, 4.1);
    let lid = band(v, 4.72, 4.86) * band(x, 0.3, T.glass.x);
    black = max(black, 0.8 * max(seam, lid));
    // sills and the lips of the wheel arches in black plastic, the arch itself open round the tyre
    black = max(black, within(1.05 - v));
    for (var k = 0; k < 2; k++) {
      let r = length(vec2f(x - T.more[k], y - ${f(WHEEL)}));
      black = max(black, within(0.372 - r) * within(3.9 - v));
    }
    // the handles
    let hy = y - (mix(T.more.z, T.more.w, x / L) - 0.11);
    black = max(black, 0.55 * band(hy, -0.012, 0.012) * max(band(x, T.doors.y - 0.24, T.doors.y - 0.07), band(x, T.doors.z - 0.24, T.doors.z - 0.07)) * within(4.0 - v));
  }
  let nose = T.size.z; let tail = T.size.w;
  // the lamps, round the corners of the nose and the tail
  let head = band(y, nose - 0.13 - 0.05 * sat(x * 2.0), nose - 0.015 + 0.16 * x) * within(0.42 - x) * within(l - 0.5 * half);
  let rear = band(y, tail - 0.17, tail - 0.02) * within(x - (L - 0.24)) * within(l - 0.42 * half);
  lamp = vec4f(mix(vec3f(0.34, 0.35, 0.36), vec3f(0.42, 0.012, 0.01), step(L * 0.5, x)), max(head, rear));
  if (part == 1u) {
    let ahead = x < L * 0.5;
    if (ahead) { black = max(black, max(band(y, 0.27, nose - 0.16) * within(0.5 * half - l), band(y, 0.24, 0.36) * within(0.62 * half - l))); }
    else { black = max(black, within(0.4 - y)); }
    plate = band(l, -1.0, 0.26) * band(y - select(0.6, 0.42, ahead), -0.055, 0.055);
  }
  if (part == 3u) { black = 0.35; }
  s.albedo = paint; s.roughness = 0.34; s.model = ${MODEL.CLEARCOAT}.0; s.param = 1.0;
  s.albedo = mix(s.albedo, vec3f(0.012), black); s.roughness = mix(s.roughness, 0.5, black); s.param = 1.0 - 0.75 * black;
  s.albedo = mix(s.albedo, vec3f(0.62, 0.62, 0.58), plate);
  s.albedo = mix(s.albedo, lamp.rgb, lamp.a); s.roughness = mix(s.roughness, 0.18, lamp.a); s.param = mix(s.param, 1.0, lamp.a);
  s.albedo = mix(s.albedo, vec3f(0.006, 0.0075, 0.008), glass); s.roughness = mix(s.roughness, 0.05, glass); s.param = mix(s.param, 1.0, glass);
  s.ao = mix(0.5, 1.0, smoothstep(0.1, 0.62, y));
  return packG(wetten(s, in.world, true), pixelVelocity(in.pos, in.prev));
}`;

const NEAR = 75, FAR = 900, TILE = 60;

// Test the cars against this frame's circuit, racing cars and vegetation.
// Each lot keeps the same distance limits in the primary and reflected views.
const CULL = /* wgsl */`
${WGSL_VIEW}
${WGSL_FARTHEST}
${PARKED}
struct Lot { lo: vec3f, first: u32, hi: vec3f, count: u32 }
${bindings({
  view: uniform('View'), pyramid: tex2d, lots: read('array<Lot>'), parked: read('array<Parked>'),
  args: readWrite('array<atomic<u32>>'), closeCars: readWrite('array<Parked>'),
  farCars: readWrite('array<Parked>'),
})}
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let b = lots[group.x];
  let d = view.camPos.xyz - clamp(view.camPos.xyz, b.lo, b.hi);
  if (dot(d,d) > ${FAR * FAR}.0) { return; }
  let m = view.viewProj;
  let wide = 2.8 * sqrt(m[0]*m[0] + m[2]*m[2]);
  for (var j = lane; j < b.count; j += 64u) {
    let car = parked[b.first + j];
    let p = (car.at - view.camPos.xyz) - view.eyeLo.xyz;
    let c = projectLocal(m, p + vec3f(0, 1, 0));
    let e = wide + abs(m[1]) * (1.2 + 2.8 * abs(car.dir.z));
    if (coveredByDepth(pyramid, c, e)) { continue; }
    if (dot(d,d) < ${NEAR * NEAR}.0) { closeCars[atomicAdd(&args[1], 1u)] = car; }
    else { farCars[atomicAdd(&args[6], 1u)] = car; }
  }
}`;

class ParkedCars {
  // places: [{ x, y, z, tx, tz, slope, type (0 .. 1), colour: [r, g, b] }]
  constructor(places) {
    this.places = places; this.rainCaster = true;
    const tiles = new Map();
    for (const p of places) {
      const key = `${Math.floor(p.x / TILE)},${Math.floor(p.z / TILE)}`;
      if (!tiles.has(key)) tiles.set(key, []);
      tiles.get(key).push(p);
    }
    this.tiles = []; this.data = new Float32Array(Math.max(8, places.length * 8));
    const words = new Uint32Array(this.data.buffer);
    let k = 0;
    for (const list of tiles.values()) {
      const t = { first: k, count: list.length, min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity] };
      for (const p of list) {
        const o = k++ * 8;
        this.data.set([p.x, p.y, p.z, 0, p.tx, p.tz, p.slope, TYPE_OF(p.type)], o);
        words[o + 3] = p.colour.reduce((c, v, i) => c | Math.round(Math.sqrt(sat(v)) * 255) << (8 * i), ((k - 1) % 7) << 24) >>> 0;
        [p.x, p.y, p.z].forEach((v, i) => { t.min[i] = Math.min(t.min[i], v - (i === 1 ? 0.6 : 2.7)); t.max[i] = Math.max(t.max[i], v + 2.7); });
      }
      this.tiles.push(t);
    }
  }

  async init(depth, view) {
    if (!this.tiles.length) return;
    const S = GPUBufferUsage, shapes = TYPES.map(shape), near = faces(0), far = faces(1), tiny = faces(2);
    this.far = [far.length, near.length];
    this.tiny = [tiny.length, near.length + far.length];
    this.index = buffer('parked-index', Uint16Array.from([...near, ...far, ...tiny]), S.INDEX);
    this.points = buffer('parked-points', Float32Array.from(shapes.flat()), S.STORAGE);
    this.parked = buffer('parked-cars', this.data, S.STORAGE);
    const entry = (binding) => ({ binding, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } });
    this.layout = bindLayout({ label: 'parked', entries: [entry(0), entry(1)] });
    this.group = layoutGroup(this.layout, [this.points, this.parked], 'parked');
    const module = shader('parked', CODE(shapes[0].length / 8)), layout = pipelineLayout(frameBindGroupLayout(), this.layout);
    const lots = new Float32Array(8 * this.tiles.length), u = new Uint32Array(lots.buffer);
    this.tiles.forEach((t, i) => {
      lots.set(t.min, 8 * i); u[8 * i + 3] = t.first;
      lots.set(t.max, 8 * i + 4); u[8 * i + 7] = t.count;
    });
    this.args = new Uint32Array([near.length, 0, 0, 0, 0, far.length, 0, near.length, 0, 0]);
    this.draws = buffer('parked-draws', this.args.byteLength, S.INDIRECT | S.COPY_DST | S.STORAGE);
    const visible = [0, 1].map(() => buffer('parked-visible', this.data.byteLength, S.STORAGE));
    this.groups = visible.map(b => layoutGroup(this.layout, [this.points, b], 'parked-visible'));
    [this.pipeG, this.pipeS, this.pipeCull] = await Promise.all([
      gbufferPipeline('parked-gbuffer', layout, module, { buffers: [], fs: 'fs' }),
      shadowPipelines('parked-shadow', layout, { module, entryPoint: 'vs_shadow' }),
      computePassPipeline('parked-cull', CULL, 'main'),
    ]);
    this.cullGroup = bindGroup(this.pipeCull, 0, [view.ubo, depth, buffer('parking-lots', lots, S.STORAGE), this.parked, this.draws, ...visible]);
  }

  cullGround(pass) {
    if (!this.tiles.length) return;
    gpu.device.queue.writeBuffer(this.draws, 0, this.args);
    pass.setPipeline(this.pipeCull); pass.setBindGroup(0, this.cullGroup);
    pass.dispatchWorkgroups(this.tiles.length);
  }

  drawLamp(pass, view) { this.draw(pass, 'lamp', 0, view); }

  draw(pass, kind, viewIndex, view) {
    if (!this.tiles.length) return;
    if (kind === 'tufts') {
      pass.setPipeline(this.pipeG); pass.setIndexBuffer(this.index, 'uint16');
      for (let i = 0; i < 2; i++) { pass.setBindGroup(1, this.groups[i]); pass.drawIndexedIndirect(this.draws, i * 20); }
      return;
    }
    if (kind !== 'shadow' && kind !== 'lamp' && !(kind === 'gbuffer' && view.isMirror)) return;
    const shadow = kind === 'shadow' || kind === 'lamp', P = view.pos;
    let bound = false;
    // (a cascade whose texels are half a metre wide has nothing to show of a car)
    if (shadow && view.sphere && 2 * view.sphere[3] / view.width > 0.5) return;
    // Skip distant lots once even a two-metre car is less than a pixel wide.
    const focal = shadow ? 0 : view.height * Math.abs(view.proj[5]) * 0.5;
    const reach = Math.min(FAR, focal * 2);
    for (const t of this.tiles) {
      if (!aabbInFrustum(view.planes, view.planeCount, t.min[0], t.min[1], t.min[2], t.max[0], t.max[1], t.max[2])) continue;
      let range = this.far;
      if (!shadow) {
        const dx = Math.max(t.min[0] - P[0], 0, P[0] - t.max[0]), dz = Math.max(t.min[2] - P[2], 0, P[2] - t.max[2]);
        const d2 = dx * dx + dz * dz;
        if (d2 > reach * reach) continue;
        if (d2 > 0.25 * focal * focal) range = this.tiny;
      }
      if (!bound) { bound = true; pass.setPipeline(shadow ? this.pipeS[kind] : this.pipeG); pass.setBindGroup(1, this.group); pass.setIndexBuffer(this.index, 'uint16'); }
      pass.drawIndexed(range[0], t.count, range[1], 0, t.first);
    }
  }
}
// what people drive to a race: two hatchbacks in ten, a saloon, an estate, three SUVs, a coupe or two and a van
const TYPE_OF = (r) => [0, 0, 1, 1, 2, 3, 3, 3, 4, 5][Math.min(9, Math.floor(r * 10))];

export { ParkedCars, TYPES, shape, faces };
