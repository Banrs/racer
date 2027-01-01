import { ZONE } from '../world/carslot.js';
import { v3add, v3sub, v3cross, m3vec, m3fromAxisAngle } from '../world/people/rigmath.js';

// Collision and distant-light fallback only. The followed car's beams always use triangle depth.
// In car-local space, with the origin on the road, a low hull with rounded ends supports a
// narrower canopy. Return the squared distance in unit radii and the closest parameter on
// p + t*v, 0 <= t <= end. A point query uses end = 0.
const WGSL_CAR_PROFILE = /* wgsl */`
fn closestOnRay(p: vec3f, v: vec3f, end: f32) -> vec2f {
  let t = clamp(-dot(p, v) / max(dot(v, v), 1e-12), 0.0, end);
  let d = p + t * v;
  return vec2f(dot(d, d), t);
}
fn carProfile(p: vec3f, v: vec3f, end: f32, size: vec3f) -> vec2f {
  // size = half width, height and half length. Stretch a capsule along the axle line.
  let r = size * vec3f(1.0, 0.315, 0.40);
  let q = (p - vec3f(0.0, size.y * 0.34, 0.0)) / r;
  let d = v / r;
  let side = closestOnRay(vec3f(q.xy, 0.0), vec3f(d.xy, 0.0), end);
  let z = q.z + side.y * d.z;
  var hull = side;
  if (abs(z) > 1.5) {
    hull = closestOnRay(q - vec3f(0.0, 0.0, 1.5 * sign(z)), d, end);
  }
  let top = size * vec3f(0.57, 0.49, 0.54);
  let canopy = closestOnRay((p - vec3f(0.0, 0.51 * size.y, 0.0)) / top, v / top, end);
  return select(hull, canopy, canopy.x < hull.x);
}`;

// A point on the ground only needs a few cars, even on a full grid. Project
// the four influence regions onto X and Z once per frame, then intersect two
// columns in the lighting pass. Shared by the main view and both mirrors.
const MAX_CAR_OCC = 20, BINS = 128, BIN_M = 8, SUN_REACH = 60;
const PIVOT_OFFSET = 12 + MAX_CAR_OCC * 16, MASK_OFFSET = PIVOT_OFFSET + 4;
// A separate uniform table keeps the dynamic and static sectors independent.
// Static IDs outside this prefix use the full proximity mask.
const STATIC_LAMPS = 256;
const SECTOR_OFFSET = MASK_OFFSET + BINS * 2 * 4, SECTORS = 64, LOCAL_LAMPS = 32;
function occluderData() {
  const data = new Float32Array(SECTOR_OFFSET + LOCAL_LAMPS * SECTORS);
  data.controls = data.subarray(PIVOT_OFFSET, MASK_OFFSET);
  data.masks = new Uint32Array(data.buffer, MASK_OFFSET * 4, BINS * 2 * 4);
  data.sectors = new Uint32Array(data.buffer, SECTOR_OFFSET * 4);
  data.bounds = new Float32Array(MAX_CAR_OCC);                        // radius of the sphere round each car
  data.casters = new Float32Array(MAX_CAR_OCC);                       // what goes with its z axis (WGSL_CAR_U)
  data.places = [];                                                   // which of all the cars each one is (ssr.js)
  return data;
}
// Dashboard LCDs stay fixed. A wheel-mounted panel follows the same pivot
// and angle as the mesh, including any offset from the steering column.
const pos = [0, 0, 0], normal = [0, 0, 0], rot = new Float64Array(9);
function instrumentPose(out, model, b, o) {
  const panel = model.anchors?.wheelDisplay;
  if (!panel) return;
  if (out.screen !== panel) {
    const art = model.articulations?.find(a => a.channel === 'steer');
    out.screen = panel;
    out.pivot = art?.pivot || panel.centre;
    out.mount = art && model.body.parts[model.body.zones.indexOf(ZONE.DISPLAY)] === art.part ? art : null;
  }
  const p = out.pivot, a = out.mount;
  v3cross(normal, panel.right, panel.up);
  const area = Math.hypot(normal[0], normal[1], normal[2]);
  if (area < 1e-6) return;
  let centre = panel.centre;
  if (a) {
    const angle = a.angle[0] + (a.angle[1] - a.angle[0]) * b[o + 36];
    m3fromAxisAngle(rot, a.axis[0], a.axis[1], a.axis[2], angle);
    centre = v3add(pos, p, m3vec(pos, rot, v3sub(pos, centre, p)));
    m3vec(normal, rot, normal);
  }
  for (let j = 0; j < 3; j++) {
    const r = o + 4 * j, x = b[r], y = b[r + 1], z = b[r + 2];
    out.controls[j] = x * p[0] + y * p[1] + z * p[2] + b[r + 3];
    out[4 + j] = x * centre[0] + y * centre[1] + z * centre[2] + b[r + 3];
    out[8 + j] = (x * normal[0] + y * normal[1] + z * normal[2]) / area;
  }
  out[7] = 4 * area;
  // Default fill 0..1 (-1 flashes). Ferrari's amber strip uses 2..3 and all red at 4.
  const fill = b[o + 29];
  out[11] = model.id === 'ferrari_296gt3' || model.id === 'ferrari_499p' ? (fill < 0 ? 4 : 2 + fill) : fill;
}
function bin(d) { return Math.max(0, Math.min(BINS - 1, Math.floor(d / BIN_M + BINS / 2))); }
function span(masks, base, bit, lo, hi) {
  // Clamp to the outer columns, which also cover points beyond the grid.
  const end = base + 4 * bin(hi + 0.0625);
  for (let j = base + 4 * bin(lo - 0.0625); j <= end; j += 4) masks[j] |= bit;
}
function indexOccluders(data, centre, sun) {
  const m = data.masks;
  m.fill(0);
  data[1] = centre[0]; data[2] = centre[2];
  for (let i = 0; i < data[0]; i++) {
    const k = 12 + 16 * i, bit = 1 << i;
    const h = data[k + 7] * 0.5;
    data.bounds[i] = Math.hypot(data[k + 3], h, data[k + 11]) + 0.3;
    // The segment test allows one radius both along and across the ray at either end.
    const r = data.bounds[i] * Math.SQRT2;
    for (let axis = 0; axis < 2; axis++) {
      const a = axis * 2, base = axis * BINS * 4, d = data[k + a] - data[1 + axis];
      span(m, base, bit, d - 7, d + 7);
      span(m, base + 1, bit, d - 22, d + 22);
      span(m, base + 2, bit, d - 55, d + 55);
      const p = d + h * data[k + 8 + a], q = p - SUN_REACH * sun[a];
      span(m, base + 3, bit, Math.min(p, q) - r, Math.max(p, q) + r);
    }
  }
}
// A lamp sees a car over a short arc. Use the two horizontal tangents to
// its bounding sphere, with the same folded diamond coordinates as WGSL.
// Each receiver then intersects one sector with its own proximity mask.
function sector(x, z) {
  const t = x / (Math.abs(x) + Math.abs(z));
  return Math.floor((z >= 0 ? 1 + t : 3 - t) * (SECTORS / 4));
}
function indexLampShadows(cars, lights) {
  if (!lights || !cars[0] || lights[4] <= lights[7]) return SECTOR_OFFSET;
  const masks = cars.sectors, end = lights[4] * SECTORS;
  indexSectors(cars, lights, masks, 8, lights[7], lights[4]);
  return SECTOR_OFFSET + end;
}
function staticSectors() { return new Uint32Array(STATIC_LAMPS * SECTORS); }
function indexStaticShadows(cars, lamps, count, masks) {
  if (!lamps || !cars[0]) return 0;
  const n = Math.min(STATIC_LAMPS, count);
  indexSectors(cars, lamps, masks, 0, 0, n);
  return n * SECTORS;
}
function indexSectors(cars, lights, masks, offset, first, count) {
  masks.fill(0, 0, count * SECTORS);
  for (let j = first; j < count; j++) {
    const l = offset + j * 16, base = j * SECTORS;
    for (let i = 0; i < cars[0]; i++) {
      const k = 12 + i * 16, h = cars[k + 7] * 0.5, bit = 1 << i;
      const x = cars[k] + h * cars[k + 8] - lights[l];
      const y = cars[k + 1] + h * cars[k + 9] - lights[l + 1];
      const z = cars[k + 2] + h * cars[k + 10] - lights[l + 2];
      const d2 = x * x + z * z, r = cars.bounds[i] + 0.05;
      if (d2 + y * y > (Math.abs(lights[l + 3]) + Math.SQRT2 * r) ** 2) continue;
      let lo = 0, hi = SECTORS - 1;
      // A ray may extend one radius past the lamp. Keep the whole circle
      // within sqrt(2) radii, except the emitting car (also skipped in WGSL).
      if (d2 <= 2 * r * r) {
        if (Math.abs(x * cars[k + 4] + y * cars[k + 5] + z * cars[k + 6]) < cars[k + 3] + 0.25 &&
            Math.abs(x * cars[k + 8] + y * cars[k + 9] + z * cars[k + 10]) < h + 0.25 &&
            Math.abs(x * cars[k + 12] + y * cars[k + 13] + z * cars[k + 14]) < cars[k + 11] + 0.25) continue;
      } else {
        const t = Math.sqrt(d2 - r * r);
        lo = sector(x * t - z * r, z * t + x * r);
        hi = sector(x * t + z * r, z * t - x * r);
        if (hi < lo) hi += SECTORS;
      }
      for (let a = lo; a <= hi; a++) masks[base + (a & (SECTORS - 1))] |= bit;
    }
  }
}
// Per car: origin on the road and half width, x axis and height, y axis and half length, z axis and its model with an eighth
// of the metres it moves in a frame (carModel, carTravel).
const WGSL_CAR_U = /* wgsl */`
// Renderer._carOccluders packs four 16-byte rows per car, origin at ground level.
struct CarOccluder {
  origin: vec3f, hx: f32,
  right: vec3f, height: f32,
  up: vec3f, hz: f32,
  back: vec3f, motion: f32,
}
struct CarU {
  head: vec4f, panel: vec4f, panelNormal: vec4f, cars: array<CarOccluder, ${MAX_CAR_OCC}>,
  controls: vec4f, slices: array<vec4u, ${2 * BINS}>,
  shadows: array<vec4u, ${LOCAL_LAMPS * SECTORS / 4}>,
}
fn occludersAt(p: vec3f) -> vec4u {
  let xz = (p.xz - carU.head.yz) * ${1 / BIN_M} + ${BINS / 2}.0;
  let b = vec2u(clamp(xz, vec2f(0.0), vec2f(${BINS - 1}.0)));
  return carU.slices[b.x] & carU.slices[${BINS}u + b.y];
}
fn carAxes(c: CarOccluder) -> mat3x3f { return mat3x3f(c.right, c.up, c.back); }
fn carHalfSize(c: CarOccluder) -> vec3f { return vec3f(c.hx, 0.5 * c.height, c.hz); }
fn carModel(c: CarOccluder) -> u32 { return u32(c.motion); }
fn carTravel(c: CarOccluder) -> f32 { return fract(c.motion) * 8.0; }
// The near list is packed in instance order. A car can be absent if
// it lies beyond the shadow range. The instance mask fits in head.w.
fn carSlot(instance: i32) -> i32 {
  if (instance < 0) { return -1; }
  let bit = 1u << u32(instance);
  let present = u32(carU.head.w);
  return select(-1, i32(countOneBits(present & (bit - 1u))), (present & bit) != 0u);
}`;
const WGSL_CAR_INDEX = /* wgsl */`
${WGSL_CAR_U}
@group(0) @binding(40) var<uniform> fixedShadows: array<vec4u, ${STATIC_LAMPS * SECTORS / 4}>;
fn shadowSector(delta: vec2f) -> u32 {
  let q = delta.x / max(abs(delta.x) + abs(delta.y), 1e-9);
  return u32(select(3.0 - q, 1.0 + q, delta.y >= 0.0) * ${SECTORS / 4}.0) & ${SECTORS - 1}u;
}
fn fixedCasters(lamp: u32, delta: vec2f) -> u32 {
  if (lamp >= ${STATIC_LAMPS}u) { return 0xffffffffu; }
  let a = shadowSector(delta);
  return fixedShadows[lamp * ${SECTORS / 4}u + (a >> 2u)][a & 3u];
}
fn shadowCasters(lamp: i32, delta: vec2f) -> u32 {
  let a = shadowSector(delta);
  return carU.shadows[u32(lamp) * ${SECTORS / 4}u + (a >> 2u)][a & 3u];
}`;

export { WGSL_CAR_PROFILE, WGSL_CAR_U, WGSL_CAR_INDEX, MAX_CAR_OCC, SUN_REACH, occluderData, instrumentPose, indexOccluders, indexLampShadows, staticSectors, indexStaticShadows };
