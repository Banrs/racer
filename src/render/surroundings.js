// What stands around each car, as its metallic paint mirrors it.
//
// Silver paint has two layers. The lacquer mirrors sharply and has a ray of its own at every pixel (ssr.js lacquer). The
// aluminium flakes under it scatter some twenty degrees wide, and what they mirror is a property of the place the car is
// at, not of the panel: so it is gathered once for the whole car. A sheaf of rays leaves the middle of the car
// in every direction (each frame for the nearest cars, in turn for the others: plan), passes through the car itself and brings back the light of the sky, the road, the stands and the
// other cars (ssr.js around). This pass blurs them to the lobe of the paint, for every direction the paint can face, and
// to the light a matt surface facing that way would receive. The lighting pass looks both up by direction alone:
// whatever the shape of the panel, its reflection is as smooth as the panel is. (Before, the lobe was put together from
// the mirror rays of the pixels near by, so the gills and edges of the car were printed on the paint beside them.)
// What the car hides from its own panels is known from its traced diffuse light (gi.js): that light over what would
// arrive with the car taken away.
//
// The map of one car is an octahedral square of SIDE texels and a border of one, twice over: the lobe, then the matt light.
import { gpu, unscoped, texture, storageBuffer, uniformBuffer, bindGroup, computePassPipeline } from '../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON } from './common.js';
import { MAX_CAR_OCC } from './carProfile.js';

// ROUGH: the roughness of the flakes (cars.js, factory metal). EYE: the height the rays leave from, over the road (m).
const RAYS = 1024, SIDE = 24, TILE = SIDE + 2, ROUGH = 0.42, EYE = 0.55;
// SETTLE (s): the light of the last frames that a map holds on to. At 80 m/s posts and the edges of shadows pass from ray to
// ray, a metre and more a frame, and the whole side of a car winked with each. JUMP (m): farther in a frame is a new place.
const SETTLE = 0.06, JUMP = 12;
// A full grid is too many rays for every frame: the nearest cars take theirs each time, the others in turn.
const NEAR = 2, ROWS = 5;

// The rays' directions: a spherical Fibonacci lattice, every ray speaking for the same solid angle. They stand still in
// the world, so a car at rest has no noise at all in its paint.
function rayTable() {
  const out = new Float32Array(RAYS * 4), turn = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < RAYS; i++) {
    const y = 1 - (2 * i + 1) / RAYS, r = Math.sqrt(1 - y * y), a = i * turn;
    out.set([r * Math.cos(a), y, r * Math.sin(a), 0], i * 4);
  }
  return out;
}

const FILTER_CS = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> rayTable: array<vec4f, ${RAYS}>;
@group(0) @binding(2) var rays: texture_2d<f32>;             // one row a car traced this frame, pre-exposed
@group(0) @binding(3) var<storage, read_write> around: array<vec4f>;
@group(0) @binding(4) var<uniform> rows: array<vec4f, ${MAX_CAR_OCC}>;       // of each row: x = 1 to start again, y = its slot, z = frames since its last
@compute @workgroup_size(${TILE / 2}, ${TILE / 2}) fn gather(@builtin(global_invocation_id) id: vec3u) {
  // (the border continues the square across its edge, where the octahedron folds)
  var e = (vec2f(id.xy) - 0.5) * ${2 / SIDE} - 1.0;
  if (abs(e.x) > 1.0) { e = vec2f(sign(e.x) * 2.0 - e.x, -e.y); }
  if (abs(e.y) > 1.0) { e = vec2f(-e.x, sign(e.y) * 2.0 - e.y); }
  let d = octDecode(e);
  let a2 = ${(ROUGH ** 4).toFixed(6)};
  var lobe = vec3f(0.0); var matt = vec3f(0.0); var wl = 0.0; var wm = 0.0;
  for (var i = 0; i < ${RAYS}; i++) {
    let c = dot(d, rayTable[i].xyz);
    if (c <= 0.0) { continue; }
    // GGX about the half vector of the two directions, seen face on (Karis, "Real Shading in Unreal Engine 4", 2013)
    let k = 0.5 * (1.0 + c) * (a2 - 1.0) + 1.0;
    let w = c * a2 / (k * k);
    let light = textureLoad(rays, vec2i(i, i32(id.z)), 0).rgb;
    lobe += light * w; wl += w;
    matt += light * c; wm += c;
  }
  let row = rows[id.z];
  let at = (u32(row.y) * 2u * ${TILE}u + id.y) * ${TILE}u + id.x;
  let back = 1.0 / max(view.preExp.x, 1e-12);
  let k = max(row.x, min(1.0 - exp(-row.z * view.camFwd.w * ${(1 / SETTLE).toFixed(3)}), 0.6));
  around[at] = mix(around[at], vec4f(lobe * (back / max(wl, 1e-9)), 1.0), k);
  around[at + ${TILE * TILE}u] = mix(around[at + ${TILE * TILE}u], vec4f(matt * (back / max(wm, 1e-9)), 1.0), k);
}`;

// The lookups, for the lighting pass, which declares around. slot: the car's place in CarU (carProfile.js).
const WGSL_SURROUNDINGS = /* wgsl */`
fn aroundSpot(d: vec3f) -> vec2f { return (octEncode(d) * 0.5 + 0.5) * ${SIDE}.0 + 1.0; }
// The light the flakes gather about direction d (a: 1 where the map is traced). A quadratic spline over nine texels:
// straight lines between them would show as creases on a smooth panel.
fn aroundLobe(slot: u32, d: vec3f) -> vec4f {
  let g = aroundSpot(d);
  let c = clamp(vec2i(floor(g)), vec2i(1), vec2i(${SIDE}));
  let f = g - vec2f(c) - 0.5;
  let w0 = 0.5 * (0.5 - f) * (0.5 - f); let w2 = 0.5 * (0.5 + f) * (0.5 + f); let w1 = 1.0 - w0 - w2;
  let base = i32(slot) * ${2 * TILE * TILE} + (c.y - 1) * ${TILE} + c.x - 1;
  var sum = vec4f(0.0);
  for (var j = 0; j < 3; j++) {
    let row = base + j * ${TILE};
    sum += (around[row] * w0.x + around[row + 1] * w1.x + around[row + 2] * w2.x) * select(select(w2.y, w1.y, j == 1), w0.y, j == 0);
  }
  return sum;
}
// The irradiance / pi of a surface with normal n if the car itself hid nothing from it.
fn aroundLight(slot: u32, n: vec3f) -> vec3f {
  let g = aroundSpot(n) - 0.5;
  let c = clamp(vec2i(floor(g)), vec2i(0), vec2i(${SIDE}));
  let f = g - vec2f(c);
  let at = i32(slot) * ${2 * TILE * TILE} + ${TILE * TILE} + c.y * ${TILE} + c.x;
  return mix(mix(around[at].rgb, around[at + 1].rgb, f.x), mix(around[at + ${TILE}].rgb, around[at + ${TILE + 1}].rgb, f.x), f.y);
}
// Where a ray from p (height h over the road the car stands on, whose normal is up) is to be looked up. The rays left
// from one point of the car, and the road is near: a ray that dips is taken to the road first, then seen from there.
fn aroundFrom(p: vec3f, d: vec3f, origin: vec3f, up: vec3f) -> vec3f {
  let dip = -dot(d, up);
  if (dip <= 1e-3) { return d; }
  return normalize(p + d * (max(dot(p - origin, up), 0.02) / dip) - origin - up * ${EYE});
}`;

class Surroundings {
  async init() {
    this.table = uniformBuffer('car-ray-table', rayTable());
    this.row = uniformBuffer('car-surroundings-rows', MAX_CAR_OCC * 16);
    this._row = new Float32Array(MAX_CAR_OCC * 4);
    this._last = Array.from({ length: MAX_CAR_OCC }, () => ({ car: -1, at: [0, 0, 0], frames: 0 }));      // whose map each slot holds, where that car was, and since when
    this.buffer = storageBuffer('car-surroundings', MAX_CAR_OCC * 2 * TILE * TILE * 16);
    this.pipeline = await computePassPipeline('car-surroundings', FILTER_CS, 'gather');
  }
  // (the rays' texture waits for the first quality that traces)
  bind(viewUbo) {
    this.raysView ??= unscoped(() => texture('car-surrounding-rays', 'rgba16float', RAYS, MAX_CAR_OCC, { usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING })).createView();
    this.group = bindGroup(this.pipeline, 0, [viewUbo, this.table, this.raysView, this.buffer, this.row], 'car-surroundings');
  }
  // Whose maps are traced this frame, one row of rays each: every car that is new to its slot of the lighting pass's list,
  // the NEAR cars nearest the eye, and of the others those that have waited longest, ROWS in all. places[k]: the car in
  // slot k; bodies: the cars' instance data (cars.js); reset: all start again. Returns the cars, row by row.
  plan(places, bodies, stride, eye, reset) {
    const due = places.map((car, slot) => {
      const o = car * stride, at = [bodies[o + 3], bodies[o + 7], bodies[o + 11]], last = this._last[slot];
      const fresh = reset || car !== last.car || Math.hypot(...at.map((v, i) => v - last.at[i])) > JUMP;
      last.car = car; last.at = at; last.frames++;
      return { car, slot, fresh, far: Math.hypot(...at.map((v, i) => v - eye[i])) };
    });
    for (let k = places.length; k < MAX_CAR_OCC; k++) this._last[k].car = -1;
    const fresh = due.filter((d) => d.fresh), known = due.filter((d) => !d.fresh).sort((p, q) => p.far - q.far);
    const rest = known.slice(NEAR).sort((p, q) => this._last[q.slot].frames - this._last[p.slot].frames);
    const rows = [...fresh, ...known.slice(0, NEAR), ...rest.slice(0, Math.max(0, ROWS - NEAR - fresh.length))];
    rows.forEach(({ slot, fresh: f }, r) => {
      this._row.set([f ? 1 : 0, slot, this._last[slot].frames, 0], r * 4);
      this._last[slot].frames = 0;
    });
    gpu.device.queue.writeBuffer(this.row, 0, this._row);
    return rows.map((d) => d.car);
  }
  // After the rays, in the same pass.
  filter(pass, cars) {
    pass.setPipeline(this.pipeline); pass.setBindGroup(0, this.group);
    pass.dispatchWorkgroups(2, 2, cars);
  }
  clear(enc) {
    enc.clearBuffer(this.buffer);
    for (const last of this._last) last.car = -1;
  }
}

export { Surroundings, WGSL_SURROUNDINGS, rayTable, RAYS, EYE };
