// Moving projectors. A depth layer per physical lamp serves the opaque lighting pass, the air
// and a local first bounce. The depth pass uses the scene meshes, independent of the player's view.
import { bindings, tex2d, depth2d, uniform } from './bindings.js';
import { shader, renderPipeline, bindGroup, texture, storageBuffer, computePassPipeline, entryBindGroup } from '../gpu/device.js';
import { m4, v3 } from '../core/math.js';
import { FIELD_WIDTH, FIELD_HEIGHT, FIELD_VIEWS, FIELD_MODELS, FIELD_VS } from './bodyShadows.js';
import { VERTEX_LAYOUT, DEPTH_FORMAT, WGSL_COMMON, WGSL_SHARED } from './common.js';
import { WGSL_LIGHT_TYPES } from './lights.js';

const NEAR = 0.24;
const WIDTH = FIELD_WIDTH, HEIGHT = FIELD_HEIGHT;
const GRID = [24, 12, 44];

// This projection uses increasing, infinite-far depth like the existing less-equal shadow sampler.
// The range plane is for CPU culling. lampFrame reconstructs the same three axes from Light in WGSL.
function setProjectorView(v, data, index) {
  const k = 8 + index * 16, d = data.subarray(k + 8, k + 11);
  const x = v3.normalize([], v3.cross([], d, Math.abs(d[1]) > Math.fround(0.99) ? [0, 0, 1] : [0, 1, 0]));
  const y = v3.cross([], x, d);
  for (let i = 0; i < 3; i++) x[i] = x[i] * data[k + 12] + y[i] * data[k + 11];
  v3.cross(y, x, d);
  const eye = data.subarray(k, k + 3);
  m4.fromBasis(v.world, x, y, [-d[0], -d[1], -d[2]], eye);
  const p = v.projNJ;
  p.fill(0);
  p[0] = 1 / data[k + 13]; p[5] = 1 / data[k + 14];
  p[10] = -1; p[11] = -1; p[14] = -NEAR;
  v.set(v.world, p, 0, 0, WIDTH, HEIGHT, NEAR);
  const f = v.planes, offset = eye[0] * d[0] + eye[1] * d[1] + eye[2] * d[2];
  f[16] = d[0]; f[17] = d[1]; f[18] = d[2]; f[19] = -offset - NEAR;
  f[20] = -d[0]; f[21] = -d[1]; f[22] = -d[2]; f[23] = offset + data[k + 3];
  v.planeCount = 6;
}

// A single bilinear comparison suffices in the temporally integrated air volume.
const WGSL_PROJECTOR = /* wgsl */`
const LAMP_NEAR = ${NEAR};
// Coaxial backscatter is drawn by three layers (continuous air, wheel
// mist and resolved drops). Roll off this shared peak only when looking
// down the nearby projector. Crossing beams and oncoming lamps retain
// their full phase function. This never changes the light on a surface.
fn beamVeil(source: vec3f, eye: vec3f, cosine: f32) -> f32 {
  let d = source - eye;
  return (1.0 - smoothstep(100.0, 576.0, dot(d,d))) * smoothstep(0.69, 0.944, -cosine);
}
fn beamVisibility(index: i32, p: vec3f, n: vec3f, surface: bool) -> f32 {
  let lamp = lightU.dyn[index];
  let toPoint = p - lamp.pos.xyz;
  let d = length(toPoint);
  let biased = toPoint + n * (0.0015 + 0.00062 * d);
  // (lampFrame's axes, as packed once per frame on the CPU)
  let frame = mat3x3f(lightU.frames[index * 2].xyz * lamp.prm.y, lightU.frames[index * 2 + 1].xyz * lamp.prm.z, lamp.dir.xyz);
  let pb = biased * frame;
  let q = vec3f(pb.xy / (max(pb.z, 0.001) * lamp.prm.yz), pb.z);
  if (q.z <= LAMP_NEAR) { return 1.0; }
  let uv = ndcToUv(q.xy);
  let grazing = 1.0 - sat(dot(n, -toPoint) / max(d, 0.01));
  let z = 1.0 - LAMP_NEAR / q.z - (0.0000024 + 0.0000036 * grazing) - 0.001 / q.z;
  let centre = textureSampleCompareLevel(beamDepth, shadowCmp, uv, index, z);
  if (!surface) { return centre; }
  // Resolve tyre contact with a tight filter. Project the finite source onto more distant receivers
  // using the separation in reciprocal depth. Cap the search near the lens and across silhouettes.
  let size = vec2f(textureDimensions(beamDepth));
  let pixel = vec2i(clamp(uv * size, vec2f(0.0), size - 1.0));
  let invBlocker = (1.0 - textureLoad(beamDepth, pixel, index, 0)) / LAMP_NEAR;
  let spread = (0.5 * lamp.prm.w / lamp.prm.yz) * max(0.0, invBlocker - 1.0 / q.z);
  let texel = clamp(spread * size, vec2f(0.74), vec2f(4.0)) / size;
  let u = vec2f(0.83, -0.56) * texel;
  let v = vec2f(0.56, 0.83) * texel;
  // 1 - near / z is affine across a plane in projector UV. Follow that plane
  // through the filter, especially on the strip of road just beyond a tyre.
  let axisN = (n * frame).xy;
  let incidence = max(-dot(n, biased), max(0.012 * d, 0.02));
  let grad = 2.0 * LAMP_NEAR * lamp.prm.yz * vec2f(1.0, -1.0) * axisN / incidence;
  let limit = 0.16 * LAMP_NEAR / q.z;
  let du = clamp(dot(grad, u), -limit, limit);
  let dv = clamp(dot(grad, v), -limit, limit);
  let ring = textureSampleCompareLevel(beamDepth, shadowCmp, uv + u, index, z + du)
           + textureSampleCompareLevel(beamDepth, shadowCmp, uv - u, index, z - du)
           + textureSampleCompareLevel(beamDepth, shadowCmp, uv + v, index, z + dv)
           + textureSampleCompareLevel(beamDepth, shadowCmp, uv - v, index, z - dv);
  return centre * 0.24 + ring * 0.19;
}`;

// A car-relative field keeps both lamp footprints in the fine cells, at any circuit coordinates.
// Keep it in a storage buffer so deferred shading fits even the 16-sampled-texture devices.
const FIELD = /* wgsl */`
const GRID = vec3u(${GRID.join(', ')});
const OFFSET = vec3f(11.5, 4.5, 9.0);
const SPACING = 0.72;
struct Moment { flux: vec3f, weight: f32, axis: vec3f, pad: f32 }
fn gridIndex(i: vec3u) -> u32 { return i.x + GRID.x * (i.y + GRID.y * i.z); }
fn gridCentre() -> vec3f {
  let last = i32(lightU.head2.w) - 1;
  return (lightU.dyn[0].pos.xyz + lightU.dyn[last].pos.xyz) * 0.5;
}`;

const WGSL_BEAM_BOUNCE = /* wgsl */`
${FIELD}
fn beamBounce(p: vec3f, n: vec3f) -> vec3f {
  if (lightU.head2.w < 0.5) { return vec3f(0.0); }
  let q = ((p - gridCentre()) / SPACING + n * 0.5) * lampFrame(lightU.dyn[0]) + OFFSET;
  let margin = min(q, vec3f(GRID) - 1.0 - q);
  let edge = min(margin.x, min(margin.y, margin.z));
  if (edge <= 0.0) { return vec3f(0.0); }
  let f = fract(q);
  var rgb = vec3f(0.0); var axis = vec3f(0.0); var coverage = 0.0;
  for (var i = 0u; i < 8u; i++) {
    let off = (vec3u(i) >> vec3u(0, 1, 2)) & vec3u(1u);
    let w = select(1.0 - f, f, off > vec3u(0u));
    let weight = w.x * w.y * w.z;
    let s = bounceGrid[gridIndex(vec3u(q) + off)];
    rgb += s.flux * weight;
    axis += s.axis * weight; coverage += s.weight * weight;
  }
  let direction = axis / max(luma(rgb), 0.00001);
  let m = sat(dot(direction, direction));
  let spread = sqrt(max(0.00001, (1.0 - m) * (1.0 + 0.5 * m)));
  let cosine = clamp(dot(direction, n), -1.0, 1.0);
  let response = max(0.0, cosine) + 0.25 * sq(max(0.0, spread - abs(cosine))) / spread;
  return rgb * (response * smoothstep(0.0, 2.0, edge) / max(coverage, 0.42));
}`;

// Fit a small reflector to each of 32 angular sectors per projector. Sample the first hit in
// projector depth, fetching the receiver's own linear colour only if camera depth agrees with it.
const BOUNCE_CS = /* wgsl */`
${WGSL_SHARED}
${WGSL_LIGHT_TYPES}
${bindings({
  view: uniform('View'), lightU: uniform('LightU'), beamDepth: 'texture_depth_2d_array',
  albedoTex: tex2d, normalTex: tex2d, depthTex: depth2d,
})}
struct Patch { centre: vec3f, radius2: f32, n: vec3f, pad: f32, energy: vec3f, pad2: f32, air: vec4f }
@group(0) @binding(6) var<storage, read_write> patches: array<Patch, 64>;
@group(0) @binding(7) var<storage, read_write> momentsOut: array<Moment>;
${FIELD}

fn beamDistance(pix: vec2i, layer: i32) -> f32 {
  return ${NEAR} / max(1e-5, 1.0 - textureLoad(beamDepth, pix, layer, 0));
}
var<workgroup> sectors: array<vec4f, 32>;
@compute @workgroup_size(32) fn fit(@builtin(global_invocation_id) id: vec3u) {
  let layer = i32(id.x / 32u);
  let l = lightU.dyn[layer];
  let frame = lampFrame(l);
  let base = vec2f(f32(id.x % 8u), f32((id.x / 8u) % 4u));
  let size = vec2f(textureDimensions(beamDepth));
  var energy = vec3f(0.0); var centre = vec3f(0.0); var normal = vec3f(0.0);
  var total = 0.0; var moment = 0.0;
  var airFlux = vec3f(0.0); var path = 0.0;
  for (var k = 0u; k < 16u; k++) {
    let cell = vec2f(f32(k % 4u), f32(k / 4u)) + 0.5;
    let q = 2.0 * (base + cell * 0.25) / vec2f(8, 4) - 1.0;
    let power = beamProfile(q);
    if (power.y <= 0.0) { continue; }
    let pix = vec2i(ndcToUv(q) * size);
    let z = beamDistance(pix, layer);
    let slope = q * l.prm.yz;
    let ray = vec3f(slope, 1.0);
    // The angular integral of intensity gives flux. Each ray can
    // illuminate air only up to its first hit. Keep the four disjoint
    // paths near the car so short shadows affect the return as well.
    let omega = (4.0 / 512.0) * l.prm.y * l.prm.z * pow(dot(ray, ray), -1.5);
    let span = min(10.0, z * length(ray));
    let source = power * l.color.rgb * (omega * span);
    airFlux += source;
    path += luma(source) * span;
    if (z > 27.0 || z < 0.35) { continue; }
    let dp = frame * ray * z;
    // A visible patch takes its paint and normal from the G-buffer. Outside the camera
    // estimate a geometric normal from the light view and use a neutral, low road reflectance.
    let dx = frame * (ray + vec3f(2.0 * l.prm.y / size.x, 0, 0)) * beamDistance(pix + vec2i(1,0), layer) - dp;
    let dy = frame * (ray + vec3f(0, 2.0 * l.prm.z / size.y, 0)) * beamDistance(pix - vec2i(0,1), layer) - dp;
    var n = normalize(cross(dx, dy) - 1e-10 * dp);
    var rho = vec3f(0.075);
    let clip = view.viewProj * vec4f(l.pos.xyz + dp, 1.0);
    let uv = ndcToUv(clip.xy / max(clip.w, 0.01));
    if (clip.w > 0.0 && all(uv >= vec2f(0.0)) && all(uv < vec2f(1.0))) {
      let at = vec2i(uv * view.size.xy);
      let depth = view.camRight.w / max(1e-7, textureLoad(depthTex, at, 0));
      if (abs(depth - clip.w) < 0.13 + 0.018 * depth) {
        let nr = textureLoad(normalTex, at, 0);
        let base = textureLoad(albedoTex, at, 0);
        rho = base.rgb * (1.0 - metalness(base.w));
        n = surfaceNormal(nr);
      }
    }
    if (dot(n, dp) > 0.0) { n = -n; }
    let r2 = dot(dp, dp);
    let flux = power * l.color.rgb * rho * (omega / PI * r2 / (r2 + 0.67));
    let weight = luma(flux);
    energy += flux; total += weight;
    centre += dp * weight; normal += n * weight; moment += r2 * weight;
  }
  // The projected area of the lit air grows as r² while illuminance
  // falls as 1/r². Integrate each quarter of the near path separately.
  let lane = id.x % 32u;
  sectors[lane] = vec4f(airFlux, path);
  workgroupBarrier();
  var air = vec4f(0.0);
  if (lane == 0u) {
    var sum = vec4f(0.0);
    for (var k = 0u; k < 32u; k++) { sum += sectors[k]; }
    let lengthM = sum.w / max(luma(sum.rgb), 1e-9);
    air = vec4f(sum.rgb * (0.25 * 2.5 * view.fog.x), lengthM);
  }
  if (total < 1e-6) {
    var onlyAir: Patch;
    onlyAir.air = air;
    patches[id.x] = onlyAir;
    return;
  }
  centre /= total;
  let n = normalize(normal - l.dir.xyz * 1e-8);
  let r2 = max(0.5 * SPACING * SPACING, 2.0 * (moment / total - dot(centre, centre)));
  patches[id.x] = Patch(centre + n * 0.056 + (l.pos.xyz - gridCentre()), r2, n, 0.0, energy, 0.0, air);
}

var<workgroup> tile: array<Patch, 64>;
@compute @workgroup_size(4, 4, 4) fn scatter(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
  let count = u32(lightU.head2.w) * 32u;
  if (lane < count) { tile[lane] = patches[lane]; }
  workgroupBarrier();
  let p = lampFrame(lightU.dyn[0]) * ((vec3f(id) - OFFSET) * SPACING);
  var flux = vec3f(0.0); var axis = vec3f(0.0);
  // Cull cells behind the first surface from both lenses. Close to an occluder
  // omit those cells and renormalize the remaining interpolation weights.
  var open = 0.0;
  for (var j = 0; j < i32(lightU.head2.w); j++) {
    let l = lightU.dyn[j];
    let q = beamCoords(l, p + (gridCentre() - l.pos.xyz));
    if (q.z <= 0.24 || any(abs(q.xy) >= vec2f(1.0))) { open = 1.0; break; }
    let uv = ndcToUv(q.xy);
    let limit = beamDistance(vec2i(uv * vec2f(textureDimensions(beamDepth))), j);
    if (q.z < limit + 0.34) { open = 1.0; break; }
  }
  if (open > 0.0) {
    // Each lamp has four finite air segments along the beam.
    // Receivers in front of the lamps already see direct light. Behind
    // the lenses use the backward lobe of the aerosol phase function.
    let behind = dot(p, lightU.dyn[0].dir.xyz);
    if (behind < 1.0 && view.fog.x > 0.0) {
      for (var j = 0u; j < count; j += 32u) {
        let lamp = lightU.dyn[j / 32u];
        let integral = tile[j].air.rgb;
        let step = 0.25 * tile[j].air.w;
        let toLamp = (lamp.pos.xyz - gridCentre()) - p;
        for (var k = 0u; k < 4u; k++) {
          let t = step * (f32(k) + 0.5);
          let delta = toLamp + lamp.dir.xyz * t;
          let r2 = dot(delta, delta) + 1e-5;
          let wi = delta * inverseSqrt(r2);
          let mu = -dot(lamp.dir.xyz, wi);
          let phase = 0.6 * hg(mu, 0.55) + 0.4 * hg(mu, -0.15);
          let radius2 = 0.055 + step * step / 12.0 + sq(t * lamp.prm.y * 0.32);
          let E = integral * (phase * (1.0 - smoothstep(-0.5, 1.0, behind)) / (r2 + radius2));
          flux += E; axis += luma(E) * wi;
        }
      }
    }
    for (var k = 0u; k < count; k++) {
      let emitter = tile[k];
      if (emitter.radius2 == 0.0) { continue; }
      let delta = emitter.centre - p;
      let r2 = dot(delta, delta) + 0.0001;
      if (r2 >= 64.0) { continue; }
      let wi = delta * inverseSqrt(r2);
      let front = max(dot(emitter.n, -wi), 0.0);
      let E = emitter.energy * (front * (1.0 - smoothstep(20.0, 64.0, r2)) / (r2 + emitter.radius2));
      flux += E; axis += luma(E) * wi;
    }
  }
  momentsOut[gridIndex(id)] = Moment(flux, open, axis, 0.0);
}`;

class Headlights {
  constructor(View) {
    this.views = [new View('lamp-l'), new View('lamp-r')];
    this.depth = texture('headlamp-depth', DEPTH_FORMAT, WIDTH, HEIGHT, { layers: 3 });
    this.depthView = this.depth.createView({ dimension: '2d-array' });
    this.bodyLayer = this.depth.createView({ dimension: '2d', baseArrayLayer: 2, arrayLayerCount: 1 });
    this.targets = this.views.map((_, i) => this.depth.createView({ dimension: '2d', baseArrayLayer: i, arrayLayerCount: 1 }));
    this.patches = storageBuffer('headlamp-reflectors', 64 * 64);
    this.field = storageBuffer('headlamp-bounce', GRID[0] * GRID[1] * GRID[2] * 32);
  }


  async init() {
    const module = shader('body-depth', WGSL_COMMON + WGSL_LIGHT_TYPES + FIELD_VS);
    const body = renderPipeline({ label: 'body-depth', layout: 'auto',
      vertex: { module, entryPoint: 'vs_body', buffers: [VERTEX_LAYOUT] },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less' } });
    [this.fit, this.scatter, this.body] = await Promise.all([
      computePassPipeline('headlamp-fit', BOUNCE_CS, 'fit'),
      computePassPipeline('headlamp-scatter', BOUNCE_CS, 'scatter'),
      body,
    ]);
  }

  bind(res) {
    this.bodyGroup = bindGroup(this.body, 0, [res.lights.ubo], 'body-depth');
    const resources = [res.viewUbo, res.lights.ubo, this.depthView, res.g0, res.g1, res.depth, this.patches, this.field];
    this.fitGroup = entryBindGroup(this.fit, resources, 'reflectors');
    this.scatterGroup = entryBindGroup(this.scatter, resources, 'lamp-bounce');
  }

  render(enc, lights, drawables, cars) {
    // Build once per set of models. Cars share the result in local space, even across races and resizes.
    if (cars?.slots && this.sources !== cars.slots) {
      this.sources = cars.slots;
      const pass = enc.beginRenderPass({ label: 'body-depth', colorAttachments: [],
        depthStencilAttachment: { view: this.bodyLayer, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' } });
      pass.setPipeline(this.body);
      pass.setBindGroup(0, this.bodyGroup);
      for (let i = 0; i < Math.min(FIELD_MODELS, cars.slots.length); i++) {
        const m = cars.slots[i].lods[1][0];
        pass.setVertexBuffer(0, m.vb);
        pass.setIndexBuffer(m.ib, m.indexFormat);
        pass.drawIndexed(m.indexCount, FIELD_VIEWS, 0, 0, i * FIELD_VIEWS);
      }
      pass.end();
    }
    for (let i = 0; i < lights.projectorCount; i++) {
      const v = this.views[i];
      setProjectorView(v, lights.data, i);
      v.upload();
      const pass = enc.beginRenderPass({ label: 'headlamp-' + i, colorAttachments: [],
        depthStencilAttachment: { view: this.targets[i], depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' } });
      pass.setBindGroup(0, v.group);
      for (const drawable of drawables) drawable.drawLamp?.(pass, v, lights.owner);
      pass.end();
    }
  }

  bounce(enc, lights) {
    if (!lights.projectorCount) return;
    const pass = enc.beginComputePass({ label: 'headlamp-bounce' });
    pass.setPipeline(this.fit); pass.setBindGroup(0, this.fitGroup);
    pass.dispatchWorkgroups(lights.projectorCount);
    pass.setPipeline(this.scatter); pass.setBindGroup(0, this.scatterGroup);
    pass.dispatchWorkgroups(GRID[0] / 4, GRID[1] / 4, GRID[2] / 4);
    pass.end();
  }
}

export { Headlights, WGSL_PROJECTOR, WGSL_BEAM_BOUNCE, setProjectorView };
