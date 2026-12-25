// Grass: instanced tufts of blades on the verges inside the circuit corridor and on a band of meadow behind the
// barriers. Tufts are scattered in track coordinates, so none ever stands on asphalt, a kerb or a gravel bed. Each
// 16 m stretch of each side is generated the first time the camera comes near it and stored in random order, so
// drawing a prefix thins it evenly with distance; blades shrink into the turf before they are dropped.
import { gpu, shader, renderPipeline, buffer, indexBuffer, uniformBuffer, bindGroup } from '../../gpu/device.js';
import { aabbInFrustum, sphereInFrustum, mulberry32, clamp, lerp, saturate } from '../../core/math.js';
import { WGSL_WET, WGSL_LAYERS, WGSL_VIEW, WGSL_COMMON, WGSL_GBUFFER, WGSL_FRAME_BINDINGS, frameBindGroupLayout, gbufferTargets, DEPTH_MAIN, MODEL } from '../../render/common.js';
import { MAT, MAT_M, MAT_LOD_SHIFT } from '../../render/textures.js';
import { SURF, KERB_W, GRAVEL_INSET, GRAVEL_OUTSET, SHELF, BARRIER } from '../track/track.js';
import { TERRAIN, blocked } from '../terrain/terraingen.js';
import { WGSL_AIR_U, WGSL_CAR_GUST } from '../../render/airflow.js';

const CHUNK = 16;            // metres of track per chunk
const DENS_VERGE = 24;       // tufts per m^2 on the mown verge
const DENS_BAND = 7;         // on the meadow behind the barrier
const BAND0 = 0.4, BAND = 11;      // the meadow band starts this far behind the barrier line and is this wide (m)
const MESH_OUTER = 3.0;      // the corridor mesh reaches this far behind the barrier; terrain takes over beyond
// blades per tuft by quality: drawing fewer of a tuft's blades thins it evenly (each blade is placed by its own hash)
const BLADES = { low: 10, medium: 12, high: 20, ultra: 26 };
// Close to the eye a tuft fills up with more: their number rises from its own at far metres to most at near, each of
// them growing out of the turf in its turn. Drawn in two rings, so that the outer tufts do not carry the inner ones' blades.
const CLOSE = { low: { near: 2.5, mid: 4.5, far: 8, verge: 28, meadow: 48 }, medium: { near: 3, mid: 6, far: 11, verge: 48, meadow: 90 }, high: { near: 4, mid: 7, far: 15, verge: 96, meadow: 210 }, ultra: { near: 5, mid: 11, far: 25, verge: 130, meadow: 260 } };
const MAX_CLOSE = 6000;      // tufts to a ring
const bladesAt = (c, d, own, most) => Math.min(most, Math.ceil(own + (most - own) * clamp((c.far - d) / (c.far - c.near), 0, 1)));

const MAX_BLADES = Math.max(...Object.values(CLOSE).map((c) => Math.max(c.verge, c.meadow)));

const CODE = /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_GBUFFER}
${WGSL_FRAME_BINDINGS}
${WGSL_LAYERS}
${WGSL_WET}
// lod: x = full-density distance, y = far limit, z = density scale, w = blades per tuft; close: x = near, y = far, z = most, w = its own
struct GU { lod: vec4f, close: vec4f }
@group(1) @binding(0) var<uniform> gu: GU;
${WGSL_AIR_U}
@group(1) @binding(1) var<uniform> airU: AirU;
${WGSL_CAR_GUST}

struct VIn { @builtin(vertex_index) vi: u32, @location(0) pos: vec3f, @location(1) prm: u32 }
struct VOut {
  @builtin(position) clip: vec4f,
  @location(0) prev: vec3f,
  @location(1) @interpolate(flat) root: vec3f,     // tuft xz, mown (0 / 1)
  @location(2) @interpolate(flat) turf: vec4f,     // surface normal and close shading weight
  @location(3) @interpolate(flat) blade: vec4f,    // seed, width direction xz
  @location(4) tb: vec2f,                         // height along the blade 0..1, side -1..1
  @location(5) face: vec3f,                       // normal, curled across its width
}

// The gusts that cross the woods (gustAt in shaders.js: the same fronts at the same 5 m/s) run on over the grass, with
// waves some 14 m long riding on them; on top each blade shakes at a rate of its own. At most 1.25 (see prepare).
fn windGust(xz: vec2f, t: f32, phase: f32, rate: f32) -> f32 {
  let dir = view.wind.xy;
  let x = dot(xz, dir) - 5.0 * t; let y = dot(xz, vec2f(-dir.y, dir.x));
  let g = 0.7 + 0.3 * (0.6 * sin(x * 0.045 + 0.8 * sin(y * 0.013)) + 0.4 * sin(x * 0.11 + y * 0.03 + 1.3));
  return g * (0.7 + 0.3 * sin(x * 0.46 + 1.4 * sin(y * 0.19 + x * 0.06)) + 0.25 * sin(rate * t + phase)) * view.wind.z;
}
// A blade bends, it does not stretch: how much its line shrinks (or, blown upright, grows) under the wind's bend.
fn bladeKeep(lean: vec3f, bend: vec3f, bh: f32) -> f32 {
  let b = lean + bend;
  return sqrt((dot(lean, lean) + bh * bh) / max(dot(b, b) + bh * bh, 1e-10));
}

// The verge's tufts (this module). r: a tuft's rank; the share of the tufts that stands falls with the distance, and a
// tuft sinks into the turf as its turn to go approaches.
@vertex fn vs(in: VIn) -> VOut {
  let r = f32(in.prm & 255u) / 255.0;
  let dist = distance(in.pos, view.camPos.xyz);
  let f = pow(sat(1.0 - (dist - gu.lod.x) / (gu.lod.y - gu.lod.x)), 1.5) * gu.lod.z;
  let mown = f32((in.prm >> 20u) & 1u);
  return bladeAt(in, dist, smoothstep(r, r + 0.1, f * 1.1), mown, mix(0.34, 0.27, mown), 1.0, f32((in.prm >> 14u) & 63u));
}
// The meadow's (meadow.js): how far the tuft has grown, and the ring it stands in: each ring has a quarter of the last
// one's tufts, twice as wide.
@vertex fn vs_meadow(in: VIn) -> VOut {
  let ring = f32((in.prm >> 14u) & 63u) / 8.0;
  return bladeAt(in, distance(in.pos, view.camPos.xyz), f32(in.prm & 255u) / 255.0, 0.0, 0.3 * exp2(ring), pow(1.45, ring), 7.0);
}

// spread: the radius the tuft's blades stand in; wide: how much wider than life a blade is drawn
fn bladeAt(in: VIn, dist: f32, grow: f32, mown: f32, spread: f32, wide: f32, seed: f32) -> VOut {
  var o: VOut;
  let simple = in.vi >= ${5 * MAX_BLADES}u;
  let blade = (in.vi / 5u) % ${MAX_BLADES}u; let v = in.vi % 5u;
  // Five points per blade, two at the foot, two at half height and the tip.
  let t = f32(v >> 1u) * 0.5;
  let sd = select(select(-1.0, 1.0, (v & 1u) != 0u), 0.0, v == 4u);
  let hc = (in.prm >> 8u) & 63u;                                  // 0 = no tuft here
  let hgt = select(0.0, 0.02 + f32(hc) / 63.0 * 0.5, hc > 0u);
  let nxz = vec2f(f32((in.prm >> 21u) & 31u) - 16.0, f32((in.prm >> 26u) & 31u) - 16.0) / 15.0 * 0.62;
  let gn = vec3f(nxz.x, sqrt(max(1.0 - dot(nxz, nxz), 0.05)), nxz.y);
  let fb = f32(blade);
  let h1 = hash22(in.pos.xz * 17.3 + vec2f(fb * 7.1 + seed, fb * 3.3));
  let h2 = hash22(in.pos.xz * 31.7 + vec2f(fb * 1.9, seed * 0.37 + fb));
  let ang = h1.x * TAU;
  let off = vec2f(cos(ang), sin(ang)) * sqrt(h1.y) * spread;
  var root = in.pos + vec3f(off.x, 0.0, off.y);
  root.y -= (gn.x * off.x + gn.z * off.y) / gn.y;                 // stay on the ground plane
  // wheels press the grass flat where they have run (the track map); it stands up again within a minute or two
  let turf = wheelTracks(root.xz);
  let stalk = step(0.93, fract(h1.x * 13.7)) * (1.0 - mown);         // a flowering stem here and there, over the leaves
  // (the blades that only stand close by are the lower, younger ones)
  let many = mix(gu.close.w, gu.close.z, sat((gu.close.y - dist) / (gu.close.y - gu.close.x)));
  let extra = fb >= gu.close.w; let out = select(1.0, sat((many - fb) * 0.16) * (0.62 + 0.3 * h2.y), extra);
  let bh = hgt * (0.55 + 0.6 * h2.x + 0.5 * stalk) * grow * out * (1.0 - 0.9 * max(turf.g, turf.a));
  // a blade never turns edge-on: its width leans toward lying across the line of sight
  let toCam = normalize(view.camPos.xyz - root);
  let across = normalize(cross(vec3f(0.0, 1.0, 0.0), toCam) + vec3f(1e-5, 0.0, 0.0));
  let fa = (hash22(in.pos.xz * 3.1).x + (h2.y - 0.5) * 0.7) * TAU;      // (a tuft's blades lean much the same way)
  let rdir = vec3f(cos(fa), 0.0, sin(fa));
  let wdir = normalize(mix(rdir, across * select(-1.0, 1.0, dot(rdir, across) >= 0.0), 0.62));
  // a real blade (3-7 mm across), but never narrower than about two thirds of a pixel: the field keeps its cover at a
  // distance without fat ribbons up close, and the finer the image, the finer the grass
  let px = dist * 2.0 * view.misc.y * view.size.w;
  let width = max((0.0015 + 0.0019 * h1.x) * mix(1.3, 1.0, mown) * (1.0 - 0.4 * stalk), px * 0.36 * (12.0 / gu.lod.w)) * wide * min(1.0, bh * 30.0)
    * select(1.0, 1.3, simple);  // (slim at the foot, widest halfway up; the single triangle has the same area)
  // droop, plus wind in travelling gusts
  let lean = (rdir * 0.267499 + vec3f(-rdir.z, 0.0, rdir.x) * 0.963558) * ((0.35 + 0.85 * h2.x) * bh);
  let rate = 5.0 + 3.0 * h2.x;
  let push = vec3f(view.wind.x, 0.0, view.wind.y) * (bh * 0.45);
  let sway = windGust(root.xz, view.camPos.w, fa, rate);
  let gust = carGust(root, 0.0, view.camPos.w);
  let bend = push * sway + gust * bh;
  // Parallel chord of the parabola: offset the line by half the
  // midpoint error so even the simple blade follows its curved centre.
  let curve = t * t - select(0.0, 0.125, simple);
  let spine = (vec3f(0.0, bh * t, 0.0) + (lean + bend) * curve) * bladeKeep(lean, bend, bh);
  let p = root + spine + wdir * (sd * width * select(0.6 + 0.8 * t, 1.0, simple));
  // the blade's position a frame ago (the wind one frame back) for a true motion vector
  let bendP = push * windGust(root.xz, view.camPos.w - view.camFwd.w, fa, rate)
    + carGust(root, view.camFwd.w, view.camPos.w - view.camFwd.w) * bh;
  // (the small difference is taken first: at world coordinates of kilometres a still blade would not come out still)
  let spineP = (vec3f(0.0, bh * t, 0.0) + (lean + bendP) * curve) * bladeKeep(lean, bendP, bh);
  let pPrev = p + (spineP - spine);
  o.clip = view.viewProj * vec4f(p, 1.0);
  o.prev = (view.prevViewProjNJ * vec4f(pPrev, 1.0)).xyw;
  o.root = vec3f(in.pos.xz, mown);
  // bent over by a gust, the blades turn their upper faces up and into the wind: the light runs over the field with it
  // (about the mean sway, 0.49, so that the grass keeps the brightness of the ground it stands on)
  let tilt = vec3f(view.wind.x, 0.0, view.wind.y) * ((0.49 * view.wind.z - sway) * 0.16) - gust * 0.12;
  o.turf = vec4f(normalize(gn + tilt), 1.0 - smoothstep(4.0, 22.0, dist));
  o.blade = vec4f(max(h1.x, stalk), h2.x, wdir.xz);
  o.tb = vec2f(t, sd);
  // the blade's surface: across its width and along its (leaning, bending) length
  let along = normalize(vec3f(0.0, bh, 0.0) + (lean + bend) * (2.0 * t) + vec3f(0.0, 1e-4, 0.0));
  o.face = normalize(cross(wdir, along)) + wdir * (sd * 0.45);
  return o;
}

@fragment fn fs(in: VOut, @builtin(front_facing) front: bool) -> GOut {
  // the colour of the turf under the tuft, as the ground shaders compute it (see meadow())
  let xz = in.root.xy;
  let tile = xz / ${MAT_M.GRASS};
  let patchId = patchOf(textureSampleLevel(noiseTex, sampAniso, patchNoise(tile), 0.0).r);
  let tex = textureSampleLevel(matAlbedo, sampAniso, patchUV(tile, patchId.id + round(patchId.t)).xy, ${MAT.GRASS}, ${(3.5 + MAT_LOD_SHIFT).toFixed(1)}).rgb;
  let m60 = textureSampleLevel(noiseTex, sampAniso, xz / 233.0 + vec2f(0.37, 0.11), 0.0);
  let m9 = textureSampleLevel(noiseTex, sampAniso, xz / 31.0 + vec2f(0.71, 0.53), 0.0);
  let n2 = textureSampleLevel(noiseTex, sampAniso, xz / 9.1 + vec2f(0.13, 0.87), 0.0);
  let sw = swardAt(m60, m9, n2, 0.0, in.root.z);
  var c = sw.c * mix(vec3f(1.0), tex / GRASS_MEAN, 0.7) * 1.08;
  // every blade its own shade: some bluer and darker, some yellower; a few have dried out
  let t = in.tb.x;
  let hv = in.blade.y - 0.5;
  // and every tuft too: where single blades are finer than the pixels this is what still reads as grass
  let tuft = hash22(in.root.xy * 5.3);
  c *= mix(0.74, 1.3, tuft.x) * mix(vec3f(0.94, 1.0, 0.92), vec3f(1.08, 1.0, 0.96), tuft.y);
  c *= vec3f(1.0 + hv * 0.28, 1.0 + hv * 0.08, 1.0 - hv * 0.3) * (0.86 + 0.28 * fract(in.blade.x * 7.31));
  let dry = max(smoothstep(0.9, 1.0, in.blade.x), sw.dry * step(0.45, fract(in.blade.y * 5.3)) * 0.8);
  let tips = smoothstep(0.72, 1.0, t) * (1.0 - 0.72 * in.root.z);
  // (close by the foot stands in the dark of the tuft, and what one sees of the field is mostly its upper half)
  c *= mix(mix(mix(0.5, 0.72, in.root.z), 1.2, t), 0.24 + 0.92 * t, in.turf.w);
  c *= 1.0 + in.turf.w * 0.7 * (fract(in.blade.x * 23.7) - 0.5);
  c += vec3f(0.12, 0.096, 0.044) * dry * tips;
  c = mix(c, vec3f(luma(c)) * vec3f(1.34, 1.2, 0.72), dry * 0.45 + t * 0.06);
  var s = surfaceDefault();
  s.albedo = c;
  // near the camera each blade shades as itself (the side facing the eye), farther out as the turf beneath it, where
  // blades are smaller than the pixels and only their average orientation is seen
  let face = normalize(in.face) * select(-1.0, 1.0, front);
  // (blades stand mostly upright, but a field of them takes the sun about as the turf does: the blade normal leans
  // well toward the ground's, or the verge goes darker than the soil showing between its blades)
  let k = in.turf.w * 0.40;
  s.N = normalize(mix(normalize(in.turf.xyz + vec3f(in.blade.z, 0.0, in.blade.w) * (in.tb.y * 0.14)), normalize(face + in.turf.xyz * 1.25), k));
  // (between the blades close by there is hardly any sky: the foot of a tuft is its darkest part)
  // matt turf at a distance, softly waxy only close up so mid-range blades do not sparkle white against the sun
  s.roughness = mix(0.78, 0.58, in.turf.w); s.ao = mix(mix(0.82, 0.3, in.turf.w), 1.0, sqrt(t));
  // The sun through a blade: the thin tip passes it on, the foot is thick, folded in its sheath and stands behind the
  // rest of the tuft, which no shadow map holds.
  s.model = ${MODEL.GRASS}.0; s.param = mix(0.25, 0.72, t);
  return packG(wetten(s, vec3f(0.0), false), pixelVelocity(in.clip, in.prev));
}`;

class Grass {
  // track: Track; sampler: TerrainSampler; air: the uniform of the cars' air (airflow.js)
  constructor(track, sampler, air) {
    this.track = track; this.sampler = sampler; this.air = air;
    this.meshOuter = track.def.env.meshOuter ?? MESH_OUTER;
    this.meshSkirt = track.def.env.meshSkirt ?? 0;
    this.density = 1;            // 0 switches the grass off; quality settings scale it
    this.blades = BLADES.high;
    this.skipMirror = true;
    this.near = 26; this.far = 120;
    const n = track.n, ds = track.ds;
    this.per = Math.max(1, Math.round(CHUNK / ds));            // centreline samples per chunk
    this.chunks = Math.ceil(n / this.per);
    const C2 = this.chunks * 2;
    this.roots = new Array(C2); this.count = new Uint32Array(C2); this.ready = new Uint8Array(C2);
    this.box = new Float32Array(C2 * 6);                       // min xyz, max xyz
    const st = [0, 0, 0, 0, 0, 0];
    for (let c = 0; c < this.chunks; c++) for (let side = 0; side < 2; side++) {
      const c2 = c * 2 + side, i0 = c * this.per, i1 = Math.min(n, i0 + this.per);
      let area = 0, band = 0;
      for (let i = i0; i < i1; i++) { this._strips(i, side, st); area += (st[1] - st[0] + st[3] - st[2]) * ds; band += (st[5] - st[4]) * ds; }
      const cnt = Math.round(area * DENS_VERGE + band * DENS_BAND);
      this.count[c2] = cnt;
      // provisional bounds from the centreline, replaced by exact ones when the chunk is generated
        const im = Math.min(n - 1, (i0 + i1) >> 1), sg = side === 0 ? 1 : -1, off = track.hw[im] + sg * track.edgeShift[im] + track.runW[side][im] * 0.5 + 3;
      const mx = track.px[im] + track.lx[im] * off * sg, mz = track.pz[im] + track.lz[im] * off * sg, my = track.py[im];
      const rr = CHUNK * 0.5 + track.runW[side][im] * 0.5 + BAND;
      this.box.set([mx - rr, my - 6, mz - rr, mx + rr, my + 6, mz + rr], c2 * 6);
    }
    this.visible = 0;
    this.limit2 = new Float32Array(256);
    this.u = new Float32Array(8);
    this.close = CLOSE.high; this.closeRoots = new Uint32Array(MAX_CLOSE * 8); this.closeCount = [0, 0];
  }

  // Lateral strips of grass at centreline sample i on a side, as distances beyond the track edge:
  // out = [a0, b0, a1, b1 (verge), a2, b2 (meadow band behind the barrier)]. Empty strips have b <= a.
  _strips(i, side, out) {
    // (a guardrail stands on posts: the grass grows on under it)
    const tr = this.track, w = tr.runW[side][i], rail = tr.barType?.[side][i] === BARRIER.ARMCO, foot = rail ? 0.05 : 0.3;
    const e0 = tr.surveyRoad ? tr.surveyRoad.kerbReach[2*i+side]+0.35 : tr.kerb[side][i] ? KERB_W+0.24 : 0.35;
    out[0] = out[1] = out[2] = out[3] = 0;
    if (tr.surveyRoad) {
      const hi = w - foot;
      if (hi > e0) {
        const steps = Math.max(4, Math.min(24, Math.ceil((hi - e0) / 1.5)));
        const de = (hi - e0) / steps;
        let slot = 0, start = -1;
        for (let k = 0; k <= steps; k++) {
          const e = e0 + k * de;
          const grass = k < steps && tr.zoneAt(i, side, e + de * 0.5, 0.5) === SURF.GRASS;
          if (grass && start < 0) start = e;
          else if (!grass && start >= 0) {
            if (slot < 4) { out[slot] = start; out[slot + 1] = e; slot += 2; }
            else {
              const s = (out[1] - out[0] <= out[3] - out[2]) ? 0 : 2;
              if (e - start > out[s + 1] - out[s]) { out[s] = start; out[s + 1] = e; }
            }
            start = -1;
          }
        }
      }
    } else if (tr.runType[side][i] === SURF.GRASS) { out[0] = e0; out[1] = Math.max(e0, w - foot); }
    else if (tr.runType[side][i] === SURF.GRAVEL) { out[0] = e0; out[1] = Math.max(e0, GRAVEL_INSET - 0.2); out[2] = w - GRAVEL_OUTSET + 0.2; out[3] = Math.max(out[2], w - foot); }
    out[4] = w + (rail ? 0.05 : BAND0); out[5] = w + BAND0 + BAND;
    return out;
  }

  async init() {
    const d = gpu.device;
    this.layout = d.createBindGroupLayout({ label: 'grass', entries: [0, 1].map((binding) => ({ binding, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } })) });
    const module = shader('grass', CODE);
    const pipeline = (entryPoint) => renderPipeline({
      label: 'grass', layout: d.createPipelineLayout({ bindGroupLayouts: [frameBindGroupLayout(), this.layout] }),
      vertex: {
        module, entryPoint,
        buffers: [{ arrayStride: 16, stepMode: 'instance', attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'uint32' }] }],
      },
      fragment: { module, entryPoint: 'fs', targets: gbufferTargets() },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: DEPTH_MAIN,
    });
    [this.pipeline, this.meadowPipeline] = await Promise.all([pipeline('vs'), pipeline('vs_meadow')]);
    // Share the four base corners across the blade's three triangles.
    // This tiny index buffer works for every density and every tuft.
    const pattern = [0, 1, 2, 1, 3, 2, 2, 3, 4];
    const indices = new Uint16Array(MAX_BLADES * 12);
    for (let i = 0; i < MAX_BLADES; i++) {
      for (let j = 0; j < 9; j++) indices[9 * i + j] = 5 * i + pattern[j];
      const base = 5 * (MAX_BLADES + i);
      indices.set([base, base + 1, base + 4], MAX_BLADES * 9 + 3 * i);
    }
    this.index = indexBuffer('grass-blades', indices);
    this._reserve(16384);
    this.closeBuf = buffer('grass-close', this.closeRoots.byteLength, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    this.ubo = uniformBuffer('grass-u', 32);
    this.group = bindGroup(this.pipeline, 1, [this.ubo, this.air]);
  }

  // What meadow.js draws its own tufts with: { buffer, group } of the settings, the pipeline and the blades' indices.
  unitGroup(label) { const u = uniformBuffer(label + '-u', 32); return { u, group: bindGroup(this.meadowPipeline, 1, [u, this.air]) }; }
  begin(pass, unit) { pass.setPipeline(this.meadowPipeline); pass.setBindGroup(1, unit.group); pass.setIndexBuffer(this.index, 'uint16'); }
  get simpleIndex() { return MAX_BLADES * 9; }

  // Retain one packed CPU copy of each generated chunk. GPU capacity
  // follows the high-water mark in view, not the length of the circuit.
  _reserve(count) {
    if (this.stream && this.stream.length >= 4 * count) return;
    const words = new Uint32Array(4 * 2 ** Math.ceil(Math.log2(count)));
    if (this.stream) {
      words.set(this.stream.subarray(0, (this.visible - this.simple) * 4));
      if (this.simple) words.set(this.stream.subarray(-this.simple * 4), words.length - this.simple * 4);
    }
    this.stream = words;
    this.buf?.destroy();
    this.buf = buffer('grass', words.byteLength, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
  }

  // Scatters one chunk (c2 = chunk * 2 + side).
  _generate(c2) {
    const tr = this.track, sm = this.sampler, n = tr.n;
    const c = c2 >> 1, side = c2 & 1, sg = side === 0 ? 1 : -1;
    const i0 = c * this.per, i1 = Math.min(n, i0 + this.per), m = i1 - i0, N = this.count[c2];
    this.ready[c2] = 1;
    if (!N) return;
    const rnd = mulberry32(0x9e3779b1 ^ (c2 * 7919));
    // each sample's strips, and the cumulative weights: per sample, verge then band
    const cum = new Float32Array(m * 2), strips = [];
    let acc = 0;
    for (let k = 0; k < m; k++) {
      const st = this._strips(i0 + k, side, [0, 0, 0, 0, 0, 0]);
      strips.push(st);
      acc += (st[1] - st[0] + st[3] - st[2]) * DENS_VERGE; cum[k * 2] = acc;
      acc += (st[5] - st[4]) * DENS_BAND; cum[k * 2 + 1] = acc;
    }
    const ab = new ArrayBuffer(N * 16), fl = new Float32Array(ab), u32 = new Uint32Array(ab);
    const info = {}, nrm = [0, 1, 0], meshOuter = this.meshOuter, meshSkirt = this.meshSkirt;
    let minX = Infinity, minY = Infinity, minZ = Infinity, maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    let valid = 0;
    for (let q = 0; q < N; q++) {
      let x = 0, y = 0, z = 0, h = 0, mown = 1, nx = 0, nz = 0;
      for (let attempt = 0; attempt < 3; attempt++) {
        // pick a sample and a strip by area
        const pick = rnd() * acc;
        let j = 0;
        while (j < m * 2 - 1 && cum[j] <= pick) j++;
        const k = j >> 1, isBand = (j & 1) === 1, a = i0 + k, b = a + 1 === n ? 0 : a + 1, u = rnd();
        const st = strips[k];
        let e;
        if (isBand) e = st[4] + rnd() * (st[5] - st[4]);
        else { const w0 = st[1] - st[0], w1 = st[3] - st[2]; e = rnd() * (w0 + w1) < w0 ? st[0] + rnd() * w0 : st[2] + rnd() * w1; }
        const hw = lerp(tr.hw[a], tr.hw[b], u);
        const d = lerp(tr.edgeShift[a], tr.edgeShift[b], u) + sg * (hw + e);
        let lx = lerp(tr.lx[a], tr.lx[b], u), lz = lerp(tr.lz[a], tr.lz[b], u);
        const ll = Math.hypot(lx, lz) || 1; lx /= ll; lz /= ll;
        x = lerp(tr.px[a], tr.px[b], u) + lx * d; z = lerp(tr.pz[a], tr.pz[b], u) + lz * d;
        const yc = lerp(tr.py[a], tr.py[b], u), slope = lerp(tr.slope[a], tr.slope[b], u), grade = lerp(tr.grade[a], tr.grade[b], u);
        const lim = hw + SHELF, w = tr.runW[side][a], beyond = e - w;
        const patch = 0.5 + 0.5 * Math.sin(x * 0.37 + z * 0.21) * Math.sin(z * 0.29 - x * 0.17);       // taller and shorter stands
        if (beyond < meshOuter) {
          // on the corridor mesh: the road's cross slope carries SHELF metres past the edge, then it is level sideways
          const skirtK = beyond > 1.5 && meshSkirt ? meshSkirt / Math.max(1e-3, meshOuter - 1.5) : 0;
          y = yc + slope * clamp(d, -lim, lim) - (beyond > 1.5 ? skirtK * (beyond - 1.5) : 0);
          const ls = skirtK ? -sg * skirtK : (Math.abs(d) > lim ? 0 : slope), tx = -lz, tz = lx;
          nx = -ls * lx - grade * tx; nz = -ls * lz - grade * tz;
          const nl = Math.hypot(nx, 1, nz); nx /= nl; nz /= nl;
          if (tr.surveyRoad) {
            const ground = tr.surveyedGround(x, z);
            if (ground.gravelFraction >= 0) {
              if (rnd() < ground.gravelFraction) continue;
            } else if (ground.material >= 0 && ground.material !== SURF.GRASS) continue;
            const gl = Math.hypot(ground.dx, 1, ground.dz);
            y = ground.y; nx = -ground.dx / gl; nz = -ground.dz / gl;
          }
          if (beyond < 0) {
            // mown verge: turf right up to the asphalt, a little thinner in its first hand's breadths, left longer where
            // the mower cannot reach by the barrier
            if (e < 0.5 && rnd() > 0.75 + 0.5 * e) continue;
            h = (0.06 + 0.06 * rnd()) * (0.75 + 0.5 * patch) * (e < 1.2 ? 0.72 + 0.23 * e : 1) * (w - e < 0.8 ? 1.7 : 1);
          } else {
            if (tr.surveyRoad && sm.info(x, z, info)?.hard > 1.5) continue;
            if (blocked(x, z, 1.0) || sm.paved(x, z) > 0.42) continue;                 // pit lane, grandstand apron
            h = 0.12 + 0.16 * rnd() + 0.1 * patch;
          }
        } else {
          // open meadow behind the barrier: on the terrain, where it is neither built on, wooded, steep nor wet
          if (blocked(x, z, 1.0) || sm.paved(x, z) > 0.42) continue;
          const inf = sm.info(x, z, info);
          if (!inf || inf.beyond < 1.5 || inf.hard > 1.5) continue;
          y = sm.height(x, z);
          // (a surveyed circuit's own ground runs on over the terrain for some metres here: its banks are drawn by it,
          // and they are kept clear however close the wood stands)
          const ground = tr.surveyRoad ? tr.surveyedGround(x, z) : null;
          if (ground && ground.material >= 0 && ground.y > y) {
            const gl = Math.hypot(ground.dx, 1, ground.dz);
            y = ground.y; nrm[0] = -ground.dx / gl; nrm[1] = 1 / gl; nrm[2] = -ground.dz / gl;
          } else {
            if (sm.forest(x, z) > 0.3 + rnd() * 0.4) continue;
            sm.normal(x, z, nrm);
          }
          if (y < TERRAIN.lakeLevel + 0.6 || nrm[1] < 0.5) continue;
          nx = nrm[0]; nz = nrm[2];
          const far = Math.min(1, (beyond - meshOuter) / 5);
          h = 0.13 + (0.14 + 0.2 * far) * rnd() + (0.1 + 0.14 * far) * patch; mown = beyond < 6.5 ? 1 : 0;
        }
        break;
      }
      if (h <= 0) continue;
      const o = valid * 4;
      fl[o] = x; fl[o + 1] = y - 0.012; fl[o + 2] = z;
      const hc = clamp(Math.round((h - 0.02) / 0.5 * 63), 1, 63);
      const cx = clamp(Math.round(nx / 0.62 * 15) + 16, 1, 31), cz = clamp(Math.round(nz / 0.62 * 15) + 16, 1, 31);
      u32[o + 3] = ((hc << 8) | (Math.floor(rnd() * 64) << 14) | (mown << 20) | (cx << 21) | (cz << 26)) >>> 0;
      if (x < minX) minX = x; if (x > maxX) maxX = x; if (y < minY) minY = y; if (y > maxY) maxY = y; if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
      valid++;
    }
    this.count[c2] = valid;
    if (!valid) return;
    for (let q = 0; q < valid; q++) u32[q * 4 + 3] = (u32[q * 4 + 3] | Math.floor(q * 256 / valid)) >>> 0;
    this.box.set([minX - 0.5, minY - 0.2, minZ - 0.5, maxX + 0.5, maxY + 0.8, maxZ + 0.5], c2 * 6);
    const words = valid * 2 < N ? u32.slice(0, valid * 4) : u32;
    this.roots[c2] = { words, pos: new Float32Array(words.buffer) };
  }

  // quality tier: density and blades per tuft
  setQuality(q) {
    this.density = q === 'low' ? 0.6 : q === 'medium' ? 0.6 : 1;
    this.blades = BLADES[q] || BLADES.high; this.close = CLOSE[q] || CLOSE.high;
    [this.near, this.far] = q === 'ultra' ? [38, 160] : q === 'low' ? [10, 45] : [26, 120];
  }

  prepare(renderer, view) {
    this.visible = this.simple = 0; this.closeCount.fill(0);
    if (this.density <= 0) return;
    // ranges follow the projected size of a blade (resolution, field of view and quality)
    const k = clamp(renderer.lodScale || 1, 0.7, 1.35);
    const C2 = this.chunks * 2, P = view.pos, far = this.far * k, near = this.near * k, box = this.box;
    // Invert the blade shader's grow curve once per 8-bit rank. Leave
    // a margin for float32 and let the GPU evaluate every partial fade.
    const limit = this.limit2, mid2 = this.close.mid ** 2, close2 = this.close.far ** 2, { closeRoots, closeCount } = this;
    for (let i = 0; i < 256; i++) {
      const r = Math.max(0, i / 255 - 1e-5) / (1.1 * this.density);
      limit[i] = r > 1 ? -1 : (far - (far - near) * Math.pow(r, 2 / 3) + 0.05) ** 2;
    }
    // The scattered root slides at most 0.34 / min(gn.y). Include full
    // growth, lean, gust, pixel-width expansion and projection jitter.
    const wind = renderer.wind;
    const gust = 0.45 * 1.25 * Math.abs(wind[2]) * Math.hypot(wind[0], wind[1]);
    const pixel = far * 2 / Math.max(0.01, view.height * view.projNJ[5]);
    const radius = 0.8 + 0.52 * 1.15 * Math.hypot(1, 1.2 + gust) + 2 * pixel;
    // A chord stands in for a bend below about three pixels, with a larger
    // tolerance when the blade moves across the image during the shutter.
    const pxPerMetre = view.height * view.projNJ[5] * 0.5;
    const travel = renderer.shutterTravel;
    const tx = travel?.[0] || 0, ty = travel?.[1] || 0, tz = travel?.[2] || 0;
    const sweep2 = tx * tx + ty * ty + tz * tz, motionK = 0.096 * pxPerMetre * pxPerMetre;
    // The two nearest chunks not yet scattered: done after the loop, and drawn from the next frame.
    let near0 = Infinity, chunk0 = 0, near1 = Infinity, chunk1 = 0;
    for (let c2 = 0; c2 < C2; c2++) {
      if (!this.count[c2]) continue;
      const o = c2 * 6;
      // distance from the camera to the chunk's box
      const dx = Math.max(box[o] - P[0], 0, P[0] - box[o + 3]), dy = Math.max(box[o + 1] - P[1], 0, P[1] - box[o + 4]), dz = Math.max(box[o + 2] - P[2], 0, P[2] - box[o + 5]);
      const dist = Math.hypot(dx, dy, dz);
      if (dist > far) continue;
      if (!this.ready[c2]) {
        if (dist < far - 8) { if (dist < near0) { near1 = near0; chunk1 = chunk0; near0 = dist; chunk0 = c2; } else if (dist < near1) { near1 = dist; chunk1 = c2; } }
        continue;
      }
      if (!aabbInFrustum(view.planes, view.planeCount, box[o], box[o + 1], box[o + 2], box[o + 3], box[o + 4], box[o + 5])) continue;
      // With the box's furthest corner behind each plane within the radius, no tuft in it can fail the sphere test.
      let inside = true;
      for (let p = 0; p < view.planeCount && inside; p++) {
        const a = view.planes[p * 4], b = view.planes[p * 4 + 1], c = view.planes[p * 4 + 2];
        inside = a * box[o + (a >= 0 ? 0 : 3)] + b * box[o + (b >= 0 ? 1 : 4)] + c * box[o + (c >= 0 ? 2 : 5)] + view.planes[p * 4 + 3] >= -radius;
      }
      const f = Math.pow(saturate(1 - (dist - near) / (far - near)), 1.5) * this.density;
      const cnt = Math.min(this.count[c2], Math.ceil(this.count[c2] * Math.min(1, f * 1.1 + 0.02)));
      if (!cnt) continue;
      const { words, pos } = this.roots[c2];
      this._reserve(this.visible + cnt);
      const out = this.stream;
      // The two batches grow towards one another in the same staging array.
      let front = (this.visible - this.simple) * 4, back = out.length - this.simple * 4;
      for (let i = 0; i < cnt * 4; i += 4) {
        const x = pos[i], y = pos[i + 1], z = pos[i + 2];
        const px = x - P[0], py = y - P[1], pz = z - P[2];
        const prm = words[i + 3], d2 = px * px + py * py + pz * pz;
        if (d2 > limit[prm & 255]) continue;
        if (!inside && !sphereInFrustum(view.planes, view.planeCount, x, y, z, radius)) continue;
        const ring = d2 < mid2 ? 0 : 1;
        if (d2 < close2 && closeCount[ring] < MAX_CLOSE) {
          const j = (ring * MAX_CLOSE + closeCount[ring]++) * 4;
          closeRoots[j] = words[i]; closeRoots[j + 1] = words[i + 1]; closeRoots[j + 2] = words[i + 2]; closeRoots[j + 3] = prm;
          continue;
        }
        const h = 0.02 + ((prm >>> 8) & 63) * (0.5 / 63);
        const switchAt = h * pxPerMetre * (0.285 + ((prm >>> 14) & 63) * 0.0012);
        // Only the motion transverse to the sightline broadens the silhouette.
        const along = px * tx + py * ty + pz * tz;
        const radius2 = d2 + Math.min(6 * d2, motionK * Math.max(0, sweep2 - along * along / Math.max(d2, 1)));
        let j;
        if (radius2 > switchAt * switchAt && d2 > 10 * 10) { back -= 4; j = back; }
        else { j = front; front += 4; }
        out[j] = words[i]; out[j + 1] = words[i + 1]; out[j + 2] = words[i + 2]; out[j + 3] = prm;
      }
      this.simple = (out.length - back) / 4;
      this.visible = front / 4 + this.simple;
    }
    // (a wide verge's chunk is ten thousand tufts: it has the frame to itself)
    const wide = this.count[chunk0] > 3000;
    if (near0 < Infinity) this._generate(chunk0);
    if (near1 < Infinity && !wide) this._generate(chunk1);
    for (const ring of [0, 1]) if (closeCount[ring]) gpu.device.queue.writeBuffer(this.closeBuf, ring * MAX_CLOSE * 16, closeRoots, ring * MAX_CLOSE * 4, closeCount[ring] * 4);
    if (!this.visible && !closeCount[0] && !closeCount[1]) return;
    const full = this.visible - this.simple;
    if (full) gpu.device.queue.writeBuffer(this.buf, 0, this.stream, 0, full * 4);
    if (this.simple) gpu.device.queue.writeBuffer(this.buf, full * 16, this.stream, this.stream.length - this.simple * 4, this.simple * 4);
    this.u.set([near, far, this.density, this.blades, this.close.near, this.close.far, this.close.verge, this.blades]);
    gpu.device.queue.writeBuffer(this.ubo, 0, this.u);
  }

  draw(pass, kind) {
    const [inner, outer] = this.closeCount, { close, blades } = this;
    if (kind !== 'gbuffer' || !(this.visible + inner + outer)) return;
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(1, this.group);
    pass.setIndexBuffer(this.index, 'uint16');
    pass.setVertexBuffer(0, this.closeBuf);
    if (inner) pass.drawIndexed(close.verge * 9, inner);
    if (outer) pass.drawIndexed(bladesAt(close, close.mid, blades, close.verge) * 9, outer, 0, 0, MAX_CLOSE);
    pass.setVertexBuffer(0, this.buf);
    const full = this.visible - this.simple;
    if (full) pass.drawIndexed(this.blades * 9, full);
    if (this.simple) pass.drawIndexed(this.blades * 3, this.simple, MAX_BLADES * 9, 0, full);
  }
}

export { Grass, MAX_CLOSE, bladesAt };
