// Forest: procedurally grown trees, hedges and undergrowth (see vegetation/treegen.js), placed from the baked forest
// density with species patches, clearings, graded edges and litter near the track. Every plant lives in one storage
// buffer; a compute pass sorts the visible ones each frame into per-view, per-type, per-LOD lists that are drawn with
// indirect draws: full mesh near and hemi-octahedral impostors (baked on the GPU at load from the full mesh: albedo,
// normal, depth) in the distance for trees, full and reduced mesh for the undergrowth, with dithered cross-fades.
import { layoutGroup, gpu, shader, FULLSCREEN_VS, renderPipeline, computePipeline, computePassPipeline, buffer, uniformBuffer, sampler, bindGroup, bindLayout, pipelineLayout } from '../../gpu/device.js';
import { MIRROR_SLOTS } from '../../render/mirrors.js';
import { albedoEncoder, paintAlbedo } from '../../gpu/albedo.js';
import { frameBindGroupLayout, gbufferPipeline, DEPTH_MAIN, depthShadow, shadowPrimitive, VERTEX_LAYOUT, V } from '../../render/common.js';
import { createFoliageTextures, buildMips, downsamplePipeline, createAlbedoNormalPair, createMsaaTargets, msaaResolvePass, FOLIAGE_TRANS, LEAF_ROUGH } from './foliagetex.js';
import { inPieces } from '../../core/pieces.js';
import { growVegetation } from './treegen.js';
import { VEG_WGSL, IMP_WGSL, CROWN_DEPTH, CULL_WGSL, IMP, OUTLINE, LEAF_THIN, MAX_TYPES, VIEWS, LOD_BASE, BLOCKS, MESH_LIMIT } from './shaders.js';
import { TERRAIN, blocked } from '../terrain/terraingen.js';
import { cross } from '../geom.js';
import { mulberry32, hash2, smoothstep, clamp } from '../../core/math.js';

const TYPE_FLOATS = 28;        // floats per type in the type table (seven vec4)
const DRAW_STRIDE = 256;
// WebGPU's dynamic offset overload can read one element of this table.
// A busy forest submits hundreds of draws across cascades and rear views.
const OFFSETS = Uint32Array.from({ length: Math.max(BLOCKS + MIRROR_SLOTS * 5, IMP.F ** 2) * MAX_TYPES }, (_, i) => i * DRAW_STRIDE);
const CULL_BYTES = 640 + MIRROR_SLOTS * 16;
// per quality: LOD distance scale of the trees and of the undergrowth, undergrowth density
const QUALITY = { low: [0.7, 0.55, 0.35], medium: [0.8, 0.75, 0.7], high: [1, 1, 1], ultra: [1.5, 1.4, 1] };

function vnoise(x, z) {
  const ix = Math.floor(x), iz = Math.floor(z), fx = x - ix, fz = z - iz;
  const u = fx * fx * (3 - 2 * fx), v = fz * fz * (3 - 2 * fz);
  const a = hash2(ix, iz), b = hash2(ix + 1, iz), c = hash2(ix, iz + 1), d = hash2(ix + 1, iz + 1);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}
// The hemi-octahedral frame directions are identical for every species.
// Only the crown's projected height and radius depend on the tree.
const FRAMES = Array.from({ length: IMP.F ** 2 }, (_, i) => {
  const tx = (i % IMP.F) / (IMP.F - 1) * 2 - 1, ty = Math.floor(i / IMP.F) / (IMP.F - 1) * 2 - 1;
  const x = (tx + ty) / 2, z = (tx - ty) / 2, y = Math.max(0, 1 - Math.abs(x) - Math.abs(z));
  const len = Math.hypot(x, y, z), d = [x / len, y / len, z / len], l = Math.hypot(d[2], d[0]);
  const right = l > 1e-4 ? [d[2] / l, 0, -d[0] / l] : [1, 0, 0];
  return { basis: [...right, 0, ...cross(d, right), 0, ...d, 0], sin: d[1], cos: Math.sqrt(Math.max(0, 1 - d[1] ** 2)) };
});

class Trees {
  constructor(track, sampler_) {
    this.track = track; this.sampler = sampler_;
    this.env = track.def.env.trees.species || 'alpine';
    this.k = QUALITY.high;
    this.ready = false;
  }
  setQuality(q) { this.k = QUALITY[q] || QUALITY.high; }

  // ---- placement --------------------------------------------------------------------------------------------------
  // (a job: core/pieces.js)
  *_place(types) {
    const T = TERRAIN, sm = this.sampler, track = this.track, env = this.env, TS = track.def.env.trees;
    const roles = {};
    types.forEach(({ def }, i) => (roles[def.role] ??= []).push(i));
    const pick = (role, r) => { const l = roles[role]; return l[Math.min(l.length - 1, Math.floor(r * l.length))]; };
    const per = types.map(() => []);
    const add = (t, x, y, z, yaw, scale, seed, tint) => {
      const road = track.surveyRoad;
      if (road && (road.pitAt(x, z, null, 6.5) || road.cover(x, z) !== 0)) return;
      // The grass in the closed GP loop is an open service area.
      const clearing = TS.clearing;
      if (clearing && (x-clearing[0])**2+(z-clearing[1])**2 < clearing[2]**2) return;
      per[t].push(x, y, z, yaw, scale, t, seed, tint);
    };
    const rnd = mulberry32(90210);
    // Draw a fixed number per candidate. Rejecting one root must not move the rest of the circuit.
    const info = {}, loc = {};
    const melezes = TS.larches ? [track.sOf(TS.larches[0]), track.sOf(TS.larches[1])] : [0, -1];
    const okGround = (x, z, minBeyond) => {
      if (!sm.info(x, z, info) || info.beyond < minBeyond || blocked(x, z) || sm.paved(x, z) > 0.1) return NaN;
      if (TS.reach && info.beyond > TS.reach) return NaN;
      const y = sm.height(x, z);
      if (y < T.lakeLevel + 2.2) return NaN;
      const g1 = sm.height(x + 2, z) - y, g2 = sm.height(x, z + 2) - y;
      if (g1 * g1 + g2 * g2 > 2.6) return NaN;
      return y;
    };
    // The mantle of a wood: a closed belt of thickets along its rim, waist to twice head high and as uneven as the light
    // they got, brambles running out of it into the grass. ox, oz: the way out of the wood; a hedgerow has none.
    const mantle = (x, z, ox, oz) => {
      const under = mulberry32(731041 ^ Math.imul(Math.floor(4 * x), 8191) ^ Math.floor(4 * z));
      // the rim runs along the axis on which the wood goes on both ways
      let along = 0, most = -1;
      for (let k = 0; k < 4; k++) {
        const a = k * Math.PI / 4, c = Math.cos(a) * 7, s = Math.sin(a) * 7, m = Math.min(sm.forest(x + c, z + s), sm.forest(x - c, z - s));
        if (m > most + 0.02) { most = m; along = a; }
      }
      const put = (role, out, scale, sink, minBeyond) => {
        const side = (under() - 0.5) * 4, px = x + ox * out + Math.cos(along) * side, pz = z + oz * out + Math.sin(along) * side, y = okGround(px, pz, minBeyond);
        if (Number.isFinite(y)) add(pick(role, under()), px, y - sink, pz, -along + (under() - 0.5) * 0.9 + (under() < 0.5 ? Math.PI : 0), scale, under(), under());
      };
      const age = vnoise(x / 17 + 4.7, z / 17 + 9.2);
      put('thicket', 0.5 + 2 * under(), 0.5 + 0.7 * age + 0.3 * under(), 0.1, 7.5);
      if (under() < 0.6) put('thicket', -2.5 * under(), 0.8 + 0.7 * under(), 0.1, 7.5);
      for (let k = 0; k < 3; k++) if (under() < 0.75) put('bush', 1.5 + 3 * under() * under() + 1.5 * age, 0.6 + 0.9 * under(), 0.08, 6.5);
      if (roles.sapling && under() < 0.35) put('sapling', 1 + 4 * under(), 0.35 + 0.75 * under(), 0.05, 7.5);
    };
    // the kind of tree a stand has at a place; rim: whether it grew up in the light
    const kind = (x, z, y, rim, r) => {
      if (env === 'alpine') {
        // spruce, with fir in patches and larch along the larch valley and on open ground; beech on the low ground
        const beech = vnoise(x / 130 + 6.1, z / 130 + 2.3) * smoothstep(T.lakeLevel + 60, T.lakeLevel + 25, y);
        if (beech > 0.6 && r > 0.25) return rim ? 'broadEdge' : 'broad';
        let larch = rim ? 0.15 : 0.05;
        if (info.beyond < 240) { track.locate(x, z, -1, loc); if (loc.s > melezes[0] && loc.s < melezes[1]) larch = 0.55; }
        if (y > 45) larch += Math.min(0.3, (y - 45) / 200);
        const sp = r < larch ? 'larch' : vnoise(x / 95 + 1.7, z / 95 + 4.2) > 0.6 && r < larch + 0.7 ? 'fir' : 'spruce';
        return rim ? sp + 'Edge' : sp;
      }
      const grove = vnoise(x / 70 + 11, z / 70 + 5);
      if (r < (rim ? 0.24 : 0.09)) return 'birch';
      const dark = env === 'upland' ? 'spruce' : 'pine', share = env === 'upland' ? smoothstep(0.42, 0.56, grove) * 0.93 : 0.85 - smoothstep(0.27, 0.71, grove) * 0.6;
      const sp = hash2(Math.floor(x), Math.floor(z)) < share * (rim && env !== 'upland' ? 0.6 : 1) ? dark : 'broad';
      return rim ? sp + 'Edge' : sp;
    };
    const spacing = 5.2, n = Math.floor(T.nearSize / spacing);
    for (let j = 0; j < n; j++, yield) for (let i = 0; i < n; i++) {
      const x = T.nearOrigin[0] + (i + rnd()) * spacing, z = T.nearOrigin[1] + (j + rnd()) * spacing;
      const r1 = rnd(), r2 = rnd(), r3 = rnd(), tint = rnd(), r5 = rnd(), yaw = rnd() * 6.283;
      if (TS.ellipse) {
        const ex = (x - T.center[0]) / TS.ellipse, ez = (z - T.center[1]) / TS.ellipse;
        if (ex * ex + ez * ez > 1) continue;
      }
      const dens = sm.forest(x, z);
      const lone = hash2(Math.floor(x / 37), Math.floor(z / 37)) > 0.86 ? 0.05 : 0.004;
      if (r1 > dens * 0.92 + lone) continue;
      // (clearings inside the stands, with their graded edges, are in the baked density: terraingen.js FOREST_FS)
      const y = okGround(x, z, 7.5);
      if (!Number.isFinite(y)) continue;
      // how open is the ground around (edge-grown trees keep their branches low)
      const fx1 = sm.forest(x + 9, z), fx0 = sm.forest(x - 9, z), fz1 = sm.forest(x, z + 9), fz0 = sm.forest(x, z - 9);
      const around = (fx1 + fx0 + fz1 + fz0) / 4;
      const open = Math.max(1 - around * 1.15, info.beyond < 22 ? 0.5 : 0);
      // seed: fraction random, integer part how deep inside a stand the tree stands (0..7: sky hidden low down)
      const interior = Math.max(0, Math.min(1, (around - 0.4) / 0.45)) * (info.beyond < 16 ? 0.35 : 1);
      const seed = r5 * 0.999 + Math.round(interior * 7);
      if (env !== 'alpine' && dens > 0.45 && around < 0.42) {
        // hedgerow: thickets end to end, a tree now and then, poplar lines along some
        const poplars = roles.poplar && hash2(Math.floor(x / 160), Math.floor(z / 160)) > 0.84;
        if (poplars && r2 < 0.5) add(pick('poplar', r3), x, y - 0.15, z, yaw, 0.8 + 0.3 * r3, seed, tint);
        else if (r2 < 0.09) add(pick('broadEdge', r3), x, y - 0.15, z, yaw, 0.65 + 0.4 * r3, seed, tint);
        mantle(x, z, 0, 0);
        continue;
      }
      const alone = dens < 0.25, rim = alone || open > 0.28;
      const role = alone && env !== 'alpine' ? 'broadEdge' : kind(x, z, y, rim, r2);
      // trees of a stand are much of an age; along its rim and in the open they come at every one
      const sc = alone ? 0.5 + 0.55 * r3 : rim ? 0.5 + 0.55 * Math.sqrt(r3) : 0.66 + 0.3 * vnoise(x / 60 + 2.2, z / 60 + 7.1) + 0.26 * Math.sqrt(r3);
      add(pick(role, r1 / (dens * 0.92 + lone)), x, y - 0.18, z, yaw, sc, seed, tint);
      if (alone ? r5 < 0.3 : around < (rim ? 0.97 : 0.8)) {
        const gx = fx0 - fx1, gz = fz0 - fz1, gl = Math.hypot(gx, gz) || 1;
        mantle(x, z, gx / gl, gz / gl);
      }
    }
    // ---- undergrowth and litter in a band behind the barriers, where the driver sees it
    const tr = track, step = 2.6;
    const rsm = mulberry32(4711);
    for (let s = 0; s < tr.length; s += step, yield) {
      const i = Math.min(tr.n - 1, Math.floor(s / tr.ds));
      for (let side = 0; side < 2; side++) {
        const sg = side === 0 ? 1 : -1, edgeD = tr.wall[side][i];
        for (let q = 0; q < 8; q++) {
          const b = 6.5 + 40 * Math.pow(rsm(), 1.6), along = (rsm() - 0.5) * step;
          const d = sg * (edgeD + b);
          const x = tr.px[i] + tr.lx[i] * d - tr.lz[i] * along, z = tr.pz[i] + tr.lz[i] * d + tr.lx[i] * along;
          const ra = rsm(), rb = rsm(), rc = rsm(), chance = rsm(), yaw = rsm(), seed = rsm(), tint = rsm();
          const dens = sm.forest(x, z);
          if (dens < 0.25) continue;
          // plants grow in patches
          const patch = vnoise(x / 13 + 5.3, z / 13 + 1.1);
          if (chance > smoothstep(0.25, 0.7, patch) + 0.15) continue;
          const isSapling = dens >= 0.35 && ra >= 0.6 && ra < 0.68 && roles.sapling;
          const y = okGround(x, z, isSapling ? 7.5 : 6.5);
          if (!Number.isFinite(y)) continue;
          let t = -1, sc = 1, sink = 0.05;
          if (dens < 0.35) { t = pick('bush', rb); sc = 0.6 + 0.6 * rc; }
          else if (ra < 0.42) { t = pick('fern', rb); sc = 0.7 + 0.6 * rc; }
          else if (ra < 0.6) { t = pick('bush', rb); sc = 0.6 + 0.7 * rc; }
          else if (isSapling) { t = pick('sapling', rb); sc = 0.45 + 0.8 * rc; }
          else if (ra < 0.72) { t = pick('log', rb); sc = 0.6 + 0.6 * rc; sink = 0.12; }
          else if (ra < 0.78) { t = pick('stump', rb); sc = 0.7 + 0.6 * rc; sink = 0.08; }
          else if (ra < 0.84 && roles.rock) { t = pick('rock', rb); sc = 0.35 + 1.1 * rc * rc; sink = 0.25 * sc; }
          else { t = pick('fern', rb); sc = 0.6 + 0.5 * rc; }
          add(t, x, y - sink, z, yaw * 6.283, sc, seed, tint);
        }
      }
    }
    // Broken field boundaries along the country roads. A run follows the
    // side of the field (independent of the width of the paved shoulder).
    // Keep a separate seed so changing this layer never moves the woods.
    const field = mulberry32(62579);
    for (const [start, end] of TS.fieldEdges || []) for (const sign of [-1, 1]) {
      let s = start + field() * 45;
      for (; s < end; yield) {
        const span = 68 + field() * 145, d = 27 + field() * 29, turn = field() * 0.12 - 0.06;
        const h = 0.5 + field() * 0.35, oak = field() * span;
        for (let u = 0; u < span && s + u < end; u += 4.2) {
          const i = Math.floor((s + u) / tr.ds);
          const w = sign * (d + u * turn + 1.4 * (field() - 0.5));
          const x = tr.px[i] + tr.lx[i] * w, z = tr.pz[i] + tr.lz[i] * w;
          const chance = field(), scale = field(), type = field(), yaw = field(), seed = field(), tint = field();
          if (sm.forest(x, z) > 0.22 || chance < 0.095) continue;
          const y = okGround(x, z, 11);
          if (!Number.isFinite(y)) continue;
          const tree = Math.abs(u - oak) < 2.1;
          const size = tree ? 0.61 + scale * 0.25 : h * (0.62 + scale * 0.55 + 0.16 * Math.sin(u * 0.19));
          add(pick(tree ? 'broadEdge' : 'thicket', type), x, y - 0.1, z, Math.atan2(-tr.lx[i], -tr.lz[i]) + (yaw - 0.5) * 0.6, size, seed, tint);
        }
        s += span + 15 + field() * 63;
      }
    }
    return per;
  }

  // farDepth: view of the renderer's depth pyramid (render/fardepth.js)
  // Placement is already grouped by species. Upload directly and keep only the
  // trees and tall hedges until the reflection grid is built.
  _upload(per) {
    let count = 0, tall = 0;
    const typeBase = per.map((a, t) => {
      const base = count;
      count += a.length / 8;
      if (this.types[t].def.imp) tall += a.length;
      return base;
    });
    this.count = count;
    const trees = new Float32Array(tall);
    // The longest mesh band ends before 221 m even on Ultra
    // (130 + 7 m for rocks, ×1.4 ×1.15). It fits in at most 3 × 3
    // cells around the eye. Reserve room for the densest nine.
    const cells = new Map();
    this.instBuf = buffer('veg-instances', Math.max(1, count) * 32, GPUBufferUsage.STORAGE, dest => {
      const inst = new Float32Array(dest);
      let cursor = 0;
      per.forEach((a, t) => {
        const start = typeBase[t] * 8;
        inst.set(a, start);
        for (let j = start; j < start + a.length; j += 8) {
          const key = Math.floor(inst[j] / MESH_LIMIT) * 65536 + Math.floor(inst[j + 2] / MESH_LIMIT);
          cells.set(key, (cells.get(key) || 0) + 1);
        }
        if (this.types[t].def.imp) {
          trees.set(inst.subarray(start, start + a.length), cursor);
          cursor += a.length;
        }
      });
    });
    this.poseCount = [...cells.values()].sort((a, b) => b - a).slice(0, 9).reduce((a, b) => a + b, 0);
    return { typeBase, trees };
  }

  async init(farDepth, main) {
    this.tallFrom = -1;
    const d = gpu.device;
    const ft = await createFoliageTextures(), veg = await inPieces(growVegetation(this.env));
    this.types = veg.types; this.quadFirst = veg.quadFirst; this.hull = veg.hull;
    this.mesh = veg.mb.upload('vegetation');
    const { typeBase, trees } = this._upload(await inPieces(this._place(this.types)));
    const N = this.count;
    // One packed plant index and fade per list entry. The main and
    // mirror submissions reuse both the list storage and the sway records.
    const outline = Math.ceil(BLOCKS * Math.max(1, N) / 64) * 64; // 256-byte binding alignment
    const rows = IMP.F * IMP.F * (IMP.ROWS + 1);
    // ---- per-type table
    let layer = 0;
    const tdata = new Float32Array(MAX_TYPES * TYPE_FLOATS);
    this.types.forEach((ty, t) => {
      const { def, P, bounds: b } = ty, leaf = P.layer, [near, far] = def.lod;
      ty.layer = def.imp ? layer++ : -1;
      // Mesh to impostor for trees, full to reduced to culled for small
      // plants. The second shadow cascade also uses thinned branches.
      const lod = def.imp ? [near, near, near * 0.2, near * 0.2] : [near, far, 6, 14];
      ty.tone = [...(P.bark || [0.8, 0.7, 0.6]), FOLIAGE_TRANS[leaf] ?? 0];
      // Match the mesh's average transmission and roughness in the atlas.
      const thin = leaf === undefined ? 1 : LEAF_THIN[0] + (LEAF_THIN[1] - LEAF_THIN[0]) * ft.thinness[leaf];
      tdata.set([...lod, b.rh, b.y0, b.y1, ty.layer, ...ty.tone,
        typeBase[t], def.shadow, LEAF_ROUGH[leaf] ?? 0.5, +!def.imp, ...b.prof, ...b.stem, thin], t * TYPE_FLOATS);
    });
    this.impLayers = layer;
    this.visBuf = buffer('veg-visible', (outline + rows * layer) * 4, GPUBufferUsage.STORAGE);
    this.poses = buffer('veg-sway', Math.max(1, this.poseCount) * 32, GPUBufferUsage.STORAGE);
    this.typeBuf = buffer('veg-types', tdata, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const du = this._drawTables(N, typeBase, outline, rows);
    this.argsBuf = buffer('veg-args', this.argsTemplate, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
    this.drawBuf = buffer('veg-draw', du, GPUBufferUsage.UNIFORM);
    this.cullU = uniformBuffer('veg-cull', CULL_BYTES);
    this.cullData = new ArrayBuffer(CULL_BYTES);
    this.cullF32 = new Float32Array(this.cullData);
    this.cullU32 = new Uint32Array(this.cullData);
    // ---- impostor atlases
    const F = IMP.F, AW = F * IMP.FW, AH = F * IMP.FH;
    ({ albedo: this.impA, normal: this.impN } = createAlbedoNormalPair('veg-imp', AW, AH, Math.max(1, layer), 5));

    // ---- pipelines
    const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    this.layout = bindLayout({
      label: 'veg',
      entries: [
        { binding: 0, visibility: VF, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 16 } },
        ...[1, 2, 3].map(binding => ({ binding, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } })),
        { binding: 4, visibility: VF, buffer: { type: 'uniform' } },
        ...[5, 6, 7, 8].map((binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, texture: { viewDimension: '2d-array' } })),
        { binding: 9, visibility: GPUShaderStage.FRAGMENT, sampler: {} },
      ],
    });
    const arrayView = t => t.createView({ dimension: '2d-array' });
    const group = (impA, impN) => layoutGroup(this.layout, [
      { buffer: this.drawBuf, size: 16 }, this.poses, this.instBuf, this.visBuf, this.typeBuf,
      ...[ft.albedo, ft.normal, impA, impN].map(arrayView), sampler('anisoClamp'),
    ]);
    this.group = group(this.impA, this.impN);
    this.bakeLayout = bindLayout({ label: 'veg-bake', entries: [{ binding: 0, visibility: VF, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 80 } }] });
    const vm = shader('vegetation', VEG_WGSL), im = shader('impostors', IMP_WGSL), cm = shader('veg-cull', CULL_WGSL);
    const layout = pipelineLayout(frameBindGroupLayout(), this.layout);
    const bakeLayout = pipelineLayout(frameBindGroupLayout(), this.layout, this.bakeLayout);
    const cull = async mirrors => {
      const pipe = await computePipeline({ label: mirrors ? 'veg-rear' : 'veg-cull',
        layout: 'auto', compute: { module: cm, entryPoint: 'cull', constants: { mirrors } } });
      const group = bindGroup(pipe, 0, [this.cullU, this.instBuf, this.visBuf, this.argsBuf, this.typeBuf, farDepth, this.poses, main.ubo]);
      return { pipe, group };
    };
    const shadow = (label, module, vs, fs, buffers) => renderPipeline({
      label, layout, vertex: { module, entryPoint: vs, buffers }, fragment: { module, entryPoint: fs, targets: [] },
      primitive: shadowPrimitive(), depthStencil: depthShadow(4, 3),
    });
    const impostor = (label, fs) => gbufferPipeline(label, layout, im, { buffers: [], vs: 'vs_imp', fs });
    const depth = shader('veg-depth', FULLSCREEN_VS + CROWN_DEPTH);
    [this.pipeMG, this.pipeMS, this.pipeIG, this.pipeIF, this.pipeIS, this.pipeBake, this.mainCull, this.rearCull,
      this.trimPipe, this.visiblePipe, this.depthPipe, this.downPipe, this.encode] = await Promise.all([
      gbufferPipeline('veg-gbuffer', layout, vm),
      shadow('veg-shadow', vm, 'vs_shadow', 'fs_shadow', [VERTEX_LAYOUT]),
      impostor('veg-imp', 'fs_imp'), impostor('veg-imp-far', 'fs_imp_far'),
      shadow('veg-imp-shadow', im, 'vs_imp', 'fs_imp_shadow', []),
      renderPipeline({ label: 'veg-bake', layout: bakeLayout, vertex: { module: vm, entryPoint: 'vs_bake', buffers: [VERTEX_LAYOUT] },
        fragment: { module: vm, entryPoint: 'fs_bake', targets: [{ format: 'rgba8unorm-srgb' }, { format: 'rgba8unorm' }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' }, multisample: { count: 4 } }),
      cull(0), cull(1), computePassPipeline('veg-outline', OUTLINE, 'trim'),
      impostor('veg-visible', 'fs_imp_visible'),
      renderPipeline({ label: 'veg-depth', layout: 'auto', vertex: { module: depth, entryPoint: 'vs_full' },
        fragment: { module: depth, entryPoint: 'fs_depth', targets: [] }, depthStencil: { ...DEPTH_MAIN, depthCompare: 'always' } }),
      downsamplePipeline(true), albedoEncoder(),
    ]);
    this.baked = !layer;
    if (layer) {
      this.dummy = d.createTexture({ label: 'veg-dummy', format: 'rgba8unorm', size: [1, 1, 1], usage: GPUTextureUsage.TEXTURE_BINDING });
      this.bakeVegGroup = group(this.dummy, this.dummy);
      this.trimGroup = bindGroup(this.trimPipe, 0, [arrayView(this.impN), { buffer: this.visBuf, offset: outline * 4 }]);
      this._bakeUniforms();
    }
    this.ready = true;
    return { types: this.types.map(t => t.bounds), origin: TERRAIN.nearOrigin, size: TERRAIN.nearSize, trees };
  }

  _bakeUniforms() {
    // impostor frame uniforms: per impostor type and frame, the frame basis and extents
    const bk = new Float32Array(this.impLayers * FRAMES.length * DRAW_STRIDE / 4);
    for (const { layer, bounds: b, tone } of this.types) {
      if (layer < 0) continue;
      const hx = b.rh * 1.03 + 0.05, height = b.y1 - b.y0, cy = (b.y0 + b.y1) / 2, radius = Math.hypot(b.rh, height / 2);
      FRAMES.forEach(({ basis, sin, cos }, i) => {
        const hy = 0.5 * (height * cos + 2 * b.rh * sin) * 1.03 + 0.05;
        bk.set([...basis, hx, hy, cy, radius, ...tone], (layer * FRAMES.length + i) * DRAW_STRIDE / 4);
      });
    }
    this.bakeBuf = buffer('veg-bake-u', bk, GPUBufferUsage.UNIFORM);
    this.bakeGroup = layoutGroup(this.bakeLayout, [{ buffer: this.bakeBuf, size: 80 }]);
  }

  // Renders every impostor type from F x F directions into its atlas layer (4x MSAA, a random share of the samples per card), then mips.
  _bake(frameGroup) {
    const d = gpu.device, F = IMP.F, AW = F * IMP.FW, AH = F * IMP.FH;
    const paint = paintAlbedo(this.impA, this.encode), msaa = createMsaaTargets(AW, AH);
    const enc = d.createCommandEncoder();
    for (const ty of this.types) {
      if (ty.layer < 0) continue;
      const pass = msaaResolvePass(enc, msaa, paint, this.impN, ty.layer, [0.035, 0.06, 0.03, 0.6], [0.5, 0.5, 0.5, 0]);
      pass.setPipeline(this.pipeBake);
      pass.setBindGroup(0, frameGroup);
      pass.setBindGroup(1, this.bakeVegGroup, OFFSETS, 0, 1);
      pass.setVertexBuffer(0, this.mesh.vb); pass.setIndexBuffer(this.mesh.ib, 'uint32');
      const r = ty.ranges[0];
      for (let j = 0; j < F; j++) for (let i = 0; i < F; i++) {
        pass.setViewport(i * IMP.FW, j * IMP.FH, IMP.FW, IMP.FH, 0, 1);
        pass.setBindGroup(2, this.bakeGroup, OFFSETS, ty.layer * F * F + j * F + i, 1);
        pass.drawIndexed(r.count, 1, r.first, 0, 0);
      }
      pass.end();
      buildMips(enc, this.downPipe, paint, this.impN, ty.layer);
    }
    const trim = enc.beginComputePass({ label: 'veg-outline' });
    trim.setPipeline(this.trimPipe); trim.setBindGroup(0, this.trimGroup);
    trim.dispatchWorkgroups(F * F, IMP.ROWS + 1, this.impLayers); trim.end();
    d.queue.submit([enc.finish()]);
    this.trimGroup = null;
    paint.destroy();
    for (const t of [msaa.msA, msaa.msN, msaa.msD]) t.destroy();
    this.bakeBuf.destroy(); this.dummy.destroy();
    this.bakeBuf = this.dummy = this.bakeVegGroup = this.bakeGroup = null;
    this.baked = true;
  }

  prepare(renderer, view) { this._prepare(renderer, view, renderer.lodScale); }
  // Slots are contiguous by LOD then type. A mirror needs its own far list
  // but no shadow lists. Only the small, immutable draw uniforms coexist.
  _drawTables(N, typeBase, outline, rows) {
    const nT = this.types.length, main = BLOCKS * nT, rear = MIRROR_SLOTS * 5 * nT;
    this.argsTemplate = new Uint32Array(main * 5 + 5);
    this.argsTemplate[main * 5 + 1] = 3;    // draw the crown-depth triangle if the cull kept a main impostor
    this.mirrorArgs = new Uint32Array(rear * 5 + 1);
    const du = new Uint32Array((main + rear) * DRAW_STRIDE / 4);
    for (let i = 0; i < main + rear; i++) {
      const mirror = i >= main, slot = mirror ? i - main : i;
      const b = Math.floor(slot / nT), t = i % nT, ty = this.types[t];
      let v = 0;
      if (!mirror) while (v + 1 < VIEWS && b >= LOD_BASE[v + 1] + (v >= 2)) v++;
      const level = mirror ? b % 5 : b - LOD_BASE[v], l = Math.min(level, 2);
      const r = l < 2 ? ty.ranges[l] : v || level > 2 ? { first: this.quadFirst, count: 6 } : this.hull;
      (mirror ? this.mirrorArgs : this.argsTemplate).set([r.count, 0, r.first, 0, 0], slot * 5);
      const shape = v && l === 2 ? outline + rows * ty.layer : +(level > 2);
      du.set([b * N + typeBase[t], l, v, shape], i * DRAW_STRIDE / 4);
    }
    return du;
  }

  prepareMirrors(renderer, list, lodScale) { this._prepare(renderer, renderer.main, lodScale, list); }

  _prepare(renderer, view, lodScale, mirrors) {
    if (!this.ready || !this.count) return;
    const d = gpu.device;
    if (!this.baked) this._bake(view.group);
    const k = this.k;
    this.mainView = renderer.main;
    const cam = view.pos;
    const f = this.cullF32, u = this.cullU32;
    // Bands follow the projected size of a plant (render resolution, field of view: renderer.lodScale), as selection
    // by screen-space error asks (Luebke et al. 2002, ch. 4); limited to 0.75..1.15 so native 4K or a narrow view
    // does not multiply the meshes drawn (the meshes in a band grow with the square of the scale: at 1.3, native 4K
    // cost 1 ms more in a forest).
    const ls = clamp(lodScale || 1, 0.75, 1.15);
    // w: impostors beyond the farthest cascade (no shadow map there) keep the card's depth (fs_imp_far)
    const sp = renderer.shadows.splits, farImp = sp[sp.length - 1] * 1.05;
    f[0] = cam[0]; f[1] = cam[1]; f[2] = cam[2]; f[3] = farImp;
    f[4] = k[0] * ls; f[5] = k[1] * ls; f[6] = k[2];
    // no shadow lists while the sun is down or for cached cascades not refreshed this frame
    const sunUp = !mirrors && view.data[V.sunDir + 3] > 0.5;
    this.cullPass = mirrors ? this.rearCull : this.mainCull;
    let mask = 0;
    if (sunUp) for (let i = 0; i < 4; i++) if (!renderer.shadows.refresh || renderer.shadows.refresh[i]) mask |= 1 << i;
    u[8] = this.count; u[9] = mirrors ? mirrors.length : sunUp ? VIEWS : 1; u[10] = this.types.length; u[11] = mask;
    for (let i = 0; i < VIEWS; i++) {
      const v = mirrors ? mirrors[i]?.mv : i ? renderer.shadows.views[i - 1] : view;
      const base = 12 + i * 24;
      if (v) f.set(v.planes, base);
      if (v && (!i || mirrors)) {
        // 48 pixels in metres at camera depth. Work relative to the main
        // eye for precision, with a separate offset for each tilted lens.
        const a = 156 + 4 * i, pixel = 96 / (v.projNJ[5] * v.height);
        let w = 0;
        for (let j = 0; j < 3; j++) {
          f[a + j] = pixel * v.data[V.camFwd + j];
          w += f[a + j] * (cam[j] - v.pos[j]);
        }
        f[a + 3] = w;
        // Each lens resolves its own set of branches. The initial broad
        // cut uses the largest range so it can never drop a smaller view.
        // Relax the main camera minimum gradually for small images. A
        // direct proportional cut loses whole branches against the sky.
        // At 0.1 the closest pair of fade bands is still 2.53 m apart,
        // safely above the 1 m minimum width assumed by lodInterval.
        const zoom = v.lodScale ?? ls;
        f[168 + i] = mirrors ? Math.min(ls, Math.max(zoom, clamp(Math.sqrt(2 * zoom), 0.1, 0.75))) / ls : 1;
      }
      for (let j = base + 4 * (v?.planeCount || 0); j < base + 24; j += 4) {
        f[j] = f[j + 1] = f[j + 2] = 0;
        f[j + 3] = 1;
      }
    }
    const tallFrom = renderer.shadows.tallFrom || 0;
    // At ~20 pixels per crown the extra geometry costs more than the empty corners.
    const trimThrough = renderer.shadows.res > 2048 ? 3 : 2;
    if (this.tallFrom !== tallFrom || this.trimThrough !== trimThrough) {
      this.trimThrough = trimThrough;
      this.tallFrom = tallFrom;
      this.types.forEach(({ def, ranges }, t) => {
        if (!def.imp) return;
        for (let v = 1; v < VIEWS; v++) {
          const stride = this.types.length * 5, slot = LOD_BASE[v] * stride + t * 5;
          for (let l = v >= 3 ? 1 : 0; l < 2; l++) this.argsTemplate[slot + l * stride] = v <= tallFrom ? ranges[l].woody : ranges[l].count;
          this.argsTemplate[slot + 2 * stride] = v <= trimThrough ? IMP.ROWS * 6 : 6;
          this.argsTemplate[slot + 2 * stride + 2] = this.quadFirst + (v <= trimThrough ? 6 : 0);
        }
      });
    }
    // occlusion against last frame's depth, unless the camera cut or the target was just made
    f.set(view.prevViewProjNJ, 12 + 120);
    f[148] = view.projNJ[0]; f[149] = view.projNJ[5]; f[150] = mirrors || renderer.resetHistory ? 0 : 1; f[151] = 2.0;
    const travel = k === QUALITY.ultra ? null : renderer.shutterTravel;
    f[152] = sp[2]; f[153] = this.tallFrom;
    f[154] = travel ? travel[0] : 0; f[155] = travel ? travel[2] : 0;
    d.queue.writeBuffer(this.cullU, 0, this.cullData);
    d.queue.writeBuffer(this.argsBuf, 0, mirrors ? this.mirrorArgs : this.argsTemplate);
  }

  // into the renderer's (or the mirrors') culling pass, after prepare
  cull(pass) {
    if (!this.ready || !this.count) return;
    pass.setPipeline(this.cullPass.pipe); pass.setBindGroup(0, this.cullPass.group);
    pass.dispatchWorkgroups(Math.ceil(this.count / 64));
  }

  // Once after the main view: the depth of the visible impostors, before the renderer builds its depth pyramid.
  finishDepth(renderer, enc) {
    if (!this.ready || !this.count || !this.impLayers) return;
    if (this.depthSrc !== renderer.depthView) {
      this.depthSrc = renderer.depthView;
      this.depthGroup = bindGroup(this.depthPipe, 0, [renderer.gViews[2], renderer.gViews[0]]);
    }
    const p = enc.beginRenderPass({ label: 'crown-depth', colorAttachments: [],
      depthStencilAttachment: { view: renderer.depthView, depthLoadOp: 'load', depthStoreOp: 'store' } });
    p.setPipeline(this.depthPipe); p.setBindGroup(0, this.depthGroup);
    p.drawIndirect(this.argsBuf, this.argsTemplate.byteLength - 16); p.end();
  }

  _draw(pass, slot, offset) {
    pass.setBindGroup(1, this.group, OFFSETS, offset + slot, 1);
    pass.drawIndexedIndirect(this.argsBuf, slot * 20);
  }

  draw(pass, kind, v, view) {
    if (!this.ready || !this.count) return;
    const shadow = kind === 'shadow', nT = this.types.length, mirror = !shadow && view?.isMirror;
    const base = mirror ? 5 * view.mirrorIndex : LOD_BASE[v], offset = mirror ? BLOCKS * nT : 0;
    pass.setVertexBuffer(0, this.mesh.vb);
    pass.setIndexBuffer(this.mesh.ib, 'uint32');
    pass.setPipeline(shadow ? this.pipeMS : this.pipeMG);
    const distant = shadow && v >= 3;
    for (let t = 0; t < nT; t++) {
      const { def } = this.types[t];
      if (shadow && (v - 1 > def.shadow || distant && def.imp)) continue;
      for (let l = distant ? 1 : 0; l < 2; l++) this._draw(pass, (base + l) * nT + t, offset);
    }
    // (no impostors in a cascade that leaves the crowns to the next one: shadows.js tallFrom)
    if (shadow && v - 1 < this.tallFrom) return;
    pass.setPipeline(shadow ? this.pipeIS : view === this.mainView ? this.visiblePipe : this.pipeIG);
    for (let level = 2; level <= (shadow ? 2 : 4); level++) {
      if (level === 4) pass.setPipeline(this.pipeIF);
      const first = (base + level) * nT;
      for (let t = 0; t < nT; t++) if (this.types[t].layer >= 0) this._draw(pass, first + t, offset);
    }
  }
}

export { Trees };
