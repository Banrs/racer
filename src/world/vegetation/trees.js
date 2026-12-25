// Forest: procedurally grown trees, hedges and undergrowth (see vegetation/treegen.js), placed from the baked forest
// density with species patches, clearings, graded edges and litter near the track. Every plant lives in one storage
// buffer; a compute pass sorts the visible ones each frame into per-view, per-type, per-LOD lists that are drawn with
// indirect draws: full mesh near and hemi-octahedral impostors (baked on the GPU at load from the full mesh: albedo,
// normal, depth) in the distance for trees, full and reduced mesh for the undergrowth, with dithered cross-fades.
import { gpu, shader, FULLSCREEN_VS, renderPipeline, computePipeline, buffer, uniformBuffer, sampler, bindGroup } from '../../gpu/device.js';
import { frameBindGroupLayout, gbufferTargets, DEPTH_MAIN, depthShadow, shadowPrimitive, VERTEX_LAYOUT, V } from '../../render/common.js';
import { createFoliageTextures, buildMips, downsamplePipeline, createAlbedoNormalPair, createMsaaTargets, msaaResolvePass, FOLIAGE_TRANS, LEAF_ROUGH } from './foliagetex.js';
import { inPieces } from '../../core/pieces.js';
import { growVegetation } from './treegen.js';
import { VEG_WGSL, IMP_WGSL, CROWN_DEPTH, CULL_WGSL, IMP, LEAF_THIN, MAX_TYPES, VIEWS } from './shaders.js';
import { TERRAIN, blocked } from '../terrain/terraingen.js';
import { cross } from '../geom.js';
import { mulberry32, hash2, smoothstep, clamp } from '../../core/math.js';

const TYPE_FLOATS = 28;        // floats per type in the type table (seven vec4)
const DRAW_STRIDE = 256;
const CULL_BYTES = 48 + 30 * 16 + 64 + 16 + 16;
// per quality: LOD distance scale of the trees and of the undergrowth, undergrowth density
const QUALITY = { low: [0.7, 0.55, 0.35], medium: [0.8, 0.75, 0.7], high: [1, 1, 1], ultra: [1.5, 1.4, 1] };

function vnoise(x, z) {
  const ix = Math.floor(x), iz = Math.floor(z), fx = x - ix, fz = z - iz;
  const u = fx * fx * (3 - 2 * fx), v = fz * fz * (3 - 2 * fz);
  const a = hash2(ix, iz), b = hash2(ix + 1, iz), c = hash2(ix, iz + 1), d = hash2(ix + 1, iz + 1);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}
// hemi-octahedral direction of frame (i, j) on an F x F grid
function hemiDec(u, v) {
  const tx = u * 2 - 1, ty = v * 2 - 1, px = (tx + ty) / 2, pz = (tx - ty) / 2;
  const y = Math.max(0, 1 - Math.abs(px) - Math.abs(pz)), l = Math.hypot(px, y, pz);
  return [px / l, y / l, pz / l];
}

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
    types.forEach((t, i) => { (roles[t.def.role] = roles[t.def.role] || []).push(i); });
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
    // Keep new understorey placements independent of the surveyed stands.
    const under = mulberry32(731041);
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
      const sp = rnd() < share * (rim && env !== 'upland' ? 0.6 : 1) ? dark : 'broad';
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
          const ra = rsm(), rb = rsm(), rc = rsm();
          const dens = sm.forest(x, z);
          if (dens < 0.25) continue;
          // plants grow in patches
          const patch = vnoise(x / 13 + 5.3, z / 13 + 1.1);
          if (rsm() > smoothstep(0.25, 0.7, patch) + 0.15) continue;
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
          add(t, x, y - sink, z, rsm() * 6.283, sc, rsm(), rsm());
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
          if (sm.forest(x, z) > 0.22 || field() < 0.095) continue;
          const y = okGround(x, z, 11);
          if (!Number.isFinite(y)) continue;
          const tree = Math.abs(u - oak) < 2.1;
          const size = tree ? 0.61 + field() * 0.25 : h * (0.62 + field() * 0.55 + 0.16 * Math.sin(u * 0.19));
          add(pick(tree ? 'broadEdge' : 'thicket', field()), x, y - 0.1, z, Math.atan2(-tr.lx[i], -tr.lz[i]) + (field() - 0.5) * 0.6, size, field(), field());
        }
        s += span + 15 + field() * 63;
      }
    }
    return per;
  }

  // farDepth: view of the renderer's depth pyramid (render/fardepth.js)
  async init(farDepth) {
    const d = gpu.device;
    const ft = await createFoliageTextures(), veg = await inPieces(growVegetation(this.env));
    this.foliage = ft;
    this.types = veg.types; this.quadFirst = veg.quadFirst; this.hull = veg.hull;
    this.mesh = veg.mb.upload('vegetation');
    const nT = this.types.length;
    // ---- instances, sorted by type
    const per = await inPieces(this._place(this.types));
    const counts = per.map((a) => a.length / 8), N = counts.reduce((a, b) => a + b, 0);
    this.count = N;
    const inst = new Float32Array(Math.max(1, N) * 8);
    const typeBase = [];
    let o = 0;
    for (let t = 0; t < nT; t++) { typeBase.push(o / 8); inst.set(per[t], o); o += per[t].length; }
    this.instBuf = buffer('veg-instances', inst, GPUBufferUsage.STORAGE);
    // the trees and tall hedges a reflection can meet (render/rtscene.js treeGrid): all but the undergrowth
    this.standing = {
      types: this.types.map((t) => t.bounds), origin: TERRAIN.nearOrigin, size: TERRAIN.nearSize,
      trees: inst.filter((v, i) => this.types[inst[(i & ~7) + 5]].def.imp),
    };
    // One cutoff word per plant, then three lists (full, reduced, impostor) per view: the main one and each cascade
    // (and a last block: main-view impostors beyond the shadow cascades)
    const visBlocks = 1 + 3 * VIEWS + 1;
    this.farBlock = visBlocks - 1;
    this.visBuf = buffer('veg-visible', visBlocks * Math.max(1, N) * 4, GPUBufferUsage.STORAGE);
    // ---- per-type table
    let layer = 0;
    const tdata = new Float32Array(MAX_TYPES * TYPE_FLOATS);
    this.types.forEach((ty, t) => {
      const def = ty.def, P = ty.P, b = ty.bounds;
      ty.layer = def.imp ? layer++ : -1;
      const small = !def.imp;
      // Trees go from the full mesh straight to the impostor (baked from the full mesh) at 70 m, at 1080p / 55 deg
      // (scaled by quality, size and renderer.lodScale in the cull pass), over a dithered band a fifth of that wide;
      // the shadow cascades draw them at the same LOD with the same dither, except that the two coarse cascades take
      // the reduced mesh, the same layout thinned (treegen.js), where the view has the full one. (The main view has no
      // reduced-mesh band: thinning changes the dappled light a crown lets through onto the trees nearer the camera,
      // and with the casters following the view the LOD error in motion would rise from 3.1 to 5.3.) Undergrowth:
      // full, reduced, then a fade-out.
      tdata.set(small ? [...def.lod, 6, 14] : [def.lod[0], def.lod[0], def.lod[0] * 0.2, def.lod[0] * 0.2], t * TYPE_FLOATS);
      tdata.set([b.rh, b.y0, b.y1, ty.layer], t * TYPE_FLOATS + 4);
      const bark = P.bark || [0.8, 0.7, 0.6];
      ty.tone = [bark[0], bark[1], bark[2], P.layer !== undefined ? FOLIAGE_TRANS[P.layer] : 0];       // bark colour, foliage translucency
      tdata.set(ty.tone, t * TYPE_FLOATS + 8);
      // misc.z: the foliage roughness vegSurface gives this type's leaves (shaders.js), for its impostor
      const rough = P.layer === undefined ? 0.5 : LEAF_ROUGH[P.layer];
      tdata.set([typeBase[t], def.shadow, rough, small ? 1 : 0], t * TYPE_FLOATS + 12);
      tdata.set(b.prof, t * TYPE_FLOATS + 16);
      tdata.set(b.stem, t * TYPE_FLOATS + 22);
      // the mean of what vegSurface reads texel by texel from the atlas, for the impostor
      tdata[t * TYPE_FLOATS + 24] = P.layer === undefined ? 1 : LEAF_THIN[0] + (LEAF_THIN[1] - LEAF_THIN[0]) * ft.thinness[P.layer];
    });
    this.impLayers = layer;
    this.typeBuf = buffer('veg-types', tdata, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    // ---- indirect args and per-draw uniforms: slot = (view * types + type) * 3 + lod
    const slots = (VIEWS + 1) * nT * 3;
    this.argsTemplate = new Uint32Array(slots * 5 + 4);
    this.argsTemplate[slots * 5] = 3;       // the crown-depth triangle, drawn when the cull keeps a main-view impostor
    const du = new Uint32Array(slots * DRAW_STRIDE / 4);
    for (let v = 0; v < VIEWS; v++) for (let t = 0; t < nT; t++) for (let l = 0; l < 3; l++) {
      // (impostors: the hull in the main view, a plain quad in the shadow maps, where the sun looks down on the crowns)
      const slot = (v * nT + t) * 3 + l, r = l < 2 ? this.types[t].ranges[l] : v ? { first: this.quadFirst, count: 6 } : this.hull;
      this.argsTemplate.set([r.count, 0, r.first, 0, 0], slot * 5);
      du.set([(1 + 3 * v + l) * N + typeBase[t], l, v, l === 2 && v > 0 ? 1 : 0], slot * DRAW_STRIDE / 4);
    }
    // the far main-view impostors (CULL_WGSL emitFar) have their own slots after the others
    for (let t = 0; t < nT; t++) {
      const slot = (VIEWS * nT + t) * 3;
      this.argsTemplate.set([6, 0, this.quadFirst, 0, 0], slot * 5);
      du.set([this.farBlock * N + typeBase[t], 2, 0, 1], slot * DRAW_STRIDE / 4);       // (w = 1: a plain quad, vs_imp)
    }
    this.argsBuf = buffer('veg-args', this.argsTemplate, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
    this.drawBuf = buffer('veg-draw', du, GPUBufferUsage.UNIFORM);
    this.cullU = uniformBuffer('veg-cull', CULL_BYTES);
    this.cullData = new ArrayBuffer(CULL_BYTES);
    this.cullF32 = new Float32Array(this.cullData);
    this.cullU32 = new Uint32Array(this.cullData);
    // ---- impostor atlases
    const F = IMP.F, AW = F * IMP.FW, AH = F * IMP.FH;
    this.impMips = 5;
    ({ albedo: this.impA, normal: this.impN } = createAlbedoNormalPair('veg-imp', AW, AH, Math.max(1, this.impLayers), this.impMips));
    this.dummy = d.createTexture({ label: 'veg-dummy', format: 'rgba8unorm', size: [1, 1, 1], usage: GPUTextureUsage.TEXTURE_BINDING });

    // ---- pipelines
    const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    this.layout = d.createBindGroupLayout({
      label: 'veg',
      entries: [
        { binding: 0, visibility: VF, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 16 } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: VF, buffer: { type: 'uniform' } },
        ...[5, 6, 7, 8].map((binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, texture: { viewDimension: '2d-array' } })),
        { binding: 9, visibility: GPUShaderStage.FRAGMENT, sampler: {} },
      ],
    });
    const group = (impA, impN) => d.createBindGroup({
      layout: this.layout,
      entries: [
        { binding: 0, resource: { buffer: this.drawBuf, size: 16 } },
        { binding: 2, resource: { buffer: this.instBuf } }, { binding: 3, resource: { buffer: this.visBuf } }, { binding: 4, resource: { buffer: this.typeBuf } },
        { binding: 5, resource: ft.albedo.createView({ dimension: '2d-array' }) }, { binding: 6, resource: ft.normal.createView({ dimension: '2d-array' }) },
        { binding: 7, resource: impA.createView({ dimension: '2d-array' }) }, { binding: 8, resource: impN.createView({ dimension: '2d-array' }) },
        { binding: 9, resource: sampler('anisoClamp') },
      ],
    });
    this.group = group(this.impA, this.impN);
    this.bakeVegGroup = group(this.dummy, this.dummy);
    this.bakeLayout = d.createBindGroupLayout({ label: 'veg-bake', entries: [{ binding: 0, visibility: VF, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 80 } }] });
    const vm = shader('vegetation', VEG_WGSL), im = shader('impostors', IMP_WGSL), cm = shader('veg-cull', CULL_WGSL);
    const layout = d.createPipelineLayout({ bindGroupLayouts: [frameBindGroupLayout(), this.layout] });
    const bakeLayout = d.createPipelineLayout({ bindGroupLayouts: [frameBindGroupLayout(), this.layout, this.bakeLayout] });
    [this.pipeMG, this.pipeMS, this.pipeIG, this.pipeIF, this.pipeIS, this.pipeBake, this.pipeCull] = await Promise.all([
      renderPipeline({ label: 'veg-gbuffer', layout, vertex: { module: vm, entryPoint: 'vs', buffers: [VERTEX_LAYOUT] },
        fragment: { module: vm, entryPoint: 'fs_gbuffer', targets: gbufferTargets() }, primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: DEPTH_MAIN }),
      renderPipeline({ label: 'veg-shadow', layout, vertex: { module: vm, entryPoint: 'vs_shadow', buffers: [VERTEX_LAYOUT] },
        fragment: { module: vm, entryPoint: 'fs_shadow', targets: [] }, primitive: shadowPrimitive('none'), depthStencil: depthShadow(4, 3.0) }),
      renderPipeline({ label: 'veg-imp', layout, vertex: { module: im, entryPoint: 'vs_imp', buffers: [] },
        fragment: { module: im, entryPoint: 'fs_imp', targets: gbufferTargets() }, primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: DEPTH_MAIN }),
      renderPipeline({ label: 'veg-imp-far', layout, vertex: { module: im, entryPoint: 'vs_imp', buffers: [] },
        fragment: { module: im, entryPoint: 'fs_imp_far', targets: gbufferTargets() }, primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: DEPTH_MAIN }),
      renderPipeline({ label: 'veg-imp-shadow', layout, vertex: { module: im, entryPoint: 'vs_imp', buffers: [] },
        fragment: { module: im, entryPoint: 'fs_imp_shadow', targets: [] }, primitive: shadowPrimitive('none'), depthStencil: depthShadow(4, 3.0) }),
      renderPipeline({ label: 'veg-bake', layout: bakeLayout, vertex: { module: vm, entryPoint: 'vs_bake', buffers: [VERTEX_LAYOUT] },
        fragment: { module: vm, entryPoint: 'fs_bake', targets: [{ format: 'rgba8unorm-srgb' }, { format: 'rgba8unorm' }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' }, multisample: { count: 4 } }),
      computePipeline({ label: 'veg-cull', layout: 'auto', compute: { module: cm, entryPoint: 'cull' } }),
    ]);
    const depth = shader('veg-depth', FULLSCREEN_VS + CROWN_DEPTH);
    [this.visiblePipe, this.depthPipe] = await Promise.all([
      renderPipeline({ label: 'veg-visible', layout, vertex: { module: im, entryPoint: 'vs_imp', buffers: [] },
        fragment: { module: im, entryPoint: 'fs_imp_visible', targets: gbufferTargets() }, primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: DEPTH_MAIN }),
      renderPipeline({ label: 'veg-depth', layout: 'auto', vertex: { module: depth, entryPoint: 'vs_full' },
        fragment: { module: depth, entryPoint: 'fs_depth', targets: [] }, depthStencil: { ...DEPTH_MAIN, depthCompare: 'always' } }),
    ]);
    this.cullGroup = bindGroup(this.pipeCull, 0, [this.cullU, this.instBuf, this.visBuf, this.argsBuf, this.typeBuf, farDepth]);
    // impostor frame uniforms: per impostor type and frame, the frame basis and extents
    const FR = F * F, bk = new Float32Array(Math.max(1, this.impLayers) * FR * DRAW_STRIDE / 4);
    for (const ty of this.types) {
      if (ty.layer < 0) continue;
      const b = ty.bounds, hx = b.rh * 1.03 + 0.05, He = b.y1 - b.y0, cy = (b.y0 + b.y1) / 2, rad = Math.hypot(b.rh, He / 2);
      for (let j = 0; j < F; j++) for (let i = 0; i < F; i++) {
        const dd = hemiDec(i / (F - 1), j / (F - 1));
        let r = [dd[2], 0, -dd[0]]; const rl = Math.hypot(r[0], r[2]); r = rl > 1e-4 ? [r[0] / rl, 0, r[2] / rl] : [1, 0, 0];
        const u = cross(dd, r);
        const sy = dd[1], cyy = Math.sqrt(Math.max(0, 1 - sy * sy));
        const hy = 0.5 * (He * cyy + 2 * b.rh * sy) * 1.03 + 0.05;
        bk.set([...r, 0, ...u, 0, ...dd, 0, hx, hy, cy, rad, ...ty.tone], (ty.layer * FR + j * F + i) * DRAW_STRIDE / 4);
      }
    }
    this.bakeBuf = buffer('veg-bake-u', bk, GPUBufferUsage.UNIFORM);
    this.bakeGroup = d.createBindGroup({ layout: this.bakeLayout, entries: [{ binding: 0, resource: { buffer: this.bakeBuf, size: 80 } }] });
    this.downPipe = await downsamplePipeline();
    this.planes = new Float32Array(30 * 4);
    this.baked = false;
    this.ready = true;
  }

  // Renders every impostor type from F x F directions into its atlas layer (4x MSAA, a random share of the samples per card), then mips.
  _bake(frameGroup) {
    const d = gpu.device, F = IMP.F, AW = F * IMP.FW, AH = F * IMP.FH;
    if (this.impLayers > 0) {
      const msaa = createMsaaTargets(AW, AH);
      const enc = d.createCommandEncoder();
      for (const ty of this.types) {
        if (ty.layer < 0) continue;
        const pass = msaaResolvePass(enc, msaa, this.impA, this.impN, ty.layer, [0.035, 0.06, 0.03, 0], [0.5, 0.5, 0.5, 0.6]);
        pass.setPipeline(this.pipeBake);
        pass.setBindGroup(0, frameGroup);
        pass.setBindGroup(1, this.bakeVegGroup, [0]);
        pass.setVertexBuffer(0, this.mesh.vb); pass.setIndexBuffer(this.mesh.ib, 'uint32');
        const r = ty.ranges[0];
        for (let j = 0; j < F; j++) for (let i = 0; i < F; i++) {
          pass.setViewport(i * IMP.FW, j * IMP.FH, IMP.FW, IMP.FH, 0, 1);
          pass.setBindGroup(2, this.bakeGroup, [(ty.layer * F * F + j * F + i) * DRAW_STRIDE]);
          pass.drawIndexed(r.count, 1, r.first, 0, 0);
        }
        pass.end();
      }
      buildMips(enc, this.downPipe, this.impA, this.impN, this.impLayers, this.impMips);
      d.queue.submit([enc.finish()]);
      for (const t of [msaa.msA, msaa.msN, msaa.msD]) t.destroy();
    }
    this.bakeBuf?.destroy();
    this.dummy?.destroy();
    this.bakeBuf = this.dummy = this.bakeVegGroup = this.bakeGroup = null;
    this.baked = true;
  }

  prepare(renderer, view) {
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
    const ls = clamp(renderer.lodScale || 1, 0.75, 1.15);
    // w: impostors beyond the farthest cascade (no shadow map there) keep the card's depth (fs_imp_far)
    const sp = renderer.shadows.splits, farImp = sp[sp.length - 1] * 1.05;
    f[0] = cam[0]; f[1] = cam[1]; f[2] = cam[2]; f[3] = farImp;
    f[4] = k[0] * ls; f[5] = k[1] * ls; f[6] = k[2];
    // no shadow lists while the sun is down or for cached cascades not refreshed this frame
    const sunUp = view.data[V.sunDir + 3] > 0.5;
    let mask = 0;
    if (sunUp) for (let i = 0; i < 4; i++) if (!renderer.shadows.refresh || renderer.shadows.refresh[i]) mask |= 1 << i;
    u[8] = this.count; u[9] = sunUp ? VIEWS : 1; u[10] = this.types.length; u[11] = mask;
    const pl = this.planes;
    const fill = (v, V) => {
      for (let p = 0; p < 6; p++) {
        const o = (v * 6 + p) * 4;
        if (V && p < V.planeCount) {
          const vp = V.planes, po = p * 4;
          pl[o] = vp[po]; pl[o + 1] = vp[po + 1]; pl[o + 2] = vp[po + 2]; pl[o + 3] = vp[po + 3];
        } else { pl[o] = 0; pl[o + 1] = 0; pl[o + 2] = 0; pl[o + 3] = 1; }
      }
    };
    fill(0, view);
    const sv = renderer.shadows.views;
    this.tallFrom = renderer.shadows.tallFrom || 0;
    for (let i = 0; i < 4; i++) fill(1 + i, sv[i]);
    f.set(pl, 12);
    // occlusion against last frame's depth, unless the camera cut or the target was just made
    f.set(view.prevViewProjNJ, 12 + 120);
    f[148] = view.projNJ[0]; f[149] = view.projNJ[5]; f[150] = renderer.resetHistory ? 0 : 1; f[151] = 2.0;
    const travel = k === QUALITY.ultra ? null : renderer.shutterTravel;
    f[152] = sp[2]; f[153] = this.tallFrom;
    f[154] = travel ? travel[0] : 0; f[155] = travel ? travel[2] : 0;
    d.queue.writeBuffer(this.cullU, 0, this.cullData);
    d.queue.writeBuffer(this.argsBuf, 0, this.argsTemplate);
  }

  // into the renderer's (or the mirrors') culling pass, after prepare
  cull(pass) {
    if (!this.ready || !this.count) return;
    pass.setPipeline(this.pipeCull); pass.setBindGroup(0, this.cullGroup);
    pass.dispatchWorkgroups(Math.ceil(this.count / 64));
  }

  // Once after the main view: the depth of the visible impostors, before the renderer builds its depth pyramid.
  finishDepth(renderer, enc) {
    if (!this.ready || !this.count || !this.impLayers) return;
    if (this.depthSrc !== renderer.depthView) {
      this.depthSrc = renderer.depthView;
      this.depthGroup = bindGroup(this.depthPipe, 0, [renderer.gViews[1], renderer.gViews[0]]);
    }
    const p = enc.beginRenderPass({ label: 'crown-depth', colorAttachments: [],
      depthStencilAttachment: { view: renderer.depthView, depthLoadOp: 'load', depthStoreOp: 'store' } });
    p.setPipeline(this.depthPipe); p.setBindGroup(0, this.depthGroup);
    p.drawIndirect(this.argsBuf, this.argsTemplate.byteLength - 16); p.end();
  }

  draw(pass, kind, v, view) {
    if (!this.ready || !this.count) return;
    const shadow = kind === 'shadow', nT = this.types.length;
    pass.setVertexBuffer(0, this.mesh.vb);
    pass.setIndexBuffer(this.mesh.ib, 'uint32');
    pass.setPipeline(shadow ? this.pipeMS : this.pipeMG);
    for (let t = 0; t < nT; t++) {
      if (shadow && v - 1 > this.types[t].def.shadow) continue;
      for (let l = 0; l < 2; l++) {
        const slot = (v * nT + t) * 3 + l;
        pass.setBindGroup(1, this.group, [slot * DRAW_STRIDE]);
        pass.drawIndexedIndirect(this.argsBuf, slot * 20);
      }
    }
    // (no impostors in a cascade that leaves the crowns to the next one: shadows.js tallFrom)
    if (shadow && v - 1 < this.tallFrom) return;
    pass.setPipeline(shadow ? this.pipeIS : view === this.mainView ? this.visiblePipe : this.pipeIG);
    for (let t = 0; t < nT; t++) {
      if (this.types[t].layer < 0) continue;
      const slot = (v * nT + t) * 3 + 2;
      pass.setBindGroup(1, this.group, [slot * DRAW_STRIDE]);
      pass.drawIndexedIndirect(this.argsBuf, slot * 20);
    }
    if (shadow) return;
    pass.setPipeline(this.pipeIF);
    for (let t = 0; t < nT; t++) {
      if (this.types[t].layer < 0) continue;
      const slot = (VIEWS * nT + t) * 3;
      pass.setBindGroup(1, this.group, [slot * DRAW_STRIDE]);
      pass.drawIndexedIndirect(this.argsBuf, slot * 20);
    }
  }
}

export { Trees };
