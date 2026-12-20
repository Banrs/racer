// Forest: procedurally grown trees, hedges and undergrowth (see vegetation/treegen.js), placed from the baked forest
// density with species patches, clearings, graded edges and litter near the track. Every plant lives in one storage
// buffer; a compute pass sorts the visible ones each frame into per-view, per-type, per-LOD lists that are drawn with
// indirect draws: full mesh near and hemi-octahedral impostors (baked on the GPU at load from the full mesh: albedo,
// normal, depth) in the distance for trees, full and reduced mesh for the undergrowth, with dithered cross-fades.
import { gpu, shader, FULLSCREEN_VS, renderPipeline, computePipeline, computePassPipeline, buffer, uniformBuffer, sampler, bindGroup } from '../../gpu/device.js';
import { frameBindGroupLayout, gbufferTargets, DEPTH_MAIN, depthShadow, shadowPrimitive, VERTEX_LAYOUT, V } from '../../render/common.js';
import { createFoliageTextures, buildMips, downsamplePipeline, createAlbedoNormalPair, createMsaaTargets, msaaResolvePass, FOLIAGE_TRANS, LEAF_ROUGH } from './foliagetex.js';
import { buildVegetation } from './treegen.js';
import { CROWN_SWEEP_BIAS, VEG_WGSL, IMP_WGSL, CROWN_DEPTH, CULL_WGSL, HIZ0_WGSL, HIZ_DOWN_WGSL, IMP, MAX_TYPES, VEG_VIEWS, TYPE_FLOATS } from './shaders.js';
import { TERRAIN, blocked } from '../terrain/terraingen.js';
import { cross } from '../geom.js';
import { mulberry32, hash2, smoothstep, clamp, sphereInFrustum } from '../../core/math.js';

const VIEWS = VEG_VIEWS;       // main view + four shadow cascades
const DRAW_STRIDE = 256;
const CULL_BYTES = 48 + 30 * 16 + 64 + 16 + 16;
// per quality: full-mesh, reduced-mesh (= full-mesh so trees jump straight to impostors in main view) and undergrowth scales, undergrowth density
const QUALITY = { low: [0.7, 0.7, 0.55, 0.35], medium: [0.8, 0.8, 0.75, 0.7], high: [1, 1, 1, 1], ultra: [1.5, 1.5, 1.4, 1] };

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
    this.env = track.def.env.trees.species === 'country' ? 'country' : 'alpine';
    this.k = QUALITY.high;
    this.ready = false;
  }
  setQuality(q) { this.k = QUALITY[q] || QUALITY.high; }

  // ---- placement --------------------------------------------------------------------------------------------------
  _place(types) {
    const T = TERRAIN, sm = this.sampler, track = this.track, country = this.env === 'country';
    const roles = {};
    types.forEach((t, i) => { (roles[t.def.role] = roles[t.def.role] || []).push(i); });
    const pick = (role, r) => { const l = roles[role]; return l ? l[Math.min(l.length - 1, Math.floor(r * l.length))] : -1; };
    const per = types.map(() => []);
    const add = (t, x, y, z, yaw, scale, seed, tint) => {
      if (t < 0) return;
      const road = track.surveyRoad;
      if (road && (road.pitAt(x, z, null, 6.5) || road.cover(x, z) !== 0)) return;
      // The grass in the closed GP loop is an open service area.
      const clearing = TS.clearing;
      if (clearing && (x-clearing[0])**2+(z-clearing[1])**2 < clearing[2]**2) return;
      per[t].push(x, y, z, yaw, scale, t, seed, tint);
    };
    const rnd = mulberry32(90210);
    // Keep new understorey placements independent of the surveyed stands.
    const coppice = mulberry32(731041);
    const info = {}, loc = {};
    const TS = track.def.env.trees;
    const melezes = TS.larches ? [track.sOf(TS.larches[0]), track.sOf(TS.larches[1])] : [0, -1];
    const okGround = (x, z, minBeyond) => {
      if (!sm.info(x, z, info) || info.beyond < minBeyond || blocked(x, z)) return NaN;
      if (TS.reach && info.beyond > TS.reach) return NaN;
      const y = sm.height(x, z);
      if (y < T.lakeLevel + 2.2) return NaN;
      const g1 = sm.height(x + 2, z) - y, g2 = sm.height(x, z + 2) - y;
      if (g1 * g1 + g2 * g2 > 2.6) return NaN;
      return y;
    };
    const spacing = 5.2, n = Math.floor(T.nearSize / spacing);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const x = T.nearOrigin[0] + (i + rnd()) * spacing, z = T.nearOrigin[1] + (j + rnd()) * spacing;
      const r1 = rnd(), r2 = rnd(), r3 = rnd(), r4 = rnd(), r5 = rnd();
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
      const seed = rnd() * 0.999 + Math.round(interior * 7), tint = r4;
      const addHedge = (x, z, spread, s0, s1) => {
        const ox = x + (rnd() - 0.5) * spread, oz = z + (rnd() - 0.5) * spread, oy = okGround(ox, oz, 6.5);
        if (Number.isFinite(oy)) add(pick('hedge', rnd()), ox, oy - 0.1, oz, rnd() * 6.283, s0 + s1 * rnd(), rnd(), rnd());
      };
      if (country) {
        const hedge = dens > 0.45 && around < 0.42;
        if (hedge) {
          // hedgerow: shrubs close together, a field oak now and then, poplar lines along some
          const poplars = hash2(Math.floor(x / 160), Math.floor(z / 160)) > 0.84;
          if (r2 < 0.07) add(pick('field', r3), x, y - 0.15, z, r4 * 6.283, 0.75 + 0.45 * r3, seed, tint);
          else if (poplars && r2 < 0.5) add(pick('poplar', r3), x, y - 0.15, z, r4 * 6.283, 0.8 + 0.3 * r3, seed, tint);
          else { add(pick('hedge', r3), x, y - 0.1, z, r4 * 6.283, 0.75 + 0.5 * r3, seed, tint); addHedge(x, z, 4, 0.65, 0.5); }
          continue;
        }
        if (dens < 0.25) {
          // Pick species, size and yaw separately. Saplings cluster on the
          // sunny edges of the copses, leaving the fields between them open.
          const patch = vnoise(x / 35, z / 35);
          const sc = 0.52 + 0.53 * r2 + 0.17 * patch;
          add(pick('field', r3), x, y - 0.15, z, r4 * 6.283, sc, seed, r5);
          if (patch > 0.48 && info.beyond < 235 && r5 < 0.71) {
            const dir = coppice() * 6.283;
            for (let k = 0; k < 3; k++) {
              const a = dir + k * 0.75, d = 3 + 5 * coppice();
              const px = x + d * Math.cos(a), pz = z + d * Math.sin(a), py = okGround(px, pz, 8);
              if (Number.isFinite(py)) add(pick('hedge', coppice()), px, py - 0.1, pz, 6.283 * coppice(), 0.55 + coppice() * 0.86, coppice(), coppice());
            }
          }
          continue;
        }
        // Younger broadleaves on the light side of a stand interrupt the
        // uniform band of bare pine trunks. Age and tint vary in groups.
        const grove = vnoise(x / 57 + 11, z / 57 + 5);
        const young = vnoise(x / 22 + 4.7, z / 22 + 9.2);
        const edge = open > 0.34;
        const mixed = smoothstep(0.27, 0.71, grove) * 0.6 + (edge ? 0.35 : 0.13);
        const t = r2 < mixed ? pick('broad', r3) : edge && r5 < 0.64 ? pick('edge', r3) : pick('forest', r5);
        const mature = 0.67 + 0.4 * (seed % 1) + 0.13 * dens;
        const sc = mature * (edge ? 0.63 + 0.43 * young : 0.84 + 0.26 * young);
        const band = info.beyond;
        add(t, x, y - 0.18, z, r4 * 6.283, sc, seed, 0.66 * r3 + 0.34 * grove);
        if (open > 0.35 && rnd() < 0.6) addHedge(x, z, 6, 0.5, 0.4);
        if (band < 90 && (edge || young > 0.54) && coppice() < 0.39 + 0.52 * young) {
          const ax = fx0 - fx1, az = fz0 - fz1;
          const dir = Math.atan2(az, ax) + (coppice() - 0.5) * 1.35;
          const n = young > 0.56 ? 3 : 2;
          for (let k = 0; k < n; k++) {
            const step = 2.3 + 3.9 * coppice(), angle = dir + k * 0.82;
            const ox = x + Math.cos(angle) * step, oz = z + Math.sin(angle) * step;
            const oy = okGround(ox, oz, 7.5);
            if (!Number.isFinite(oy)) continue;
            const sapling = !k && coppice() < 0.4;
            const scale = sapling ? 0.25 + 0.21 * coppice() : 0.49 + 0.76 * coppice();
            add(pick(sapling ? 'broad' : 'hedge', coppice()), ox, oy - 0.09, oz, coppice() * 6.283, scale, coppice(), 0.37 + 0.62 * coppice());
          }
        }
        continue;
      }
      // alpine: spruce, with fir in patches and larch along the larch valley and on open ground; beech in patches on
      // the low ground (the montane fir-beech-spruce wood, Ellenberg 1988)
      let sp = 0;
      const firs = vnoise(x / 95 + 1.7, z / 95 + 4.2);
      const beech = vnoise(x / 130 + 6.1, z / 130 + 2.3) * smoothstep(T.lakeLevel + 60, T.lakeLevel + 25, y);
      if (beech > 0.6 && r2 > 0.25 && roles.beech) {
        const sc = (open > 0.4 ? 0.7 + 0.45 * r3 : 0.8 + 0.35 * r3 * r3 + 0.1 * dens);
        add(pick(open > 0.4 ? 'beechEdge' : 'beech', r3), x, y - 0.18, z, r4 * 6.283, sc, seed, tint);
        continue;
      }
      let wLarch = open > 0.45 ? 0.3 : 0.08;
      if (info.beyond < 240) { track.locate(x, z, -1, loc); if (loc.s > melezes[0] && loc.s < melezes[1]) wLarch = 0.68; }
      if (y > 45) wLarch += Math.min(0.3, (y - 45) / 200);
      if (r2 < wLarch) sp = 2; else if (firs > 0.6 && r2 < wLarch + 0.75) sp = 1;
      const edge = open > 0.4;
      const roleT = sp === 0 ? (edge ? [1] : [0, 2]) : sp === 1 ? (edge ? [4] : [3]) : (edge ? [6] : [5]);
      const t = roleT[Math.floor(r3 * roleT.length) % roleT.length];
      const sc = edge ? 0.47 + 0.68 * r5 : 0.69 + 0.48 * r5 * r5 + 0.14 * dens;
      add(t, x, y - 0.18, z, r4 * 6.283, sc, seed, tint);
      // graded edge: saplings and shrubs on the open side of edge trees
      if (open > 0.3 && rnd() < 0.55) {
        let gx = fx0 - fx1, gz = fz0 - fz1; const gl = Math.hypot(gx, gz) || 1; gx /= gl; gz /= gl;
        const k = 1 + Math.floor(rnd() * 2);
        for (let q = 0; q < k; q++) {
          const dd = 2.5 + rnd() * 4, ox = x + gx * dd + (rnd() - 0.5) * 3, oz = z + gz * dd + (rnd() - 0.5) * 3;
          const sap = rnd() < 0.6, oy = okGround(ox, oz, sap ? 7.5 : 6.5);
          if (!Number.isFinite(oy)) continue;
          if (sap) add(pick('sapling', rnd()), ox, oy - 0.05, oz, rnd() * 6.283, 0.55 + 0.7 * rnd(), rnd(), rnd());
          else add(pick('bush', rnd()), ox, oy - 0.05, oz, rnd() * 6.283, 0.7 + 0.6 * rnd(), rnd(), rnd());
        }
      }
    }
    // ---- undergrowth and litter in a band behind the barriers, where the driver sees it
    const tr = track, step = 2.6;
    const rsm = mulberry32(4711);
    for (let s = 0; s < tr.length; s += step) {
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
          const isSapling = dens >= 0.35 && ra >= 0.6 && ra < 0.68 && !country;
          const y = okGround(x, z, isSapling ? 7.5 : 6.5);
          if (!Number.isFinite(y)) continue;
          let t = -1, sc = 1, sink = 0.05;
          if (dens < 0.35) { t = pick('bush', rb); sc = 0.6 + 0.6 * rc; }
          else if (ra < 0.42) { t = pick('fern', rb); sc = 0.7 + 0.6 * rc; }
          else if (ra < 0.6) { t = pick('bush', rb); sc = 0.6 + 0.7 * rc; }
          else if (isSapling) { t = pick('sapling', rb); sc = 0.45 + 0.8 * rc; }
          else if (ra < 0.72) { t = pick('log', rb); sc = 0.6 + 0.6 * rc; sink = 0.12; }
          else if (ra < 0.78) { t = pick('stump', rb); sc = 0.7 + 0.6 * rc; sink = 0.08; }
          else if (ra < 0.84 && !country) { t = pick('rock', rb); sc = 0.35 + 1.1 * rc * rc; sink = 0.25 * sc; }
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
      while (s < end) {
        const span = 68 + field() * 145, d = 27 + field() * 29, turn = field() * 0.12 - 0.06;
        const h = 0.52 + field() * 0.32, oak = field() * span;
        for (let u = 0; u < span && s + u < end; u += 2.7) {
          const i = Math.floor((s + u) / tr.ds);
          const w = sign * (d + u * turn + 1.4 * (field() - 0.5));
          const x = tr.px[i] + tr.lx[i] * w, z = tr.pz[i] + tr.lz[i] * w;
          if (sm.forest(x, z) > 0.22 || field() < 0.095) continue;
          const y = okGround(x, z, 11);
          if (!Number.isFinite(y)) continue;
          const tree = Math.abs(u - oak) < 1.35;
          const size = tree ? 0.61 + field() * 0.25 : h * (0.62 + field() * 0.55 + 0.16 * Math.sin(u * 0.19));
          add(pick(tree ? 'field' : 'hedge', field()), x, y - 0.1, z, field() * 6.283, size, field(), field());
        }
        s += span + 15 + field() * 63;
      }
    }
    return per;
  }

  async init() {
    const d = gpu.device;
    const ftP = createFoliageTextures(), veg = buildVegetation(this.env), ft = await ftP;
    this.foliage = ft;
    this.types = veg.types; this.quadFirst = veg.quadFirst; this.hull = veg.hull;
    this.mesh = veg.mb.upload('vegetation');
    const nT = this.types.length;
    // ---- instances, sorted by type
    const per = this._place(this.types);
    const counts = per.map((a) => a.length / 8), N = counts.reduce((a, b) => a + b, 0);
    this.count = N;
    const inst = new Float32Array(Math.max(1, N) * 8);
    const typeBase = [];
    let o = 0;
    for (let t = 0; t < nT; t++) { typeBase.push(o / 8); inst.set(per[t], o); o += per[t].length; }
    this.instBuf = buffer('veg-instances', inst, GPUBufferUsage.STORAGE);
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
      tdata.set(small ? [def.lod[0], def.lod[1], 6, 14] : [def.lod[0], def.lod[1], def.lod[0] * 0.2, def.lod[0] * 0.2], t * TYPE_FLOATS);
      tdata.set([b.rh, b.y0, b.y1, ty.layer], t * TYPE_FLOATS + 4);
      const bark = P.bark || [0.8, 0.7, 0.6];
      ty.tone = [bark[0], bark[1], bark[2], P.layer !== undefined ? FOLIAGE_TRANS[P.layer] : 0];       // bark colour, foliage translucency
      tdata.set(ty.tone, t * TYPE_FLOATS + 8);
      // misc.z: the foliage roughness vegSurface gives this type's leaves (shaders.js leafRough), for its impostor
      const rough = P.layer === undefined ? 0.5 : LEAF_ROUGH[P.layer];
      tdata.set([typeBase[t], def.shadow, rough, small ? 1 : 0], t * TYPE_FLOATS + 12);
      tdata.set(b.prof, t * TYPE_FLOATS + 16);
      tdata.set(b.stem, t * TYPE_FLOATS + 22);
    });
    this.impLayers = layer;
    this._buildCrownCells(per);
    this.typeBuf = buffer('veg-types', tdata, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    // ---- indirect args and per-draw uniforms: slot = (view * types + type) * 3 + lod
    const slots = (VIEWS + 1) * nT * 3;
    this.argsTemplate = new Uint32Array(slots * 5);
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
    // occlusion: a depth pyramid of the previous frame
    this.hizMips = 10;
    this.hiz = d.createTexture({ label: 'veg-hiz', format: 'r32float', size: [512, 256], mipLevelCount: this.hizMips, usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
    this.hizViews = [];
    for (let m = 0; m < this.hizMips; m++) this.hizViews.push(this.hiz.createView({ baseMipLevel: m, mipLevelCount: 1 }));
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
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' }, multisample: { count: 4, alphaToCoverageEnabled: true } }),
      computePipeline({ label: 'veg-cull', layout: 'auto', compute: { module: cm, entryPoint: 'cull' } }),
      computePassPipeline('veg-hiz0', HIZ0_WGSL, 'main'),
      computePassPipeline('veg-hizdown', HIZ_DOWN_WGSL, 'main'),
    ]).then((p) => { [this.pipeHiz0, this.pipeHizDown] = p.slice(7); return p; });
    const depth = shader('veg-depth', FULLSCREEN_VS + CROWN_DEPTH);
    [this.visiblePipe, this.depthPipe] = await Promise.all([
      renderPipeline({ label: 'veg-visible', layout, vertex: { module: im, entryPoint: 'vs_imp', buffers: [] },
        fragment: { module: im, entryPoint: 'fs_imp_visible', targets: gbufferTargets() }, primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: DEPTH_MAIN }),
      renderPipeline({ label: 'veg-depth', layout: 'auto', vertex: { module: depth, entryPoint: 'vs_full' },
        fragment: { module: depth, entryPoint: 'fs_depth', targets: [] }, depthStencil: { ...DEPTH_MAIN, depthCompare: 'always' } }),
    ]);
    this.hizDown = [];
    for (let m = 1; m < this.hizMips; m++) this.hizDown.push(bindGroup(this.pipeHizDown, 0, [this.hizViews[m - 1], this.hizViews[m]]));
    this.hizSrc = null;
    this.hizView = this.hiz.createView();
    this.cullGroup = bindGroup(this.pipeCull, 0, [this.cullU, this.instBuf, this.visBuf, this.argsBuf, this.typeBuf, this.hizView]);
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

  // Conservative main-view impostor bounds for the crown-depth pass. Each cell stores a sphere enclosing the
  // world-space bounds of every impostor-capable plant inside it (hull extents, bulge and wind sway included).
  _buildCrownCells(per) {
    const CELL = 16, cells = new Map();
    const heads = [], minX = [], maxX = [], minY = [], maxY = [], minZ = [], maxZ = [], next = [];
    const ix = [], iby = [], iy = [], iz = [], ir = [], ifac = [];
    for (let t = 0; t < this.types.length; t++) {
      const ty = this.types[t];
      if (ty.layer < 0) continue;
      const b = ty.bounds, y0 = b.y0, y1 = b.y1, rh = b.rh;
      const cy = (y0 + y1) * 0.5, hd = (y1 - y0) * 0.5;
      const hx = rh * 1.03 + 0.05;
      const hyMax = Math.hypot(hd, rh) * 1.03 + 0.05;
      const stem = b.stem || [0, 0], sl = Math.hypot(stem[0], stem[1]);
      const bulge = Math.max(sl * (Math.abs(cy) + hyMax), 0.7 * hx);
      const baseR = Math.hypot(hx, hyMax) + bulge;
      const src = per[t];
      for (let i = 0; i < src.length; i += 8) {
        const x = src[i], y = src[i + 1], z = src[i + 2], sc = src[i + 4];
        const wind = 4 * (0.012 * y1 * sc + 0.03) + 0.5;
        const r = baseR * sc + wind + 0.5;
        const wy = y + cy * sc;
        const key = (Math.floor(x / CELL) + 32768) * 65536 + (Math.floor(z / CELL) + 32768);
        let ci = cells.get(key);
        if (ci === undefined) {
          ci = heads.length;
          cells.set(key, ci);
          heads.push(-1);
          minX.push(x - r); maxX.push(x + r); minY.push(wy - r); maxY.push(wy + r); minZ.push(z - r); maxZ.push(z + r);
        } else {
          if (x - r < minX[ci]) minX[ci] = x - r; if (x + r > maxX[ci]) maxX[ci] = x + r;
          if (wy - r < minY[ci]) minY[ci] = wy - r; if (wy + r > maxY[ci]) maxY[ci] = wy + r;
          if (z - r < minZ[ci]) minZ[ci] = z - r; if (z + r > maxZ[ci]) maxZ[ci] = z + r;
        }
        const k = ix.length;
        ix.push(x); iby.push(y); iy.push(wy); iz.push(z); ir.push(r); ifac.push(ty.def.lod[0] * Math.max(0.8, Math.min(1.35, sc)));
        next.push(heads[ci]); heads[ci] = k;
      }
    }
    const n = heads.length;
    if (!n) { this.crownCells = null; return; }
    const cx = new Float32Array(n), cy = new Float32Array(n), cz = new Float32Array(n), cr = new Float32Array(n);
    for (let c = 0; c < n; c++) {
      cx[c] = (minX[c] + maxX[c]) * 0.5; cy[c] = (minY[c] + maxY[c]) * 0.5; cz[c] = (minZ[c] + maxZ[c]) * 0.5;
      cr[c] = Math.hypot(maxX[c] - cx[c], maxY[c] - cy[c], maxZ[c] - cz[c]) + 1;
    }
    this.crownCells = {
      n, cx, cy, cz, cr, head: Int32Array.from(heads), next: Int32Array.from(next),
      ix: Float32Array.from(ix), iby: Float32Array.from(iby), iy: Float32Array.from(iy), iz: Float32Array.from(iz), ir: Float32Array.from(ir), ifac: Float32Array.from(ifac),
    };
  }

  // Returns [x, y, w, h] pixel scissor for the main-view crown-depth pass. null = full screen (conservative fallback).
  // An empty rect (w or h zero) means no impostor-capable plant intersects the view: the pass can be skipped.
  _crownBounds(view, renderer) {
    const cells = this.crownCells;
    if (!cells) return [0, 0, 0, 0];
    const W = view.width | 0, H = view.height | 0;
    if (W <= 0 || H <= 0) return null;
    const full = [0, 0, W, H];
    const { n, cx, cy, cz, cr, head, next, ix, iby, iy, iz, ir, ifac } = cells, planes = view.planes, pc = view.planeCount;
    const world = view.world, proj = view.proj;
    const ox = world[12], oy = world[13], oz = world[14];
    const p0 = proj[0], p5 = proj[5], p8 = proj[8], p9 = proj[9];
    const ls = Math.min(1.15, Math.max(0.75, renderer.lodScale || 1));
    // The closest possible impostor starts 10% before its band centre.
    // Include the motion allowance in the conservative scissor too.
    const kbase = 0.88 * this.k[0] * ls * (1 - CROWN_SWEEP_BIAS);
    let x0 = W, y0 = H, x1 = 0, y1 = 0, found = false;
    const add = (sx, sy, sz, r) => {
      const dx = sx - ox, dy = sy - oy, dz = sz - oz;
      const x = dx * world[0] + dy * world[1] + dz * world[2];
      const y = dx * world[4] + dy * world[5] + dz * world[6];
      const z = -(dx * world[8] + dy * world[9] + dz * world[10]);
      const zmin = z - r, zmax = z + r;
      if (zmin <= 0.05) return false;
      const xmin = x - r, xmax = x + r, ymin = y - r, ymax = y + r;
      const uMax = (p0 >= 0 ? p0 * xmax / zmin : p0 * xmin / zmin) + p8;
      const uMin = (p0 >= 0 ? p0 * xmin / zmax : p0 * xmax / zmax) + p8;
      const vMax = (p5 >= 0 ? p5 * ymax / zmin : p5 * ymin / zmin) + p9;
      const vMin = (p5 >= 0 ? p5 * ymin / zmax : p5 * ymax / zmax) + p9;
      const px0 = (uMin * 0.5 + 0.5) * W, px1 = (uMax * 0.5 + 0.5) * W;
      const py0 = (0.5 - vMax * 0.5) * H, py1 = (0.5 - vMin * 0.5) * H;
      if (px0 < x0) x0 = px0; if (px1 > x1) x1 = px1;
      if (py0 < y0) y0 = py0; if (py1 > y1) y1 = py1;
      found = true;
      return true;
    };
    for (let i = 0; i < n; i++) {
      const sx = cx[i], sy = cy[i], sz = cz[i], r = cr[i];
      if (!sphereInFrustum(planes, pc, sx, sy, sz, r)) continue;
      const dx = sx - ox, dy = sy - oy, dz = sz - oz;
      const z = -(dx * world[8] + dy * world[9] + dz * world[10]);
      if (z - r > 0.05) {
        if (!add(sx, sy, sz, r)) return null;
      } else {
        // The cell is close to/overlapping the camera plane; project its individual plant spheres and skip
        // plants too close to be drawn as main-view impostors at this quality and resolution.
        for (let k = head[i]; k >= 0; k = next[k]) {
          const px = ix[k], py = iy[k], pz = iz[k], pr = ir[k];
          if (!sphereInFrustum(planes, pc, px, py, pz, pr)) continue;
          const tx = px - ox, ty = iby[k] - oy, tz = pz - oz;
          const lim = kbase * ifac[k];
          if (tx * tx + ty * ty + tz * tz < lim * lim) continue;
          if (!add(px, py, pz, pr)) return null;
        }
      }
      if (x0 <= -2 && y0 <= -2 && x1 >= W + 2 && y1 >= H + 2) return full;
    }
    if (!found) return [0, 0, 0, 0];
    const ix0 = Math.max(0, Math.floor(x0) - 3), iy0 = Math.max(0, Math.floor(y0) - 3);
    const ix1 = Math.min(W, Math.ceil(x1) + 3), iy1 = Math.min(H, Math.ceil(y1) + 3);
    if (ix1 <= ix0 || iy1 <= iy0) return [0, 0, 0, 0];
    if (ix0 === 0 && iy0 === 0 && ix1 === W && iy1 === H) return full;
    return [ix0, iy0, ix1 - ix0, iy1 - iy0];
  }

  // Renders every impostor type from F x F directions into its atlas layer (4x MSAA, alpha to coverage), then mips.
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

  prepare(renderer, view, enc) {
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
    f[4] = k[0] * ls; f[5] = k[1] * ls; f[6] = k[2] * ls; f[7] = k[3];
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
    const depth = renderer.targets && renderer.targets.depth;
    const occ = !!depth && this.hizSrc === depth && !renderer.resetHistory;
    f.set(view.prevViewProjNJ, 12 + 120);
    f[148] = view.projNJ[0]; f[149] = view.projNJ[5]; f[150] = occ ? 1 : 0; f[151] = 2.0;
    const travel = k === QUALITY.ultra ? null : renderer.shutterTravel;
    f[152] = sp[2]; f[153] = this.tallFrom;
    f[154] = travel ? travel[0] : 0; f[155] = travel ? travel[2] : 0;
    d.queue.writeBuffer(this.cullU, 0, this.cullData);
    d.queue.writeBuffer(this.argsBuf, 0, this.argsTemplate);
    const own = !enc;
    if (own) enc = d.createCommandEncoder();
    const pass = enc.beginComputePass({ label: 'veg-cull' });
    pass.setPipeline(this.pipeCull); pass.setBindGroup(0, this.cullGroup);
    pass.dispatchWorkgroups(Math.ceil(this.count / 64));
    pass.end();
    if (own) d.queue.submit([enc.finish()]);
  }

  // Once after the main view. Rain tests against this frame. Vegetation keeps
  // the same pyramid until the next frame, including across mirror renders.
  finishDepth(renderer, enc) {
    const depth = renderer.targets?.depth;
    if (!this.ready || !this.count || !depth) return null;
    if (depth !== this.hizSrc) {
      this.hizSrc = depth;
      this.hiz0 = bindGroup(this.pipeHiz0, 0, [renderer.depthView, this.hizViews[0]]);
      this.depthGroup = bindGroup(this.depthPipe, 0, [renderer.gViews[1], renderer.gViews[0]]);
    }
    if (this.impLayers > 0) {
      const rect = this._crownBounds(renderer.main, renderer);
      if (rect === null || rect[2] > 0 && rect[3] > 0) {
        const p = enc.beginRenderPass({ label: 'crown-depth', colorAttachments: [],
          depthStencilAttachment: { view: renderer.depthView, depthLoadOp: 'load', depthStoreOp: 'store' } });
        p.setPipeline(this.depthPipe); p.setBindGroup(0, this.depthGroup);
        if (rect) p.setScissorRect(rect[0], rect[1], rect[2], rect[3]);
        p.draw(3); p.end();
      }
    }
    const pass = enc.beginComputePass({ label: 'far-depth' });
    pass.setPipeline(this.pipeHiz0); pass.setBindGroup(0, this.hiz0); pass.dispatchWorkgroups(64, 32);
    pass.setPipeline(this.pipeHizDown);
    for (let m = 1; m < this.hizMips; m++) { pass.setBindGroup(0, this.hizDown[m - 1]); pass.dispatchWorkgroups(Math.ceil(Math.max(1, 512 >> m) / 8), Math.ceil(Math.max(1, 256 >> m) / 8)); }
    pass.end();
    return this.hizView;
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
