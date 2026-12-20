// The circuit corridor as explicit geometry: racing surface, kerbs, and the verge / gravel / painted run-off
// between the track edge and the barriers (plus a 3 m shelf behind them that meets the terrain).
// Materials are resolved per pixel from track coordinates (uv = s, d) and a small per-metre data texture,
// so zone borders stay crisp at any distance.
import { gpu, shader, renderPipeline, uniformBuffer, sampler, dataTexture, halfArray, MAX_TEXTURE_2D } from '../../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_GBUFFER, WGSL_FRAME_BINDINGS, WGSL_LAYERS, WGSL_RAIN_RINGS, WGSL_RAIN_HITS, MeshBuilder, frameBindGroupLayout, gbufferTargets, DEPTH_MAIN, depthShadow, VERTEX_LAYOUT, MODEL } from '../../render/common.js';
import { WGSL_DRAINAGE } from '../../render/rainPhysics.js';
import { MAT } from '../../render/textures.js';
import { RUT_MAX } from '../../render/tracks.js';
import { SURF, KERB_W, GRAVEL_INSET, GRAVEL_OUTSET, SHELF, kerbProfile, kerbTooth, kerbStations } from './track.js';
import { aabbInFrustum, clamp, boxSmooth } from '../../core/math.js';
import { START_GRID_SIZE, LEMANS, startGridSlot } from '../../sim/race.js';

const KIND = { TRACK: 0, VERGE: 1, KERB: 2, SURVEY: 3, SURVEY_KERB: 4 };
const OUTER = 3.0;       // shelf behind the barrier line covered by this mesh (m)

// Per-metre data the shader samples by s. Rows: 0 (hw, lineD, rubber, edgeShift)  1 (wallL, wallR, gravelL, gravelR)
//                                              2 (runoffL, runoffR, braking, 0)
const DATA_ROWS = 3;
function buildTrackData(track) {
  const n = track.n, d = new Float32Array(n * DATA_ROWS * 4);
  const ks = boxSmooth(track.curv, 12, 2);
  const smoothFlag = (arr, fn, r = 3, p = 2) => boxSmooth(Float64Array.from(arr, fn), r, p);
  const gravel = [0, 1].map((s) => smoothFlag(track.runType[s], (v) => (v === SURF.GRAVEL ? 1 : 0)));
  const runoff = [0, 1].map((s) => smoothFlag(track.runType[s], (v) => (v === SURF.RUNOFF ? 1 : 0)));
  // braking zones: the stretch leading into each slow corner
  const brakeRaw = new Float32Array(n);
  for (const c of track.corners) {
    if (c.radius > 170) continue;
    const len = Math.min(190, 40 + (170 - c.radius) * 1.15);
    for (let m = 0; m < len; m++) { const i = ((Math.floor(c.s0 / track.ds) - m) % n + n) % n; brakeRaw[i] = Math.max(brakeRaw[i], 1 - m / len * 0.4); }
  }
  const brake = boxSmooth(brakeRaw, 8, 2);
  const lineD = track.lineD || new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const rubber = Math.min(1, Math.abs(ks[i]) * 75 + brake[i] * 0.85 + 0.12);
    d.set([track.hw[i], lineD[i], rubber, track.edgeShift[i]], i * 4);
    d.set([track.wall[0][i], track.wall[1][i], gravel[0][i], gravel[1][i]], (n + i) * 4);
    d.set([runoff[0][i], runoff[1][i], brake[i], track.kerbScheme[0][i] + 4 * track.kerbScheme[1][i]], (2 * n + i) * 4);
  }
  return d;
}

// The survey mesh is also used for contact queries. Only the distant draw indices are coarsened.
// Collapse whole cross-sections together, pinning both sides of each 64 m draw boundary, the
// lap seam, and the irregular triangulations at changes of run-off. No T junctions when only
// one of two adjoining draws switches detail. Check the crown, kerb and shelf, not just the spine.
const ROAD_CHUNK = 64;
const ROAD_ERROR = 0.12;
function surveyLodRows(track) {
  const { n, ds, surveyRoad: { columns, xyz, stations, faces, offsets } } = track;
  const fixed = new Uint8Array(n), keep = new Uint32Array(n);
  const count = n * columns;
  fixed[0] = fixed[n - 1] = 1;
  for (let i = 1; i < n; i++) {
    if (Math.floor(stations[i*columns]/ROAD_CHUNK) !== Math.floor(stations[(i-1)*columns]/ROAD_CHUNK)) fixed[i-1] = fixed[i] = 1;
    // A strip narrowing to zero has only one triangle. Keep that triangle at
    // either end of a kerb even when the taper itself is below the tolerance.
    for (let a = (i-1)*columns; a < i*columns-1; a++) {
      const b = a + columns;
      if ((offsets[a] === offsets[a+1]) !== (offsets[b] === offsets[b+1])) { fixed[i-1] = fixed[i] = 1; break; }
    }
  }
  for (let f = 0; f < faces.length; f += 3) {
    if (faces[f] < count && faces[f+1] < count && faces[f+2] < count) continue;
    for (let j = f; j < f + 3; j++) {
      const r = stations[faces[j]] / ds;
      fixed[Math.floor(r) % n] = fixed[Math.ceil(r) % n] = 1;
    }
  }
  const fits = (a, b) => {
    for (let row = a + 1; row < b; row++) {
      const t = (row - a) / (b - a);
      for (let col = 0; col < columns; col++) {
        const x = (a*columns+col)*3, y = (b*columns+col)*3, z = (row*columns+col)*3;
        const dx = xyz[z] - xyz[x] - t*(xyz[y] - xyz[x]);
        const dy = xyz[z+1] - xyz[x+1] - t*(xyz[y+1] - xyz[x+1]);
        const dz = xyz[z+2] - xyz[x+2] - t*(xyz[y+2] - xyz[x+2]);
        if (dx*dx + dy*dy + dz*dz > ROAD_ERROR*ROAD_ERROR) return false;
      }
    }
    return true;
  };
  const span = Math.max(2, Math.round(5 / ds));
  for (let a = 0; a < n - 1;) {
    let b = a + 1;
    while (!fixed[b] && b - a < span && fits(a, b + 1)) b++;
    // Keep the middle strip's diagonal between the two retained sections.
    for (let i = a; i <= b; i++) keep[i] = i - a < b - i ? a : b;
    a = b;
  }
  return keep;
}

function addSurveySurface(track, mb) {
  const { xyz, faces, material, offsets, stations } = track.surveyRoad;
  const count = xyz.length/3, base = mb.vcount, L = track.length;
  const vertex = (id, s, kind) => mb.vertex(xyz[id*3],xyz[id*3+1],xyz[id*3+2],0,1,0,s,offsets[id],kind/255,0,0,1);
  for (let id=0; id<count; id++) {
    vertex(id,stations[id],KIND.SURVEY);
  }
  const variants = new Map();
  const faceVertex = (id, kerb, wraps) => {
    const wrap = wraps && stations[id] < L/2;
    if (!kerb && !wrap) return base+id;
    const key = id + count * (Number(kerb) + 2 * Number(wrap));
    if (!variants.has(key)) variants.set(key, vertex(id,stations[id]+(wrap ? L : 0),kerb ? KIND.SURVEY_KERB : KIND.SURVEY));
    return variants.get(key);
  };
  const chunks = Array.from({length:Math.ceil(L/ROAD_CHUNK)},()=>[]);
  for (let i=0; i<faces.length; i+=3) chunks[Math.floor(stations[faces[i]]/ROAD_CHUNK)%chunks.length].push(i);
  const parts = [];
  for (const chunk of chunks) {
    if (!chunk.length) continue;
    const first=mb.icount, box=[Infinity,Infinity,Infinity,-Infinity,-Infinity,-Infinity];
    for (const i of chunk) {
      const a=faces[i], b=faces[i+1], c=faces[i+2];
      for (const id of [a,b,c]) for (let k=0;k<3;k++) {
        box[k]=Math.min(box[k],xyz[3*id+k]); box[k+3]=Math.max(box[k+3],xyz[3*id+k]);
      }
      const wraps=Math.max(stations[a],stations[b],stations[c])-Math.min(stations[a],stations[b],stations[c])>L/2;
      const kerb = material[i/3] === SURF.KERB;
      mb.triN(faceVertex(a,kerb,wraps),faceVertex(b,kerb,wraps),faceVertex(c,kerb,wraps));
    }
    parts.push({box,ranges:[first,mb.icount-first]});
  }
  const keep = surveyLodRows(track), cols = track.surveyRoad.columns;
  const remap = id => id >= keep.length*cols ? id : keep[Math.floor(id/cols)]*cols + id%cols;
  let part = 0;
  for (const chunk of chunks) {
    if (!chunk.length) continue;
    const first = mb.icount;
    for (const i of chunk) {
      const a = remap(faces[i]), b = remap(faces[i+1]), c = remap(faces[i+2]);
      if (a === b || a === c || b === c) continue;
      const wraps = Math.max(stations[a], stations[b], stations[c]) - Math.min(stations[a], stations[b], stations[c]) > L/2;
      const kerb = material[i/3] === SURF.KERB;
      mb.triN(faceVertex(a, kerb, wraps), faceVertex(b, kerb, wraps), faceVertex(c, kerb, wraps));
    }
    parts[part++].distant = [first, mb.icount - first];
  }
  return parts;
}

function emitGrid(mb, base, rows, cols, step = 1) {
  for (let r = 0; r < rows; r += step) for (let c = 0; c < cols - 1; c++) {
    const a = base + r * cols + c;
    const b = a + Math.min(step, rows - r) * cols;
    mb.quadN(a, b, b + 1, a + 1);
  }
}

function buildMeshes(track) {
  const n = track.n, ds = track.ds;
  const outer = track.def.env.meshOuter ?? OUTER, skirt = track.def.env.meshSkirt ?? 0;
  const mb = new MeshBuilder(n * 34, n * 180);
  if (track.surveyRoad) {
    mb.parts = { surveyRoad: addSurveySurface(track, mb) };
    return mb;
  }
  const f = {};
  const normalAt = (fr, sl) => {
    const nx = -sl * fr.lx - fr.grade * fr.tx, nz = -sl * fr.lz - fr.grade * fr.tz, l = Math.hypot(nx, 1, nz);
    return [nx / l, 1 / l, nz / l];
  };
  const yAt = (fr, d) => {
    const lim = fr.hw + SHELF;
    return fr.y + fr.slope * clamp(d, -lim, lim);
  };

  // ---- racing surface: 5 columns
  const cols = [-1, -0.5, 0, 0.5, 1];
  const parts = { surface: mb.icount, verge: [], kerbs: [], distant: [], kerbLods: [] };
  let base = mb.vcount;
  for (let i = 0; i <= n; i++) {
    track.frame(i * ds, f);
    const s = i * ds, nm = normalAt(f, f.slope);
    for (const c of cols) {
      const d = c * f.hw + f.edgeShift;
      mb.vertex(f.x + f.lx * d, yAt(f, d), f.z + f.lz * d, nm[0], nm[1], nm[2], s, d, KIND.TRACK / 255, 0, 0, 1);
    }
  }
  emitGrid(mb, base, n, 5);

  // ---- verges, both sides
  for (let side = 0; side < 2; side++) {
    const sg = side === 0 ? 1 : -1;
    base = mb.vcount;
    parts.verge.push(mb.icount);
    const NC = 13;
    for (let i = 0; i <= n; i++) {
      const k = i % n;
      track.frame(i * ds, f);
      const s = i * ds;
      const w = track.runW[side][k];
      const isGravel = track.runType[side][k] === SURF.GRAVEL;
      const kerb = track.kerb[side][k] || track.kerb[side][(k + 1) % n] || track.kerb[side][(k + n - 1) % n];
      const gi = GRAVEL_INSET, go = w - GRAVEL_OUTSET, span = Math.max(go - gi, 0);
      const es = [0, 0.5, KERB_W, gi, gi + 0.4, gi + span * 0.33, gi + span * 0.66, go - 0.4, go, w, w + 0.02, w + 1.5, w + outer];
      let prev = 0;
      for (let c = 0; c < NC; c++) {
        let e = es[c];
        if (c < 9) e = Math.min(e, w);
        e = Math.max(e, prev); prev = e;
        const d = f.edgeShift + sg * (f.hw + e);
        let y = yAt(f, d);
        if (c === NC - 1 && skirt) y -= skirt;                 // dips under a coarser terrain so they always overlap
        if (isGravel && c >= 4 && c <= 7 && span > 1.2) y -= 0.05;
        if (kerb && e <= KERB_W + 0.01) y -= 0.035;
        const nm = normalAt(f, e > SHELF ? 0 : f.slope);
        mb.vertex(f.x + f.lx * d, y, f.z + f.lz * d, nm[0], nm[1], nm[2], s, d, KIND.VERGE / 255, 0, 0, 1);
      }
    }
    emitGrid(mb, base, n, NC);
  }

  // ---- kerbs: serrated, rows every 0.3 m of lap station (on the physics' teeth: kerbStations)
  const prof = [0, 0.25, 0.5, 0.85, 1.2, KERB_W];
  for (let side = 0; side < 2; side++) {
    const sg = side === 0 ? 1 : -1, flags = track.kerb[side];
    // contiguous runs (the lap seam is handled by starting from a gap)
    let start = 0;
    while (start < n && flags[start]) start++;
    const allKerb = start === n;
    if (allKerb) start = 0;
    let i = start;
    do {
      if (flags[i] && (allKerb || !flags[(i + n - 1) % n])) {
        let len = 0;
        while (flags[(i + len) % n] && len < n) len++;
        const s0 = i * ds, stations = kerbStations(s0, s0 + len * ds, track.length), rows = stations.length - 1;
        const b0 = mb.vcount;
        for (let r = 0; r <= rows; r++) {
          const s = stations[r];
          track.frame(s, f);
          const ramp = Math.min(1, r / 3, (rows - r) / 3);
          const tooth = kerbTooth(track.wrapS(s));
          for (let c = 0; c < prof.length; c++) {
            const e = prof[c], d = f.edgeShift + sg * (f.hw + e);
            const h = (kerbProfile(e) + (e > 0.05 && e < KERB_W - 0.2 ? tooth : 0)) * ramp + 0.004;
            // normal from the cross profile slope
            const dh = (kerbProfile(e + 0.05) - kerbProfile(Math.max(e - 0.05, 0))) / 0.1 * ramp;
            const nm = normalAt(f, f.slope + dh * sg);
            mb.vertex(f.x + f.lx * d, f.y + f.slope * d + h, f.z + f.lz * d, nm[0], nm[1], nm[2], s, d, KIND.KERB / 255, 0, 0, 1);
          }
        }
        const k0 = mb.icount;
        emitGrid(mb, b0, rows, prof.length);
        parts.kerbs.push(k0, mb.icount - k0, i, len);
        const first = mb.icount;
        emitGrid(mb, b0, rows, prof.length, 6);
        parts.kerbLods.push([first, mb.icount - first]);
        i = (i + len) % n;
        if (i === start) break;
        continue;
      }
      i = (i + 1) % n;
    } while (i !== start);
  }
  // All three strips share stations and use the same stride at distance.
  let start = 0;
  for (const cols of [5, 13, 13]) {
    parts.distant.push(mb.icount);
    emitGrid(mb, start, n, cols, 3);
    start += (n + 1) * cols;
  }
  mb.parts = parts;
  return mb;
}

// Laps longer than a texture row (more than FOLD_W samples) store each data row folded over several texture rows
// and interpolate by hand.
const FOLD_W = 4096;
const foldRows = (n) => Math.ceil(n / FOLD_W);
function foldData(data, n) {
  const K = foldRows(n), out = new Uint16Array(FOLD_W * DATA_ROWS * K * 4);
  for (let r = 0; r < DATA_ROWS; r++) for (let i = 0; i < n; i++) {
    const o = ((r * K + Math.floor(i / FOLD_W)) * FOLD_W + (i % FOLD_W)) * 4;
    for (let c = 0; c < 4; c++) out[o + c] = data[(r * n + i) * 4 + c];
  }
  return out;
}
// The surveyed run-off map (track.js runoffMap: one row of 2 sides x span cells per survey station, rows wrapping
// round the lap) has more rows than a texture may be tall on the long laps, so its upload copy is laid out in K pages
// of H rows side by side: texel (page p, row j) holds map row (p*H + j) mod count. Each page carries one row more than
// it owns, the first row of the next page (of the lap, for the last), so the hardware's bilinear filter between a
// row and the next never leaves the page and the lap's seam needs no special case. A short lap is one page.
function runoffPages(count, span, max = MAX_TEXTURE_2D) {
  const K = Math.ceil(count / (max - 1)), H = Math.ceil(count / K);
  const pages = { K, H, count, span, width: K * 2 * span, height: H + 1 };
  if (pages.width > max) throw new Error(`run-off map too large for a texture (${count} rows x ${span} cells)`);
  return pages;
}
// data: (2*row + side)*span + cell texels of 2 bytes (the CPU's own copy, left untouched)
function pageRunoff(data, pages) {
  const { K, H, count, span, width, height } = pages, rowBytes = 4 * span, out = new Uint8Array(width * height * 2);
  for (let p = 0; p < K; p++) for (let j = 0; j < height; j++) {
    const r = (p * H + j) % count;
    out.set(data.subarray(r * rowBytes, (r + 1) * rowBytes), (j * width + p * 2 * span) * 2);
  }
  return out;
}
// Sizes of the per-circuit textures the road requests (both within MAX_TEXTURE_2D).
function roadTextureSizes(track) {
  const n = track.n, map = track.runoffMap;
  const runoff = map && runoffPages(map.count, map.span);
  return {
    trackData: n > MAX_TEXTURE_2D ? [FOLD_W, DATA_ROWS * foldRows(n)] : [n, DATA_ROWS],
    runoff: runoff && [runoff.width, runoff.height],
    paint: runoff && map.paint && [runoff.width, runoff.height],
  };
}

const TDATA_FOLDED = (n) => /* wgsl */`
fn tload(i: u32, row: f32) -> vec4f {
  return textureLoad(trackData, vec2i(i32(i % ${FOLD_W}u), i32(row) * ${foldRows(n)} + i32(i / ${FOLD_W}u)), 0);
}
fn tdata(s: f32, row: f32) -> vec4f {
  let f = fract(s / ru.length) * ${n}.0;
  let i0 = u32(floor(f)) % ${n}u; let i1 = (i0 + 1u) % ${n}u;
  return mix(tload(i0, row), tload(i1, row), fract(f));
}
fn tnear(s: f32, row: f32) -> vec4f {
  return tload(u32(round(fract(s / ru.length) * ${n}.0)) % ${n}u, row);
}`;
const TDATA = /* wgsl */`
fn tdata(s: f32, row: f32) -> vec4f {
  let n = f32(textureDimensions(trackData).x);
  return textureSampleLevel(trackData, dataSamp, vec2f(s / ru.length + 0.5 / n, (row + 0.5) / ${DATA_ROWS}.0), 0.0);
}
fn tnear(s: f32, row: f32) -> vec4f {
  let n = textureDimensions(trackData).x;
  return textureLoad(trackData, vec2i(i32(u32(round(fract(s / ru.length) * f32(n))) % n), i32(row)), 0);
}`;

const GRAVEL_EDGING = 0.2;     // width of the concrete edging round a gravel bed (m), inside the bed's outline
const ROAD_WGSL = (n, mapped, pages, pitLane) => /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_GBUFFER}
${WGSL_FRAME_BINDINGS}
${WGSL_LAYERS}
struct RoadU { length: f32, poleBar: f32, slotGap: f32, poleLat: f32, gridStart: f32, lemans: f32, lemansPole: f32, pad0: f32 }
${mapped ? '@group(1) @binding(3) var runoffMap: texture_2d<f32>;' : ''}
${mapped?.paint ? '@group(1) @binding(4) var paintMap: texture_2d<f32>;' : ''}
@group(1) @binding(0) var<uniform> ru: RoadU;
@group(1) @binding(1) var trackData: texture_2d<f32>;
@group(1) @binding(2) var dataSamp: sampler;
${n > MAX_TEXTURE_2D ? TDATA_FOLDED(n) : TDATA}

struct VIn { @location(0) pos: vec3f, @location(1) normal: vec4f, @location(2) uv: vec2f, @location(3) color: vec4f }
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) world: vec3f, @location(1) normal: vec3f, @location(2) uv: vec2f,
  @location(3) @interpolate(flat) kind: u32,
  @location(4) prev: vec3f,
}
@vertex fn vs_lamp(v: VIn) -> @builtin(position) vec4f { return view.viewProj * vec4f(v.pos, 1.0); }
@vertex fn vs(v: VIn) -> VOut {
  var o: VOut;
  let wp = vec4f(v.pos, 1.0);
  o.world = v.pos; o.normal = v.normal.xyz; o.uv = v.uv;
  o.kind = u32(v.color.r * 255.0 + 0.5);
  o.pos = view.viewProj * wp; o.prev = (view.prevViewProjNJ * wp).xyw;
  return o;
}

// exact box-filter coverage of the interval [a, b] by a footprint of width w centred on x
fn cov(x: f32, a: f32, b: f32, w0: f32) -> f32 {
  let w = max(w0, 1e-4);
  return max(min(x + 0.5 * w, b) - max(x - 0.5 * w, a), 0.0) / w;
}
// Eigenvalues of JᵀJ, the squared axes of a screen pixel's footprint
// in texture space. The road noise is low frequency. Its bandwidth
// follows the short axis with a floor set by the long one.
fn footprint(dx: vec2f, dy: vec2f) -> vec2f {
  let xx = dot(dx, dx); let yy = dot(dy, dy); let xy = dot(dx, dy);
  let gap = sqrt(sq(xx - yy) + 4.0 * xy * xy);
  return 0.5 * vec2f(xx + yy + gap, max(0.0, xx + yy - gap));
}
fn nz2(uv: vec2f, g1: vec2f, g2: vec2f) -> vec4f {
  let axes = footprint(g1, g2);
  let size = f32(textureDimensions(noiseTex).x);
  let lod = 0.5 * log2(max(1.0, max(axes.x * 0.25, axes.y) * size * size));
  return textureSampleLevel(noiseTex, sampAniso, uv, lod);
}

// Paired samples along the principal axis for the two overlapping
// asphalt textures. Share one footprint across colour, height, normals,
// roughness and AO. Offset only by the variance the mip did not cover.
fn asphalt(uv: vec2f, gx: vec2f, gy: vec2f) -> Lay {
  let dx = gx * gradK(); let dy = gy * gradK();
  let axes = footprint(dx, dy);
  let size = f32(textureDimensions(matAlbedo).x);
  let width = max(max(axes.x / 64.0, axes.y), 1.0 / (size * size));
  let lod = 0.5 * log2(width * size * size) + 0.1;
  let xx = dot(dx, dx); let yy = dot(dy, dy); let xy = dot(dx, dy);
  // Use the longer eigenvector formula to avoid cancellation at a pole.
  let v = select(vec2f(xy, axes.x - xx), vec2f(axes.x - yy, xy), xx >= yy);
  let axis = (dx * v.x + dy * v.y) * inverseSqrt(max(dot(v, v), 1e-32));
  let delta = axis * (0.25 * sqrt(max(0.0, 1.0 - width / max(axes.x, 1e-16))));
  let a = 0.5 * (textureSampleLevel(matAlbedo, sampAniso, uv - delta, ${MAT.ASPHALT}, lod)
               + textureSampleLevel(matAlbedo, sampAniso, uv + delta, ${MAT.ASPHALT}, lod));
  let b = 0.5 * (textureSampleLevel(matNormal, sampAniso, uv - delta, ${MAT.ASPHALT}, lod)
               + textureSampleLevel(matNormal, sampAniso, uv + delta, ${MAT.ASPHALT}, lod));
  return Lay(a.rgb, a.a, b.xy * 2.0 - 1.0, b.b, b.a);
}
fn asphalt2(p: vec2f, gx: vec2f, gy: vec2f) -> Lay {
  let rq = mat2x2f(0.8, 0.6, -0.6, 0.8);
  var a2 = asphalt(rq * p / 1.13 + vec2f(0.37, 0.61), rq * gx / 1.13, rq * gy / 1.13);
  a2.n = transpose(rq) * a2.n;
  return a2;
}
// Water left by the rain (view.misc.w: 0 dry .. 1 soaked). It gathers in the shallow hollows of the surface, which
// run along the direction of travel, so the same spot goes through three stages as the level rises: x = damp (the
// surface is dark with water), y = a film that glosses the texture over, z = a standing puddle.
// sd: metres along and across the track with their screen derivatives; bias: local offset of the level; h: height
// of the surface texture. The pattern repeats a whole number of times around the lap, so it has no seam at the line.
fn waterOn(sd: vec2f, dx: vec2f, dy: vec2f, bias: f32, h: f32) -> vec3f {
  let w = view.misc.w;
  if (w < 0.001) { return vec3f(0.0); }
  let k1 = vec2f(round(ru.length / 31.0) / ru.length, 1.0 / 8.3);
  let k2 = vec2f(round(ru.length / 140.0) / ru.length, 1.0 / 27.0);
  let a = nz2(sd * k1 + vec2f(0.13, 0.57), dx * k1, dy * k1);
  let b = nz2(sd * k2 + vec2f(0.71, 0.29), dx * k2, dy * k2);
  let lvl = w * 1.5 - 0.62 + (a.r - 0.5) * 0.75 + (b.g - 0.5) * 1.1 + bias;
  return vec3f(smoothstep(-0.34, 0.02, lvl), smoothstep(0.0, 0.34, lvl), smoothstep(0.4, 0.52, lvl - (h - 0.5) * 0.16));
}
${WGSL_RAIN_RINGS}
${WGSL_RAIN_HITS}
@group(1) @binding(5) var<storage, read> roadHits: array<u32>;
// The four cells surrounding the sample contain every impact that
// could reach it before the packet damps out. The procedural spectrum
// still supplies the unresolved smaller drops and the distant surface.
fn localImpacts(p: vec2f, px: f32, fill: f32, dx: vec2f, dy: vec2f) -> vec2f {
  let narrow = min(length(dx), length(dy));
  let dist = distance(p, view.camPos.xz);
  if (dist >= 13.0 || narrow >= 0.018 || px > 0.13) { return vec2f(0.0); }
  let uv = p * 4.0;
  let corner = vec2i(floor(uv - 0.5));
  let depth = mix(0.00028, 0.0038, fill);
  var slope = vec2f(0.0);
  for (var i = 0; i < 4; i++) {
    let cell = corner + vec2i(i & 1, i >> 1);
    let hit = roadHits[hitIndex(cell)];
    if (hit == 0u) { continue; }
    let sub = vec2f(vec2u(hit, hit >> 9u) & vec2u(511u));
    let d = (uv - vec2f(cell) - (sub + 0.5) / 512.0) * 0.25;
    let r2 = dot(d, d);
    if (r2 >= 0.015625) { continue; }
    let age = f32((hit >> 18u) & 255u) * (HIT_LIFE / 255.0);
    let amplitude = f32(hit >> 26u) / 63.0;
    let k = mix(430.0, 218.0, amplitude);
    let fade = (1.0 - smoothstep(0.007, 0.015625, r2)) * (1.0 - smoothstep(0.27, HIT_LIFE, age));
    slope += ringSlope(d, k, age, depth, dx, dy) * amplitude * fade;
  }
  return slope * mix(0.058, 0.165, fill) * (1.0 - smoothstep(9.0, 13.0, dist))
    * (1.0 - smoothstep(0.009, 0.018, narrow)) * (1.0 - smoothstep(0.052, 0.13, px));
}

${WGSL_DRAINAGE}

// Centimetre-scale wind ripples between individual impacts. Four wave
// directions share the shallow-water dispersion relation of the rings.
// Filter each band over the projected pixel. Return the variance that
// no longer fits in screen space so it can broaden the specular lobe.
fn sheetWaves(p: vec2f, dx: vec2f, dy: vec2f, amount: f32) -> vec3f {
  let w = view.wind.xy;
  // The four wave numbers and their finite-depth frequencies are fixed.
  // Fold them while building the pipeline, leaving wind and phase live.
  const kx = vec4f(29.0, 52.0, 85.0, 116.0);
  const ky = vec4f(16.0, -13.0, 24.0, -69.0);
  let a = kx * w.x - ky * w.y;
  let b = kx * w.y + ky * w.x;
  const k = sqrt(kx * kx + ky * ky);
  const omega = sqrt(k * (9.81 + 0.0000728 * k * k) * tanh(k * 0.0015));
  let phase = a * p.x + b * p.y - omega * view.camPos.w;
  let fx = a * dx.x + b * dx.y; let fy = a * dy.x + b * dy.y;
  let filterW = exp(-0.055 * (fx * fx + fy * fy));
  let slope = vec4f(0.0034, 0.0056, 0.0072, 0.009) * amount;
  let s = cos(phase) * filterW * slope / k;
  let variance = 0.5 * dot(slope * slope, 1.0 - filterW * filterW);
  return vec3f(dot(a, s), dot(b, s), variance);
}
// Height of a gravel bed where wheels have run, in metres (0 = untouched), from the track map (render/tracks.js):
// t.a = how deep the wheel sank (of RUT_MAX), t.r = that times 1 - q*q across the mark (q: 0 on the tyre's line,
// 1 at the edge of the mark). The tyre's own width is ploughed down; the stones it pushed aside lie heaped along
// both sides (about half of them: the rest are packed down or thrown).
fn rutH(t: vec4f) -> f32 {
  if (t.a < 0.004) { return 0.0; }
  let q2 = sat(1.0 - t.r / t.a);
  let sink = 1.0 - smoothstep(0.0, 0.36, q2);
  let heap = sin(sat((q2 - 0.36) / 0.64) * 3.14159);
  return t.a * ${RUT_MAX.toFixed(2)} * (heap * 0.5 - sink);
}

@fragment fn fs_gbuffer(in: VOut) -> GOut {
  let p = in.world;
  let s = in.uv.x; let d = in.uv.y;
  let gx = dpdx(p.xz); let gy = dpdy(p.xz);
  let dux = dpdx(in.uv); let duy = dpdy(in.uv);
  let wS = abs(dux.x) + abs(duy.x); let wD = abs(dux.y) + abs(duy.y);
  let px = max(length(gx), length(gy));                    // metres per pixel
  // the direction of travel (tS) on the ground, from the screen derivatives of s
  let detG = gx.x * gy.y - gx.y * gy.x;
  let sgG = select(-1.0, 1.0, detG >= 0.0);
  let gS = vec2f(dux.x * gy.y - duy.x * gx.y, duy.x * gx.x - dux.x * gy.x) * sgG;
  let tS = gS / max(length(gS), 1e-12);
  let dist = distance(p, view.camPos.xyz);
  let faceN = cross(dpdy(p), dpdx(p));
  let surveyed = in.kind >= ${KIND.SURVEY}u;
  let faceUp = select(vec3f(0.0, 1.0, 0.0), faceN * select(-1.0, 1.0, faceN.y >= 0.0), dot(faceN, faceN) > 1e-12);
  let N0 = normalize(select(in.normal, faceUp, surveyed));
  let t0 = tdata(s, 0.0);
  let hw = t0.x + select(-t0.w,t0.w,d>=0.0);
  let e = abs(d) - hw;
  let left = d >= 0.0;
  var kind = in.kind;
  if (surveyed) {
    kind = select(${KIND.VERGE}u,${KIND.TRACK}u,e<=0.0);
    if (in.kind == ${KIND.SURVEY_KERB}u) { kind=${KIND.KERB}u; }
  }
  var su = surfaceDefault();
  var nDetail = vec2f(0.0);

  if (kind == ${KIND.TRACK}u) {
    // ---------------- racing surface ----------------
    // two rotated copies at nearly the same scale, chosen by a patch mask: the repeat is hidden without the stone
    // ever being magnified into gravel. Outside the transition one copy has weight exactly 0 (layMix's blend is
    // exact at 0 and 1), so its four texture fetches and filter math are skipped.
    let patchMask = smoothstep(0.44, 0.56, nz2(p.xz / 5.3 + vec2f(0.21, 0.4), gx / 5.3, gy / 5.3).r);
    var L: Lay;
    if (patchMask <= 0.0) {
      L = asphalt(p.xz / 0.9, gx / 0.9, gy / 0.9);
    } else if (patchMask >= 1.0) {
      L = asphalt2(p.xz, gx, gy);
    } else {
      L = layMix(asphalt(p.xz / 0.9, gx / 0.9, gy / 0.9), asphalt2(p.xz, gx, gy), patchMask);
    }
    let fine = nz2(p.xz / 2.7, gx / 2.7, gy / 2.7);
    // one surface, resurfaced this season: no lane joints, saw cuts, cracks or patched sections, no stains. What a
    // new surface does show: the passes of the paver (bands about 4.5 m wide along the track, each a shade apart,
    // meeting without a seam), and a faint large-scale variation in tone.
    let mLong = nz2(vec2f(s / 260.0, d / 37.0), vec2f(dux.x / 260.0, dux.y / 37.0), vec2f(duy.x / 260.0, duy.y / 37.0));
    let mMid = nz2(p.xz / 19.0, gx / 19.0, gy / 19.0);
    let lane = (d + 40.0) / 4.5;
    let lf = fract(lane); let li = floor(lane);
    let tone = mix(hash21(vec2f(li, 3.1)), hash21(vec2f(li + 1.0, 3.1)), smoothstep(0.85, 1.0, lf)) - 0.5;
    var alb = L.c * (0.82 + 0.36 * mLong.r) * (0.85 + 0.30 * mMid.r) * (1.0 + 0.14 * tone);
    var rough = L.r;
    // The racing line has a faint sheen. Sliding tyres leave the actual marks below.
    let lo = d - t0.y;
    let streak = nz2(vec2f(s / 95.0, d / 2.3), vec2f(dux.x / 95.0, dux.y / 2.3), vec2f(duy.x / 95.0, duy.y / 2.3));
    let streak2 = nz2(vec2f(s / 31.0, d / 0.9), vec2f(dux.x / 31.0, dux.y / 0.9), vec2f(duy.x / 31.0, duy.y / 0.9));
    let core = exp(-sq(lo / 1.05)); let skirt = exp(-sq(lo / 2.4));
    let load = 0.22 + 0.78 * t0.z;
    let rub = sat((core * 0.75 + skirt * 0.4) * load * (0.5 + 0.75 * streak.a + 0.3 * (streak2.r - 0.5)));
    alb = mix(alb, vec3f(0.03, 0.03, 0.032), rub * 0.22);
    rough = mix(rough, 0.5, rub * 0.22);
    var flatten = rub * 0.15;
    var polish = mix(0.2, 0.31, rub);
    // ---- paint
    var paint = select(cov(e, -0.34, -0.16, wD), 0.0, surveyed);
    let sRel = s - ru.length * step(ru.length * 0.5, s);                      // metres from the start line, negative before it
    paint = max(paint, cov(sRel, -0.2, 0.2, wS) * step(e, -0.34));            // start / finish line
    // A separate starting grid can sit downstream of the lap timing stripe.
    if (ru.gridStart != 0.0) {
      paint = max(paint, cov(sRel - ru.gridStart, -0.12, 0.12, wS) * step(e, -0.34));
    }
    // chequered band just past a combined start / finish line
    let chk = step(0.5, fract(sRel / 0.6)) + step(0.5, fract((d + 30.0) / 0.6));
    if (ru.gridStart == 0.0) {
      paint = max(paint, cov(sRel, 0.35, 1.55, wS) * step(e, -0.34) * step(0.5, abs(chk - 1.0)) * sat(1.3 - max(wS, wD) * 3.0));
    }
    // Staggered 1x1 grid OR classic Le Mans echelon bay lines & driver start circles.
    var sighting = 0.0;
    if (ru.lemans > 0.5) {
      let gap = ${LEMANS.gap.toFixed(2)};
      let ang = ${LEMANS.angle.toFixed(4)};
      let sn = sin(ang); let cs = cos(ang);
      // Driver start circles along the far (left) edge of the straight
      let dMark = t0.x + t0.w - ${LEMANS.mark.toFixed(2)};
      let s0 = ru.lemansPole - 1.3 * sn;
      let kMark = round((s0 - sRel) / gap);
      if (kMark >= 0.0 && kMark < ${START_GRID_SIZE.slots.toFixed(1)}) {
        let ds = sRel - (s0 - kMark * gap);
        let dd = d - dMark;
        let r = length(vec2f(ds, dd));
        let wR = max(wS, wD);
        // Crisp painted white ring (radius 0.56 m, 9 cm stroke) + small centre spot
        paint = max(paint, cov(r, 0.48, 0.57, wR));
        paint = max(paint, cov(r, -0.01, 0.08, wR) * 0.75);
      }
      // Diagonal echelon bay dividers along the pit-wall (right) side
      let edgeR = -(t0.x - t0.w);
      let dRight = d - edgeR;
      if (dRight > -1.2 && dRight < 5.6) {
        // Transform into angled bay coordinates: u along bay normal, v along bay length (nose toward road)
        let sBay = sRel - (ru.lemansPole + 0.5 * gap);
        let uLine = sBay * cs + dRight * sn;
        let kBay = round(-uLine / (gap * cs));
        if (kBay >= 0.0 && kBay <= ${START_GRID_SIZE.slots.toFixed(1)}) {
          let distL = uLine + kBay * gap * cs;
          let vLen = dRight / max(cs, 0.1);
          paint = max(paint, cov(distL, -0.06, 0.06, max(wS, wD)) * cov(vLen, 0.3, 5.4, max(wS, wD)));
        }
        // Dashed nose alignment guide line parallel to the pit wall
        let bayRange = step(sRel, ru.lemansPole + 2.0) * step(ru.lemansPole - ${START_GRID_SIZE.slots.toFixed(1)} * gap - 2.0, sRel);
        paint = max(paint, cov(dRight, 4.95, 5.09, wD) * bayRange * 0.85);
      }
    } else {
      for (var col = 0; col < 2; col++) {
        let gd = d - select(-ru.poleLat, ru.poleLat, col == 0);
        let first = ru.poleBar - f32(col) * ru.slotGap;
        let row = round((first - sRel) / (2.0 * ru.slotGap));
        if (row >= 0.0 && row < ${(START_GRID_SIZE.slots / 2).toFixed(1)}) {
          let x = sRel - first + row * (2.0 * ru.slotGap);
          let width = ${(START_GRID_SIZE.width / 2).toFixed(2)};
          let halfStroke = ${(START_GRID_SIZE.stroke / 2).toFixed(2)};
          let bar = cov(x, -halfStroke, halfStroke, wS) * cov(gd, -width, width, wD);
          let stub = cov(x, -${START_GRID_SIZE.bracket}, halfStroke, wS) * cov(abs(gd), width - 2.0 * halfStroke, width, wD);
          paint = max(paint, max(bar, stub));
          sighting = max(sighting, cov(x, 0.0, 2.0, wS) * cov(gd, -width, -width + 0.10, wD));
        }
      }
    }
    // New paint follows the tooth of the stone, even on the racing line.
    let wear = smoothstep(0.5, 0.9, L.h * (0.55 + 0.9 * fine.g)) * 0.1;
    paint *= 1.0 - sat(wear);
    alb = mix(alb, vec3f(0.70, 0.70, 0.67) * (0.82 + 0.25 * fine.b), paint);
    alb = mix(alb, vec3f(0.72, 0.50, 0.035), sighting * (1.0 - sat(wear)));
    rough = mix(rough, 0.5, paint); flatten = max(flatten, paint * 0.5); polish *= 1.0 - paint * 0.6;
    // rubber the tyres have laid sliding: black, and smoother than the stone it fills
    let laid = sat(wheelTracks(p.xz).r * (0.75 + 0.5 * fine.g));
    alb = mix(alb, vec3f(0.02), laid * 0.78); rough = mix(rough, 0.44, laid * 0.5);
    // ---- after rain: water lies longest toward the edges, and the cars dry the line they drive first
    let dryLine = (core * 0.5 + skirt * 0.6) * load * 1.25 * (1.0 - smoothstep(0.62, 0.9, view.misc.w));
    var wt = waterOn(in.uv, dux, duy, smoothstep(-2.4, -0.2, e) * 0.22 - dryLine, L.h);
    if (view.venue.y > 0.05 && wt.y > 0.0) {
      let gD = vec2f(dux.y * gy.y - duy.y * gx.y, duy.y * gx.x - dux.y * gy.x) * sgG;
      let tD = gD / max(length(gD), 1e-12);
      // Texture depth is estimated from the stone, roller and rubber
      // masks. Retain the slow wetting/drying state after a shower.
      let textureDepth = clamp(0.71 + 0.22 * (L.h - 0.5) + 0.33 * (mMid.r - 0.5) - 0.11 * rub, 0.42, 1.05);
      let depth = filmDepth(N0, tD, d - t0.w, t0.x, textureDepth);
      let hollows = 0.43 * (mLong.r - 0.5) + 0.41 * (streak.r - 0.5) + 0.17 * (fine.r - 0.5)
                  + 0.63 * (mMid.g - 0.39) + 0.20 * (streak2.g - 0.39);
      let pooled = smoothstep(-0.22, 0.19, depth + hollows) * wt.y;
      let inflow = smoothstep(0.05, 2.0, view.venue.y) * smoothstep(0.25, 0.76, view.misc.w);
      wt.z = mix(wt.z, pooled, 0.94 * inflow);
    }
    // the film as the tyres have left it (the simulated field): cleared where they ran, heaped beside, levelling
    // again; the damp stays
    var heaped = 0.0;
    if (view.misc.w > 0.001) {
      let ws = waterShift(p.xz); let part = sat(-ws); let more = sat(ws);
      wt.y = sat(wt.y * (1.0 - 0.85 * part) + more * 0.3 * wt.x); wt.z = sat(wt.z * (1.0 - 0.95 * part) + 0.65 * more * wt.y);
      heaped = more * wt.y;
    }
    alb *= mix(1.0, mix(0.52, 0.85, paint), wt.x);                            // wet stone and binder are darker, paint hardly
    let filmRoughness = 0.18 + 0.085 * (fine.r - 0.5) + 0.09 * (streak.g - 0.45);
    rough = mix(mix(mix(rough, 0.38, wt.x * 0.9), filmRoughness, wt.y), 0.044, wt.z);
    flatten = max(flatten, max(wt.y * 0.55, wt.z));
    // rain falling now: the rings of the drops on the film and the puddles close by, a ruffled surface further off
    let rain = view.misc.z * wt.y;
    // Short waves where the tyres have shouldered water aside. Farther
    // away, these become a wider rather than a broken specular highlight.
    rough = rainRuffle(rough, rain, px);
    rough = mix(rough, max(rough, 0.19), heaped);
    var wave = vec3f(0.0);
    if (rain > 0.01 && px < 0.4) {
      let strength = rain * mix(0.21, 1.0, wt.z) * min(1.5, view.wind.z);
      wave = sheetWaves(p.xz, gx, gy, strength * (1.0 - smoothstep(0.25, 0.4, px)));
      rough = sqrt(sqrt(sq(sq(rough)) + wave.z));
    }
    su.albedo = alb; su.roughness = rough; su.ao = mix(L.ao, 1.0, 0.35);
    // (a film of water takes the place of the polished tops: the roughness above already carries it)
    // One byte holds two UNORM4 values. Polished stone (0..0.5)
    // occupies the low nibble and film coverage the high nibble.
    su.model = ${MODEL.ROAD}.0;
    su.param = (round(30.0 * polish * (1.0 - wt.y)) + 16.0 * round(15.0 * wt.y)) / 255.0;
    nDetail = L.n * (1.0 - flatten) * 0.7;
    if (rain > 0.01) {
      let impacts = localImpacts(p.xz, px, wt.z, gx, gy);
      nDetail += (rainRings(p.xz, px, wt.z, gx, gy) + impacts) * rain - wave.xy;
    }
    if (heaped > 0.015 && px < 0.23) {
      // Gradient of the actual displaced water surface, in world axes.
      let span = 0.064;
      let dx = vec2f(span, 0.0); let dz = dx.yx;
      let dh = vec2f(waterShift(p.xz + dx) - waterShift(p.xz - dx),
                     waterShift(p.xz + dz) - waterShift(p.xz - dz));
      nDetail -= dh * (0.0025 / (2.0 * span)) * wt.y * (1.0 - smoothstep(0.07, 0.23, px));
    }
  } else if (kind == ${KIND.KERB}u) {
    // ---------------- kerb ----------------
    let c = lay(${MAT.CONCRETE}, p.xz / 1.9, gx / 1.9, gy / 1.9);
    let par = step(0.5, fract(floor(s / 2.0) * 0.5));
    // paint scheme of this side (track data row 2, w: left + 4 * right): 0 red and white, 1 red and yellow,
    // 2 blue and yellow (Le Mans). Two codes share the channel, so it is read at the nearest station, never blended:
    // halfway between a station at 1 + 4 * 1 and one at 1 + 4 * 2 the filtered value is 7, which is neither's left
    let schemes = u32(round(tnear(s, 2.0).w));
    let scheme = select(schemes >> 2u, schemes, left) & 3u;
    let kerbA = select(vec3f(0.50, 0.028, 0.026), vec3f(0.02, 0.10, 0.40), scheme == 2u);
    var col = mix(kerbA, select(vec3f(0.70, 0.70, 0.67), vec3f(0.95, 0.64, 0.055), scheme >= 1u), par);
    let fine = nz2(p.xz / 1.3, gx / 1.3, gy / 1.3);
    let chip = smoothstep(0.62, 0.8, fine.g * 0.55 + c.h * 0.3 + fine.b * 0.25);
    col = mix(col, c.c, chip * 0.08);                      // a well kept circuit: the paint is nearly whole
    let bj = (0.5 - abs(fract(s / 2.0) - 0.5)) * 2.0;
    col = mix(col, vec3f(0.05), cov(bj, -0.008, 0.008, wS) * 0.8);
    let streak = nz2(vec2f(s / 40.0, d * 1.6), vec2f(dux.x / 40.0, dux.y * 1.6), vec2f(duy.x / 40.0, duy.y * 1.6));
    let rub = (1.0 - smoothstep(0.15, 1.25, e)) * smoothstep(0.35, 0.75, streak.a) * 0.2;
    col *= mix(1.0, 0.5, rub);
    // wet paint shines
    let wk = waterOn(in.uv, dux, duy, 0.05, 0.5);
    // serrated profile: ribs across the direction of travel every 0.6 m (matching the kerb mesh and physics teeth).
    su.albedo = col * mix(1.0, 0.8, wk.x);
    let ribF = fract(s / 0.6);
    let drop = cov(ribF, 0.84, 1.0, wS / 0.6);
    let ribs = sat(1.6 - wS / 0.2) * smoothstep(0.02, 0.2, e);
    let ribAO = 1.0 - 0.2 * ribs * max(drop, smoothstep(0.25, 0.0, ribF));       // (kept faint: a strong regular pattern strobes at speed)
    su.roughness = mix(mix(0.44, 0.6, rub) + chip * 0.05, 0.13, wk.x * 0.9); su.ao = mix(c.ao, 1.0, 0.5) * ribAO;
    nDetail = c.n * 0.4 * (1.0 - wk.y * 0.6) - tS * (mix(0.07, -0.35, drop) * ribs);
  } else {
    // ---------------- verge: grass, gravel bed, painted run-off, shelf behind the barrier ----------------
    let t1 = tdata(s, 1.0); let t2 = tdata(s, 2.0);
    let wall = select(t1.y, t1.x, left);
    let gravelK = select(t1.w, t1.z, left);
    let runoffK = select(t2.y, t2.x, left);
    let run = wall - hw;                                    // edge-to-barrier distance
    ${mapped ? `// the map's row at this station, in its page (runoffPages): page p holds rows p*H .. p*H + H, side by side
    let dims = textureDimensions(runoffMap);
    let span = ${pages.span}u;
    let station = fract(s / ru.length) * ${pages.count}.0;
    let page = min(u32(station), ${pages.count - 1}u) / ${pages.H}u;
    let rowIn = station - f32(page * ${pages.H}u);                        // rows into the page, 0 .. H
    let side0 = page * ${2 * pages.span}u + select(span, 0u, left);         // first texel of this side's cells
    let cell = clamp(e/${mapped.step.toFixed(3)}, .5, f32(span)-.5) + f32(side0);
    let uv = vec2f(cell,rowIn+.5) / vec2f(dims);
    let cover = textureSampleLevel(runoffMap, dataSamp, uv, 0.0).rg;
    let edgeDistance = (cover*255.0 - 128.0)/32.0;
    let aa = max(.02, .5*px);
    let masks = smoothstep(vec2f(-aa),vec2f(aa),edgeDistance);` : ''}
    let beyond = e - run;
    let mac = macroNoise(p.xz, gx, gy);
    let fine = nz2(p.xz / 2.7, gx / 2.7, gy / 2.7);
    var L = meadow(p.xz, gx, gy, dist, 0.0, 0.0, beyond, mac);
    // a kept verge is mown in passes along the track, each laying the blades the other way: bands about 2.4 m wide,
    // alternately a shade lighter and darker (the blades lean toward or away from the eye), out to where the mower
    // stops. Their edges are filtered by the pixel's size, so far bands settle to the mean.
    let mowW = max(px / 2.4, 0.04);
    let mow = smoothstep(0.5 - mowW, 0.5 + mowW, abs(fract(e / 4.8) * 2.0 - 1.0)) - 0.5;
    L.c *= 1.0 + 0.16 * mow * (1.0 - smoothstep(16.0, 28.0, e)) * (1.0 - sat(mowW * 2.0 - 0.2));
    // the turf is cut to the edge of the asphalt: only a narrow seam of soil shows under the overhanging blades
    // (plain soil: the stones of open ground, repeating along the whole lap, do not belong on a kept verge)
    let dirtW = (1.0 - smoothstep(0.03, 0.2, e + (fine.r - 0.5) * 0.14)) * 0.75;
    if (dirtW > 0.0) {
      var dirt = lay(${MAT.DIRT}, p.xz / 3.1, gx / 3.1, gy / 3.1);
      dirt.c = mix(dirt.c, vec3f(0.1, 0.082, 0.058), 0.8); dirt.h = mix(dirt.h, 0.4, 0.8);
      L = hblend(L, dirt, dirtW);
    }
    // gravel bed. A bed is built, not grown: the turf is cut to a line, a flush concrete edging holds the stones in,
    // and the stones lie a little below it. So its boundary is that line and what stands on it, never a mix of the
    // two grounds (and a bed begins and ends along the track at a line too, not by fading over a station).
    // gEdge: metres inside the bed's outline, negative outside (factor 7 compensates for 2-pass r=3 boxSmooth slope 1/7).
    let gEdge = ${mapped ? 'select(-4.0, edgeDistance.x, e >= 0.0 && e < run)' : `min(min(e - ${GRAVEL_INSET.toFixed(2)}, run - ${GRAVEL_OUTSET.toFixed(2)} - e), (gravelK - 0.5) * 7.0 * ru.length / ${n}.0)`};
    let gw = max(px, 0.015);
    let gIn = sat(gEdge / gw + 0.5);
    let wt0 = wheelTracks(p.xz);
    let rutH0 = rutH(wt0);
    let rutSunk = sat(-rutH0 / 0.05);
    // The gravel layer and its edging only influence the strip around the bed: outside gIn == 0 both weights are 0.
    var grav = Lay(vec3f(0.0), 0.0, vec2f(0.0), 0.0, 0.0);
    var gMask = 0.0;
    var edging = 0.0;
    if (gIn > 0.0) {
      grav = lay(${MAT.GRAVEL}, p.xz / 1.7, gx / 1.7, gy / 1.7);
      // (the stones lap a few centimetres onto the edging, stone by stone)
      gMask = sat((gEdge - ${GRAVEL_EDGING.toFixed(2)} + (grav.h - 0.5) * 0.05) / gw + 0.5);
      edging = gIn * (1.0 - gMask);
      // The bed is level and plain: no pattern is drawn into it (a regular one flickers in the corner of the eye at
      // speed). What shapes it is what has driven over it: each wheel's rut and the stones heaped beside it, from the
      // track map, as the slope of that surface in the normal and the darker, packed stones of the rut's floor.
      grav.c *= vec3f(1.12, 1.08, 1.0) * (0.85 + 0.3 * mac.m9.r) * (1.0 - 0.24 * rutSunk + 0.05 * sat(rutH0 / 0.03));
    }
    var rutN = vec2f(0.0);
    if (gMask > 0.0) {
      rutN = clamp(vec2f(rutH(wheelTracks(p.xz + vec2f(0.1, 0.0))) - rutH0, rutH(wheelTracks(p.xz + vec2f(0.0, 0.1))) - rutH0) * 10.0, vec2f(-1.2), vec2f(1.2)) * gMask;
    }
    // the turf stands a little proud of the edging and shades its rim; the stones sit below it
    L.c *= 1.0 - 0.45 * sat(1.0 + gEdge / 0.05) * (1.0 - gIn);
    if (edging > 0.0) {
      var edg = lay(${MAT.CONCRETE}, p.xz / 1.3, gx / 1.3, gy / 1.3);
      edg.c = mix(edg.c, vec3f(0.5, 0.5, 0.48), 0.6) * (0.92 + 0.12 * fine.r);
      edg.c = mix(edg.c, grav.c, step(0.9, fine.b) * 0.7);                      // a stone or two kicked onto it
      L = layMix(L, edg, edging);
    }
    if (gMask > 0.0) {
      grav.c *= 1.0 - 0.3 * sat(1.0 - (gEdge - ${GRAVEL_EDGING.toFixed(2)}) / 0.05);
      L = layMix(L, grav, gMask);
    }
    // painted asphalt run-off
    let rMask = ${mapped ? 'masks.y' : `sat((runoffK - 0.5) * 7.0 * ru.length / ${n}.0 / max(wS, 0.02) + 0.5)`} * step(0.0, e) * (1.0 - step(run, e));
    if (rMask > 0.001) {
      var asp = lay(${MAT.ASPHALT}, p.xz / 0.97, gx / 0.97, gy / 0.97);
      asp.c *= 1.12;
      ${mapped ? (mapped.paint ? `// surveyed paint on the run-off: each colour's outline rebuilt from the four cells around the point
      // (track.js paintDistances: label, distance to its patch's outline), so paint edges are smooth curves, not cells
      let pfx = cell - 0.5; let px0 = floor(pfx); let pu = pfx - px0;
      let plo = f32(side0); let phi = plo + f32(span) - 1.0;
      let pxa = u32(clamp(px0, plo, phi)); let pxb = u32(clamp(px0 + 1.0, plo, phi));
      let pya = min(u32(rowIn), ${pages.H - 1}u); let pyb = pya + 1u; let pv = rowIn - f32(pya);
      var ptex = array<vec2f, 4>(textureLoad(paintMap, vec2u(pxa, pya), 0).rg, textureLoad(paintMap, vec2u(pxb, pya), 0).rg,
                                textureLoad(paintMap, vec2u(pxa, pyb), 0).rg, textureLoad(paintMap, vec2u(pxb, pyb), 0).rg);
      var pw = array<f32, 4>((1.0 - pu) * (1.0 - pv), pu * (1.0 - pv), (1.0 - pu) * pv, pu * pv);
      var pSum = vec3f(0.0); var pCov = 0.0;
      for (var ia = 0u; ia < 4u; ia++) {
        let la = u32(round(ptex[ia].x * 255.0));
        var seen = la == 0u;
        for (var ib = 0u; ib < ia; ib++) { seen = seen || u32(round(ptex[ib].x * 255.0)) == la; }
        if (seen) { continue; }
        var sdp = 0.0;
        for (var ib = 0u; ib < 4u; ib++) {
          let db = ptex[ib].y * 255.0 / 32.0;
          sdp += pw[ib] * select(-db, db, u32(round(ptex[ib].x * 255.0)) == la);
        }
        let cvg = smoothstep(-aa, aa, sdp);
        var pcol = vec3f(0.80, 0.80, 0.78);
        if (la == 2u) { pcol = vec3f(0.55, 0.05, 0.04); } else if (la == 3u) { pcol = vec3f(0.85, 0.62, 0.05); }
        else if (la == 4u) { pcol = vec3f(0.08, 0.40, 0.29); } else if (la == 5u) { pcol = vec3f(0.06, 0.18, 0.50); }
        else if (la == 6u) { pcol = vec3f(0.16, 0.42, 0.70); }                                  // light blue (Le Mans)
        pSum += cvg * pcol; pCov += cvg;
      }
      if (pCov > 0.001) {
        let pcol = pSum / pCov;
        let pk = 0.92 * min(pCov, 1.0) * (1.0 - smoothstep(0.55, 0.95, asp.h * (0.6 + 0.8 * fine.g)) * 0.08);
        asp.c = mix(asp.c, pcol * (0.9 + 0.2 * fine.b), pk);
        asp.r = mix(asp.r, 0.5, pk * 0.8);
        asp.n *= 1.0 - pk * 0.4;
      }` : '') : `// signature paint: coral limit band at the edge, then diagonal glacier-blue chevrons
      let diag = (s + e * 1.35) / 15.0;
      let stripe = cov(fract(diag) - 0.5, -0.27, 0.27, (wS + wD * 1.35) / 15.0);
      var pc = mix(vec3f(0.56, 0.60, 0.63), vec3f(0.018, 0.085, 0.20), stripe);
      let limit = cov(e, 0.35, 1.7, wD);
      pc = mix(pc, vec3f(0.62, 0.105, 0.05), limit);
      let inner = cov(e, 2.1, run - 0.5, wD) * step(4.5, run);
      let pk = max(limit, inner) * (1.0 - smoothstep(0.55, 0.95, asp.h * (0.6 + 0.8 * fine.g)) * 0.10);
      asp.c = mix(asp.c, pc * (0.85 + 0.25 * fine.b), pk);
      asp.r = mix(asp.r, 0.5, pk * 0.8);
      asp.n *= 1.0 - pk * 0.4;`}
      L = layMix(L, asp, rMask);
    }
    ${pitLane ? `let pitS=s-select(0.0,ru.length,s>ru.length*.5);
    if (!left && beyond>=0.0 && pitS>=${pitLane[0].toFixed(1)} && pitS<=${pitLane[1].toFixed(1)}) {
      L=lay(${MAT.ASPHALT},p.xz/.97,gx/.97,gy/.97);
    }` : ''}
    // wet: the painted run-off like the track (puddles and all), the gravel only darker
    let wv = waterOn(in.uv, dux, duy, 0.08, L.h) * vec3f(max(rMask, gMask * 0.8), rMask, rMask);
    // (grass the wheels have pressed flat lies paler and shinier than the turf standing beside it; where a wheel
    // slid, the turf is torn down to the soil)
    let turf = wt0 * (1.0 - gIn) * (1.0 - rMask);
    let torn = sat(turf.a * (0.7 + 0.6 * fine.g));
    L.c = mix(L.c * mix(vec3f(1.0), vec3f(1.22, 1.2, 0.86), turf.g * 0.8), vec3f(0.085, 0.066, 0.044), torn * 0.85);
    L.r = mix(L.r * (1.0 - 0.22 * turf.g), 0.85, torn);
    su.albedo = L.c * mix(1.0, 0.58, wv.x); su.roughness = mix(mix(mix(L.r, 0.4, wv.x * 0.85), 0.15, wv.y), 0.035, wv.z); su.ao = L.ao;
    // the turf in the rain: wet blades a little darker, with a sheen (as the meadows, common.js wetten())
    let turfW = view.misc.w * (1.0 - max(gIn, rMask));
    su.albedo *= mix(1.0, 0.8, turfW); su.roughness = mix(su.roughness, min(su.roughness, 0.4), turfW);
    nDetail = L.n * mix(0.9, 1.5, gMask) * (1.0 - max(wv.y * 0.55, wv.z));
    nDetail -= rutN;
    su.ao *= 1.0 - 0.3 * rutSunk * gMask;
  }
  if (surveyed) {
    let stripe = cov(e, -0.08, 0.08, wD);
    su.albedo = mix(su.albedo,vec3f(.70,.70,.67),stripe);
    su.roughness = mix(su.roughness,.55,stripe);
  }
  su.N = normalize(N0 + vec3f(nDetail.x, 0.0, nDetail.y));
  return packG(su, pixelVelocity(in.pos, in.prev));
}`;

class Road {
  constructor(track, impacts) { this.track = track; this.impacts = impacts; }

  _texShape() { return roadTextureSizes(this.track).trackData; }
  _data() {
    const data = halfArray(buildTrackData(this.track));
    return this.folded ? foldData(data, this.track.n) : data;
  }

  async init() {
    const d = gpu.device, track = this.track;
    const map = track.runoffMap, pages = map && runoffPages(map.count, map.span);
    const surfaceTex = map && dataTexture('runoff-survey', 'rg8unorm', pages.width, pages.height, pageRunoff(map.distances, pages), 2);
    const paintTex = map?.paint && dataTexture('runoff-paint', 'rg8unorm', pages.width, pages.height, pageRunoff(map.paint, pages), 2);
    this.folded = track.n > MAX_TEXTURE_2D;
    const [tw, th] = this._texShape();
    this.dataTex = dataTexture('trackData', 'rgba16float', tw, th, this._data(), 8);
    const grid = track.def.startGrid;
    const pole = startGridSlot(track, 0), second = startGridSlot(track, 1);
    this.ubo = uniformBuffer('road', 32);
    this._uboData = new Float32Array([track.length, pole.bar, pole.bar - second.bar, pole.d, grid?.start ?? 0, 0, pole.bar - 3, 0]);
    this._lemans = false;
    d.queue.writeBuffer(this.ubo, 0, this._uboData);
    const mb = buildMeshes(track);
    this._chunks(mb.parts);
    this.drawList = [];
    this.mesh = mb.upload('road');
    this.layout = d.createBindGroupLayout({
      label: 'road',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: {} },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: {} },
        ...(map ? [{ binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: {} }] : []),
        ...(paintTex ? [{ binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: {} }] : []),
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
      ],
    });
    this.group = d.createBindGroup({
      layout: this.layout,
      entries: [
        { binding: 0, resource: { buffer: this.ubo } },
        { binding: 1, resource: this.dataTex.createView() },
        { binding: 2, resource: sampler('linearURepeat') },
        ...(map ? [{ binding: 3, resource: surfaceTex.createView() }] : []),
        ...(paintTex ? [{ binding: 4, resource: paintTex.createView() }] : []),
        { binding: 5, resource: { buffer: this.impacts } },
      ],
    });
    const module = shader('road', ROAD_WGSL(track.n, map, pages, track.surveyRoad && track.def.venue.pits?.lane));
    this.lampDepth = await renderPipeline({
      label: 'road-headlamp', layout: d.createPipelineLayout({ bindGroupLayouts: [frameBindGroupLayout()] }),
      vertex: { module, entryPoint: 'vs_lamp', buffers: [VERTEX_LAYOUT] },
      primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: depthShadow(2, 1.8),
    });
    this.pipe = await renderPipeline({
      label: 'road-gbuffer',
      layout: d.createPipelineLayout({ bindGroupLayouts: [frameBindGroupLayout(), this.layout] }),
      vertex: { module, entryPoint: 'vs', buffers: [VERTEX_LAYOUT] },
      fragment: { module, entryPoint: 'fs_gbuffer', targets: gbufferTargets() },
      primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
      depthStencil: DEPTH_MAIN,
    });
  }

  setLeMans(on) {
    const v = !!on;
    if (this._lemans === v || !this.ubo) return;
    this._lemans = v;
    this._uboData[5] = v ? 1 : 0;
    gpu.device.queue.writeBuffer(this.ubo, 0, this._uboData);
  }

  // Refresh the data texture (e.g. once the racing line is known).
  updateData() {
    const [w, h] = this._texShape();
    gpu.device.queue.writeTexture({ texture: this.dataTex }, this._data(), { bytesPerRow: w * 8, rowsPerImage: h }, [w, h]);
  }

  // Frustum-culled chunks of CH centreline samples: index ranges of the surface and both verges, plus kerb runs.
  _chunks(parts) {
    if (parts.surveyRoad) { this.chunks = parts.surveyRoad; return; }
    const tr = this.track, n = tr.n, CH = 48, list = [];
    const box = (i0, i1) => {
      const b = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
      for (let k = i0; k <= i1; k++) {
        const i = k % n, e = tr.hw[i] + Math.max(tr.runW[0][i], tr.runW[1][i]) + (tr.def.env.meshOuter ?? OUTER) + 1;
        b[0] = Math.min(b[0], tr.px[i] - e); b[1] = Math.min(b[1], tr.py[i] - e * 0.25 - 2); b[2] = Math.min(b[2], tr.pz[i] - e);
        b[3] = Math.max(b[3], tr.px[i] + e); b[4] = Math.max(b[4], tr.py[i] + e * 0.25 + 2); b[5] = Math.max(b[5], tr.pz[i] + e);
      }
      return b;
    };
    for (let i0 = 0; i0 < n; i0 += CH) {
      const i1 = Math.min(n, i0 + CH);
      const u = i0 / 3, v = Math.ceil(i1 / 3) - u;
      const distant = [parts.distant[0] + u * 24, v * 24, parts.distant[1] + u * 72, v * 72, parts.distant[2] + u * 72, v * 72];
      list.push({ box: box(i0, i1), distant, ranges: [parts.surface + i0 * 24, (i1 - i0) * 24, parts.verge[0] + i0 * 72, (i1 - i0) * 72, parts.verge[1] + i0 * 72, (i1 - i0) * 72] });
    }
    const K = parts.kerbs;
    for (let k = 0; k < K.length; k += 4) list.push({ box: box(K[k + 2], K[k + 2] + K[k + 3]), ranges: [K[k], K[k + 1]], distant: parts.kerbLods[k / 4] });
    this.chunks = list;
  }

  prepare(renderer, view) {
    // The survey tolerance projects to less than half a pixel at the switch.
    this._cull(view, this.drawList, Math.max(215, 285 * renderer.lodScale));
  }

  _cull(view, out, limit = Infinity) {
    out.length = 0;
    // Emit by sub-range slot (surface, verge0, verge1) so contiguous visible chunks merge cleanly into few draws.
    const vis = this._vis ??= [];
    vis.length = 0;
    for (const c of this.chunks) {
      const b = c.box;
      if (!aabbInFrustum(view.planes, view.planeCount, b[0], b[1], b[2], b[3], b[4], b[5])) continue;
      if (limit === Infinity) { vis.push(c.ranges); continue; } // lamp shadow frusta
      const p = view.pos;
      const dx = Math.max(b[0] - p[0], 0, p[0] - b[3]);
      const dz = Math.max(b[2] - p[2], 0, p[2] - b[5]);
      vis.push(dx * dx + dz * dz > limit * limit ? c.distant : c.ranges);
    }
    for (let slot = 0; slot < 6; slot += 2) {
      for (let i = 0; i < vis.length; i++) {
        const r = vis[i];
        if (slot >= r.length) continue;
        const start = r[slot], count = r[slot + 1], L = out.length;
        if (L && out[L - 2] + out[L - 1] === start) out[L - 1] += count;
        else out.push(start, count);
      }
    }
  }

  // The near asphalt itself intercepts the beam. Cull from the lamp so a crest still blocks
  // the road beyond it when the driver looks backwards, or when a mirror is being rendered.
  drawLamp(pass, view) {
    const list = this._lampList ??= [];
    this._cull(view, list);
    pass.setPipeline(this.lampDepth);
    this._drawRanges(pass, list);
  }

  draw(pass, kind) {
    if (kind !== 'gbuffer' || !this.drawList.length) return;
    pass.setPipeline(this.pipe);
    pass.setBindGroup(1, this.group);
    this._drawRanges(pass, this.drawList);
  }

  _drawRanges(pass, L) {
    pass.setVertexBuffer(0, this.mesh.vb);
    pass.setIndexBuffer(this.mesh.ib, 'uint32');
    for (let i = 0; i < L.length; i += 2) pass.drawIndexed(L[i + 1], 1, L[i]);
  }
}

export { Road, buildMeshes, surveyLodRows, runoffPages, pageRunoff, roadTextureSizes, buildTrackData, foldData, ROAD_WGSL };
