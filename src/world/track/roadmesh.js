// The circuit corridor as explicit geometry: racing surface, kerbs, and the verge / gravel / painted run-off
// between the track edge and the barriers (plus a 3 m shelf behind them that meets the terrain).
// Materials are resolved per pixel from track coordinates (uv = s, d) and a small per-metre data texture,
// so zone borders stay crisp at any distance.
import { breathe, finish, inPieces } from '../../core/pieces.js';
import { groundPages, GROUND_SHADER } from './ground.js';
import { LANES, WGSL_DRAINAGE_AT } from './drainage.js';
import { gpu, storageBuffer, shader, renderPipeline, uniformBuffer, sampler, dataTexture, halfArray, MAX_TEXTURE_2D } from '../../gpu/device.js';
import { WGSL_VIEW, WGSL_COMMON, WGSL_GBUFFER, WGSL_FRAME_BINDINGS, WGSL_LAYERS, RELIEF_SHADE, WGSL_RAIN_EXPOSURE, WGSL_RAIN_RINGS, WGSL_RAIN_HITS, MeshBuilder, frameBindGroupLayout, gbufferTargets, DEPTH_MAIN, depthShadow, VERTEX_LAYOUT, MODEL } from '../../render/common.js';
import { WGSL_DRAINAGE } from '../../render/rainPhysics.js';
import { MAT, MAT_M, layAt, wildAt, deepAt } from '../../render/textures.js';
import { RUT_MAX } from '../../render/tracks.js';
import { SURF, KERB_W, GRAVEL_INSET, GRAVEL_OUTSET, SHELF, kerbProfile, kerbTooth, kerbStations } from './track.js';
import { aabbInFrustum, clamp, boxSmooth } from '../../core/math.js';
import { START_GRID_SIZE, startGridSlot } from '../../sim/race.js';
import { LEMANS } from '../../sim/lemans.js';

const KIND = { TRACK: 0, VERGE: 1, KERB: 2, SURVEY: 3, SURVEY_KERB: 4, APRON: 5 };
const OUTER = 3.0;       // shelf behind the barrier line covered by this mesh (m)

// Per-metre data the shader samples by s. Rows: 0 (hw, lineD, rubber, edgeShift)  1 (wallL, wallR, gravelL, gravelR)
//                                              2 (runoffL, runoffR, braking, kerb colours)
//                                              3 (phaseL, phaseR, concrete inner & outer; surveyed only)
// The surveyed courses use the otherwise idle gravel and run-off
// channels for slab phase, end distance, divider and second-row end.
const DATA_ROWS = 4;
function buildTrackData(track) {
  const n = track.n, d = new Float32Array(n * DATA_ROWS * 4);
  const smoothFlag = (arr, fn, r = 3, p = 2) => boxSmooth(Float64Array.from(arr, fn), r, p);
  const field=track.surveyRoad?.data, slabs=field?.bowl;
  const gravel = !field && [0, 1].map((s) => smoothFlag(track.runType[s], (v) => (v === SURF.GRAVEL ? 1 : 0)));
  const runoff = !field && [0, 1].map((s) => smoothFlag(track.runType[s], (v) => (v === SURF.RUNOFF ? 1 : 0)));
  const none = new Float32Array(n), lineD = track.lineD || none, { laid, braked } = track.rubber || { laid: none, braked: none };
  for (let i = 0; i < n; i++) {
    d.set([track.hw[i], lineD[i], laid[i], track.edgeShift[i]], i * 4);
    const a=6*i;
    const first = field ? slabs?.[a+2] ?? 0 : gravel[0][i];
    const second = field ? (slabs?.[a+1] ? slabs[a+3] : -5) : gravel[1][i];
    d.set([track.wall[0][i], track.wall[1][i], first, second], (n+i)*4);
    d.set([field ? slabs?.[a+4] ?? 0 : runoff[0][i], field ? slabs?.[a+5] ?? 0 : runoff[1][i],
           braked[i], track.kerbScheme[0][i] + 4*track.kerbScheme[1][i]], (2*n+i)*4);
    if (field) d.set([field.phaseK[2*i],field.phaseK[2*i+1],slabs?.[a]??0,slabs?.[a+1]??0], (3*n+i)*4);
  }
  return d;
}

// Only the distant draw indices are coarsened. Keep the outer vertices
// of every shoulder, all material changes and the two rows at each draw
// boundary. A close draw can then meet a distant one without a T-junction.
const ROAD_CHUNK = 64;
const ROAD_ERROR = .065;

function upright(v,a,b,c) {
  a*=3; b*=3; c*=3;
  return (v[b+2]-v[a+2])*(v[c]-v[a]) - (v[b]-v[a])*(v[c+2]-v[a+2]) > .0001;
}

function surveyLodRows(track) {
  const { n, ds, surveyRoad: { columns, xyz, stations, material } } = track;
  const fixed = new Uint8Array(n), keep = new Uint32Array(n);
  fixed[0] = fixed[n-1] = 1;
  const m=2*(columns-1);
  for (let i=1; i<n; i++) {
    if (Math.floor(stations[i*columns]/ROAD_CHUNK) !== Math.floor(stations[(i-1)*columns]/ROAD_CHUNK)) fixed[i-1]=fixed[i]=1;
    if (material[i*m]!==material[(i-1)*m] || material[(i+1)*m-1]!==material[i*m-1]) fixed[i]=1;
  }
  const fits = (a,b) => {
    for (let row=a+1; row<b; row++) {
      // The outermost strip does not collapse. At high kerbs a fan
      // that spans too many sections can move its crown through the
      // ground even when all its corner vertices fit the chord.
      const u = row * columns * 3 + 1, v = u + (columns - 1) * 3;
      if (b-a > 3 && (Math.abs(xyz[u]-xyz[u+3]) > .06 || Math.abs(xyz[v]-xyz[v-3]) > .06)) return false;
      const t=(row-a)/(b-a);
      for (let col=0; col<columns; col++) {
        const x=(a*columns+col)*3, y=(b*columns+col)*3, z=(row*columns+col)*3;
        const dx=xyz[z]-xyz[x]-t*(xyz[y]-xyz[x]);
        const dy=xyz[z+1]-xyz[x+1]-t*(xyz[y+1]-xyz[x+1]);
        const dz=xyz[z+2]-xyz[x+2]-t*(xyz[y+2]-xyz[x+2]);
        if (dx*dx+dy*dy+dz*dz > ROAD_ERROR*ROAD_ERROR) return false;
      }
    }
    // Check both fans at the kerb returns. Their narrowest band
    // is only 115 mm wide, so a lateral tolerance alone is unsafe.
    for (let i=a; i<b; i++) {
      const x=i*columns, y=x+columns, l=columns-1;
      const u=(2*i<a+b ? a : b)*columns, v=(2*(i+1)<a+b ? a : b)*columns;
      if (!upright(xyz,x,y,v+1) || !upright(xyz,u+l-1,y+l,x+l)) return false;
      if (u!==v && (!upright(xyz,x,v+1,u+1) || !upright(xyz,u+l-1,v+l-1,y+l))) return false;
    }
    return true;
  };
  const span=Math.max(2,Math.round(9/ds));
  for (let a=0; a<n-1;) {
    let b=a+1;
    while (!fixed[b] && b-a<span && fits(a,b+1)) b++;
    for (let i=a; i<=b; i++) keep[i]=(i-a < b-i) ? a : b;
    a=b;
  }
  return keep;
}

// Contract a set of non-adjacent apron vertices. Every changed triangle
// stays in one draw and in the same 6 cm vertical slab as the triangles
// it replaces. The terrain skirt and the road join are locked.
function surveyLodVertices(track) {
  const { n, surveyRoad:{ xyz, faces, columns, stations, data } }=track;
  const base=n*columns, count=stations.length;
  const rows=surveyLodRows(track), to=new Uint32Array(count);
  for (let i=0;i<base;i++) {
    const j=i%columns;
    to[i]=j===0 || j===columns-1 ? i : rows[Math.floor(i/columns)]*columns+j;
  }
  const start=6*(columns-1)*n;
  const head=new Int32Array(count-base).fill(-1), next=new Int32Array(faces.length-start);
  const lock=new Uint8Array(count-base);
  for (let p=start;p<faces.length;p++) {
    const i=faces[p]-base;
    if (i>=0) { next[p-start]=head[i]; head[i]=p; }
  }
  const adj = k => k%3===2 ? k-2 : k+1;
  for (let i=base;i<count;i++) {
    const j=i-base, first=head[j];
    to[i]=i;
    if (first<0 || lock[j] || data.where[j*3+2]>0) continue;
    const x=xyz[3*i], y=xyz[3*i+1], z=xyz[3*i+2];
    const chunk=Math.floor(stations[faces[first-first%3]]/ROAD_CHUNK);
    let xx=0,xz=0,zz=0,xy=0,zy=0,shortest=12,goal=-1;
    for (let k=first;k>=0;k=next[k-start]) {
      if (Math.floor(stations[faces[k-k%3]]/ROAD_CHUNK)!==chunk) { goal=-1; break; }
      const a=faces[adj(k)], dx=xyz[3*a]-x, dy=xyz[3*a+1]-y, dz=xyz[3*a+2]-z;
      xx+=dx*dx; xz+=dx*dz; zz+=dz*dz; xy+=dx*dy; zy+=dz*dy;
      const d=dx*dx+dz*dz;
      if (d<shortest && a>=base && !data.where[(a-base)*3+2]) { shortest=d; goal=a; }
    }
    const det=xx*zz-xz*xz;
    if (goal<0 || det<.0001) continue;
    const sx=(zz*xy-xz*zy)/det, sz=(xx*zy-xz*xy)/det;
    let collapsed=0;
    for (let k=first;k>=0;k=next[k-start]) {
      const p=adj(k), a=faces[p], b=faces[adj(p)];
      const h=y+sx*(xyz[3*a]-x)+sz*(xyz[3*a+2]-z);
      if (Math.abs(xyz[3*a+1]-h)>.03) { collapsed=0; break; }
      if (a===goal || b===goal) collapsed++;
      else if (!upright(xyz,goal,a,b)) { collapsed=0; break; }
    }
    if (collapsed!==2) continue;
    to[i]=goal;
    for (let k=first;k>=0;k=next[k-start]) {
      const a=faces[adj(k)];
      if (a>=base) lock[a-base]=1;
    }
  }
  return to;
}

// Accumulate area-weighted normals on the continuous survey vertices,
// before splitting them for UVs, draw chunks and material attributes.
// Keep the two sides of a raised kerb independent of the bank beside it.
// Both levels of detail then shade a shared edge identically.
function surveyNormals(xyz, faces, material) {
  const normal = new Float32Array(xyz.length);
  for (let i=0; i<faces.length; i+=3) {
    if (material[i/3]===SURF.KERB) continue;
    const a=3*faces[i], b=3*faces[i+1], c=3*faces[i+2];
    const ux=xyz[b]-xyz[a], uy=xyz[b+1]-xyz[a+1], uz=xyz[b+2]-xyz[a+2];
    const vx=xyz[c]-xyz[a], vy=xyz[c+1]-xyz[a+1], vz=xyz[c+2]-xyz[a+2];
    const x=uy*vz-uz*vy, y=uz*vx-ux*vz, z=ux*vy-uy*vx;
    for (let j=i; j<i+3; j++) {
      const p=3*faces[j];
      normal[p]+=x; normal[p+1]+=y; normal[p+2]+=z;
    }
  }
  for (let i=0; i<normal.length; i+=3) {
    const x=normal[i], y=normal[i+1], z=normal[i+2];
    const len=Math.sqrt(x*x+y*y+z*z);
    if (len>0) {
      normal[i]=x/len; normal[i+1]=y/len; normal[i+2]=z/len;
    } else normal[i+1]=1;
  }
  return normal;
}

function* addSurveySurface(track, mb) {
  const { xyz, faces, material, offsets, stations, columns, data }=track.surveyRoad;
  const count=stations.length, L=track.length, base=track.n*columns;
  const normal=surveyNormals(xyz,faces,material);
  yield;
  const chunks=Math.ceil(L/ROAD_CHUNK), parts=[];
  // A counting sort keeps adjacent chunks contiguous in both index
  // streams without retaining one JavaScript array per section.
  const slot=i=>Math.floor(stations[faces[i]]/ROAD_CHUNK)%chunks;
  const begin=new Uint32Array(chunks+1), order=new Uint32Array(faces.length/3);
  for (let i=0;i<faces.length;i+=3) begin[slot(i)+1]++;
  for (let i=1;i<begin.length;i++) begin[i]+=begin[i-1];
  const cursor=begin.slice();
  for (let i=0;i<faces.length;i+=3) order[cursor[slot(i)]++]=i;
  // Share vertices except on a material boundary or at the UV seam.
  const main=new Uint32Array(count), kerb=new Map(), bank=new Map();
  const vertex = (id,kind,wraps) => {
    const wrap=wraps && stations[id]<L/2, key=id+(wrap?count:0);
    const simple=!wrap && kind===(id>=base ? KIND.APRON : KIND.SURVEY);
    const cache=kind===KIND.SURVEY_KERB ? kerb : bank;
    const code=key+(kind===KIND.APRON ? count*2 : 0);
    const prev=simple ? main[id] : cache.get(code);
    if (prev) return prev-1;
    const shelf=id>=base ? data.where[(id-base)*3+2] : 0;
    const p=3*id;
    const made=mb.vertex(xyz[p],xyz[p+1],xyz[p+2],normal[p],normal[p+1],normal[p+2],
                         stations[id]+(wrap?L:0),offsets[id],kind/255,shelf,0,1);
    if (simple) main[id]=made+1;
    else cache.set(code,made+1);
    return made;
  };
  function* emit(to) {
    let j=0;
    for (let k=0;k<chunks;k++, yield) {
      if (begin[k]===begin[k+1]) continue;
      const first=mb.icount, box=to?null:[Infinity,Infinity,Infinity,-Infinity,-Infinity,-Infinity];
      for (let p=begin[k];p<begin[k+1];p++) {
        const i=order[p];
        let a=faces[i], b=faces[i+1], c=faces[i+2];
        if (to) {
          a=to[a]; b=to[b]; c=to[c];
          if (a===b || b===c || a===c) continue;
        } else {
          for (let t=i;t<i+3;t++) for (let axis=0;axis<3;axis++) {
            const v=xyz[3*faces[t]+axis];
            box[axis]=Math.min(box[axis],v); box[axis+3]=Math.max(box[axis+3],v);
          }
        }
        const wrap=Math.max(stations[a],stations[b],stations[c])-Math.min(stations[a],stations[b],stations[c])>L/2;
        const kind=material[i/3]===SURF.KERB ? KIND.SURVEY_KERB : material[i/3]===SURF.ASPHALT ? KIND.SURVEY : KIND.APRON;
        mb.tri(vertex(a,kind,wrap),vertex(b,kind,wrap),vertex(c,kind,wrap));
      }
      const ranges=[first,mb.icount-first];
      if (to) parts[j++].distant=ranges;
      else parts.push({box,ranges});
    }
  }
  yield* emit(null);
  yield* emit(surveyLodVertices(track));
  return parts;
}

function emitGrid(mb, base, rows, cols, step = 1) {
  for (let r = 0; r < rows; r += step) for (let c = 0; c < cols - 1; c++) {
    const a = base + r * cols + c;
    const b = a + Math.min(step, rows - r) * cols;
    mb.quadN(a, b, b + 1, a + 1);
  }
}

function buildMeshes(track) { return finish(meshes(track)); }
// (the same as a job: core/pieces.js)
function* meshes(track) {
  const n = track.n, ds = track.ds;
  const outer = track.def.env.meshOuter ?? OUTER, skirt = track.def.env.meshSkirt ?? 0;
  const road = track.surveyRoad;
  const mb = road ? new MeshBuilder(road.stations.length + n*3, Math.ceil(road.faces.length*1.55))
                  : new MeshBuilder(n * 34, n * 180);
  if (road) {
    mb.parts = { surveyRoad: yield* addSurveySurface(track, mb) };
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
// Size of the data texture (within MAX_TEXTURE_2D).
function roadTextureSizes({ n }) { return n > MAX_TEXTURE_2D ? [FOLD_W, DATA_ROWS * foldRows(n)] : [n, DATA_ROWS]; }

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
// The surveyed concrete follows the bank inside the left edge. The
// little Karussell's outer row ends before the inner one. Material
// changes here precede rubber and the shared water film.
const BOWL_WGSL = /* wgsl */`
    let panel = tdata(s,1.).zw;
    if (panel.y > -1.) {
      let edges = tdata(s,3.).zw;
      let split = tdata(s,2.).xy;
      let x = t0.x+t0.w-d;
      let width = max(.001, wD+.08*wS);
      let row = select(0.,smoothstep(-.5*width,.5*width,x-split.x),split.x>0.);
      let across = cov(x,edges.x,edges.y,width);
      let end = mix(panel.y,min(panel.y,split.y),row);
      let amount = across*smoothstep(-max(.001,.5*wS),max(.001,.5*wS),end);
      if (amount > 0.) {
        var slab = ${layAt('CONCRETE')};
        let joint = abs(fract(panel.x+.5)-.5);
        let crossCut = cov(joint,-.0025,.0025,wS*.26);
        let seam = select(0.,cov(x,split.x-.009,split.x+.009,width),split.x>0.);
        let shade = hash21(vec2f(floor(panel.x),round(row)))-.5;
        let tint = 1.+.11*shade*(1.-smoothstep(1.,3.,wS));
        slab.c = mix(vec3f(.39,.365,.33),slab.c,.35)*tint;
        slab.c *= (1.-.55*max(crossCut,seam))*(1.-.22*rub);
        slab.r = mix(.61,.49,rub);
        alb = mix(alb,slab.c,amount);
        rough = mix(rough,slab.r,amount);
        L = layMix(L,slab,amount);
      }
    }`;

const ROAD_WGSL = (n, planar = false, bowls = false) => /* wgsl */`
${WGSL_VIEW}
${WGSL_COMMON}
${WGSL_GBUFFER}
${WGSL_FRAME_BINDINGS}
${WGSL_LAYERS}
${planar ? GROUND_SHADER : ''}
struct RoadU { length: f32, poleBar: f32, slotGap: f32, poleLat: f32, gridStart: f32, lemans: f32, lemansPole: f32, pad0: f32 }
@group(1) @binding(0) var<uniform> ru: RoadU;
@group(1) @binding(1) var trackData: texture_2d<f32>;
@group(1) @binding(2) var dataSamp: sampler;
@group(1) @binding(3) var drainTex: texture_2d<f32>;
${WGSL_DRAINAGE_AT(n)}
${n > MAX_TEXTURE_2D ? TDATA_FOLDED(n) : TDATA}

struct VIn { @location(0) pos: vec3f, @location(1) normal: vec4f, @location(2) uv: vec2f, @location(3) color: vec4f }
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) world: vec3f, @location(1) normal: vec3f, @location(2) uv: vec2f,
  @location(3) @interpolate(flat) kind: u32,
  @location(4) prev: vec3f, @location(5) shelf: f32,
}
@vertex fn vs_lamp(v: VIn) -> @builtin(position) vec4f { return view.viewProj * vec4f(v.pos, 1.0); }
@vertex fn vs(v: VIn) -> VOut {
  var o: VOut;
  let wp = vec4f(v.pos, 1.0);
  o.world = v.pos; o.normal = v.normal.xyz; o.uv = v.uv;
  o.kind = u32(v.color.r * 255.0 + 0.5); o.shelf = v.color.g;
  o.pos = view.viewProj * wp; o.prev = (view.prevViewProjNJ * wp).xyw;
  return o;
}

// exact box-filter coverage of the interval [a, b] by a footprint of width w centred on x
fn cov(x: f32, a: f32, b: f32, w0: f32) -> f32 {
  let w = max(w0, 1e-4);
  return max(min(x + 0.5 * w, b) - max(x - 0.5 * w, a), 0.0) / w;
}
// Mean of a square wave over a footprint of w0 cycles centred on x. The wave is 0 in the first half of each cycle and
// 1 in the second, so blocks of paint finer than a pixel settle to their average instead of strobing.
fn halfWave(x: f32, w0: f32) -> f32 {
  let w = max(w0, 1e-3);
  let a = fract(x) - 0.5 * w; let b = a + w;
  let area = 0.5 * (floor(b) - floor(a)) + max(fract(b) - 0.5, 0.0) - max(fract(a) - 0.5, 0.0);
  return sat(area / w);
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
// How the surface lies (-1..1 or so): the two longest waves of the noise. A road's unevenness grows with its wavelength
// (ISO 8608), so water lies in long, smooth shapes, with no specks in them.
fn swell(uv: vec2f, g1: vec2f, g2: vec2f) -> f32 {
  let axes = footprint(g1, g2);
  let size = f32(textureDimensions(noiseTex).x);
  return 4.0 * textureSampleLevel(noiseTex, sampAniso, uv, max(0.5 * log2(max(1.0, max(axes.x * 0.25, axes.y) * size * size)), log2(size) - 6.0)).r - 2.0;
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
  return Lay(a.rgb, a.a, b.xy * 2.0 - 1.0, b.b, b.a, 0.0);
}
fn asphalt2(p: vec2f, gx: vec2f, gy: vec2f) -> Lay {
  let rq = mat2x2f(0.8, 0.6, -0.6, 0.8);
  var a2 = asphalt(rq * p / ${(MAT_M.ASPHALT * 1.15).toFixed(2)} + vec2f(0.37, 0.61), rq * gx / ${(MAT_M.ASPHALT * 1.15).toFixed(2)}, rq * gy / ${(MAT_M.ASPHALT * 1.15).toFixed(2)});
  a2.n = transpose(rq) * a2.n;
  return a2;
}
// Water left by the rain (view.misc.w: 0 dry .. 1 soaked): x = how damp the surface is (dark with water), y = how high the
// water stands, in mm above the tops of the stones (below 0 it lies between them). It gathers in the shallow hollows of
// the surface, which run along the direction of travel.
// sd: metres along and across the track with their screen derivatives; bias: local offset of the level; open: how much of
// the rain reaches the spot (what runs in and what the tyres carry keep a third of the water under a roof). The pattern
// repeats a whole number of times around the lap, so it has no seam at the line.
fn waterOn(sd: vec2f, dx: vec2f, dy: vec2f, bias: f32, open: f32) -> vec2f {
  let w = view.misc.w;
  if (w < 0.001) { return vec2f(0.0, -9.0); }
  let k1 = vec2f(round(ru.length / 31.0) / ru.length, 1.0 / 8.3);
  let k2 = vec2f(round(ru.length / 140.0) / ru.length, 1.0 / 27.0);
  let lvl = w * 1.5 - 0.62 + 0.2 * swell(sd * k1 + vec2f(0.13, 0.57), dx * k1, dy * k1) + 0.35 * swell(sd * k2 + vec2f(0.71, 0.29), dx * k2, dy * k2) + bias;
  return vec2f(smoothstep(-0.34, 0.02, lvl) * mix(0.35, 1.0, open), 1.7 * (lvl - 0.42) - 1.2 * (1.0 - open));
}
// The colour of new asphalt from that of the painted one: it sends back some 5 % of the light, near black binder about paler
// stone. An old road sends back twice or three times that.
fn freshAsphalt(c: vec3f) -> vec3f { return vec3f(0.057, 0.0565, 0.0555) * pow(c / vec3f(0.080, 0.078, 0.075), vec3f(1.5)); }
// Water in a bed of stones, seen from a camera. No pixel of a wet road is half a mirror: part of it is open water, the
// rest stone standing out of it in a wet skin, and the two send back light in lobes of their own.
//   level: the water over the stones' tops, mm; h: the height of the surface here (the scan's, 0..1); pits: the mean depth
//   of the texture, mm (as the sand patch test measures it: 0.7 on a new wearing course); w: metres the sample averages
//   over; c: the cosine between the view and the road's normal.
// The scan's heights spread about their mean by 0.57 of that depth. What of the spread lies within the sample makes the
// share of it under water a cumulative normal distribution (Phi: Bowling et al. 2009).
struct Bed {
  cover: f32,       // the share under water
  seen: f32,        // that share as the camera sees it: at a glancing angle the stones that stand out hide the water behind them
  stand: f32,       // 0 a film between stones .. 1 standing water, deep enough for waves
  rough: f32,       // roughness of the water's face: the stones show through a thin film, and less the deeper they lie
  relief: f32,      // how much of the stones' slope it still follows
}
fn wetBed(level: f32, h: f32, pits: f32, w: f32, c: f32) -> Bed {
  let over = level - (h - 0.97) * pits / 0.35;
  let blur = 1.0 - 1.0 / (1.0 + sq(w / 0.0075));
  let sd = sqrt(sq(0.57 * pits) * blur + 0.0036);
  let x = clamp(over / sd, -4.0, 4.0);
  let bell = 0.3989 * exp(-0.5 * x * x); let cover = 1.0 / (1.0 + exp(-x * (1.5976 + 0.07056 * x * x)));
  let proud = max(-over, sd * (bell - x * (1.0 - cover)));               // mean height of stone above the water, mm
  let deep = max(over, sd * (bell + x * cover) / max(cover, 1e-3));      // mean depth of what is under it
  let relief = exp(-deep / 0.3);
  let rise = max(c, 0.004) / sqrt(max(1.0 - c * c, 1e-4));
  return Bed(cover, cover * exp(-proud / (8.0 * rise)), smoothstep(-0.1, 0.7, level), sqrt(sqrt(0.08 * blur * relief * relief + 4e-6)), relief);
}
${WGSL_RAIN_EXPOSURE}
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
  let N0 = normalize(select(in.normal, faceUp, in.kind == ${KIND.SURVEY_KERB}u));
  let t0 = tdata(s, 0.0);
  let hw = t0.x + select(-t0.w,t0.w,d>=0.0);
  let e = abs(d) - hw;
  let left = d >= 0.0;
  var kind = in.kind;
  if (surveyed) {
    kind = select(${KIND.VERGE}u,${KIND.TRACK}u,in.kind==${KIND.SURVEY}u);
    if (in.kind == ${KIND.SURVEY_KERB}u) { kind=${KIND.KERB}u; }
  }
  ${planar ? 'let pageID=mapPage(p.xz);' : ''}
  var su = surfaceDefault();
  var nDetail = vec2f(0.0);
  var open = 1.0;
  var film = vec3f(0.0);                                   // damp, under water, standing water: for the surveyed lines
  var laidOn = 0.0;                                        // rubber laid over them
  if (view.misc.w > 0.001) { open = rainExposure(p, N0); }
  let grain = max(min(length(gx), length(gy)), px * 0.125);                // metres the material's samples average over
  let facing = dot(normalize(view.camPos.xyz - p), N0);

  if (kind == ${KIND.TRACK}u) {
    // ---------------- racing surface ----------------
    // two rotated copies at nearly the same scale, chosen by a patch mask: the repeat is hidden without the stone
    // ever being magnified into gravel. Outside the transition one copy has weight exactly 0 (layMix's blend is
    // exact at 0 and 1), so its four texture fetches and filter math are skipped.
    let patchMask = smoothstep(0.44, 0.56, nz2(p.xz / 5.3 + vec2f(0.21, 0.4), gx / 5.3, gy / 5.3).r);
    var L: Lay;
    if (patchMask <= 0.0) {
      L = asphalt(p.xz / ${MAT_M.ASPHALT}, gx / ${MAT_M.ASPHALT}, gy / ${MAT_M.ASPHALT});
    } else if (patchMask >= 1.0) {
      L = asphalt2(p.xz, gx, gy);
    } else {
      L = layMix(asphalt(p.xz / ${MAT_M.ASPHALT}, gx / ${MAT_M.ASPHALT}, gy / ${MAT_M.ASPHALT}), asphalt2(p.xz, gx, gy), patchMask);
    }
    let fine = nz2(p.xz / 2.7, gx / 2.7, gy / 2.7);
    // one surface, well kept and a season into its use: no joints, saw cuts, cracks or patched sections, no stains. What it
    // does show: the passes of the paver (bands about 4.5 m wide along the track, a shade apart, one running into the next
    // with no edge) and a faint large-scale variation in tone.
    let mLong = nz2(vec2f(s / 260.0, d / 37.0), vec2f(dux.x / 260.0, dux.y / 37.0), vec2f(duy.x / 260.0, duy.y / 37.0));
    let mMid = nz2(p.xz / 19.0, gx / 19.0, gy / 19.0);
    let lane = (d + 40.0) / 4.5;
    let lf = fract(lane); let li = floor(lane);
    let tone = mix(hash21(vec2f(li, 3.1)), hash21(vec2f(li + 1.0, 3.1)), smoothstep(0.0, 1.0, lf)) - 0.5;
    // The screed and the rollers leave fine lines along the road, a few centimetres wide and many metres long. Seen along
    // the road they are what is left of its grain in the distance: foreshortening closes up the stones first.
    let drawn = nz2(vec2f(s / 17.0, d / 0.62), vec2f(dux.x / 17.0, dux.y / 0.62), vec2f(duy.x / 17.0, duy.y / 0.62));
    var alb = freshAsphalt(L.c)
            * (0.85 + 0.30 * mLong.r) * (0.88 + 0.24 * mMid.r) * (1.0 + 0.2 * tone) * (1.0 + 0.55 * (drawn.r - 0.5));
    var rough = L.r;
    // The racing line is rubbered in, as much as the field's tyres work on it (sim/line.js rubber): a shade darker and
    // smoother, streaked along the direction of travel. The left and the right wheels lay it, in two tracks on a straight
    // that run into one band where the drivers' lines fan out. Sliding tyres leave the actual marks below.
    let lo = d - t0.y;
    let streak = nz2(vec2f(s / 95.0, d / 2.3), vec2f(dux.x / 95.0, dux.y / 2.3), vec2f(duy.x / 95.0, duy.y / 2.3));
    let streak2 = nz2(vec2f(s / 31.0, d / 0.9), vec2f(dux.x / 31.0, dux.y / 0.9), vec2f(duy.x / 31.0, duy.y / 0.9));
    let core = exp(-sq(lo / 1.05)); let skirt = exp(-sq(lo / 2.4));
    let load = 0.34 + 0.66 * t0.z;
    let fan = mix(0.55, 1.05, t0.z);
    let wheels = exp(-sq((lo - 0.8) / fan)) + exp(-sq((lo + 0.8) / fan));
    // (laid by one tyre after another: a sheaf of narrow lines, not a wash)
    let rub = sat((wheels * 0.62 + skirt * 0.4) * load * (0.5 + 0.75 * streak.a + 0.9 * (streak2.r - 0.5) + 1.3 * (drawn.r - 0.5)));
    alb = mix(alb, vec3f(0.026, 0.026, 0.028), rub * 0.35);
    rough = mix(rough, 0.48, rub * 0.36);
    // Where the field brakes, the pairs of streaks earlier races left: each a car's track wide, fading in as its wheels
    // came near locking and out as they were let go.
    let braked = smoothstep(0.25, 0.8, tdata(s, 2.0).z);
    var streaks = 0.0;
    if (braked > 0.0) {
      for (var k = 0; k < 3; k++) {
        let len = 29.0 + 12.0 * f32(k); let c = s / len + 0.37 * f32(k); let id = vec2f(floor(c), 7.0 + f32(k));
        let h = vec3f(hash21(id), hash21(id + 0.43), hash21(id + 0.81));
        let along = fract(c); let from_ = 0.4 * h.x; let to_ = 0.62 + 0.36 * h.y;
        let on = smoothstep(from_, from_ + 0.12, along) * (1.0 - smoothstep(to_ - 0.2, to_, along));
        let x = lo - 2.2 * (h.z - 0.5) - 0.5 * (along - 0.5) * (h.x - 0.5);
        streaks = max(streaks, on * cov(abs(x) - 0.82, -0.13, 0.13, wD) * (0.25 + 0.5 * h.y) * step(0.3, h.z + 0.4 * h.x));
      }
      streaks *= braked * (0.6 + 0.8 * streak2.g);
      alb = mix(alb, vec3f(0.022), sat(streaks) * 0.8); rough = mix(rough, 0.46, sat(streaks) * 0.4);
    }
    var flatten = rub * 0.15;
    var polish = mix(0.2, 0.31, rub);
    ${bowls ? BOWL_WGSL : ''}
    // ---- paint
    var paint = select(cov(e, -0.34, -0.16, wD), 0.0, surveyed);
    let sRel = s - ru.length * step(ru.length * 0.5, s);                      // metres from the start line, negative before it
    paint = max(paint, cov(sRel, -0.2, 0.2, wS) * step(e, -0.34));            // start / finish line
    // A separate starting grid can sit downstream of the lap timing stripe.
    if (ru.gridStart != 0.0) {
      paint = max(paint, cov(sRel - ru.gridStart, -0.12, 0.12, wS) * step(e, -0.34));
    }
    // chequered band just past a combined start / finish line
    if (ru.gridStart == 0.0) {
      let chk = (2.0 * halfWave(sRel / 0.6, wS / 0.6) - 1.0) * (2.0 * halfWave((d + 30.0) / 0.6, wD / 0.6) - 1.0);
      paint = max(paint, cov(sRel, 0.35, 1.55, wS) * step(e, -0.34) * (0.5 + 0.5 * chk));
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
    laidOn = laid * 0.78;
    // ---- after rain: water lies longest toward the edges, and the cars dry the line they drive first
    let dryLine = (core * 0.5 + skirt * 0.6) * load * 1.25 * (1.0 - smoothstep(0.62, 0.9, view.misc.w));
    let wt = waterOn(in.uv, dux, duy, smoothstep(-2.4, -0.2, e) * 0.22 - dryLine, open);
    var level = wt.y;
    // Texture depth as the sand patch test finds it varies by a fifth from place to place; rubber and paint fill it.
    let pits = clamp(0.71 + 0.33 * (mMid.r - 0.5) + 0.4 * (fine.r - 0.5) + 0.3 * (drawn.r - 0.5) - 0.11 * rub, 0.42, 1.05) * (1.0 - 0.5 * paint);
    var runs = vec2f(0.0);
    if (view.venue.y > 0.05 && wt.x > 0.0) {
      let drain = drainageAt(s / ru.length, 0.5 + 0.5 * (d - t0.w) / t0.x); let fall = length(drain.yz);
      let depth = filmDepth(drain.x, fall, pits);
      // The road is even to 2 or 3 mm under a 3 m straightedge (the tolerance new wearing courses are laid to). Where it
      // lies all but level the water stands in those hollows, which the paver leaves long and narrow, and in the two wheel
      // tracks of the line. On a slope a hollow of a millimetre holds nothing: there the water is a sheet that thickens on
      // its way down. (Shorter hollows, by the same spectrum, ISO 8608: a displacement that falls with the wavelength, about
      // 0.3 mm over waves of a third of a metre to three.)
      let still = 1.0 - smoothstep(0.004, 0.013, fall);
      let ruts = exp(-sq((abs(lo) - 0.82) / 0.27)) * load;
      let lie = vec2f(round(ru.length / 90.0) / ru.length, 1.0 / 16.0);
      let lies = depth + mix(0.15, 1.6, still) * swell(in.uv * lie, dux * lie, duy * lie) + mix(0.12, 0.35, still) * ruts
               + mix(0.2, 1.0, still) * (1.4 * (mMid.r - 0.5) + 0.8 * (fine.r - 0.5));
      let inflow = smoothstep(0.05, 2.0, view.venue.y) * smoothstep(0.25, 0.76, view.misc.w);
      level = mix(level, lies - 1.2 * (1.0 - open), 0.94 * inflow);
      // and it is seen to run: a sheet this thin breaks into low waves that roll downhill faster than the water itself
      // (Balmforth & Mandre 2004, 'Dynamics of roll waves'). Two copies of the pattern take turns, so that it can follow
      // the slope round a bend.
      if (px < 0.12) {
        let roll = normalize(N0.xz + vec2f(1e-5, 0.0)) * 0.7; let beat = fract(view.camPos.w * 0.5 + vec2f(0.0, 0.5));
        let gap = max(px, 0.03); let turns = abs(2.0 * beat.x - 1.0);
        var rise = vec3f(0.0);
        for (var k = 0; k < 3; k++) {
          let q = (p.xz + vec2f(select(0.0, gap, k == 1), select(0.0, gap, k == 2))) / 1.7;
          rise[k] = mix(nz2(q - roll * beat.x, gx / 1.7, gy / 1.7).r, nz2(q - roll * beat.y + 0.37, gx / 1.7, gy / 1.7).r, turns);
        }
        runs = (rise.yz - rise.x) / gap * (0.0012 * inflow * smoothstep(-0.4, 0.5, level) * sat(fall / 0.03) * (1.0 - smoothstep(0.04, 0.12, px)));
      }
    }
    // the water as the tyres have left it (the simulated field): pressed down between the stones where they ran, heaped
    // beside, levelling again
    var more = 0.0;
    if (view.misc.w > 0.001) {
      let ws = waterShift(p.xz); more = sat(ws);
      level = mix(level, min(level, -0.8 * pits), 0.9 * sat(-ws)) + 0.6 * more;
    }
    let bed = wetBed(level, L.h, pits, grain, facing);
    film = vec3f(1.0, bed.cover, bed.stand) * wt.x;
    let heaped = more * film.y;
    alb *= mix(1.0, mix(0.52, 0.85, paint), wt.x);                            // wet stone and binder are darker, paint hardly
    // rain falling now: the rings of the drops on the film and the puddles close by, a ruffled surface further off
    let rain = view.misc.z * film.y * open * mix(0.3, 1.0, bed.stand);
    // Waves too short for the pixel widen the highlight instead: those the drops beat up, by how hard it rains, and the
    // wind's, which come and go in patches as its gusts cross the road. Then the ones where tyres have shouldered water aside.
    let gust = max(1.0 + 1.3 * swell((p.xz - view.wind.xy * (6.0 * view.camPos.w)) / 130.0, gx / 130.0, gy / 130.0), 0.0) * view.wind.z;
    let beaten = (1e-4 * min(view.venue.y, 40.0) * mix(0.3, 1.0, bed.stand) + 6e-4 * gust * bed.stand) * film.y * open * smoothstep(0.003, 0.013, px);
    var face = sqrt(sqrt(sq(sq(bed.rough)) + beaten));
    face = mix(face, max(face, 0.19), heaped);
    var wave = vec3f(0.0);
    if (rain > 0.01 && px < 0.4) {
      let strength = rain * min(1.5, view.wind.z);
      wave = sheetWaves(p.xz, gx, gy, strength * (1.0 - smoothstep(0.25, 0.4, px)));
      face = sqrt(sqrt(sq(sq(face)) + wave.z));
    }
    // The surface buffer has one lobe: the water's, wherever there is any to see. The stones' is the lighting's (its MODEL.ROAD).
    let mirror = bed.seen * smoothstep(0.5, 1.0, wt.x);
    rough = mix(mix(rough, 0.5, wt.x), face, smoothstep(0.0, 0.12, mirror));
    su.albedo = alb; su.roughness = rough;
    // (water filling the texture leaves no pits to shade the sky's reflection)
    su.ao = mix(mix(L.ao, 1.0, 0.35), 1.0, film.y);
    // One byte: 0..31 a dry road, how polished its stones are (to 0.5); from 32 on a wet one, the share of open water.
    su.model = ${MODEL.ROAD}.0;
    su.param = select(round(62.0 * polish * (1.0 - sat(2.0 * wt.x))), 32.0 + 223.0 * mirror, wt.x > 0.5) / 255.0;
    nDetail = L.n * ((1.0 - flatten) * mix(1.0, bed.relief, film.y)) - runs * film.y;
    if (rain > 0.01) {
      let impacts = localImpacts(p.xz, px, bed.stand, gx, gy);
      nDetail += (rainRings(p.xz, px, bed.stand, gx, gy) + impacts) * rain - wave.xy;
    }
    if (heaped > 0.015 && px < 0.23) {
      // Gradient of the actual displaced water surface, in world axes.
      let span = 0.064;
      let dx = vec2f(span, 0.0); let dz = dx.yx;
      let dh = vec2f(waterShift(p.xz + dx) - waterShift(p.xz - dx),
                     waterShift(p.xz + dz) - waterShift(p.xz - dz));
      nDetail -= dh * (0.0025 / (2.0 * span)) * film.y * (1.0 - smoothstep(0.07, 0.23, px));
    }
    // Specular anti-aliasing (specAA) from the relief itself: past a texel to the pixel, neighbours differ by twice its
    // variance. Taken from the neighbours, it met helper pixels off a triangle's edge whose texture reads can come back
    // empty: a normal lying flat, and dull flecks all over a wet road.
    su.roughness = sqrt(sqrt(sq(sq(rough)) + min(0.198 * dot(nDetail, nDetail) * smoothstep(0.0005, 0.003, px), 0.066)));
  } else if (kind == ${KIND.KERB}u) {
    // ---------------- kerb ----------------
    let c = ${layAt('CONCRETE')};
    let phase=${planar ? 'select(tdata(s,3.).y,tdata(s,3.).x,left)' : 's/4.0'};
    let par = halfWave(phase, wS * 0.25);                  // (a pair of blocks is about 4 m long)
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
    let bj = (0.5 - abs(fract(phase*2.) - 0.5)) * 2.0;
    col = mix(col, vec3f(0.05), cov(bj, -0.008, 0.008, wS) * 0.8);
    let streak = nz2(vec2f(s / 40.0, d * 1.6), vec2f(dux.x / 40.0, dux.y * 1.6), vec2f(duy.x / 40.0, duy.y * 1.6));
    let rub = (1.0 - smoothstep(0.15, 1.25, e)) * smoothstep(0.35, 0.75, streak.a) * 0.2;
    col *= mix(1.0, 0.5, rub);
    // (a slide goes on across the kerb, and its rubber with it; in gravel the mark's r never exceeds its a)
    let mark = wheelTracks(p.xz);
    let laid = sat((mark.r - mark.a) * (0.75 + 0.5 * fine.g));
    laidOn = laid * 0.78;
    col = mix(col, vec3f(0.02), laidOn);
    // wet paint shines
    let wk = waterOn(in.uv, dux, duy, 0.05, open);
    let bed = wetBed(wk.y, c.h, 0.3, grain, facing);
    film = vec3f(1.0, bed.cover, bed.stand) * wk.x;
    // serrated profile: ribs across the direction of travel every 0.6 m (matching the kerb mesh and physics teeth).
    su.albedo = col * mix(1.0, 0.8, wk.x);
    let ribF = fract(s / 0.6);
    let drop = cov(ribF, 0.84, 1.0, wS / 0.6);
    let ribs = sat(1.6 - wS / 0.2) * smoothstep(0.02, 0.2, e);
    let ribAO = 1.0 - 0.2 * ribs * max(drop, smoothstep(0.25, 0.0, ribF));       // (kept faint: a strong regular pattern strobes at speed)
    su.roughness = mix(mix(0.44, 0.6, rub) + chip * 0.05, mix(0.36, max(bed.rough, 0.08), bed.seen), wk.x * 0.9); su.ao = mix(c.ao, 1.0, 0.5) * ribAO;
    nDetail = c.n * 0.4 * (1.0 - film.y * 0.6) - tS * (mix(0.07, -0.35, drop) * ribs);
  } else {
    // ---------------- verge: grass, gravel bed, painted run-off, shelf behind the barrier ----------------
    let t1 = tdata(s, 1.0); let t2 = tdata(s, 2.0);
    let wall = select(t1.y, t1.x, left);
    let gravelK = select(t1.w, t1.z, left);
    let runoffK = select(t2.y, t2.x, left);
    let run = wall - hw;                                    // edge-to-barrier distance
    ${planar ? 'let field=groundField(pageID,p.xz,px);' : ''}
    let beyond = e - run;
    let mac = macroNoise(p.xz, gx, gy);
    let fine = nz2(p.xz / 2.7, gx / 2.7, gy / 2.7);
    let slant = slantAt(p, N0, px); let lie = uneven(p.xz, gx, gy) * (1.0 - smoothstep(0.1, 0.5, px));
    var L = meadow(p.xz, gx, gy, dist, abs(view.camPos.y - p.y) / max(dist, 0.1), 0.0, beyond, mac, slant);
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
      var dirt = ${deepAt('DIRT')};
      dirt.c = mix(dirt.c, vec3f(0.1, 0.082, 0.058), 0.8); dirt.h = mix(dirt.h, 0.4, 0.8);
      L = hblend(L, dirt, dirtW);
    }
    ${planar ? `// The shelf is outside the usable apron. Meet the terrain before
    // the open mesh edge, including at sharply angled wall returns.
    let inside = 1.0 - smoothstep(.08,.96,in.shelf);
    let aa = clamp(.5*px,.02,.5);
    // (and no paving climbs a bank: a service road's edge read off the photographs strays up the slope beside it)
    let rMask = smoothstep(-aa,aa,field.mask.y) * inside * smoothstep(.955,.985,N0.y);
    let loose = field.gravel;
    let gIn = select(smoothstep(-aa,aa,field.mask.x),loose,loose >= 0.) * inside;` :
    `// Arvenne has a constructed bed with a flush concrete lip.
    let rMask = sat((runoffK - 0.5) * 7.0 * ru.length / ${n}.0 / max(wS, 0.02) + 0.5) * step(0.0,e) * (1.0-step(run,e));
    let gEdge = min(min(e - ${GRAVEL_INSET.toFixed(2)}, run - ${GRAVEL_OUTSET.toFixed(2)} - e), (gravelK - 0.5) * 7.0 * ru.length / ${n}.0);
    let gw = max(px, 0.015);
    let gIn = sat(gEdge / gw + 0.5);
    var edging = 0.0;`}
    let wt0 = wheelTracks(p.xz);
    let rutH0 = rutH(wt0);
    let rutSunk = sat(-rutH0 / 0.05);
    var grav = Lay(vec3f(0.0), 0.0, vec2f(0.0), 0.0, 0.0, 0.0);
    var gMask = gIn;
    if (gIn > 0.0) {
      grav = ${deepAt('GRAVEL')};
      ${planar ? `if (loose >= 0.) {
        // The contact patch sees the mean. Resolve clumps of turf
        // and individual pebbles only in the mapped mixed margins.
        let grain = (fine.b-.5)*.67 + (grav.h-.5)*1.14 + (mac.m9.g-.5)*.41;
        gMask = inside * sat(loose + 3.3*loose*(1.-loose)*grain*(1.-smoothstep(.025,.36,px)));
      }` : `gMask = sat((gEdge - ${GRAVEL_EDGING.toFixed(2)} + (grav.h - 0.5) * 0.05) / gw + 0.5);
      edging = gIn * (1.0 - gMask);`}
      // The bed is raked level, but no more than that: soft humps a stride or so apart, no regular pattern (one flickers in
      // the corner of the eye at speed). What shapes it besides is what has driven over it: each wheel's rut and the stones heaped beside it, from the
      // track map, as the slope of that surface in the normal and the darker, packed stones of the rut's floor.
      grav.c *= vec3f(1.12, 1.08, 1.0) * (0.85 + 0.3 * mac.m9.r) * (1.0 - 0.24 * rutSunk + 0.05 * sat(rutH0 / 0.03));
    }
    var rutN = vec2f(0.0);
    if (gMask > 0.0) {
      rutN = clamp(vec2f(rutH(wheelTracks(p.xz + vec2f(0.1, 0.0))) - rutH0, rutH(wheelTracks(p.xz + vec2f(0.0, 0.1))) - rutH0) * 10.0, vec2f(-1.2), vec2f(1.2)) * gMask;
    }
    ${planar ? `// The final coat of paving covers rMask. Compensate for it
    // below so touching paving and gravel leave no grass seam, even
    // in pixels containing equal amounts of both materials.
    if (gMask > 0.) { L = layMix(L,grav,sat(gMask/max(.00001,1.-rMask))); }` :
    `L.c *= 1.0 - 0.45 * sat(1.0 + gEdge / 0.05) * (1.0 - gIn);
    if (edging > 0.0) {
      var edg = ${layAt('CONCRETE')};
      edg.c = mix(edg.c, vec3f(0.5, 0.5, 0.48), 0.6) * (0.92 + 0.12 * fine.r);
      edg.c = mix(edg.c, grav.c, step(0.9, fine.b) * 0.7);                      // a stone or two kicked onto it
      L = layMix(L, edg, edging);
    }
    if (gMask > 0.0) {
      grav.c *= 1.0 - 0.3 * sat(1.0 - (gEdge - ${GRAVEL_EDGING.toFixed(2)}) / 0.05);
      L = layMix(L, grav, gMask);
    }`}
    // painted asphalt run-off
    var coat = 0.0;
    if (rMask > 0.001) {
      var asp = ${wildAt('ASPHALT')};
      // (laid with the road, as dark and as faintly clouded: only the rubber is missing)
      asp.c = freshAsphalt(asp.c) * (0.84 + 0.24 * mac.m60.r);
      ${planar ? `asp.c=mix(asp.c,field.paint.rgb*(.92+.16*fine.b),field.paint.a*.95);
      asp.r=mix(asp.r,.51,field.paint.a);
      asp.n*=1.-field.paint.a*.4;
      coat=field.paint.a*rMask;` : `// signature paint: coral limit band at the edge, then diagonal glacier-blue chevrons
      let diag = (s + e * 1.35) / 15.0;
      let stripe = cov(fract(diag) - 0.5, -0.27, 0.27, (wS + wD * 1.35) / 15.0);
      var pc = mix(vec3f(0.56, 0.60, 0.63), vec3f(0.018, 0.085, 0.20), stripe);
      let limit = cov(e, 0.35, 1.7, wD);
      pc = mix(pc, vec3f(0.62, 0.105, 0.05), limit);
      let inner = cov(e, 2.1, run - 0.5, wD) * step(4.5, run);
      let pk = max(limit, inner) * (1.0 - smoothstep(0.55, 0.95, asp.h * (0.6 + 0.8 * fine.g)) * 0.10);
      asp.c = mix(asp.c, pc * (0.85 + 0.25 * fine.b), pk);
      asp.r = mix(asp.r, 0.5, pk * 0.8);
      asp.n *= 1.0 - pk * 0.4;
      coat = pk * rMask;`}
      L = layMix(L, asp, rMask);
    }
    // wet: the painted run-off like the track (puddles and all), the gravel only darker
    let wv = waterOn(in.uv, dux, duy, 0.08, open) * vec2f(max(rMask, gMask), 1.0);
    let bed = wetBed(wv.y + 0.5 * (fine.r - 0.5), L.h, 0.9 - 0.4 * coat, grain, facing);
    film = vec3f(wv.x, bed.cover * rMask * wv.x, bed.stand * rMask * wv.x);
    // (grass the wheels have pressed flat lies paler and shinier than the turf standing beside it; where a wheel
    // slid, the turf is torn down to the soil)
    let turf = wt0 * sat(1.0 - gIn - rMask);
    let torn = sat(turf.a * (0.7 + 0.6 * fine.g));
    L.c = mix(L.c * mix(vec3f(1.0), vec3f(1.22, 1.2, 0.86), turf.g * 0.8), vec3f(0.085, 0.066, 0.044), torn * 0.85);
    L.r = mix(L.r * (1.0 - 0.22 * turf.g), 0.85, torn);
    // rubber laid sliding across the run-off, as on the track
    let laid = sat((wt0.r - wt0.a) * (0.75 + 0.5 * fine.g)) * rMask;
    laidOn = laid * 0.78;
    L.c = mix(L.c, vec3f(0.02), laidOn); L.r = mix(L.r, 0.44, laid * 0.5);
    // (paint seals the stone, so water darkens it little)
    su.albedo = L.c * mix(1.0, mix(0.52, 0.85, coat), wv.x); su.roughness = mix(L.r, 0.5, wv.x * 0.85);
    su.ao = mix(L.ao, 1.0, film.y);
    if (rMask > 0.5 && wv.x > 0.5) {
      let mirror = bed.seen * smoothstep(0.5, 1.0, wv.x);
      su.model = ${MODEL.ROAD}.0; su.param = (32.0 + 223.0 * mirror) / 255.0;
      su.roughness = mix(su.roughness, rainRuffle(bed.rough, view.misc.z * film.y * open, px), smoothstep(0.0, 0.12, mirror));
    }
    // the turf in the rain: wet blades a little darker, with a sheen (as the meadows, common.js wettenPooled)
    let turfW = view.misc.w * open * sat(1.0 - gIn - rMask);
    su.albedo *= mix(1.0, 0.8, turfW); su.roughness = mix(su.roughness, min(su.roughness, 0.8), turfW);
    nDetail = L.n * mix(0.9, 1.5, gMask) * mix(1.0, bed.relief, film.y);
    nDetail -= rutN;
    // (paving is laid even, turf over earth less so, and stones that cars have been through least)
    let humps = (1.0 - rMask)${planar ? '' : ' * (1.0 - edging)'};
    nDetail -= lie.xy * mix(0.05, 0.058, gMask) * humps;
    su.ao *= 1.0 - sat(-lie.z) * mix(0.10, 0.12, gMask) * humps;
    if (su.model == 0.0) { su.param = ${RELIEF_SHADE} * L.s * (1.0 - film.y); }
    su.ao *= 1.0 - 0.3 * rutSunk * gMask;
  }
  if (surveyed) {
    ${planar ? `let paint=linesAt(p.xz,pageID,gx,gy);
    // The lines lie under the tyre marks and the water: a film keeps the
    // gloss it has beside them, and wet paint darkens only a little.
    let coatC=mix(paint.rgb,vec3f(.02),laidOn)*mix(1.,.85,film.x);
    let coatR=mix(mix(.55,.38,film.x*.9),su.roughness,max(film.y,film.z));
    su.albedo=mix(su.albedo,coatC,paint.a);
    su.roughness=mix(su.roughness,coatR,paint.a);` : ''}
  }
  su.N = normalize(N0 + vec3f(nDetail.x, 0.0, nDetail.y));
  return packG(su, pixelVelocity(in.pos, in.prev));
}`;

class Road {
  constructor(track, impacts) { this.track = track; this.impacts = impacts; }

  _data() {
    const data = halfArray(buildTrackData(this.track));
    return this.folded ? foldData(data, this.track.n) : data;
  }

  async init() {
    const d = gpu.device, track = this.track;
    const layoutData = track.surveyRoad && storageBuffer('course',groundPages(track.surveyRoad.data));
    this.folded = track.n > MAX_TEXTURE_2D;
    const [tw, th] = roadTextureSizes(this.track);
    this.dataTex = dataTexture('trackData', 'rgba16float', tw, th, this._data(), 8);
    const grid = track.def.startGrid;
    const pole = startGridSlot(track, 0), second = startGridSlot(track, 1);
    this.ubo = uniformBuffer('road', 32);
    this._uboData = new Float32Array([track.length, pole.bar, pole.bar - second.bar, pole.d, grid?.start ?? 0, 0, pole.bar - 3, 0]);
    this._lemans = false;
    d.queue.writeBuffer(this.ubo, 0, this._uboData);
    await breathe();
    const mb = await inPieces(meshes(track));
    this._chunks(mb.parts);
    this.drawList = [];
    this.mesh = mb.upload('road');
    this.layout = d.createBindGroupLayout({
      label: 'road',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: {} },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: {} },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: {} },
        ...(layoutData ? [{ binding: 6, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } }] : []),
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
      ],
    });
    this.group = d.createBindGroup({
      layout: this.layout,
      entries: [
        { binding: 0, resource: { buffer: this.ubo } },
        { binding: 1, resource: this.dataTex.createView() },
        { binding: 2, resource: sampler('linearURepeat') },
        { binding: 3, resource: dataTexture('drainage', 'rgba16float', track.drainage.rows, LANES, halfArray(track.drainage.texels()), 8).createView() },
        ...(layoutData ? [{ binding: 6, resource: { buffer: layoutData } }] : []),
        { binding: 5, resource: { buffer: this.impacts } },
      ],
    });
    const module = shader('road', ROAD_WGSL(track.n, !!layoutData, !!track.surveyRoad?.data.bowl));
    [this.lampDepth, this.pipe] = await Promise.all([renderPipeline({
      label: 'road-headlamp', layout: d.createPipelineLayout({ bindGroupLayouts: [frameBindGroupLayout()] }),
      vertex: { module, entryPoint: 'vs_lamp', buffers: [VERTEX_LAYOUT] },
      primitive: { topology: 'triangle-list', cullMode: 'none' }, depthStencil: depthShadow(2, 1.8),
    }), renderPipeline({
      label: 'road-gbuffer',
      layout: d.createPipelineLayout({ bindGroupLayouts: [frameBindGroupLayout(), this.layout] }),
      vertex: { module, entryPoint: 'vs', buffers: [VERTEX_LAYOUT] },
      fragment: { module, entryPoint: 'fs_gbuffer', targets: gbufferTargets() },
      primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
      depthStencil: DEPTH_MAIN,
    })]);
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
    const [w, h] = roadTextureSizes(this.track);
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

export { Road, buildMeshes, surveyLodRows, roadTextureSizes, buildTrackData, foldData, ROAD_WGSL };
