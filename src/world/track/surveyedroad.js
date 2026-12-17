import { clamp, lerp } from '../../core/math.js';
import { assetBytes } from '../../core/assets.js';
import { inflateRaw } from '../../core/binary.js';

const PROFILE_COLUMNS = 45, PROFILE_SIDE = 22;
// The kerb's outer face: the step down to the ground beyond is this wide (m) where the run-off allows.
const KERB_FOOT = 0.08;

async function decodeSurvey(asset, stride, deltaColumns) {
  const raw = await inflateRaw(await assetBytes(asset));
  if (stride === 1) return raw;
  const n = raw.length / stride, out = new Uint8Array(raw.length);
  for (let lane = 0; lane < stride; lane++) {
    const base = lane * n;
    for (let i = 0; i < n; i++) out[i * stride + lane] = raw[base + i];
  }
  if (deltaColumns) {
    if (out.length % (4 * deltaColumns)) throw new Error('Incomplete survey profile row');
    // Each uint32 is the modular difference of two float bit patterns.
    const view = new DataView(out.buffer), rowBytes = 4 * deltaColumns;
    for (let i = rowBytes; i < out.length; i += 4) {
      view.setUint32(i, view.getUint32(i, true) + view.getUint32(i - rowBytes, true), true);
    }
  }
  return out;
}

// Both Nürburgring layouts share their heightfield: one decode (concurrent reads too) per asset.
const surveyCache = new Map();
function inflate(asset, stride = 1, deltaColumns = 0) {
  if (!surveyCache.has(asset)) {
    surveyCache.set(asset, decodeSurvey(asset, stride, deltaColumns).catch(error => { surveyCache.delete(asset); throw error; }));
  }
  return surveyCache.get(asset);
}

// Decode a circuit's survey assets (heightfield, forest mask, surveyed centreline and profile, cross-sections) into its
// definition.
async function prepareCircuit(def) {
  const h = def.env?.heightfield;
  if (h) {
    if (h.asset && !h.dataBytes) h.dataBytes = await inflate(h.asset, h.encoding === 'float32' ? 4 : 2);
    if (h.forestAsset && !h.forestBytes) h.forestBytes = await inflate(h.forestAsset, 1);
  }
  const lay = def.layout;
  if (lay?.centerlineAsset && !lay.centerline) {
    const bytes = await inflate(lay.centerlineAsset, 4, 2);
    lay.centerline = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  }
  const sp = def.surveyProfile;
  if (sp && !sp.sectionsBytes) sp.sectionsBytes = await inflate(sp.asset, 4, PROFILE_COLUMNS);
  if (def.crossSectionsAsset && !def.crossSections) {
    def.crossSections = JSON.parse(new TextDecoder().decode(await inflate(def.crossSectionsAsset, 1)));
  }
}

function surveyHeights(h) {
  const data = h.dataBytes;
  if (h.encoding === 'float32') return new Float32Array(data.buffer, data.byteOffset, data.length/4);
  return Float32Array.from(new Uint16Array(data.buffer, data.byteOffset, data.length/2), value => h.zMin + value*h.zStep);
}

// The same triangle lookup is used for the generated driving surface and offline reference measurements.
class TriangleSurface {
  constructor(xyz, faces, material) {
    this.xyz = xyz;
    this.faces = faces;
    this.material = material;
    this.indexFaces();
  }

  indexFaces() {
    const faces = this.faces;
    // A small spatial bin contains every triangle whose horizontal bounds touch it.
    const v = this.xyz, bins = this.bins = new Map();
    for (let k = 0; k < faces.length; k+=3) {
      const a = faces[k]*3, b = faces[k+1]*3, c = faces[k+2]*3;
      const x0 = Math.floor(Math.min(v[a],v[b],v[c])/2), x1 = Math.floor(Math.max(v[a],v[b],v[c])/2);
      const z0 = Math.floor(Math.min(v[a+2],v[b+2],v[c+2])/2), z1 = Math.floor(Math.max(v[a+2],v[b+2],v[c+2])/2);
      for (let z = z0; z <= z1; z++) for (let x = x0; x <= x1; x++) {
        const key = z*65536+x;
        let list = bins.get(key);
        if (!list) bins.set(key,list=[]);
        list.push(k);
      }
    }
  }

  // Vertical intersection and exact face normal.
  road(x,z,out) {
    const list = this.bins.get(Math.floor(z/2)*65536+Math.floor(x/2));
    if (!list) return false;
    const v = this.xyz, faces = this.faces;
    let highest = -Infinity;
    for (let i = 0; i < list.length; i++) {
      const k = list[i], a = faces[k]*3, b = faces[k+1]*3, c = faces[k+2]*3;
      const bx = v[b]-v[a], bz = v[b+2]-v[a+2], cx = v[c]-v[a], cz = v[c+2]-v[a+2];
      const dx = x-v[a], dz = z-v[a+2], det = bx*cz-bz*cx;
      if (Math.abs(det) < 1e-10) continue;
      const u = (dx*cz-dz*cx)/det, w = (bx*dz-bz*dx)/det;
      if (u < -1e-6 || w < -1e-6 || u+w > 1.000001) continue;
      const by = v[b+1]-v[a+1], cy = v[c+1]-v[a+1];
      // Use the upper face wherever adjoining strips overlap.
      const y = v[a+1]+by*u+cy*w;
      if (y <= highest) continue;
      highest = out.y = y;
      out.material = this.material[k/3];
      out.dx = (by*cz-cy*bz)/det;
      out.dz = (cy*bx-by*cx)/det;
    }
    return highest > -Infinity;
  }

}

// Terrain height (m above the datum) and gradient under a world point: bilinear on the survey heightfield.
function landAt(h, v, datum, x, z, out) {
  const gx = clamp((x + h.offset[0] - h.x0) / h.spacing, 0, h.nx - 1.00001);
  const gy = clamp((-z + h.offset[1] - h.y0) / h.spacing, 0, h.ny - 1.00001);
  const i = Math.floor(gy) * h.nx + Math.floor(gx), u = gx % 1, w = gy % 1;
  const a = v[i], b = v[i + 1], c = v[i + h.nx], d = v[i + h.nx + 1];
  out.y = lerp(lerp(a, b, u), lerp(c, d, u), w) - datum;
  out.dx = lerp(b - a, d - c, w) / h.spacing;
  out.dz = -lerp(c - a, d - b, u) / h.spacing;
  return out;
}

// Profile columns of one side, from its first: barrier offset, kerb height and drop, the kerb's outer edge height and
// the run-off heights (near, mid, far, barrier base, shelf), lane.
const P_START = 1, P_WIDTH = 2, P_WALL = 3, P_ROAD = 11, P_KERB_H = 12, P_KERB_DROP = 14, P_OUTER = 15, P_NEAR = 16, P_SHELF = 20, P_LANE = 21;
// The ground level at the foot of the kerb (the road's edge where there is none): the run-off starts from it.
const edgeLevel = (rows, k) => rows[k + P_WIDTH] > 0 ? rows[k + P_OUTER] + rows[k + P_KERB_H] - rows[k + P_KERB_DROP] : rows[k + P_ROAD];
// The run beyond the kerb's foot out to the barrier, as the mesh's columns space it (SurveyRoad).
function runWidth(rows, k) {
  const end = rows[k + P_START] + rows[k + P_WIDTH], wall = rows[k + P_WALL];
  return wall - end - (rows[k + P_WIDTH] > 0 ? Math.min(KERB_FOOT, (wall - end) * .2) : 0);
}

// Where the barrier offset jumps by more than JUMP (m) from one station to the next (an opening begins or ends), the
// two sides' run-off columns lie at different offsets, and the export's smoothing of each column along the lap
// (tools/survey/finish_survey.py) has run the heights of the one into the other over a few stations. Where that left
// the two cross-sections more than JUMP_STEP apart at the same offset (a cliff across the run-off, across the
// direction of travel), the stations within JUMP_REACH of the jump are rebuilt from their own run's station that far
// from it, which the smoothing left alone. Each column is carried from there two ways: at the same height above the
// kerb's foot (in proportion to the run's width), and at the same height above the survey's terrain model, which no
// smoothing along the lap has touched but which is coarse and runs a bank or a building beside the run-off into it
// (the kerb's foot keeps the road's height: its own lift above the terrain fades out to the barrier). The two are
// mixed by how well each matches the far half of those stations, which the smoothing changed least: the terrain's
// where both do to within JUMP_NOISE. A run too short to have such a station has nothing of its own left: it lies
// on the terrain model, above it by its neighbours' lifts read at its own columns' offsets, except where the terrain
// is steeper than JUMP_STEEP (a bank's or a building's edge, smeared): there it takes its neighbours' cross-sections,
// read at its own offsets. Last the narrower side of the jump comes over to the wider station's own line, read at
// the same offsets, by the jump: the ground inside the nearer barrier runs on unbroken.
// On the inside of a bend whose radius is less than twice the nearer barrier's offset (anywhere within JUMP_REACH of
// the jump) the cross-sections close up into a fan or cross over (joinRunoff clips them): one station's run-off is no
// longer beside its neighbours', and the jump is left as surveyed (bent).
const JUMP = 5, JUMP_STEP = 0.25, JUMP_REACH = 8, JUMP_NOISE = 0.05, JUMP_STEEP = 0.5;
function bent(track, n, i, d) {
  const {px, pz, lx, lz, tx, tz, ds} = track;
  for (let m = -JUMP_REACH; m <= JUMP_REACH + 1; m++) {
    const a = ((i + m) % n + n) % n, b = (a + 1) % n;
    if ((px[b] + lx[b] * d - px[a] - lx[a] * d) * tx[a] + (pz[b] + lz[b] * d - pz[a] - lz[a] * d) * tz[a] < ds / 2) return true;
  }
  return false;
}
function unsmearJumps(rows, n, track, v) {
  const h = track.def.env.heightfield, ground = {};
  for (let side = 0; side < 2; side++) {
    const sign = 1 - 2 * side, at = (i) => ((i % n) + n) % n * PROFILE_COLUMNS + 1 + PROFILE_SIDE * side;
    const jumps = [];
    for (let i = 0; i < n; i++) if (Math.abs(rows[at(i + 1) + P_WALL] - rows[at(i) + P_WALL]) > JUMP) jumps.push(i);
    if (!jumps.length) continue;
    const laned = (k) => rows[k + P_LANE] > rows[k + P_WALL];
    const land = (i, d) => { const j = ((i % n) + n) % n; return landAt(h, v, track.datum, track.px[j] + track.lx[j] * sign * d, track.pz[j] + track.lz[j] * sign * d, ground); };
    // one station's run-off: the offsets of the kerb's foot, the four run-off columns and the shelf, their heights
    // above the foot (y[0]: the foot's own) and above the terrain under them, the terrain's slope there, the run's width
    const section = (i) => {
      const k = at(i), wall = rows[k + P_WALL], run = runWidth(rows, k), foot = wall - run, level = edgeLevel(rows, k);
      const d = [foot, foot + run * .25, foot + run * .5, foot + run * .75, wall, laned(k) ? rows[k + P_LANE] : wall + 3];
      const y = [0], lift = [], steep = [];
      for (let c = 1; c < 6; c++) y.push(rows[k + P_NEAR + c - 1] - level);
      for (let c = 0; c < 6; c++) { lift.push(level + y[c] - land(i, d[c]).y); steep.push(Math.hypot(ground.dx, ground.dz)); }
      return { k, d, y, level, run, lift, steep };
    };
    // a section's height above its foot, or lift above the terrain, at offset d (NaN beyond its shelf)
    const read = (sec, d, y = sec && sec.y) => {
      if (!sec || d > sec.d[5] + 1e-3) return NaN;
      let m = 1;
      while (m < 5 && sec.d[m] < d) m++;
      const span = sec.d[m] - sec.d[m - 1];
      return d <= sec.d[0] ? y[0] : span > 1e-6 ? y[m - 1] + (y[m] - y[m - 1]) * (d - sec.d[m - 1]) / span : y[m];
    };
    // (a pit lane's shelf is laid level at its own height)
    const write = (i, height) => {
      const sec = section(i);
      for (let c = 1; c < (laned(sec.k) ? 5 : 6); c++) {
        const y = height(sec, c);
        if (y === y) rows[sec.k + P_NEAR + c - 1] = sec.level + y;
      }
    };
    // a column's height above the foot when it stands above the terrain under it by `lift` (the foot's own: `foot`)
    const landed = (sec, c, lift, foot) => sec.y[c] - sec.lift[c] + lift + (sec.lift[0] - foot) * Math.max(0, 1 - c / 4);
    // the runs between jumps: first station, length, the stations JUMP_REACH in from each end (none in a short run),
    // and whether the jump before it is a cliff
    const runs = jumps.map((a, q) => {
      const length = jumps.length > 1 ? ((jumps[(q + 1) % jumps.length] - a) % n + n) % n : n, whole = length > 2 * JUMP_REACH;
      const [narrow, wide] = rows[at(a) + P_WALL] < rows[at(a + 1) + P_WALL] ? [section(a), section(a + 1)] : [section(a + 1), section(a)];
      const bend = bent(track, n, a, sign * narrow.d[4]), cliff = !bend && narrow.y.some((y, c) => Math.abs(y - read(wide, narrow.d[c])) > JUMP_STEP);
      return { first: a + 1, length, cliff, bend, reach: Math.min(JUMP_REACH, (length - 1) >> 1), head: whole ? section(a + 1 + JUMP_REACH) : null, tail: whole ? section(a + length - JUMP_REACH) : null };
    });
    runs.forEach((run, q) => {
      const { first, length, head, tail } = run, next = runs[(q + 1) % runs.length];
      if (head) {
        for (const [from, station] of [[head, (m) => first + m], [tail, (m) => first + length - 1 - m]]) {
          if (!(from === head ? run : next).cliff) continue;
          const both = (sec, c) => [from.y[c] * clamp(from.run > 1e-3 ? sec.run / from.run : 1, .5, 2), landed(sec, c, from.lift[c], from.lift[0])];
          const miss = [new Float64Array(6), new Float64Array(6)];
          for (let m = JUMP_REACH >> 1; m < JUMP_REACH; m++) {
            const sec = section(station(m));
            for (let c = 1; c < 6; c++) both(sec, c).forEach((y, w) => { miss[w][c] += Math.abs(y - sec.y[c]); });
          }
          for (let m = 0; m < JUMP_REACH; m++) write(station(m), (sec, c) => {
            const [held, land] = both(sec, c), a = (miss[0][c] + JUMP_NOISE * (JUMP_REACH - (JUMP_REACH >> 1))) ** 2, b = miss[1][c] ** 2;
            return held + (land - held) * a / (a + b);
          });
        }
        return;
      }
      if (!run.cliff && !next.cliff) return;
      const before = run.bend ? null : runs[(q + runs.length - 1) % runs.length].tail, after = next.bend ? null : next.head;
      const middle = section(first + (length >> 1));
      for (let m = 0; m < length; m++) {
        const mix = (d, lift) => {
          const a = read(before, d, lift ? before && before.lift : undefined), b = read(after, d, lift ? after && after.lift : undefined), u = (m + 1) / (length + 1);
          return a === a && b === b ? a + (b - a) * u : a === a ? a : b === b ? b : lift ? 0 : read(middle, d);
        };
        write(first + m, (sec, c) => { const y = mix(sec.d[c]); return y + (landed(sec, c, mix(sec.d[c], true), mix(sec.d[0], true)) - y) * clamp(2 - sec.steep[c] / JUMP_STEEP, 0, 1); });
      }
    });
    runs.forEach((run, q) => {
      const next = runs[(q + 1) % runs.length], a = next.first - 1;
      if (!next.cliff) return;
      const [narrow, dir, wide, reach] = rows[at(a) + P_WALL] < rows[at(a + 1) + P_WALL] ? [a, -1, a + 1, run.reach] : [a + 1, 1, a, next.reach];
      const line = section(wide);
      for (let m = 0; m < reach; m++) write(narrow + dir * m, (sec, c) => { const y = read(line, sec.d[c]); return y === y ? sec.y[c] + (y - sec.y[c]) * (reach - m) / reach : sec.y[c]; });
    });
  }
}

// A deck: the road crosses over another on a structure, so the terrain model under its centreline lies more than
// DECK_DROP (m) below it. The survey has no ground beside a deck but the road beneath, and the profile's run-off
// heights fall to it within a metre of the white line. Within DECK_REACH stations of a deck, wherever a side's
// run-off lies more than DECK_STEP (m) below the foot of the kerb and falls to there more steeply than DECK_SLOPE
// (no verge inside a barrier does; an embankment's shoulder beside the deck is left alone), the deck carries on
// level from the kerb's foot to the barrier line (the survey's parapet line: the barriers either side of the deck
// joined straight; the deck's own width is not surveyed), and that barrier is the deck's parapet. The lift fades out
// over DECK_TAPER stations beyond. The shelf behind the parapet keeps its height: the ground falls away there.
const DECK_DROP = 2, DECK_REACH = 12, DECK_STEP = 0.3, DECK_SLOPE = 0.25, DECK_TAPER = 6;
function holdDecks(rows, n, track, v) {
  const h = track.def.env.heightfield, ground = {}, deck = new Uint8Array(2 * n);
  const near = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (rows[i * PROFILE_COLUMNS] - landAt(h, v, track.datum, track.px[i], track.pz[i], ground).y <= DECK_DROP) continue;
    for (let m = -DECK_REACH; m <= DECK_REACH; m++) near[((i + m) % n + n) % n] = 1;
  }
  for (let side = 0; side < 2; side++) {
    const at = (i) => i * PROFILE_COLUMNS + 1 + PROFILE_SIDE * side;
    for (let i = 0; i < n; i++) {
      if (!near[i]) continue;
      const k = at(i), level = edgeLevel(rows, k), run = runWidth(rows, k);
      for (let c = 0; c < 4; c++) {
        const drop = level - rows[k + P_NEAR + c];
        if (drop > DECK_STEP && drop > DECK_SLOPE * run * (c + 1) / 4) deck[2 * i + side] = 1;
      }
    }
    for (let i = 0; i < n; i++) {
      let w = 0;
      for (let m = -DECK_TAPER; m <= DECK_TAPER && w < 1; m++) if (deck[2 * (((i + m) % n + n) % n) + side]) w = Math.max(w, 1 - Math.abs(m) / (DECK_TAPER + 1));
      if (!w) continue;
      const k = at(i), level = edgeLevel(rows, k);
      for (let c = P_NEAR; c < P_SHELF; c++) if (rows[k + c] < level) rows[k + c] += (level - rows[k + c]) * w;
    }
  }
}

const cache = new WeakMap();
function surveyedRoad(profile, track) {
  if (!cache.has(profile)) cache.set(profile, new SurveyRoad(profile, track));
  return cache.get(profile);
}

// Around a hairpin, runoff swept from the entry can meet runoff swept from the exit.
// Subtract the overlap in plan while retaining each surviving piece on its measured plane. home: per vertex, the
// station grid point whose station and column it counts as (itself, or for a point added at a barrier jump its
// station's kerb foot).
function joinRunoff(road, lapLength, nStations, home) {
  const {xyz,faces,material,columns,offsets,stations} = road;
  const count = faces.length/3, limits = new Float32Array(count*4), priority = new Float32Array(count);
  const seen = new Uint32Array(count), clips = new Map();
  const vertex = id => [xyz[3*id],xyz[3*id+1],xyz[3*id+2],stations[id],offsets[id],id];
  function triangle(i) {
    const points=[vertex(faces[3*i]),vertex(faces[3*i+1]),vertex(faces[3*i+2])];
    if (points.some(p=>p[3]<lapLength*.25) && points.some(p=>p[3]>lapLength*.75)) {
      for (const p of points) if (p[3]<lapLength*.5) p[3]+=lapLength;
    }
    return points;
  }
  const cross = (a,b,p) => (b[0]-a[0])*(p[2]-a[2])-(b[2]-a[2])*(p[0]-a[0]);
  function separated(p,q) {
    const sign=Math.sign(cross(...p));
    return p.some((a,h)=>q.every(v=>sign*cross(a,p[(h+1)%3],v)<=1e-7));
  }
  // Split a convex polygon by a vertical plane. Interpolate position and track coordinates at each cut.
  function split(poly,a,b,sign) {
    const inside=[], outside=[];
    let prev=poly[poly.length-1], h0=sign*cross(a,b,prev);
    for (const p of poly) {
      const h=sign*cross(a,b,p);
      if ((h<0)!==(h0<0)) {
        const u=h0/(h0-h), cut=prev.slice(0,5).map((x,k)=>x+(p[k]-x)*u);
        inside.push(cut); outside.push(cut);
      }
      (h>=0 ? inside : outside).push(p);
      prev=p; h0=h;
    }
    return [inside,outside];
  }
  function subtract(poly,clip) {
    const sign=Math.sign(cross(...clip)), keep=[];
    let rest=poly;
    for (let j=0;j<3 && rest.length>=3;j++) {
      const [inside,outside]=split(rest,clip[j],clip[(j+1)%3],sign);
      if (outside.length>=3) keep.push(outside);
      rest=inside;
    }
    // Disjoint and merely touching triangles keep their original topology.
    let area=0;
    for (let j=2;j<rest.length;j++) area+=Math.abs(cross(rest[0],rest[j-1],rest[j]));
    return area>1e-5 ? keep : null;
  }
  for (let i=0;i<count;i++) {
    const a=faces[3*i], b=faces[3*i+1], c=faces[3*i+2], k=4*i;
    limits[k]=Math.min(xyz[3*a],xyz[3*b],xyz[3*c]); limits[k+1]=Math.max(xyz[3*a],xyz[3*b],xyz[3*c]);
    limits[k+2]=Math.min(xyz[3*a+2],xyz[3*b+2],xyz[3*c+2]); limits[k+3]=Math.max(xyz[3*a+2],xyz[3*b+2],xyz[3*c+2]);
    const folded=(xyz[3*b]-xyz[3*a])*(xyz[3*c+2]-xyz[3*a+2])>(xyz[3*b+2]-xyz[3*a+2])*(xyz[3*c]-xyz[3*a]);
    priority[i]=(folded?1e4:0)+(material[i]===2?1e3:0)+Math.abs((offsets[a]+offsets[b]+offsets[c])/3);
  }
  for (let i=0;i<count;i++) {
    const k=4*i, station=Math.floor(home[faces[3*i]]/columns), col=home[faces[3*i]]%columns;
    // The road and kerb cannot reach the inward turn radius. Check the outer runoff and shelf symmetrically.
    if (Math.min(col,columns-2-col)>6) continue;
    let subject;
    for (let z=Math.floor(limits[k+2]/2);z<=Math.floor(limits[k+3]/2);z++)
      for (let x=Math.floor(limits[k]/2);x<=Math.floor(limits[k+1]/2);x++)
        for (const at of road.bins.get(z*65536+x)) {
          const j=at/3, m=4*j;
          if (seen[j]===i+1) continue;
          seen[j]=i+1;
          if (j===i || priority[j]>priority[i] || (priority[j]===priority[i] && j>i)) continue;
          const ds=Math.abs(Math.floor(home[faces[at]]/columns)-station);
          if (priority[i]<1e4 && Math.min(ds,nStations-ds)<=1) continue;
          if (limits[k]>=limits[m+1] || limits[k+1]<=limits[m] || limits[k+2]>=limits[m+3] || limits[k+3]<=limits[m+2]) continue;
          const clip=triangle(j);
          subject??=triangle(i);
          // A single separating edge rules out the common case of nearby, disjoint faces.
          if (separated(subject,clip) || separated(clip,subject) || !subtract(subject,clip)) continue;
          if (!clips.has(i)) clips.set(i,[]);
          clips.get(i).push(clip);
        }
  }
  if (!clips.size) return;
  const positions=Array.from(xyz), lateral=Array.from(offsets), along=Array.from(stations), indices=[], kinds=[];
  function index(v) {
    if (v[5]!==undefined) return v[5];
    v[5]=along.length;
    positions.push(v[0],v[1],v[2]); along.push(v[3]%lapLength); lateral.push(v[4]);
    return v[5];
  }
  for (let i=0;i<count;i++) {
    if (!clips.has(i)) { indices.push(faces[3*i],faces[3*i+1],faces[3*i+2]); kinds.push(material[i]); continue; }
    let pieces=[triangle(i)];
    for (const clip of clips.get(i)) pieces=pieces.flatMap(poly=>subtract(poly,clip)??[poly]);
    for (const poly of pieces) for (let j=2;j<poly.length;j++) {
      if (Math.abs(cross(poly[0],poly[j-1],poly[j]))<1e-5) continue;
      indices.push(index(poly[0]),index(poly[j-1]),index(poly[j])); kinds.push(material[i]);
    }
  }
  road.xyz=Float32Array.from(positions); road.faces=Uint32Array.from(indices); road.material=Uint8Array.from(kinds);
  road.stations=Float32Array.from(along); road.offsets=Float32Array.from(lateral);
  road.indexFaces();
}

// Centre height and two half-sections per station (tools/survey/export_survey.py, finish_survey.py). Each half records
// the stripe, kerb start and width, barrier offset, road crown, the kerb's cross-section (height, ramp width, drop at
// its outer edge) and the run-off heights. All topology is generated here.
// Points per side, outward: crown x7, kerb inner edge (flush with the road), ramp top, outer top, foot of the outer
// face, run-off near / mid / far, barrier base, shelf. The kerb lies on the road plane carried across it. The shelf
// runs 3 m behind the barrier, or where a side's `lane` offset is set (a pit lane beyond the barrier) out to that
// offset: there it is paved and the terrain is kept below it like the run-off.
class SurveyRoad extends TriangleSurface {
  constructor(profile, track) {
    const sec = profile.sectionsBytes;
    const n = track.n, columns = 33, mid = 16;
    if (sec.byteLength !== 4 * n * PROFILE_COLUMNS) throw new Error('Spa cross-section count does not match lap stations');
    // (a copy: the heights are put right at barrier jumps and held on decks before the mesh is built from them)
    const rows = Float32Array.from(new Float32Array(sec.buffer, sec.byteOffset, sec.byteLength / 4));
    const heights = surveyHeights(track.def.env.heightfield);
    unsmearJumps(rows, n, track, heights);
    holdDecks(rows, n, track, heights);
    const xyz = new Float32Array(n * columns * 3), offsets = new Float32Array(n * columns);
    const edges = new Float32Array(n * 2), kerbReach = new Float32Array(n * 2), laneOut = new Float32Array(n * 2), faces = [], kinds = [];
    for (let i = 0; i < n; i++) {
      const base = i * PROFILE_COLUMNS;
      const point = (col, d, y) => {
        const j = i * columns + col;
        offsets[j] = d;
        xyz[3*j] = track.px[i] + track.lx[i]*d;
        xyz[3*j+1] = y;
        xyz[3*j+2] = track.pz[i] + track.lz[i]*d;
      };
      point(mid, 0, rows[base]);
      for (let side = 0; side < 2; side++) {
        const sign = 1-2*side, k = base+1+PROFILE_SIDE*side;
        const [stripe,start,width,wall] = rows.subarray(k,k+4);
        const crown = rows.subarray(k+4,k+11);
        const [roadY,kerbH,kerbRamp,kerbDrop,outerY,nearY,midY,farY,wallY,shelfY,lane] = rows.subarray(k+11,k+22);
        laneOut[2*i+side] = lane > wall ? lane : 0;
        edges[2*i+side] = stripe;
        kerbReach[2*i+side] = width > 0 && start <= stripe+.5 ? Math.max(0,start+width-stripe) : 0;
        const end = start+width, foot = width > 0 ? Math.min(KERB_FOOT, (wall-end)*.2) : 0, run = wall-end-foot;
        const plane = d => width > 0 ? roadY+(outerY-roadY)*(d-start)/width : roadY;
        for (let j=0;j<crown.length;j++) point(mid+sign*(j+1),sign*start*(j+1)/8,crown[j]);
        const ramp = start+kerbRamp, out = end+foot;
        const distances = [start, ramp, end, out, out+run*.25, out+run*.5, out+run*.75, wall, lane > wall ? lane : wall+3];
        const heights = [roadY, plane(ramp)+kerbH, outerY+kerbH, outerY+kerbH-kerbDrop, nearY, midY, farY, wallY, shelfY];
        for (let j = 0; j < distances.length; j++) point(mid+sign*(j+8), sign*distances[j], heights[j]);
      }
    }
    // Where a side's barrier offset jumps between two stations, each cross-section gets a point at every run-off
    // offset of the other (on its own line: the station's surface does not change) as far as the nearer shelf, and
    // every link of a station with such points is joined offset for offset, outward from the kerb's foot. The ground
    // inside the nearer barrier carries straight on, and the wider station's remaining ground fans from the nearer shelf.
    const count = n*columns, extra = [], extraOffsets = [], extraStations = [], home = [], added = new Map();
    const chain = (station, sign) => {
      const list = [];
      for (let k = 0; k < 6; k++) {
        const id = station*columns+mid+sign*(11+k), d = Math.abs(offsets[id]);
        if (!list.length || d > list[list.length-1].d) list.push({id, d, y: xyz[3*id+1], shelf: k === 5});
      }
      for (const v of added.get(sign*(station+1)) ?? []) list.splice(list.findIndex(o => o.d > v.d), 0, v);
      return list;
    };
    const jumps = (i, sign) => {
      const a = offsets[i*columns+mid+sign*15], b = offsets[(i+1)%n*columns+mid+sign*15];
      return Math.abs(a-b)>JUMP && !bent(track, n, i, sign*Math.min(Math.abs(a), Math.abs(b)));
    };
    for (let i=0; i<n; i++) for (const sign of [1,-1]) {
      if (!jumps(i, sign)) continue;
      const next = (i+1)%n, P = chain(i, sign), Q = chain(next, sign), reach = Math.min(P[P.length-1].d, Q[Q.length-1].d);
      const fill = (station, list, other) => {
        for (const o of other.slice(1)) {
          if (o.d <= list[0].d+1e-3 || o.d > reach+1e-3 || list.some(v => Math.abs(v.d-o.d) < 1e-3)) continue;
          const at = list.findIndex(v => v.d > o.d), a = list[at-1], b = list[at], y = a.y+(b.y-a.y)*(o.d-a.d)/(b.d-a.d);
          const v = {id: count+extraOffsets.length, d: o.d, y, shelf: b.shelf};
          extra.push(track.px[station]+track.lx[station]*sign*o.d, y, track.pz[station]+track.lz[station]*sign*o.d);
          extraOffsets.push(sign*o.d); extraStations.push(station); home.push(station*columns+mid+sign*11);
          list.splice(at, 0, v);
          if (!added.has(sign*(station+1))) added.set(sign*(station+1), []);
          added.get(sign*(station+1)).push(v);
        }
      };
      fill(i, P, Q); fill(next, Q, P);
    }
    const zip = (i, next, sign, lane) => {
      const P = chain(i, sign), Q = chain(next, sign);
      for (let p = 0, q = 0; p < P.length-1 || q < Q.length-1;) {
        const own = p < P.length-1 && (q === Q.length-1 || P[p+1].d <= Q[q+1].d+1e-3);
        const list = own ? P : Q, k = own ? p++ : q++, inner = list[k].id, outer = list[k+1].id, across = own ? Q[q].id : P[p].id;
        if (own) faces.push(sign > 0 ? inner : outer, across, sign > 0 ? outer : inner);
        else faces.push(sign > 0 ? inner : outer, sign > 0 ? outer : inner, across);
        kinds.push(list[k+1].shelf && !lane ? 2 : 0);
      }
    };
    for (let i=0; i<n; i++) {
      const next=(i+1)%n, A=i*columns, B=next*columns;
      const zipped=[1,-1].map(sign => jumps(i, sign) || added.has(sign*(i+1)) || added.has(sign*(next+1)));
      for (let j=0; j<columns-1; j++) {
        const a=A+j, b=B+j;
        const band=Math.min(Math.abs(j-mid),Math.abs(j+1-mid));
        // (a pit lane's shelf, paved, is run-off: kind 0)
        const lane=j<mid ? laneOut[2*i+1] && laneOut[2*next+1] : laneOut[2*i] && laneOut[2*next];
        if (band>=11 && zipped[j<mid ? 1 : 0]) { if (band===11) zip(i, next, j<mid ? -1 : 1, lane); continue; }
        const kind=band>=8 && band<=10 ? 1 : band===15 && !lane ? 2 : 0;
        if (offsets[a]!==offsets[a+1]) { faces.push(a,b,a+1); kinds.push(kind); }
        if (offsets[b]!==offsets[b+1]) { faces.push(b,b+1,a+1); kinds.push(kind); }
      }
    }
    const points = new Float32Array(3*count+extra.length), lateral = new Float32Array(count+extraOffsets.length);
    points.set(xyz); points.set(extra, 3*count); lateral.set(offsets); lateral.set(extraOffsets, count);
    super(points, Uint32Array.from(faces), Uint8Array.from(kinds));
    this.columns = columns;
    this.offsets = lateral;
    this.stations = Float32Array.from(lateral,(_,i)=>(i<count ? Math.floor(i/columns) : extraStations[i-count])*track.ds);
    joinRunoff(this,track.length,n,Uint32Array.from(lateral,(_,i)=>i<count ? i : home[i-count]));
    this.edges = edges;
    this.kerbReach = kerbReach;
    this.laneOut = laneOut;
    this.landscape = track.def.env.heightfield;
    this.heights = heights;
    this.datum = track.datum;
  }

  land(x, z, out) {
    out.material = -1;
    return landAt(this.landscape, this.heights, this.datum, x, z, out);
  }

  sample(x,z,out) {
    if (!this.road(x,z,out)) this.land(x,z,out);
    return out;
  }

  // Each bilinear terrain texel influences a square two texels wide. Bound it below every
  // corridor triangle that square intersects, including triangles narrower than one texel.
  terrainFootprint(origin, size, resolution) {
    const step = size/resolution, v=this.xyz, faces=this.faces;
    const data = new Float32Array(resolution*resolution).fill(1e6);
    for (let i=0; i<faces.length; i+=3) {
      const ids=[faces[i],faces[i+1],faces[i+2]];
      // The outer shelf connects to the original hillside beyond this cut.
      if (this.material[i/3]===2) continue;
      const [a,b,c]=ids.map(id=>3*id);
      const ax=v[a], az=v[a+2], bx=v[b], bz=v[b+2], cx=v[c], cz=v[c+2];
      const ex=bx-ax, ez=bz-az, fx=cx-ax, fz=cz-az, det=ex*fz-ez*fx;
      if (Math.abs(det)<1e-9) continue;
      const dx=((v[b+1]-v[a+1])*fz-(v[c+1]-v[a+1])*ez)/det;
      const dz=((v[c+1]-v[a+1])*ex-(v[b+1]-v[a+1])*fx)/det;
      const allowance=step*(Math.abs(dx)+Math.abs(dz)), minY=Math.min(v[a+1],v[b+1],v[c+1]);
      const edges=[[ax,az,ex,ez],[bx,bz,cx-bx,cz-bz],[cx,cz,-fx,-fz]].map(([x,z,tx,tz])=>{
        const nx=-tz*Math.sign(det), nz=tx*Math.sign(det);
        return [nx,nz,nx*x+nz*z-step*(Math.abs(nx)+Math.abs(nz))];
      });
      const col0=Math.max(0,Math.ceil((Math.min(ax,bx,cx)-origin[0])/step-1.5));
      const col1=Math.min(resolution-1,Math.floor((Math.max(ax,bx,cx)-origin[0])/step+.5));
      const row0=Math.max(0,Math.ceil((Math.min(az,bz,cz)-origin[1])/step-1.5));
      const row1=Math.min(resolution-1,Math.floor((Math.max(az,bz,cz)-origin[1])/step+.5));
      for (let row=row0;row<=row1;row++) for (let col=col0;col<=col1;col++) {
        const x=origin[0]+(col+.5)*step, z=origin[1]+(row+.5)*step;
        if (edges.some(([nx,nz,min])=>nx*x+nz*z<min)) continue;
        const low=Math.max(minY,v[a+1]+dx*(x-ax)+dz*(z-az)-allowance);
        const k=row*resolution+col;
        if (low<data[k]) data[k]=low;
      }
    }
    return data;
  }
}

export { surveyHeights, surveyedRoad, prepareCircuit };
