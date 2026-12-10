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

const cache = new WeakMap();
function surveyedRoad(profile, track) {
  if (!cache.has(profile)) cache.set(profile, new SurveyRoad(profile, track));
  return cache.get(profile);
}

// Around a hairpin, runoff swept from the entry can meet runoff swept from the exit.
// Subtract the overlap in plan while retaining each surviving piece on its measured plane.
function joinRunoff(road, lapLength) {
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
  const nStations = stations.length / columns;
  for (let i=0;i<count;i++) {
    const k=4*i, station=Math.floor(faces[3*i]/columns), col=faces[3*i]%columns;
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
          const ds=Math.abs(Math.floor(faces[at]/columns)-station);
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
    const rows = new Float32Array(sec.buffer, sec.byteOffset, sec.byteLength / 4);
    const n = track.n, columns = 33, mid = 16;
    if (rows.length !== n * PROFILE_COLUMNS) throw new Error('Spa cross-section count does not match lap stations');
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
    for (let i=0; i<n; i++) {
      const next=(i+1)%n;
      for (let j=0; j<columns-1; j++) {
        const a=i*columns+j, b=next*columns+j;
        const band=Math.min(Math.abs(j-mid),Math.abs(j+1-mid));
        // (a pit lane's shelf, paved, is run-off: kind 0)
        const lane=j<mid ? laneOut[2*i+1] && laneOut[2*next+1] : laneOut[2*i] && laneOut[2*next];
        const kind=band>=8 && band<=10 ? 1 : band===15 && !lane ? 2 : 0;
        if (offsets[a]!==offsets[a+1]) { faces.push(a,b,a+1); kinds.push(kind); }
        if (offsets[b]!==offsets[b+1]) { faces.push(b,b+1,a+1); kinds.push(kind); }
      }
    }
    super(xyz, Uint32Array.from(faces), Uint8Array.from(kinds));
    this.columns = columns;
    this.offsets = offsets;
    this.stations = Float32Array.from(offsets,(_,i)=>Math.floor(i/columns)*track.ds);
    joinRunoff(this,track.length);
    this.edges = edges;
    this.kerbReach = kerbReach;
    this.laneOut = laneOut;
    this.landscape = track.def.env.heightfield;
    this.heights = surveyHeights(this.landscape);
    this.datum = track.datum;
  }

  land(x, z, out) {
    out.material = -1;
    const h = this.landscape, v = this.heights;
    const gx = clamp((x + h.offset[0] - h.x0) / h.spacing, 0, h.nx - 1.00001);
    const gy = clamp((-z + h.offset[1] - h.y0) / h.spacing, 0, h.ny - 1.00001);
    const i = Math.floor(gy) * h.nx + Math.floor(gx), u = gx % 1, w = gy % 1;
    const a = v[i], b = v[i + 1], c = v[i + h.nx], d = v[i + h.nx + 1];
    out.y = lerp(lerp(a, b, u), lerp(c, d, u), w) - this.datum;
    out.dx = lerp(b - a, d - c, w) / h.spacing;
    out.dz = -lerp(c - a, d - b, u) / h.spacing;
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
