// A circuit has a surveyed course plus a distant terrain grid.
// Both the wheel queries and the renderer consume one indexed surface.
import { clamp, lerp } from '../../core/math.js';
import { assetBytes } from '../../core/assets.js';
import { inflateRaw } from '../../core/binary.js';

const assets = {
  spa: 'spa_circuit.bin',
  sarthe: 'sarthe_circuit.bin',
  nordschleife: 'nordschleife_circuit.bin',
  nurburgring24h: 'nurburgring24h_circuit.bin',
};
const terrain = new Map();
// (a page can read each asset once only, so its packed bytes stay; what is made of them goes with its circuit: releaseCircuit)
const packed = new Map();
const bytesOf = (asset) => { if (!packed.has(asset)) packed.set(asset, assetBytes(asset)); return packed.get(asset); };

function landscape(asset, stride, nx) {
  if (!terrain.has(asset)) terrain.set(asset, (async () => {
    const bytes = await inflateRaw(await bytesOf(asset));
    if (stride === 1) return bytes;
    const out = new Uint8Array(bytes.length), n = bytes.length / stride;
    if (stride === 2) {
      // uint16: zigzag residuals (mod 2^16) of west + south - south-west
      const q = new Uint16Array(out.buffer);
      for (let i = 0; i < n; i++) {
        const z = bytes[i] | bytes[n + i] << 8, x = i % nx;
        q[i] = ((z >>> 1) ^ -(z & 1)) + (x ? q[i-1] : 0) + (i >= nx ? q[i-nx] - (x ? q[i-nx-1] : 0) : 0);
      }
      return out;
    }
    for (let k = 0; k < stride; k++) {
      for (let i = 0; i < n; i++) out[i*stride+k] = bytes[k*n+i];
    }
    return out;
  })().catch(e => { terrain.delete(asset); throw e; }));
  return terrain.get(asset);
}

function unpack(bytes) {
  const n = new DataView(bytes.buffer, bytes.byteOffset, 4).getUint32(0, true);
  let at = 4 + n;
  const data = JSON.parse(new TextDecoder().decode(bytes.subarray(4, at)));
  if (data.version !== 3) throw new Error('Unsupported circuit version');
  // Each column: zigzag first or second differences in `code >> 1` byte planes (tools/reconstruction/pack.py).
  const ints = {}, kept = ['axis', 'left', 'where', 'apron'];
  const scaled = (key, values) => {
    const scale = data.arrays[key][2];
    const out = data[key] = scale === 1 ? new Int32Array(values.length) : new Float32Array(values.length);
    for (let i = 0; i < out.length; i++) out[i] = values[i] / scale;
  };
  for (const [key, [rows, cols, , codes]] of Object.entries(data.arrays)) {
    const dst = new Float64Array(rows * cols);
    for (let j = 0; j < cols; at += rows * (codes[j] >> 1), j++) {
      let v = 0, d = 0;
      for (let i = 0; i < rows; i++) {
        let z = 0;
        for (let k = 0; k < codes[j] >> 1; k++) z |= bytes[at + k*rows + i] << 8*k;
        d = (codes[j] & 1 ? d : 0) + ((z >>> 1) ^ -(z & 1));
        dst[i*cols+j] = v += d;
      }
    }
    if (kept.includes(key)) ints[key] = dst; else scaled(key, dst);
  }
  // Apron x and z (mm) are stored less their place on the centreline at the vertex's station and lateral offset:
  // pack.py's predict, in the same float64 steps from the same integers.
  const { axis, left, where, apron } = ints, stations = axis.length/2, ds = data.length/stations;
  const [ax, lf, wh] = ['axis', 'left', 'where'].map((key) => data.arrays[key][2]);
  for (let k = 0; k < apron.length/3; k++) {
    const u = where[3*k]/wh/ds, i = Math.floor(u) % stations, j = (i+1) % stations, t = u - Math.floor(u);
    const lat = where[3*k+1]/wh;
    for (let c = 0; c < 2; c++) {
      apron[3*k+c] += Math.floor(1000*(axis[2*i+c]/ax*(1-t) + axis[2*j+c]/ax*t
        + lat*(left[2*i+c]/lf*(1-t) + left[2*j+c]/lf*t)) + .5);
    }
  }
  for (const key of kept) scaled(key, ints[key]);
  // The 32x32 page cores, then the overlap: two +z rows and two +x columns, from the neighbour or stored.
  const pages = data.tiles.length/2, field = data.field = new Uint8Array(pages*1156);
  const id = new Map(), row = (p, r) => p*1156 + r*34;
  for (let p = 0; p < pages; p++) id.set(pairKey(data.tiles[2*p], data.tiles[2*p+1]), p);
  for (let p = 0; p < pages; p++) for (let r = 0; r < 32; r++) field.set(bytes.subarray(at, at += 32), row(p, r));
  for (let p = 0; p < pages; p++) for (let r = 32; r < 34; r++) {
    const q = id.get(pairKey(data.tiles[2*p], data.tiles[2*p+1] + 1)), from = q === undefined ? -1 : row(q, r-32);
    field.set(from < 0 ? bytes.subarray(at, at += 32) : field.subarray(from, from + 32), row(p, r));
  }
  for (let p = 0; p < pages; p++) for (let r = 0; r < 34; r++) {
    const q = id.get(pairKey(data.tiles[2*p] + 1, data.tiles[2*p+1])), from = q === undefined ? -1 : row(q, r);
    field.set(from < 0 ? bytes.subarray(at, at += 2) : field.subarray(from, from + 2), row(p, r) + 32);
  }
  if (at !== bytes.length) throw new Error('Incomplete circuit');
  return data;
}

const preparing = new WeakMap();
async function prepareCircuit(def) {
  const asset = assets[def.id];
  if (!asset || def.course) return;
  if (!preparing.has(def)) preparing.set(def,(async () => {
    const h = def.env.heightfield;
    const [data, forest, paved, course] = await Promise.all([
      landscape(h.asset, h.encoding === 'float32' ? 4 : 2, h.nx),
      h.forestAsset && landscape(h.forestAsset,1),
      h.paved && landscape(h.paved.asset,1),
      Promise.resolve(bytesOf(asset)).then(inflateRaw).then(unpack),
    ]);
    def.env.heightfield = { ...h, plain: h, offset: course.origin, dataBytes: data, forestBytes: forest, pavedBytes: paved };
    def.course = course;
  })().finally(() => preparing.delete(def)));
  return preparing.get(def);
}

// Lets go of what prepareCircuit read; it can be prepared again.
function releaseCircuit(def) {
  if (!def.course) return;
  const h = def.env.heightfield;
  for (const asset of [h.asset, h.forestAsset, h.paved?.asset]) terrain.delete(asset);
  def.env.heightfield = h.plain; delete def.course;
}

function surveyHeights(h) {
  const data = h.dataBytes;
  if (h.encoding === 'float32') return new Float32Array(data.buffer, data.byteOffset, data.length/4);
  const steps = new Uint16Array(data.buffer, data.byteOffset, data.length/2), heights = new Float32Array(steps.length);
  for (let i = 0; i < steps.length; i++) heights[i] = h.zMin + steps[i]*h.zStep;
  return heights;
}

// The same triangle lookup is used for the generated driving surface and offline reference measurements.
class TriangleSurface {
  constructor(xyz, faces, material) {
    this.xyz = xyz;
    this.faces = faces;
    this.material = material;
    this.indexFaces();
  }

  // A small spatial bin (2 m) contains every triangle whose horizontal bounds touch it. Bins lie in pages of 32 x 32, made
  // where there are triangles: list[start[bin] .. start[bin + 1]]. In flat arrays: a hundred thousand little lists would
  // be a pause in a race each time the collector walks them.
  indexFaces() {
    const { faces, xyz: v } = this, n = faces.length/3, box = new Int32Array(4*n);
    let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
    for (let t = 0; t < n; t++) {
      const a = faces[3*t]*3, b = faces[3*t+1]*3, c = faces[3*t+2]*3;
      box[4*t] = Math.floor(Math.min(v[a],v[b],v[c])/2); box[4*t+1] = Math.floor(Math.min(v[a+2],v[b+2],v[c+2])/2);
      box[4*t+2] = Math.floor(Math.max(v[a],v[b],v[c])/2); box[4*t+3] = Math.floor(Math.max(v[a+2],v[b+2],v[c+2])/2);
      x0 = Math.min(x0,box[4*t]); z0 = Math.min(z0,box[4*t+1]); x1 = Math.max(x1,box[4*t+2]); z1 = Math.max(z1,box[4*t+3]);
    }
    this.binX = x0; this.binZ = z0; this.pagesX = n ? (x1-x0>>5)+1 : 0; this.pagesZ = n ? (z1-z0>>5)+1 : 0;
    const page = this.page = new Int32Array(this.pagesX*this.pagesZ).fill(-1);
    let pages = 0;
    const each = (visit) => {
      for (let t = 0; t < n; t++) for (let z = box[4*t+1]-z0; z <= box[4*t+3]-z0; z++) for (let x = box[4*t]-x0; x <= box[4*t+2]-x0; x++) visit(t,x,z);
    };
    const bin = (x,z) => page[(z>>5)*this.pagesX+(x>>5)]*1024+(z&31)*32+(x&31);
    each((t,x,z) => { const p = (z>>5)*this.pagesX+(x>>5); if (page[p] < 0) page[p] = pages++; });
    const start = this.start = new Uint32Array(pages*1024+2);
    each((t,x,z) => { start[bin(x,z)+2]++; });
    for (let i = 2; i < start.length; i++) start[i] += start[i-1];
    const list = this.list = new Uint32Array(start[start.length-1]);
    each((t,x,z) => { list[start[bin(x,z)+1]++] = 3*t; });
  }

  // Vertical intersection and exact face normal.
  road(x,z,out) {
    const i = Math.floor(x/2)-this.binX, j = Math.floor(z/2)-this.binZ, px = i>>5, pz = j>>5;
    if (!(px >= 0 && pz >= 0 && px < this.pagesX && pz < this.pagesZ)) return false;
    const id = this.page[pz*this.pagesX+px];
    if (id < 0) return false;
    const v = this.xyz, faces = this.faces, list = this.list, bin = id*1024+(j&31)*32+(i&31);
    let highest = -Infinity;
    for (let i = this.start[bin], end = this.start[bin+1]; i < end; i++) {
      const k = list[i], a = faces[k]*3, b = faces[k+1]*3, c = faces[k+2]*3;
      const ax = v[a], az = v[a+2], bx = v[b]-ax, bz = v[b+2]-az, cx = v[c]-ax, cz = v[c+2]-az;
      const dx = x-ax, dz = z-az, det = bx*cz-bz*cx, area = Math.abs(det), sign = det < 0 ? -1 : 1;
      // (most of a bin's triangles miss the point: nothing is divided until one holds it)
      const p = (dx*cz-dz*cx)*sign, q = (bx*dz-bz*dx)*sign;
      if (area < 1e-10 || p < -1e-6*area || q < -1e-6*area || p+q > 1.000001*area) continue;
      const u = p/area, w = q/area;
      const by = v[b+1]-v[a+1], cy = v[c+1]-v[a+1];
      // Shared sides of neighbouring triangles can admit either barycentric test.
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

const COLS = 21;
const pairKey = (x,z) => x + 65536*z;
function insert(grid, x0,z0,x1,z1,value) {
  for (let z=Math.floor(z0);z<=z1;z++) for (let x=Math.floor(x0);x<=x1;x++) {
    const k=pairKey(x,z);
    let list=grid.get(k);
    if (!list) grid.set(k,list=[]);
    list.push(value);
  }
}

// Each kerb has a toe, a ramp, a crown and a return. Dormant kerb rows
// become the first four pieces of a level shoulder, keeping every triangle.
function deck(track,data,terrainHeight) {
  const n = track.n, base = n*COLS, total = base+data.apron.length/3;
  const xyz = new Float32Array(total*3), offsets = new Float32Array(total), stations = new Float32Array(total);
  const faces = new Uint32Array(120*n+data.tri.length), material = new Uint8Array(faces.length/3);
  const steps = [.22,.8,1,1], sample = {};
  for (let i=0; i<n; i++) {
    const l=data.width[2*i], r=data.width[2*i+1], j=(i+1)%n;
    for (let k=0;k<COLS;k++) {
      const a=i*COLS+k, b=j*COLS+k, side=Number(k<4), band=side ? 3-k : k-17;
      const d = band>=0 ? (side ? -1 : 1)*((side ? r : l) + steps[band]*data.span[2*i+side]+(band===3 ? .115 : 0))
                        : (l+r)*(k-4)/12-r;
      xyz[3*a]=track.px[i]+d*track.lx[i]; xyz[3*a+1]=data.height[a]; xyz[3*a+2]=track.pz[i]+d*track.lz[i];
      stations[a]=i*track.ds; offsets[a]=d;
      if (k===20) continue;
      const f=120*i+6*k;
      faces[f]=a; faces[f+1]=b; faces[f+2]=b+1;
      faces[f+3]=a; faces[f+4]=b+1; faces[f+5]=a+1;
      if (k<4 || k>=16) {
        const z = Number(k<4), on = data.kerb[2*i+z]>.04 && data.kerb[2*j+z]>.04;
        material[f/3]=material[f/3+1]=on ? 1 : 4;
      }
    }
  }
  const id = v => v<n ? v*COLS : v<2*n ? (v-n)*COLS+20 : base+v-2*n;
  for (let i=base; i<total; i++) {
    const k=3*(i-base), a=3*i, x=data.apron[k], z=data.apron[k+1], mix=data.where[k+2];
    xyz[a]=x; xyz[a+2]=z;
    let y=data.apron[k+2];
    // Match the far bank before turning just the last row underneath
    // it. A metres-deep skirt made a visible scallop in shallow verges.
    if (mix>0) y=lerp(y,terrainHeight(x,z,sample).y,mix)-.24*mix**4;
    xyz[a+1]=y;
    stations[i]=data.where[k]; offsets[i]=data.where[k+1];
  }
  const shelf = v => v>=base && data.where[(v-base)*3+2]>.01;
  for (let i=0; i<data.tri.length; i+=3) {
    const a=data.tri[i], k=120*n+i;
    faces[k]=id(a); faces[k+1]=id(a+data.tri[i+1]); faces[k+2]=id(a+data.tri[i+2]);
    material[k/3]=shelf(faces[k])||shelf(faces[k+1])||shelf(faces[k+2]) ? 2 : 4;
  }
  return {xyz,offsets,stations,faces,material};
}

class SurveyRoad extends TriangleSurface {
  constructor(track,data) {
    const h=track.def.env.heightfield, heights=surveyHeights(h), datum=data.datum;
    const model=deck(track,data,(x,z,out)=>landAt(h,heights,datum,x,z,out));
    super(model.xyz,model.faces,model.material);
    this.datum=datum; this.landscape=h; this.heights=heights;
    this.columns=COLS; this.stations=model.stations; this.offsets=model.offsets;
    this.edges=data.width; this.kerbReach=data.kerb;
    this.data=data;
    this.pages=new Map();
    for (let i=0;i<data.tiles.length;i+=2) this.pages.set(pairKey(data.tiles[i],data.tiles[i+1]),i>>1);
    this.barriers=new Map();
    this.runs=[];
    let first=0;
    const v=data.walls;
    for (const [size,side,kind] of data.runs) {
      this.runs.push({first,size,side,kind});
      for (let i=first;i<first+size-1;i++) {
        const x=v[2*i], z=v[2*i+1], u=v[2*i+2], w=v[2*i+3];
        insert(this.barriers,(Math.min(x,u)-4)/8,(Math.min(z,w)-4)/8,(Math.max(x,u)+4)/8,(Math.max(z,w)+4)/8,
               {x,z,dx:u-x,dz:w-z,side,kind,run:first,head:i===first,tail:i===first+size-2});
      }
      first+=size;
    }
    if (data.garage) {
      const { run, level, grade } = data.garage;
      const facade = this.runs[run], a = facade.first * 2, b = a + (facade.size - 1) * 2;
      const dx = v[b] - v[a], dz = v[b+1] - v[a+1], length = Math.hypot(dx,dz);
      const tx = dx/length, tz = dz/length;
      this.garage = { x:v[a], y:level, z:v[a+1], tx, tz, lx:-tz, lz:tx, gy:grade, length };
      facade.building = true;
    }
    this.lanes=new Map();
    this.routes=new Map();
    for (const [key,count] of Object.entries(data.pits)) {
      const leg=data[key], tangent=new Float32Array(2*count);
      const route={leg,tangent,nearest:new Float64Array(count),timing:new Float64Array(count)};
      this.routes.set(key,route);
      for (let i=0;i<count;i++) {
        const a=Math.max(0,i-1)*5, b=Math.min(count-1,i+1)*5;
        const dx=leg[b]-leg[a], dz=leg[b+1]-leg[a+1], inv=1/Math.hypot(dx,dz);
        tangent[2*i]=dx*inv; tangent[2*i+1]=dz*inv;
      }
      for (let i=0;i<count-1;i++) {
        const k=5*i, x=leg[k],z=leg[k+1], dx=leg[k+5]-x,dz=leg[k+6]-z;
        const r=Math.max(leg[k+2],leg[k+3],leg[k+7],leg[k+8])+7;
        insert(this.lanes,(x-r)/8,(z-r)/8,(x+r)/8,(z+r)/8,{key,x,z,dx,dz,k,leg,i,route});
      }
    }
  }

  // Resolve lap position along each open lane once the track index is
  // ready. At a bypass, nearest-point projection switches between two
  // distant parts of a bend. Spread that advance over the bypass only.
  // Elsewhere keep the projection, including the timing line.
  prepareTiming(track) {
    const q={};
    for (const [name,{leg,nearest,timing}] of this.routes) {
      for (let i=0;i<nearest.length;i++) {
        track.locate(leg[5*i],leg[5*i+1],-1,q);
        nearest[i]=timing[i]=q.s;
      }
      for (let i=1;i<nearest.length;i++) {
        const gap=track.deltaS(nearest[i-1],nearest[i]);
        if (gap<4) continue;
        // Ford and La Source. The GP-only return at the Nürburgring
        // takes the driver BACK to the pits, never across the forest.
        const span=Math.ceil(Math.min(50,.75*gap));
        // The Spa GP lane splits into the race track and the old
        // through lane just 12 m after the tightest part of its turn.
        const a=Math.max(0,i-span), b=Math.min(nearest.length-1,i+(name==='grandPrix' ? 12 : span));
        const advance=track.deltaS(nearest[a],nearest[b]);
        for (let j=a+1;j<b;j++) timing[j]=track.wrapS(nearest[a]+(j-a)*advance/(b-a));
      }
    }
  }

  nearWalls(x,z) { return this.barriers.get(pairKey(Math.floor(x/8),Math.floor(z/8))); }

  // A normal to the lap can miss a wall by centimetres at a gate,
  // then hit a second run tens of metres away. Near a face use the
  // signed distance to the finite segment the car can actually hit.
  // The ends of the run do not extend across the gap.
  wallDistance(x,z,estimate) {
    const nearby = this.nearWalls(x,z);
    if (!nearby || estimate < -4) return estimate;
    let best = 16, sign = 1;
    for (let i=0; i<nearby.length; i++) {
      const {x:ax,z:az,dx,dz,side}=nearby[i], px=x-ax, pz=z-az;
      const t=clamp((px*dx+pz*dz)/(dx*dx+dz*dz),0,1);
      const d2=(px-t*dx)**2+(pz-t*dz)**2;
      if (d2>=best) continue;
      best=d2;
      sign=(side ? 1 : -1)*(px*dz-pz*dx)<0 ? -1 : 1;
    }
    return best<16 ? Math.min(estimate,sign*Math.sqrt(best)) : estimate;
  }

  pitAt(x,z,out,pad=0) {
    const list=this.lanes.get(pairKey(Math.floor(x/8),Math.floor(z/8)));
    if (!list) return false;
    let best=Infinity;
    for (const a of list) {
      const {dx,dz,k,leg,i,route}=a, rx=x-a.x,rz=z-a.z;
      if (pad) {
        const u=clamp((rx*dx+rz*dz)/(dx*dx+dz*dz),0,1);
        const signed=rx*dz-rz*dx, j=k+(signed<0?3:2);
        const r=pad+lerp(leg[j],leg[j+5],u);
        if ((rx-u*dx)**2+(rz-u*dz)**2 < r*r) return true;
        continue;
      }
      // Two successive section planes cover the whole width of a
      // curve. Chord projections leave gaps outside the bend.
      const v=route.tangent, h=2*i;
      const p=rx*v[h]+rz*v[h+1], q=(rx-dx)*v[h+2]+(rz-dz)*v[h+3];
      if (p<-.0002 || q>.0002 || p<=q) continue;
      const t=clamp(p/(p-q),0,1);
      const tx=lerp(v[h],v[h+2],t), tz=lerp(v[h+1],v[h+3],t), inv=1/Math.hypot(tx,tz);
      const d=((rx-dx*t)*tz-(rz-dz*t)*tx)*inv, j=k+(d<0?3:2);
      if (Math.abs(d)>lerp(leg[j],leg[j+5],t) || Math.abs(d)>=best) continue;
      if (!out) return true;
      out.name=a.key; out.d=d; out.s=lerp(leg[k+4],leg[k+9],t);
      out.tx=tx*inv; out.tz=tz*inv; out.i=i; out.u=t;
      out.route=route;
      best=Math.abs(d);
    }
    return best<Infinity;
  }

  cover(x,z,out) {
    if (out) out.gravelFraction=-1;
    const a=Math.floor(x/16), b=Math.floor(z/16), id=this.pages.get(pairKey(a,b));
    if (id===undefined) return 0;
    const u=(x-a*16)*2+.5, v=(z-b*16)*2+.5, ix=Math.floor(u), iz=Math.floor(v);
    const f=this.data.field, p=id*1156+ix+34*iz;
    const nw=f[p], ne=f[p+1], sw=f[p+34], se=f[p+35];
    const label=nw&15;
    if (label!==10 && (((nw^ne)|(nw^sw)|(nw^se))&15)===0) return label;
    // Camera and tyre use the same four texel centres, including
    // the one-texel overlap on adjacent pages. Only label 10 carries
    // mixed turf and gravel. All other joins are discrete.
    const fx=u-ix, fz=v-iz;
    let total=0, gravel=0, paved=0, share=0, loose=false, natural=true;
    for (let k=0;k<4;k++) {
      const w=(k&1 ? fx : 1-fx)*(k&2 ? fz : 1-fz);
      const cell=k===0?nw:k===1?ne:k===2?sw:se, value=cell>>4;
      // Bin centres keep a boundary just next to a texel centre
      // from being pushed a whole confidence step away from it.
      let tone=cell&15, strength=value-.5;
      if (tone===10) {
        loose=true;
        share+=w*value/15;
        tone=value>=8 ? 1 : 0;
        strength=Math.abs(2*value-15);
      } else if (tone===1) share+=w;
      else if (tone>1) natural=false;
      const amount=w*strength;
      total+=amount;
      if (tone===1) gravel+=amount;
      if (tone>1) paved+=amount;
    }
    if (natural&&loose) {
      if (out) out.gravelFraction=clamp(share,0,1);
      return share>=.5 ? 1 : 0;
    }
    if (2*gravel>=total) return 1;
    if (2*paved<total) return 0;
    const paint=f[p+(fx>=.5?1:0)+(fz>=.5?34:0)]&15;
    return paint>2 && paint<10 ? paint : 2;
  }

  land(x,z,out) {
    out.material=-1;
    return landAt(this.landscape,this.heights,this.datum,x,z,out);
  }

  sample(x,z,out) {
    out.gravelFraction=-1;
    if (!this.road(x,z,out)) return this.land(x,z,out);
    if (out.material>=2) {
      const k=this.cover(x,z,out);
      out.material=k===0 ? 2 : k===1 ? 3 : 4;
    }
    return out;
  }

  // Each bilinear terrain texel influences a square two texels wide. Bound it below every
  // corridor triangle that square intersects, including triangles narrower than one texel.
  // (a job: core/pieces.js)
  *terrainFootprint(origin, size, resolution) {
    const step = size/resolution, v=this.xyz, faces=this.faces;
    const data = new Float32Array(resolution*resolution).fill(1e6);
    // the triangle's three sides, each moved out by a texel: a point is inside where nx*x + nz*z >= min
    const side=new Float64Array(9);
    const place=(k,x,z,nx,nz)=>{ side[k]=nx; side[k+1]=nz; side[k+2]=nx*x+nz*z-step*(Math.abs(nx)+Math.abs(nz)); };
    for (let i=0; i<faces.length; i+=3) {
      if (i%1536===1533) yield;
      // The outer shelf connects to the original hillside beyond this cut.
      if (this.material[i/3]===2) continue;
      const a=3*faces[i], b=3*faces[i+1], c=3*faces[i+2];
      const ax=v[a], az=v[a+2], bx=v[b], bz=v[b+2], cx=v[c], cz=v[c+2];
      const ex=bx-ax, ez=bz-az, fx=cx-ax, fz=cz-az, det=ex*fz-ez*fx;
      if (Math.abs(det)<1e-9) continue;
      const dx=((v[b+1]-v[a+1])*fz-(v[c+1]-v[a+1])*ez)/det;
      const dz=((v[c+1]-v[a+1])*ex-(v[b+1]-v[a+1])*fx)/det;
      const allowance=step*(Math.abs(dx)+Math.abs(dz)), minY=Math.min(v[a+1],v[b+1],v[c+1]);
      const turn=Math.sign(det);
      place(0,ax,az,-ez*turn,ex*turn); place(3,bx,bz,-(cz-bz)*turn,(cx-bx)*turn); place(6,cx,cz,fz*turn,-fx*turn);
      const col0=Math.max(0,Math.ceil((Math.min(ax,bx,cx)-origin[0])/step-1.5));
      const col1=Math.min(resolution-1,Math.floor((Math.max(ax,bx,cx)-origin[0])/step+.5));
      const row0=Math.max(0,Math.ceil((Math.min(az,bz,cz)-origin[1])/step-1.5));
      const row1=Math.min(resolution-1,Math.floor((Math.max(az,bz,cz)-origin[1])/step+.5));
      for (let row=row0;row<=row1;row++) for (let col=col0;col<=col1;col++) {
        const x=origin[0]+(col+.5)*step, z=origin[1]+(row+.5)*step;
        if (side[0]*x+side[1]*z<side[2] || side[3]*x+side[4]*z<side[5] || side[6]*x+side[7]*z<side[8]) continue;
        const low=Math.max(minY,v[a+1]+dx*(x-ax)+dz*(z-az)-allowance);
        const k=row*resolution+col;
        if (low<data[k]) data[k]=low;
      }
    }
    return data;
  }
}

export { SurveyRoad, prepareCircuit, releaseCircuit };
