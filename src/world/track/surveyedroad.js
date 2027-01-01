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

// Packed heights stay exact to their survey step. Neighbouring prediction
// errors select a stream by bit length (tools/reconstruction/heights.py).
function landscape(bytes, nx) {
  if (!nx) {
    // Spa uses IEEE float32 byte planes.
    const out = new Uint8Array(bytes.length), n = bytes.length/4;
    for (let k = 0; k < 4; k++) for (let i = 0; i < n; i++) out[4*i+k] = bytes[k*n+i];
    return out;
  }
  const n = (bytes.length-132)/2, q = new Uint16Array(n), err = new Uint16Array(nx+1);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength), cursor = new Uint32Array(33);
  let end = 132;
  for (let j = 0; j < cursor.length; j++) {
    cursor[j] = end;
    end += view.getUint32(4*j, true);
  }
  if (end !== 132+n || n%nx) throw new Error('Invalid heightfield');
  for (let base = 0; base < n; base += nx) {
    let left = 0, corner = 0;
    for (let x = 0, i = base; x < nx; x++, i++) {
      const above = err[x], j = cursor[32-Math.clz32(left+corner+above+err[x+1])]++;
      const z = bytes[j] | bytes[n+j]<<8;
      corner = above;
      left = err[x] = z;
      const t = i-nx;
      const pred = base >= 2*nx && x >= 2 && x+1 < nx
        ? (14*q[i-1]+9*q[t]-4*q[t-1]+4*q[t+1]-3*q[i-2]-4*q[t-nx]+8)>>4
        : (x ? q[i-1] : 0) + (base ? q[t]-(x ? q[t-1] : 0) : 0);
      q[i] = pred + ((z>>>1) ^ -(z&1));
    }
  }
  return new Uint8Array(q.buffer);
}

// Each fan starts with the same minimum index a. Recover the b offsets
// first so that c can refer forward or back within the fan. Its opposite
// edge predicts one b or c for a later fan (pack.py, face_codes).
function unfoldFaces(tri, base, apron) {
  // Each edge entry points to the previous face's first offset. Save
  // that reference for the fourth corner opposite this edge as well.
  const n = apron.length/3, edge = new Int32Array(2*(base+n)), parent = new Int32Array(n);
  const gap = k => tri[k] - tri[k+1];
  for (let i = 0; i < tri.length;) {
    const a = tri[i];
    let end = i, b = 0;
    for (; end < tri.length && tri[end] === a; end += 3) {
      const code = tri[end+1];
      b = tri[end+1] = code < 0 ? gap(edge[2*a]) : b + code;
    }
    for (; i < end; i += 3) {
      b = tri[i+1];
      let c = tri[i+2];
      if (c < 0) c = tri[i+1 + 3 * (c & 1 ? (1-c)/2 : c/2)];
      else if (c === 0) c = -gap(edge[2*a+1]);
      tri[i+2] = c;
      if (a >= base) {
        const lo = Math.min(b,c), hi = Math.max(b,c), p = edge[2*a + (b>c)], j = a-base;
        if (parent[j+lo] <= 0) parent[j+lo] = -1-j;
        if (p && tri[p-1] >= base && Math.abs(gap(p)) === lo) parent[j+hi] = p;
        else if (parent[j+hi] <= 0) parent[j+hi] = -1-j;
      }
      edge[2*(a+Math.min(b,c)) + (b<c)] = i+1;
    }
  }
  // A shared edge predicts a parallelogram. Otherwise use the latest
  // fan's first vertex, falling back to the previous point on islands.
  for (let j = 1; j < n; j++) {
    const p = parent[j];
    if (p > 0) {
      const k = 3*(tri[p-1]-base), u = 3*tri[p], v = 3*tri[p+1];
      for (let c = 0; c < 3; c++) apron[3*j+c] += apron[k+u+c]+apron[k+v+c]-apron[k+c];
    } else {
      const k = 3*(p ? -1-p : j-1);
      for (let c = 0; c < 3; c++) apron[3*j+c] += apron[k+c];
    }
  }
}

function restoreApron({axis, left, width, where, apron, fix, grid, length}) {
  const n = axis.length/2, ds = length/n, scale2 = grid[1][0]**2 + grid[1][1]**2;
  for (let k = 0; k < apron.length; k += 3) {
    // Local cubic between the survey lattice and the game projection.
    // Follow pack.py's arithmetic order before each integer correction.
    const u = 1.2*apron[k]+.6*apron[k+1], v = 1.03923048*apron[k+1];
    let a = grid[3][0], b = grid[3][1];
    for (let i = 2; i >= 0; i--) {
      const x = a*u-b*v+grid[i][0];
      b = a*v+b*u+grid[i][1];
      a = x;
    }
    const x = (apron[k] = Math.floor(a*1000+.5)+fix[k])/1000;
    const z = (apron[k+1] = Math.floor(-b*1000+.5)+fix[k+1])/1000;
    // Project onto the nearer edge of this segment to recover the
    // distance along and across the road, including any pit offsets.
    const s = where[k], i = 2*(s%n), j = (i+2)%(2*n);
    const nx = left[i]/1e6, nz = left[i+1]/1e6, cx = axis[i]/1e4, cz = axis[i+1]/1e4;
    const side = +((x-cx)*nx+(z-cz)*nz < 0), sign = 1-2*side;
    const wi = width[i+side]/1000, wj = width[j+side]/1000;
    const ax = cx+nx*(sign*wi), az = cz+nz*(sign*wi);
    const dx = axis[j]/1e4+left[j]/1e6*(sign*wj)-ax, dz = axis[j+1]/1e4+left[j+1]/1e6*(sign*wj)-az;
    const t = Math.min(1, Math.max(0, ((x-ax)*dx+(z-az)*dz)/(dx*dx+dz*dz)));
    const ex = x-ax-dx*t, ez = z-az-dz*t;
    where[k] = Math.floor(100*((s+t)*ds)+.5)+fix[k+2];
    where[k+1] += Math.floor(sign*100*(wi+(wj-wi)*t+Math.sqrt((ex*ex+ez*ez)/scale2))+.5);
  }
}

// 240 is turf well inside its patch. The top four bits of the group tell
// which neighbours touch a boundary. The bottom three compare materials.
function coverGroup(left, above, corner, right) {
  const edges = (left < 240) << 3 | (above < 240) << 4 | (corner < 240) << 5 | (right < 240) << 6;
  const x = left & 15, y = above & 15, z = corner & 15;
  return edges | (x === y) | (x === z) << 1 | (y === z) << 2;
}

function unpack(bytes) {
  const stream = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 4 + stream.getUint32(0, true);
  const data = JSON.parse(new TextDecoder().decode(bytes.subarray(4, at)));
  if (data.version !== 7) throw new Error('Unsupported circuit version');
  // Low bits count integrations (0, 1 or 2), high bits count zigzag byte planes.
  const arrays = Object.entries(data.arrays);
  for (const [key, [rows, cols, , codes]] of arrays) {
    const dst = data[key] = new Int32Array(rows * cols);
    for (let j = 0; j < cols; j++) {
      const planes = codes[j] >> 2;
      if (!planes) continue;
      const order = codes[j] & 3;
      let v = 0, d = 0;
      for (let k = j, i = at; i < at+rows; i++, k += cols) {
        let z = bytes[i];
        if (planes > 1) z |= bytes[i+rows]<<8;
        if (planes > 2) z |= bytes[i+rows*2]<<16;
        if (planes > 3) z |= bytes[i+rows*3]<<24;
        d = (order === 2 ? d : 0) + ((z >>> 1) ^ -(z & 1));
        v = order ? v+d : d;
        dst[k] = v;
      }
      at += rows * planes;
    }
  }
  const { axis, left, turn, marks, apron, height } = data;
  // Curvature at the middle station gives the rotation between two
  // normals. Their fixed-point residuals keep the prediction lossless.
  const step = data.length / turn.length, scale = step / 200;
  for (let i = 2; i < axis.length; i += 2) {
    if (i >= 4) {
      const a = turn[i/2-1] * (-2*step/1e7), aa = a*a;
      const s = a*(1-aa/6), c = 1-aa*(.5-aa/24), x = left[i-4], y = left[i-3];
      left[i] += Math.round(c*x-s*y);
      left[i+1] += Math.round(s*x+c*y);
    }
    axis[i] += axis[i-2] + Math.round(-(left[i-1]+left[i+1])*scale);
    axis[i+1] += axis[i-1] + Math.round((left[i-2]+left[i])*scale);
  }
  // A paint stroke often starts at another stroke's end.
  for (let i = 0; i < marks.length; i += 12) {
    if (marks[i] === 0) {
      const k = i + 12*marks[i+1];
      marks[i] = marks[k+2]; marks[i+1] = marks[k+3];
    } else if (marks[i] > 0) marks[i]--;
  }
  unfoldFaces(data.tri, axis.length, apron);
  restoreApron(data);
  delete data.grid;
  delete data.fix;
  for (let i = 0; i < height.length; i += 21) {
    for (let j = 1; j < 21; j++) height[i+j] += height[i+j-1];
  }
  // Keep prediction exact until all corrections are in, then convert in place.
  for (const [key, [, , scale]] of arrays) {
    if (scale === 1) continue;
    const src = data[key], out = data[key] = new Float32Array(src.buffer);
    for (let i = 0; i < out.length; i++) out[i] = src[i] / scale;
  }
  // The 32x32 page cores, then the overlap: two +z rows and two +x columns, from the neighbour or stored.
  const pages = data.tiles.length/2, field = data.field = new Uint8Array(pages*1156);
  const spans = new DataView(field.buffer);
  const id = new Map(), row = (p, r) => p*1156 + r*34;
  for (let p = 0; p < pages; p++) id.set(pairKey(data.tiles[2*p], data.tiles[2*p+1]), p);
  // Scan in the same order as pack.py. Choose the next stream entirely
  // from decoded neighbours. An isolated page starts with a turf border.
  const sizes = at, cursor = new Uint32Array(128);
  at += 512;
  for (let k = 0; k < 128; k++) { cursor[k] = at; at += stream.getUint32(sizes+k*4, true); }
  const interiorEnd = cursor[8];
  for (let p = 0; p < pages; p++) for (let r = 0; r < 32; r++) {
    const dst = row(p,r);
    let left = 240, corner = 240, above = r ? field[dst-34] : 240;
    for (let j = 0; j < 32; j++) {
      // Stream 7 continues a flat patch of interior cells. With four
      // zero residuals and a flat row above, all four outputs equal left.
      if (j <= 27 && above === left && left >= 240 && corner === left && cursor[7]+4 <= interiorEnd) {
        const fill = (left*0x01010101)>>>0;
        if ((!r || spans.getUint32(dst+j-33) === fill) && stream.getUint32(cursor[7]) === 0) {
          spans.setUint32(dst+j,fill);
          cursor[7] += 4;
          j += 3;
          continue;
        }
      }
      const right = r && j < 31 ? field[dst+j-33] : 240;
      const k = coverGroup(left, above, corner, right);
      left = field[dst+j] = bytes[cursor[k]++] ^ (240 | (k & 2 ? above : left));
      corner = above; above = right;
    }
  }
  for (let k = 127, end = at; k >= 0; k--) {
    if (cursor[k] !== end) throw new Error('Invalid ground cover');
    end -= stream.getUint32(sizes+k*4, true);
  }
  for (let p = 0; p < pages; p++) {
    const q = id.get(pairKey(data.tiles[2*p], data.tiles[2*p+1] + 1));
    for (let r = 0; r < 2; r++) {
      const dst = row(p,r+32);
      if (q === undefined) field.set(bytes.subarray(at, at += 32), dst);
      else field.copyWithin(dst, row(q,r), row(q,r)+32);
    }
  }
  for (let p = 0; p < pages; p++) {
    const q = id.get(pairKey(data.tiles[2*p] + 1, data.tiles[2*p+1]));
    for (let r = 0; r < 34; r++) {
      const dst = row(p,r) + 32;
      if (q === undefined) { field[dst] = bytes[at++]; field[dst+1] = bytes[at++]; }
      else { const from = row(q,r); field[dst] = field[from]; field[dst+1] = field[from+1]; }
    }
  }
  if (at !== bytes.length) throw new Error('Incomplete circuit');
  return data;
}

// A long survey can contain over a million triangles. Inflate it, rebuild
// the mesh and index tyre contacts away from the title and drive-out animation.
// Keep compressed bytes for a circuit change. Transfer the large outputs once.
const surfaces = new WeakMap(), preparing = new WeakMap();
async function decode({ files, nx }) {
  const [road, height, forestBytes, pavedBytes] = await Promise.all(files.map(f => f && inflateRaw(f)));
  const land = height && { dataBytes: landscape(height, nx), forestBytes, pavedBytes };
  return { course: unpack(road), land };
}

async function decodeCourse(asset, h) {
  const names = h ? [asset, h.asset, h.forestAsset, h.paved?.asset] : [asset];
  const input = { files: await Promise.all(names.map(n => n && bytesOf(n))), nx: h?.encoding === 'uint16' ? h.nx : 0 };
  if (typeof Worker === 'function') {
    // The offline page has no worker URL to fetch. These functions depend
    // only on one another and the two constants below.
    const run = async ({ data }) => {
      try {
        const { course, land } = await decode(data), surface = new TriangleSurface(deck(course));
        const views = [...Object.values(course), ...Object.values(surface), ...Object.values(land || {})];
        self.postMessage({ course, land, surface }, views.filter(ArrayBuffer.isView).map(v => v.buffer));
      } catch (e) { self.postMessage({ error: e.message }); }
    };
    const source = [`const COLS = ${COLS}, pairKey = ${pairKey};`, inflateRaw, coverGroup, unfoldFaces, restoreApron,
      unpack, landscape, decode, deck, TriangleSurface, `self.onmessage = ${run};`].join('\n');
    const url = URL.createObjectURL(new Blob([source], { type: 'text/javascript' }));
    let worker;
    try {
      worker = new Worker(url, { name: 'circuit' });
      const result = await new Promise((resolve, reject) => {
        worker.onmessage = e => resolve(e.data);
        worker.onmessageerror = worker.onerror = e => { e.preventDefault(); reject(e); };
        worker.postMessage(input);
      });
      if (result.error) throw new Error(result.error);
      surfaces.set(result.course, result.surface);
      return result;
    } catch (error) {
      console.warn('Circuit worker unavailable, preparing locally', error);
    } finally { worker?.terminate(); URL.revokeObjectURL(url); }
  }
  return decode(input);
}

async function prepareCircuit(def) {
  const asset = assets[def.id];
  if (!asset || def.course) return;
  if (!preparing.has(def)) preparing.set(def,(async () => {
    // The 24h and Nordschleife layouts share one landscape. Concurrent
    // preparations share the decode as well as its transferred arrays.
    const h = def.env.heightfield, cached = terrain.get(h.asset);
    const task = decodeCourse(asset, cached ? null : h);
    if (!cached) terrain.set(h.asset, task.then(r => r.land).catch(error => { terrain.delete(h.asset); throw error; }));
    const [{ course }, land] = await Promise.all([task, terrain.get(h.asset)]);
    def.env.heightfield = { ...h, plain: h, offset: course.origin, ...land };
    def.course = course;
  })().finally(() => preparing.delete(def)));
  return preparing.get(def);
}

// Lets go of what prepareCircuit read; it can be prepared again.
function releaseCircuit(def) {
  if (!def.course) return;
  const h = def.env.heightfield;
  terrain.delete(h.asset);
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
  constructor(mesh) {
    Object.assign(this, mesh);
    if (!this.list) this.indexFaces();
  }

  // A small spatial bin (2 m) contains every triangle whose horizontal bounds touch it. Bins lie in pages of 32 x 32, made
  // where there are triangles: list[start[bin] .. start[bin + 1]]. In flat arrays: a hundred thousand little lists would
  // be a pause in a race each time the collector walks them.
  indexFaces() {
    const { faces, xyz: v } = this, n = faces.length/3, box = new Int32Array(4*n);
    // Each 2 m bin also holds a 4 x 4 conservative footprint for each
    // face. Pack the x and z spans above the face number. The four tyres
    // can reject most candidates without fetching any vertices.
    if (n > 1 << 24) throw new Error('Road index exceeds 24 bits');
    const range = (k, a, b, c) => {
      const lo = 2*Math.min(a,b,c), hi = 2*Math.max(a,b,c);
      const e = (hi-lo)*2e-6; // barycentric tolerance, inside the original bin
      box[k] = Math.max(Math.floor(lo/4)*4, Math.floor(lo-e));
      box[k+2] = Math.min(Math.floor(hi/4)*4+3, Math.floor(hi+e));
    };
    let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
    for (let t = 0; t < n; t++) {
      const a = faces[3*t]*3, b = faces[3*t+1]*3, c = faces[3*t+2]*3;
      range(4*t,v[a],v[b],v[c]); range(4*t+1,v[a+2],v[b+2],v[c+2]);
      x0 = Math.min(x0,box[4*t]>>2); z0 = Math.min(z0,box[4*t+1]>>2);
      x1 = Math.max(x1,box[4*t+2]>>2); z1 = Math.max(z1,box[4*t+3]>>2);
    }
    this.binX = x0; this.binZ = z0; this.pagesX = n ? (x1-x0>>5)+1 : 0; this.pagesZ = n ? (z1-z0>>5)+1 : 0;
    const page = this.page = new Int32Array(this.pagesX*this.pagesZ).fill(-1);
    let pages = 0;
    for (let k = 0; k < box.length; k += 4) {
      const u = ((box[k]>>2)-x0)>>5, v = ((box[k+2]>>2)-x0)>>5;
      for (let z = ((box[k+1]>>2)-z0)>>5; z <= ((box[k+3]>>2)-z0)>>5; z++) {
        for (let p = z*this.pagesX+u; p <= z*this.pagesX+v; p++) if (page[p] < 0) page[p] = pages++;
      }
    }
    const start = this.start = new Uint32Array(pages*1024+2);
    const span = (lo,hi,p) => (15 << Math.max(0,lo-p)) & (15 >> Math.max(0,p+3-hi));
    const fill = (list) => {
      for (let k = 0; k < box.length; k += 4) {
        const xLo = box[k]-4*x0, zLo = box[k+1]-4*z0, xHi = box[k+2]-4*x0, zHi = box[k+3]-4*z0;
        for (let z = zLo>>2; z <= zHi>>2; z++) {
          const row = (z>>5)*this.pagesX, face = (k>>2) | span(zLo,zHi,z*4)<<28;
          for (let x = xLo>>2; x <= xHi>>2; x++) {
            const bin = page[row+(x>>5)]*1024+(z&31)*32+(x&31);
            if (list) list[start[bin+1]++] = face | span(xLo,xHi,x*4)<<24;
            else start[bin+2]++;
          }
        }
      }
    };
    fill(null);
    for (let i = 2; i < start.length; i++) start[i] += start[i-1];
    fill(this.list = new Uint32Array(start[start.length-1]));
  }

  // Runs of occupied 64 m pages, clipped to the texel centres of a square map.
  *surfaceTiles([x0,z0], step, size) {
    const edge = x => clamp(Math.ceil(x / step - 0.5), 0, size);
    for (let k=0; k<this.page.length; k++) {
      if (this.page[k]<0) continue;
      const row=Math.floor(k/this.pagesX), end=(row+1)*this.pagesX;
      const x=2*this.binX+64*(k%this.pagesX)-x0, z=2*this.binZ+64*row-z0;
      const start=k;
      while (k+1<end && this.page[k+1]>=0) k++;
      const left=edge(x), right=edge(x+64*(k-start+1)), top=edge(z), bottom=edge(z+64);
      if (left<right && top<bottom) yield [left,right,top,bottom];
    }
  }

  // Vertical intersection and exact face normal.
  road(x,z,out) {
    const i = Math.floor(x/2)-this.binX, j = Math.floor(z/2)-this.binZ, px = i>>5, pz = j>>5;
    if (!(px >= 0 && pz >= 0 && px < this.pagesX && pz < this.pagesZ)) return false;
    const id = this.page[pz*this.pagesX+px];
    if (id < 0) return false;
    const v = this.xyz, faces = this.faces, list = this.list, bin = id*1024+(j&31)*32+(i&31);
    const mask = (1 << (24+(Math.floor(x*2)&3))) | (1 << (28+(Math.floor(z*2)&3)));
    let highest = -Infinity;
    for (let i = this.start[bin], end = this.start[bin+1]; i < end; i++) {
      const face = list[i];
      if ((face & mask) !== mask) continue;
      const k = (face & 0xffffff)*3, a = faces[k]*3, b = faces[k+1]*3, c = faces[k+2]*3;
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
function deck(data) {
  const n = data.axis.length/2, ds = data.length/n, base = n*COLS, total = base+data.apron.length/3;
  const xyz = new Float32Array(total*3), offsets = new Float32Array(total), stations = new Float32Array(total);
  const faces = new Uint32Array(120*n+data.tri.length), material = new Uint8Array(faces.length/3);
  const steps = [.22,.8,1,1];
  for (let i=0; i<n; i++) {
    const l=data.width[2*i], r=data.width[2*i+1], j=(i+1)%n;
    for (let k=0;k<COLS;k++) {
      const a=i*COLS+k, b=j*COLS+k, side=Number(k<4), band=side ? 3-k : k-17;
      const d = band>=0 ? (side ? -1 : 1)*((side ? r : l) + steps[band]*data.span[2*i+side]+(band===3 ? .115 : 0))
                        : (l+r)*(k-4)/12-r;
      xyz[3*a]=data.axis[2*i]+d*data.left[2*i]; xyz[3*a+1]=data.height[a]; xyz[3*a+2]=data.axis[2*i+1]+d*data.left[2*i+1];
      stations[a]=i*ds; offsets[a]=d;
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
  // Stored survey triplets are horizontal x,z followed by height.
  for (let i=base; i<total; i++) {
    const k=3*(i-base), v=3*i;
    xyz[v]=data.apron[k]; xyz[v+1]=data.apron[k+2]; xyz[v+2]=data.apron[k+1];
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
    super(surfaces.get(data) || deck(data));
    surfaces.delete(data);
    this.datum=datum; this.landscape=h; this.heights=heights; this.columns=COLS;
    // The contact index depends only on x and z. Finish the last few
    // rows here once the independent elevation map has arrived.
    const vtx = this.xyz, sample = {}, base = 3*track.n*COLS;
    for (let k = 2; k < data.where.length; k += 3) {
      const mix = data.where[k];
      if (mix <= 0) continue;
      const i = base+k-1;
      const y = landAt(h, heights, datum, vtx[i-1], vtx[i+1], sample).y;
      vtx[i] = lerp(vtx[i], y, mix) - .24*mix**4;
    }
    this.edges=data.width; this.kerbReach=data.kerb;
    this.data=data;
    this.pages=new Map();
    for (let i=0;i<data.tiles.length;i+=2) this.pages.set(pairKey(data.tiles[i],data.tiles[i+1]),i>>1);
    this.barriers=new Map();
    this.runs=[];
    let first=0;
    const v=data.walls, heads=[];
    for (const [size,side,kind] of data.runs) {
      this.runs.push({first,size,side,kind});
      for (let i=first;i<first+size-1;i++) {
        const x=v[2*i], z=v[2*i+1], u=v[2*i+2], w=v[2*i+3];
        const seg = {x,z,dx:u-x,dz:w-z,inv:1/Math.hypot(u-x,w-z),side,kind,run:first,head:i===first,tail:i===first+size-2};
        if (seg.head) heads.push(seg);
        insert(this.barriers,(Math.min(x,u)-4)/8,(Math.min(z,w)-4)/8,(Math.max(x,u)+4)/8,(Math.max(z,w)+4)/8,seg);
      }
      first+=size;
    }
    // Survey runs split at material changes and at short seams. A car
    // sliding past two aligned pieces sees the rail face, never a stop
    // across the lane (Catto, Ghost Collisions). Keep the segments finite.
    // A real step, sharp turn or access still exposes both end caps.
    for (const a of heads) for (const b of this.nearWalls(a.x,a.z)) {
      if (!b.tail || a.run === b.run || a.side !== b.side) continue;
      const x = a.x - b.x - b.dx, z = a.z - b.z - b.dz;
      if (x*x + z*z > 1.1*1.1 || (a.dx*b.dx + a.dz*b.dz)*a.inv*b.inv < 0.95) continue;
      if (Math.abs(x*a.dz-z*a.dx)*a.inv > 0.2 || Math.abs(x*b.dz-z*b.dx)*b.inv > 0.2) continue;
      a.head = b.tail = false;
      break;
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
    const base = 3*COLS*this.data.axis.length/2;
    const shelf = p => p < base ? 0 : this.data.where[p-base+2];
    // the triangle's three sides, each moved out by a texel: a point is inside where nx*x + nz*z >= min
    const side=new Float64Array(9);
    const place=(k,x,z,nx,nz)=>{ side[k]=nx; side[k+1]=nz; side[k+2]=nx*x+nz*z-step*(Math.abs(nx)+Math.abs(nz)); };
    for (let i=0; i<faces.length; i+=3) {
      if (i%1536===1533) yield;
      const rim=this.material[i/3]===2;
      const a=3*faces[i], b=3*faces[i+1], c=3*faces[i+2];
      const ax=v[a], az=v[a+2], bx=v[b], bz=v[b+2], cx=v[c], cz=v[c+2];
      const ex=bx-ax, ez=bz-az, fx=cx-ax, fz=cz-az, det=ex*fz-ez*fx;
      if (Math.abs(det)<1e-9) continue;
      // Beyond the collision corridor, follow the actual bank at each
      // texel centre. The last row turns 24 cm under the hillside. Give
      // that row back its clearance as well as the 35 cm render gap.
      if (rim && shelf(a)===1 && shelf(b)===1 && shelf(c)===1) continue;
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
        const k=row*resolution+col;
        let low=v[a+1]+dx*(x-ax)+dz*(z-az);
        if (rim) {
          const u=((x-ax)*fz-(z-az)*fx)/det, t=(ex*(z-az)-ez*(x-ax))/det;
          if (u<0 || t<0 || u+t>1) continue;
          const w=(1-u-t)*shelf(a)+u*shelf(b)+t*shelf(c);
          low += .85*w**4;
        } else low=Math.max(minY,low-allowance);
        if (low<data[k]) data[k]=low;
      }
    }
    return data;
  }
}

export { SurveyRoad, prepareCircuit, releaseCircuit, coverGroup };
