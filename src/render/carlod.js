// Pure CPU LOD selection, cross-fade state, decimation and tyre cylinder measurement for CarModel meshes.
import { ZONE } from '../world/carslot.js';

// Coarsest LOD whose threshold the projected radius (px) has fallen below, with hysteresis against boundary toggling.
function selectLod(px, thresholds, prev, hysteresis = 1.12) {
  let l = 0;
  while (l < thresholds.length) {
    const t = thresholds[l] * (prev > l ? hysteresis : 1);
    if (px >= t) break;
    l++;
  }
  return l;
}

// Per-object time-based dithered cross-fade state (paired with static bayer4 lodFadeKeep in common.js).
class LodFades {
  constructor(n, initial, duration = 0.3) {
    this.cur = new Uint8Array(n).fill(initial);
    this.prev = new Uint8Array(n).fill(initial);
    this.t = new Float32Array(n).fill(duration);
    this.duration = duration;
  }
  reset(i, lod) { this.cur[i] = this.prev[i] = lod; this.t[i] = this.duration; }
  update(i, target, dt) {
    const D = this.duration;
    if (target !== this.cur[i]) {
      if (this.t[i] >= D) { this.prev[i] = this.cur[i]; this.cur[i] = target; this.t[i] = 0; }
      else if (target === this.prev[i]) { this.prev[i] = this.cur[i]; this.cur[i] = target; this.t[i] = D - this.t[i]; }
    }
    if (this.t[i] < D) this.t[i] = Math.min(D, this.t[i] + dt);
  }
  fading(i) { return this.t[i] < this.duration && this.prev[i] !== this.cur[i]; }
  share(i) { const x = Math.min(1, this.t[i] / this.duration); return x * x * (3 - 2 * x); }
}

// Projected radius (px at the output resolution) below which the medium (45k triangles) and the far (12k) mesh are
// used: chosen by screen-space error. Measured at 1080p by rendering one car at each LOD from 10 to
// 80 m: the medium mesh still differed from the full one in ~1350 pixels at 133 px (25 m) and
// ~570 at 95 px; the far mesh, a coarse decimation whose holes and slivers sparkle, from the medium in ~900 at
// 74 px and still ~280 at 30 px (110 m), so it waits until a car is a few dozen pixels long. Switching
// earlier changes thousands of pixels at once. Each switch is a 0.3 s cross-fade (cars.js).
const CAR_LOD_PX = [120, 16];
// The near range covers chase, onboard and nearby opponents at any resolution. Hysteresis (selectLod, 12 %) keeps a
// car on a boundary from switching back and forth.
function carLod(distance, radiusPx, previous = 2) {
  if (distance <= (previous === 0 ? 18 : 16)) return 0;
  return selectLod(radiusPx, CAR_LOD_PX, previous);
}

// Batch short, connected edge collapses. Keeping an existing endpoint preserves its exact attributes.
// Open edges include UV seams, split normals and material boundaries in indexed meshes. Only relax
// open-edge locking when the interior alone cannot meet the budget.
function collapseCarEdges(mesh, indices, target, allowBoundary, fixed, detail = false) {
  const { positions: p, normals: n, zones, parts, uvs } = mesh;
  const size = zones.length;
  const head = new Int32Array(size).fill(-1), next = new Int32Array(indices.length);
  for (let j = 0; j < indices.length; j++) {
    const v = indices[j];
    next[j] = head[v]; head[v] = j;
  }

  const stamp = new Int32Array(size), edgeCount = new Uint8Array(size), balance = new Int16Array(size);
  const choices = new Int32Array(size), bucketNext = new Int32Array(size);
  // Costs in half-millimetre steps up to 4 m: the far mesh collapses edges well over 62 mm, shortest first too.
  const buckets = new Int32Array(8192).fill(-1), neighbors = [];
  for (let a = 0; a < size; a++) {
    if (head[a] < 0 || fixed[a]) continue;
    const mark = a + 1;
    let neighborCount = 0;
    for (let j = head[a]; j >= 0; j = next[j]) {
      const corner = j % 3;
      const u = indices[corner === 2 ? j - 2 : j + 1], v = indices[corner === 0 ? j + 2 : j - 1];
      if (stamp[u] !== mark) {
        stamp[u] = mark; edgeCount[u] = 0; balance[u] = 0; neighbors[neighborCount++] = u;
      }
      if (stamp[v] !== mark) {
        stamp[v] = mark; edgeCount[v] = 0; balance[v] = 0; neighbors[neighborCount++] = v;
      }
      edgeCount[u]++; balance[u]++;
      edgeCount[v]++; balance[v]--;
    }

    let boundary = false, irregular = false;
    for (let j = 0; j < neighborCount; j++) {
      const b = neighbors[j];
      if (edgeCount[b] === 1) boundary = true;
      else if (edgeCount[b] !== 2 || balance[b]) irregular = true;
    }
    if (irregular || (boundary && (!allowBoundary || neighborCount < 3))) continue;

    let best = -1, cost = Infinity;
    const textureCoords = uvs && usesCarUV(zones[a]);
    for (let j = 0; j < neighborCount; j++) {
      const b = neighbors[j];
      if (a === b || zones[a] !== zones[b] || (parts && parts[a] !== parts[b])) continue;
      if (boundary && edgeCount[b] !== 1) continue;
      const i = a * 3, k = b * 3;
      const dx = p[i] - p[k], dy = p[i + 1] - p[k + 1], dz = p[i + 2] - p[k + 2];
      const facing = n[i] * n[k] + n[i + 1] * n[k + 1] + n[i + 2] * n[k + 2];
      if (facing < (detail ? 0.95 : 0.2)) continue;
      if (detail) {
        // Preserve both tangent planes at the ends of the edge. Limit the
        // step in the plane as well (a long edge might cross a narrow rib).
        const planeA = dx * n[i] + dy * n[i + 1] + dz * n[i + 2];
        const planeB = dx * n[k] + dy * n[k + 1] + dz * n[k + 2];
        if (Math.max(Math.abs(planeA), Math.abs(planeB)) > 0.0008) continue;
      }
      let err = (dx * dx + dy * dy + dz * dz) * (1 + 8 * (1 - Math.min(1, facing)));
      if (textureCoords) {
        const du = uvs[a * 2] - uvs[b * 2], dv = uvs[a * 2 + 1] - uvs[b * 2 + 1];
        err += 0.25 * (du * du + dv * dv);
      }
      if (detail && err > 0.025 * 0.025) continue;
      if (err < cost) { cost = err; best = b; }
    }
    if (best < 0) continue;
    const bin = Math.min(buckets.length - 1, Math.floor(Math.sqrt(cost) * 2048));
    choices[a] = best; bucketNext[a] = buckets[bin]; buckets[bin] = a;
  }

  const moved = new Int32Array(size).fill(-1), locked = new Uint8Array(size);
  let remaining = indices.length / 3;
  for (const first of buckets) {
    if (remaining <= target) break;
    for (let a = first; a >= 0 && remaining > target; a = bucketNext[a]) {
      const b = choices[a];
      if (locked[a] || locked[b]) continue;
      const textureCoords = uvs && usesCarUV(zones[a]);
      let removed = 0, valid = true;
      for (let j = head[a]; j >= 0; j = next[j]) {
        const corner = j % 3;
        let u = indices[corner === 2 ? j - 2 : j + 1], v = indices[corner === 0 ? j + 2 : j - 1];
        if (moved[u] >= 0) u = moved[u];
        if (moved[v] >= 0) v = moved[v];
        if (u === v) continue;             // already removed by this batch
        if (detail && !withinFacePlane(p, a, b, u, v)) { valid = false; break; }
        if (u === b || v === b) { removed++; continue; }
        if (!keepsCarFace(p, 3, a, b, u, v) || (textureCoords && !keepsCarFace(uvs, 2, a, b, u, v))) {
          valid = false;
          break;
        }
      }
      if (!valid || !removed) continue;
      moved[a] = b; locked[a] = 1; locked[b] = 1;
      remaining -= removed;
    }
  }
  if (remaining === indices.length / 3) return indices;

  const out = new Uint32Array(remaining * 3);
  let j = 0;
  for (let t = 0; t < indices.length; t += 3) {
    let a = indices[t], b = indices[t + 1], c = indices[t + 2];
    if (moved[a] >= 0) a = moved[a];
    if (moved[b] >= 0) b = moved[b];
    if (moved[c] >= 0) c = moved[c];
    if (a !== b && b !== c && a !== c) { out[j++] = a; out[j++] = b; out[j++] = c; }
  }
  return out.subarray(0, j);
}

// Keep the displacement from every incident face plane under 0.8 mm.
// Use the (possibly already updated) positions of the other corners.
function withinFacePlane(p, a, b, u, v) {
  a *= 3; b *= 3; u *= 3; v *= 3;
  const ax = p[a], ay = p[a + 1], az = p[a + 2];
  const ux = p[u] - ax, uy = p[u + 1] - ay, uz = p[u + 2] - az;
  const vx = p[v] - ax, vy = p[v + 1] - ay, vz = p[v + 2] - az;
  const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
  const d = x * (p[b] - ax) + y * (p[b + 1] - ay) + z * (p[b + 2] - az);
  return d * d <= (0.0008 * 0.0008) * (x*x + y*y + z*z);
}

// The opposite edge is fixed. Compare the old and new cross products to reject flips and thin slivers.
function keepsCarFace(data, stride, a, b, u, v) {
  a *= stride; b *= stride; u *= stride; v *= stride;
  const ex = data[v] - data[u], ey = data[v + 1] - data[u + 1];
  const ax = data[a] - data[u], ay = data[a + 1] - data[u + 1];
  const bx = data[b] - data[u], by = data[b + 1] - data[u + 1];
  const nz = ex * ay - ey * ax, mz = ex * by - ey * bx;
  let dot = nz * mz, area = nz * nz;
  if (stride === 3) {
    const ez = data[v + 2] - data[u + 2], az = data[a + 2] - data[u + 2], bz = data[b + 2] - data[u + 2];
    const nx = ey * az - ez * ay, ny = ez * ax - ex * az;
    dot += nx * (ey * bz - ez * by) + ny * (ez * bx - ex * bz);
    area += nx * nx + ny * ny;
  }
  return dot >= area * 0.08;
}

function carFaceAreas(mesh, indices) {
  const p = mesh.positions, area = new Float32Array(indices.length / 3), keep = new Map();
  const counts = new Uint32Array(65536);
  for (let i = 0; i < area.length; i++) {
    const v = indices[i * 3], a = v * 3, b = indices[i * 3 + 1] * 3, c = indices[i * 3 + 2] * 3;
    const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
    const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
    area[i] = (uy * vz - uz * vy) ** 2 + (uz * vx - ux * vz) ** 2 + (ux * vy - uy * vx) ** 2;
    const key = (mesh.parts?.[v] || 0) * 256 + mesh.zones[v], prev = keep.get(key);
    counts[key]++;
    if (prev === undefined || area[i] > area[prev]) keep.set(key, i);
  }
  return { area, keep, counts };
}

const usesCarUV = (z) => z === ZONE.PAINT || z === ZONE.TEX || z === ZONE.TEXMETAL;
const fixtureZone = (zone) => zone === ZONE.HEADLIGHT || zone === ZONE.DRL || zone === ZONE.TAILLIGHT ||
  zone === ZONE.DISPLAY || zone === ZONE.SHIFTLED || zone === ZONE.RAINLIGHT ||
  zone === ZONE.STATUSLED || zone === ZONE.MIRRORLIGHT;
// a lamp or instrument vertex of a small part/material group (counts from carFaceAreas): kept through simplification
const smallFixture = (mesh, counts, v) => { const z = mesh.zones[v]; return fixtureZone(z) && counts[(mesh.parts?.[v] || 0) * 256 + z] <= 256; };

// A budget fallback for disconnected faces or dense seams. Give each part/material a representative
// triangle, then prioritise lamp, instrument and large surface triangles.
function capCarTriangles(mesh, indices, target) {
  const { area, keep, counts } = carFaceAreas(mesh, indices);
  const order = new Uint32Array(area.length);
  for (let i = 0; i < area.length; i++) {
    if (smallFixture(mesh, counts, indices[i * 3])) area[i] += 1;
    order[i] = i;
  }
  for (const i of keep.values()) area[i] = Infinity;
  order.sort((a, b) => area[b] - area[a] || a - b);
  const out = new Uint32Array(target * 3);
  const selected = order.subarray(0, target).sort();
  for (let i = 0; i < target; i++) {
    const t = selected[i] * 3;
    out[i * 3] = indices[t]; out[i * 3 + 1] = indices[t + 1]; out[i * 3 + 2] = indices[t + 2];
  }
  return out;
}

function simplifyCarMesh(mesh, target) {
  if (mesh.indices.length <= target * 3) return mesh;
  let indices = mesh.indices;
  const { keep, counts } = carFaceAreas(mesh, indices);
  const fixed = Uint8Array.from(mesh.zones, (z, i) => smallFixture(mesh, counts, i) ? 1 : 0);
  for (const t of keep.values()) {
    for (let j = t * 3; j < t * 3 + 3; j++) fixed[indices[j]] = 1;
  }
  let relaxed = false;
  for (let pass = 0; pass < 12 && indices.length > target * 3; pass++) {
    const next = collapseCarEdges(mesh, indices, target, relaxed, fixed);
    if (next.length > indices.length * (relaxed ? 0.95 : 0.82)) {
      if (relaxed) { indices = next; break; }
      relaxed = true;
    }
    indices = next;
  }
  if (indices.length > target * 3) indices = capCarTriangles(mesh, indices, target);
  return { ...mesh, indices };
}

function buildCarLods(mesh, mid = 45000, far = 12000) {
  const medium = simplifyCarMesh(mesh, mid);
  // Avoid reducing already light legacy meshes.
  return [mesh, medium, mesh.indices.length <= far * 3 * 1.33 ? mesh : simplifyCarMesh(medium, far)];
}

// A fourth index list for dense CAD bodies in the pack. Unlike the medium
// and distant levels this never unlocks boundaries, drops faces to hit a
// budget, or simplifies lamps. Keep the hero mesh for a close inspection.
const PACK_LOD = 3, LOD_COUNT = 4;
function carLevel(distance, depth, radius, focalPx, prev, hasPack) {
  const base = carLod(distance, depth > 0 ? focalPx * radius / depth : 0, prev === PACK_LOD ? 0 : prev);
  if (base || !hasPack) return base;
  // Use the near edge of the bounding sphere. Even two successive 0.8 mm
  // plane offsets project to less than half a pixel at the transition.
  const nearest = Math.max(0, depth - radius);
  const pxPerM = prev === PACK_LOD ? 280 : 225;
  return distance > (prev === PACK_LOD ? 7.7 : 9) && nearest * pxPerM > focalPx ? PACK_LOD : 0;
}
function packMesh(mesh) {
  const fixed = Uint8Array.from(mesh.zones, z => fixtureZone(z) ? 1 : 0);
  let indices = mesh.indices;
  for (let i = 0; i < 2; ++i) {
    const next = collapseCarEdges(mesh, indices, 0, false, fixed, true);
    if (next.length > indices.length * 0.96) break;
    indices = next;
  }
  return indices === mesh.indices ? mesh : { ...mesh, indices: indices.slice() };
}

// The LODs Cars draws for a model (render/cars.js init): its body's, whose medium LOD is also the car's reflection BLAS
// (at most rtscene.js CAR_BLAS_LIMIT triangles, which packCarBlas checks), and its wheels'. Pure CPU: the car worker
// builds the RB17's (world/cars/rb17worker.js).
function buildModelLods(m) {
  return {
    body: buildCarLods(m.body, 45000),
    pack: m.body.indices.length > 1500000 ? packMesh(m.body) : null,
    front: buildCarLods(m.wheel, 6500, 2400),
    rear: m.wheelRear ? buildCarLods(m.wheelRear, 6500, 2400) : null,
  };
}

function wheelCylinder(mesh, fallbackRadius) {
  const p = mesh.positions;
  let radius2 = 0, halfWidth = 0;
  for (let i = 0; i < mesh.zones.length; i++) {
    if (mesh.zones[i] !== ZONE.TYRE) continue;
    const j = i * 3;
    const x = p[j], y = p[j + 1], z = p[j + 2];
    radius2 = Math.max(radius2, y * y + z * z);
    halfWidth = Math.max(halfWidth, Math.abs(x));
  }
  return [Math.sqrt(radius2) || fallbackRadius || 0.35, halfWidth || 0.16];
}

export { LOD_COUNT, PACK_LOD, carLevel, LodFades, carLod, simplifyCarMesh, buildCarLods, buildModelLods, wheelCylinder };
