// The coarser levels of a car's meshes: index lists over the full mesh's own vertices, made by collapsing edges.
import { ZONE } from '../../src/world/carslot.js';

// Batch short, connected edge collapses. Keeping an existing endpoint preserves its exact attributes.
// Open edges include UV seams, split normals and material boundaries in indexed meshes. Only relax
// open-edge locking when the interior alone cannot meet the budget. Returns the indices left and where each vertex went (-1: it stayed).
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
  if (remaining === indices.length / 3) return { indices, moved };

  const out = new Uint32Array(remaining * 3);
  let j = 0;
  for (let t = 0; t < indices.length; t += 3) {
    let a = indices[t], b = indices[t + 1], c = indices[t + 2];
    if (moved[a] >= 0) a = moved[a];
    if (moved[b] >= 0) b = moved[b];
    if (moved[c] >= 0) c = moved[c];
    if (a !== b && b !== c && a !== c) { out[j++] = a; out[j++] = b; out[j++] = c; }
  }
  return { indices: out.subarray(0, j), moved };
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
    const next = collapseCarEdges(mesh, indices, target, relaxed, fixed).indices;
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

// The same levels made by meshoptimizer, which weighs how far each collapse moves the surface and its normals: the paint of a finished model
// stays closed over what lies under it.
async function simplifiedLods(mesh, mid = 45000, far = 12000) {
  const { MeshoptSimplifier } = await import('meshoptimizer');       // (nothing but a bake needs it)
  await MeshoptSimplifier.ready;
  const down = (target) => ({ ...mesh, indices: MeshoptSimplifier.simplifyWithAttributes(mesh.indices, mesh.positions, 3, mesh.normals, 3, [.05, .05, .05], null, target * 3, 1, ['Prune'])[0] });
  return [mesh, down(mid), down(far)];
}

// The level a dense body is drawn at in the pack (render/carlod.js PACK_LOD). Unlike the medium and distant ones it never
// unlocks boundaries, drops faces to hit a budget, or simplifies lamps. `to`: the vertex each vertex has slid onto.
function packLevel(mesh) {
  const fixed = Uint8Array.from(mesh.zones, z => fixtureZone(z) ? 1 : 0), to = Uint32Array.from(mesh.zones, (_, i) => i);
  let indices = mesh.indices;
  for (let i = 0; i < 2; ++i) {
    const next = collapseCarEdges(mesh, indices, 0, false, fixed, true);
    if (next.indices.length > indices.length * 0.96) break;
    indices = next.indices;
    to.forEach((v, k) => { if (next.moved[v] >= 0) to[k] = next.moved[v]; });
  }
  return { indices, to };
}

export { simplifyCarMesh, buildCarLods, simplifiedLods, packLevel };
