// Clear panes stand apart from the body (carslot.js glazing, lampCovers): they are drawn after it, over what is behind them.
import { ZONE } from '../carslot.js';

// Moves a body's panes, the triangles of ZONE.GLASS and ZONE.LENS, into meshes of their own.
function partPanes(body) {
  const { zones, indices } = body, piles = [[], [], []];
  for (let t = 0; t < indices.length; t += 3) {
    const zone = zones[indices[t]];
    piles[zone === ZONE.GLASS ? 1 : zone === ZONE.LENS ? 2 : 0].push(indices[t], indices[t + 1], indices[t + 2]);
  }
  return { body: { ...body, indices: Uint32Array.from(piles[0]) }, glazing: subMesh(body, piles[1]), lampCovers: subMesh(body, piles[2]) };
}
function subMesh(mesh, list) {
  const ids = [...new Set(list)], at = new Map(ids.map((id, i) => [id, i]));
  const pick = (a, w) => { const out = new a.constructor(ids.length * w); ids.forEach((id, i) => { for (let k = 0; k < w; k++) out[i * w + k] = a[id * w + k]; }); return out; };
  return { positions: pick(mesh.positions, 3), normals: pick(mesh.normals, 3), zones: pick(mesh.zones, 1), ao: pick(mesh.ao, 1), parts: pick(mesh.parts, 1), indices: Uint32Array.from(list, (id) => at.get(id)) };
}

export { partPanes };
