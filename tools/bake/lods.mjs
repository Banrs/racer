// Attribute-aware edge collapses over the original vertices. No new vertex, skin or UV data in the game.
// Garland & Heckbert (1998), Hoppe (1999), meshoptimizer's indexed simplifier and seam constraints.
import { MeshoptSimplifier } from 'meshoptimizer/simplifier';
import { ZONE } from '../../src/world/carslot.js';

await MeshoptSimplifier.ready;
const OPTICS = new Set([ZONE.HEADLIGHT, ZONE.DRL, ZONE.TAILLIGHT, ZONE.DISPLAY, ZONE.SHIFTLED, ZONE.RAINLIGHT,
  ZONE.STATUSLED, ZONE.MIRRORLIGHT, ZONE.MIRROR, ZONE.REARVIEW]);
const painted = z => z === ZONE.PAINT || z === ZONE.ACCENT;

// A colour discontinuity on lacquer is more conspicuous than a fold in matte trim. Scale the squared
// normal error accordingly, retaining chart coordinates only for the surfaces that actually sample them.
function attributes({ positions, normals, uvs, zones, parts }, wheel) {
  const values = new Float32Array(zones.length * 5);
  const root = MeshoptSimplifier.generatePositionRemap(positions, 3), seams = new Uint8Array(root.length);
  for (let i = 0; i < zones.length; i++) {
    const z = zones[i], j = root[i], textured = z === ZONE.TEX || z === ZONE.TEXMETAL;
    const gain = wheel ? 1 : painted(z) ? 1.55 : z === ZONE.CARBON || textured ? 0.85 :
      z === ZONE.TRIM || z === ZONE.METAL || (z >= ZONE.MACHINED && z <= ZONE.SWITCH_RED) || z === ZONE.CAGE ? 0.36 : 1;
    for (let k = 0; k < 3; k++) values[5 * i + k] = normals[3 * i + k] * gain;
    if (uvs && (textured || z === ZONE.PAINT)) {
      values[5 * i + 3] = uvs[2 * i]; values[5 * i + 4] = uvs[2 * i + 1];
    }
    // Coincident vertices on independently driven parts must never weld. Protect chart boundaries
    // separately so we can relax them before they consume an entire distant mesh.
    if (parts && parts[i] !== parts[j]) seams[j] = 1;
    else if (seams[j] !== 1 && z !== zones[j] && (painted(z) || painted(zones[j]))) seams[j] = 2;
    else if (!seams[j] && (z !== zones[j] || uvs && Math.abs(uvs[2*i] - uvs[2*j]) + Math.abs(uvs[2*i+1] - uvs[2*j+1]) > 0.1)) seams[j] = 3;
  }
  return { values, seams: Uint8Array.from(root, i => seams[i]) };
}

// Preserve a representative of each rig part and material. The first vertex determines the face's material.
function groups({ indices, positions: p, parts, zones }) {
  const key = i => (parts?.[i] || 0) * 256 + zones[i], count = new Uint32Array(65536), largest = new Map();
  for (let t = 0; t < indices.length; t += 3) {
    const id = key(indices[t]), a = 3 * indices[t], b = 3 * indices[t + 1], c = 3 * indices[t + 2];
    const x = p[b] - p[a], y = p[b+1] - p[a+1], z = p[b+2] - p[a+2];
    const u = p[c] - p[a], v = p[c+1] - p[a+1], w = p[c+2] - p[a+2];
    const area = (y*w - z*v) ** 2 + (z*u - x*w) ** 2 + (x*v - y*u) ** 2;
    count[id]++;
    if (area > (largest.get(id)?.area ?? -1)) largest.set(id, { area, t });
  }
  return { key, count, largest };
}

// Pack cars share the player's full wheel meshes. The more distant two levels reduce both body and wheels.
function buildCarLods(mesh, wheel = false) {
  const mid = wheel ? 4700 : 34000, far = wheel ? 1775 : 9600;
  const { indices, positions, zones } = mesh;
  if (indices.length <= far * 4) return [mesh, mesh, mesh];
  const { values, seams } = attributes(mesh, wheel), { key, count, largest } = groups(mesh);
  function simplify(input, target, normal, uv, protect, traffic = false) {
    if (input.length <= target * 3) return input;
    const locks = seams.map(s => s === 1 ? 1 : s && s <= protect ? 2 : 0); // meshopt lock, protect, free
    const fixed = [], lamps = [], work = new Uint32Array(input.length);
    const recessed = !traffic && mesh.lampRims;
    if (recessed) for (const i of recessed) locks[i] = 1;
    let n = 0;
    // Component pruning can discard even a locked island. Set small lights and instruments aside
    // entirely, along with one anchor face per group. All optics stay intact in the closest level.
    for (let t = 0; t < input.length; t += 3) {
      const a = input[t], b = input[t+1], c = input[t+2], group = key(a);
      const first = largest.get(group)?.t;
      const anchor = first !== undefined && a === indices[first] && b === indices[first+1] && c === indices[first+2];
      const z = zones[a];
      if (anchor || (OPTICS.has(z) && (traffic || count[group] <= 256 || (recessed && z === ZONE.RAINLIGHT)))) {
        fixed.push(a, b, c);
        locks[a] = locks[b] = locks[c] = 1;
      } else if (recessed && (z === ZONE.HEADLIGHT || z === ZONE.TAILLIGHT)) {
        lamps.push(a, b, c);
      } else {
        work[n++] = a; work[n++] = b; work[n++] = c;
      }
    }
    const flags = ['Permissive', 'PreserveFolds'];
    // The scans contain hundreds of separate LEDs. Pruning treats each as
    // disposable. Reserve 4% of this level for their shapes, ignoring normals
    // on the tiny emitters, then give the remaining budget to the body.
    if (lamps.length) {
      const limit = Math.min(lamps.length, Math.round(target * 0.04) * 3);
      const [lights] = MeshoptSimplifier.simplifyWithAttributes(Uint32Array.from(lamps), positions, 3, values, 5,
        [0, 0, 0, 0, 0], locks, limit, 1, flags);
      fixed.push(...lights);
    }
    if (!traffic) flags.push('Prune');
    const [result] = MeshoptSimplifier.simplifyWithAttributes(work.subarray(0, n), positions, 3, values, 5,
      [normal, normal, normal, uv, uv], locks, Math.max(0, target * 3 - fixed.length), 1, flags);
    const out = new Uint32Array(result.length + fixed.length);
    out.set(result); out.set(fixed, result.length);
    return out;
  }
  const medium = simplify(indices, mid, 0.18, 0.43, 2);
  const levels = [indices, medium, simplify(medium, far, 0.24, 0.41, 1)];
  if (!wheel && indices.length > 3 * 180000) {
    levels.push(simplify(indices, Math.min(198000, Math.round(indices.length / 3 * 0.42)), 0.15, 0.4, 3, true));
  }
  return levels.map(list => list === indices ? mesh : { ...mesh, indices: list });
}

export { buildCarLods };
