import { saturate } from '../../core/math.js';

// Building sites: level platforms cut into the terrain for the paddock and the main grandstand, plus keep-out discs
// where trees must not grow. The current circuit's sites are installed with setSites() before the world is built.
// Platform: centre (x, z), half extents (hx, hz) along its own axes, height y, blend width in metres; optional
// rotation (cos, sin: the box's x axis in world x/z) and grade gy (height change per metre along its z axis).
const SITES = [];             // mutated in place: the bundle has no live bindings

const keepOut = [];
// sites: the circuit's resolved platform list (see resolveSites in terraingen.js). Clears the keep-out discs.
function setSites(sites) { SITES.length = 0; SITES.push(...sites); keepOut.length = 0; }
function addKeepOut(x, z, r) { keepOut.push(x, z, r); }

// Point in a site's own frame: [along x, along z].
function siteLocal(s, x, z) {
  const dx = x - s.x, dz = z - s.z;
  if (s.cos === undefined) return [dx, dz];
  return [dx * s.cos + dz * s.sin, -dx * s.sin + dz * s.cos];
}

// Signed distance to a polygon site's outline (negative inside). poly: [[x, z], ...].
function polyDistance(poly, x, z) {
  let d = Infinity, inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [ax, az] = poly[i], [bx, bz] = poly[j];
    const ex = bx - ax, ez = bz - az, wx = x - ax, wz = z - az;
    const t = saturate((wx * ex + wz * ez) / (ex * ex + ez * ez || 1));
    d = Math.min(d, Math.hypot(wx - ex * t, wz - ez * t));
    if ((az > z) !== (bz > z) && x < ax + (z - az) / (bz - az) * ex) inside = !inside;
  }
  return inside ? -d : d;
}

// True where trees must not be planted.
function blocked(x, z, margin = 6) {
  for (const s of SITES) {
    if (s.poly) {
      if (x < s.box[0] - margin || x > s.box[2] + margin || z < s.box[1] - margin || z > s.box[3] + margin) continue;
      if (polyDistance(s.poly, x, z) < margin) return true;
      continue;
    }
    const q = siteLocal(s, x, z); if (Math.abs(q[0]) < s.hx + margin && Math.abs(q[1]) < s.hz + margin) return true;
  }
  for (let i = 0; i < keepOut.length; i += 3) {
    const dx = x - keepOut[i], dz = z - keepOut[i + 1], r = keepOut[i + 2];
    if (dx * dx + dz * dz < r * r) return true;
  }
  return false;
}

export { SITES, setSites, addKeepOut, blocked };
