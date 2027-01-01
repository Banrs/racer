// Restore part and material boundaries in the scans before simplification.
import { ZONE } from '../../src/world/carslot.js';
import { meshIslands } from './cabin.mjs';

// Work on whole patches of the imported mesh, including both sides of the car.
// Extents are in millimetres. The scan splits vertices at changes of surface normal.
function patches(body, accept, visit) {
  const { positions: p, zones } = body;
  const root = meshIslands(body), groups = new Map();
  for (let i = 0; i < zones.length; i++) {
    if (!accept(zones[i])) continue;
    const key = root(i);
    let a = groups.get(key);
    if (!a) groups.set(key, a = []);
    a.push(i);
  }
  for (const ids of groups.values()) {
    let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
    for (const i of ids) {
      const x = p[3*i] * 1000, y = p[3*i+1] * 1000, z = p[3*i+2] * 1000;
      x0 = Math.min(x0, x); x1 = Math.max(x1, x);
      y0 = Math.min(y0, y); y1 = Math.max(y1, y);
      z0 = Math.min(z0, z); z1 = Math.max(z1, z);
    }
    visit(ids, x0 * x1 <= 0 ? 0 : Math.min(Math.abs(x0), Math.abs(x1)), y0, z0, Math.max(-x0, x1), y1, z1);
  }
}

// The 20 mm discs are contrast targets for monitoring wing deflection
// (FIA 2026 Formula 1 Technical Regulations C3.18.15). They came as
// separate meshes, two a centimetre off the blade. Fit them to the surface
// along their original normals and let the hit determine the parent part.
function wingTargets({ positions: p, normals: n, indices, parts, zones }, dots) {
  const pos = i => p.subarray(i*3, i*3+3);
  const sub = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
  const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
  const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
  const faces = [], slots = [];
  for (let t = 0; t < indices.length; t += 3) {
    const v = indices[t], a = pos(v);
    if (zones[v] === ZONE.MARKER) { slots.push(t); continue; }
    if (zones[v] !== ZONE.CARBON || a[1] < 0.76 || a[2] < 1.75) continue;
    const e = sub(pos(indices[t+1]), a), f = sub(pos(indices[t+2]), a);
    faces.push({ v, a, e, f, normal: cross(e, f) });
  }
  let next = 0;
  for (const ids of dots) {
    // The original long diagonals cut through the cambered skin. Strip
    // the regular polygon along the chord so those edges run spanwise.
    const normal = n.subarray(3*ids[0], 3*ids[0]+3);
    const chord = cross(normal, [1, 0, 0]);
    ids.sort((a, b) => dot(pos(a), chord) - dot(pos(b), chord));
    for (let j = 2; j < ids.length; j++) {
      const a = ids[j-2], b = ids[j-1], c = ids[j];
      const face = cross(sub(pos(b), pos(a)), sub(pos(c), pos(a)));
      indices.set(dot(face, normal) > 0 ? [a, b, c] : [c, b, a], slots[next++]);
    }
    for (const i of ids) {
      const q = pos(i), d = n.subarray(3*i, 3*i+3);
      let dist = 0.02, hit = -1;
      for (const { v, a, e, f, normal } of faces) {
        const det = dot(normal, d);
        if (det < 1e-12) continue;
        const w = sub(q, a), t = dot(w, normal) / det;
        if (Math.abs(t) >= Math.abs(dist)) continue;
        const u = dot(cross(w, f), d), b = dot(cross(e, w), d);
        if (u < 0 || b < 0 || u + b > det) continue;
        dist = t; hit = v;
      }
      if (hit < 0) throw new Error('Missing SF-26 wing under marker');
      parts[i] = parts[hit];
      for (let k = 0; k < 3; k++) q[k] += d[k] * (0.00062 - dist);
    }
    if (ids.some(i => parts[i] !== parts[ids[0]])) throw new Error('SF-26 marker crosses a hinge');
  }
  if (next !== slots.length) throw new Error('Invalid SF-26 marker contours');
}

// The SF-26's active spans end at their moulded caps. The import sliced the
// front endplates and left the rear tips still. Keep the stays between the
// two moving elements on those elements. The stops on the main planes stay put.
function fitWings(body) {
  const { positions: p, parts, zones, normals } = body;
  const front = 3, rear = 1, edges = [], caps = [], dots = [];
  patches(body, z => z === ZONE.CARBON || z === ZONE.TEX || z === ZONE.PAINT,
    (ids, x, y, z, X, Y, Z) => {
      const zone = zones[ids[0]], part = parts[ids[0]];
      if (part === front) {
        if (x > 0) for (const i of ids) parts[i] = 0;  // endplates
        else for (const i of ids) if (Math.abs(p[i*3]) > 0.55) edges.push(i);
        return;
      }
      if (part) return;
      if (z > 1800 && y > 790 && zone === ZONE.PAINT) {
        for (const i of ids) zones[i] = ZONE.MARKER;
        dots.push(ids); return;
      }
      if (z > 2100 && Z < 2300 && y > 890 && Y < 996 && x > 526 && x < 549 && X < 553) {
        for (const i of ids) {
          parts[i] = rear;
          // Keep the tip inside the fixed shroud. Leave the hinge pin at its full width.
          if (zone === ZONE.CARBON) {
            const s = Math.sign(p[3*i]);
            p[3*i] -= s * 0.14 * Math.max(0, s*p[3*i] - 0.531);
          }
        }
      }
      if (z > -2537 && Z < -2128 && x > 420 && X < 590 && y > 218 && Y < 394) {
        const cap = x > 550 && X < 571 && ids.every(i => Math.abs(normals[3*i]) > 0.99);
        if (cap) caps.push(...ids);
        if ((zone === ZONE.TEX && y > 234) || (zone === ZONE.CARBON && X < 490 && y > 297)) {
          for (const i of ids) parts[i] = front;
        }
      }
    });
  // Match each pair of cap contours to the same seam. The inward-facing
  // caps in the source sit 20.59 mm too low. The moving ones are slightly oversized.
  for (const i of caps) {
    const a = i * 3, lift = parts[i] === front ? 0 : 0.02059;
    let near = 0.003, best = -1;
    for (const j of edges) {
      const b = j * 3;
      const d = Math.hypot(p[a] - p[b], p[a+1] + lift - p[b+1], p[a+2] - p[b+2]);
      if (d < near) { near = d; best = b; }
    }
    if (best < 0) throw new Error('Missing SF-26 flap edge');
    p.set(p.subarray(best, best+3), a);
  }
  // A running clearance on both sides of the rotating front blades.
  for (let i = 0; i < parts.length; i++) if (parts[i] === front && Math.abs(p[3*i]) > 0.5) p[3*i] -= Math.sign(p[3*i]) * 0.0006;
  wingTargets(body, dots);
}

// The 296 GT3 arrived as a single car-paint material all the way down to
// the undertray. Keep the unpainted fittings out of the body stripes.
function gtBodywork(body) {
  const duplicate = new Uint8Array(body.zones.length);
  patches(body, z => z === ZONE.PAINT || z === ZONE.TRIM, (ids, x, y, z, X, Y, Z) => {
    // The front arch liners repeat the painted lip of each fender,
    // within a single quantisation step. Keep just the painted faces.
    if (body.zones[ids[0]] === ZONE.TRIM) {
      if (x > 990 && y > 400 && Y < 650 && z > -1700 && Z < -1540) {
        for (const i of ids) duplicate[i] = 1;
      }
      return;
    }
    const diffuser = z > 900 && X < 800 && Y < 470;
    const pylons = z > 1690 && x > 370 && X < 401 && y > 605;
    const vanes = z > 1560 && x > 910 && X < 990 && Y < 700;
    const splitter = Z < -1600 && (Y < 210 || (x > 690 && Y < 490));
    const ducts = Z < -2100 && x > 530 && X < 720 && Y < 370;
    const mirrors = z > -800 && Z < -520 && x > 810 && y > 630 && Y < 840;
    if (diffuser || pylons || vanes || splitter || ducts || mirrors) for (const i of ids) body.zones[i] = ZONE.CARBON;
  });
  body.indices = body.indices.filter(i => !duplicate[i]);
  // The GT's small central rain lamp sits behind a cutout. Keep its entire lip.
  const p = body.positions;
  body.zones.forEach((zone, i) => {
    if ((zone === ZONE.PAINT || zone === ZONE.TRIM) && Math.abs(p[3*i]) < 0.08 &&
        p[3*i+1] > 0.54 && p[3*i+1] < 0.66 && p[3*i+2] > 2.05 && p[3*i+2] < 2.14) body.lampRims.push(i);
  });
}

// The 499P has painted fenders between bare wing stays and lower vanes.
// A rectangular mask through them would put bands on all three.
function prototypeBodywork(body) {
  patches(body, z => z === ZONE.PAINT, (ids, x, y, z, X, Y, Z) => {
    const wing = z > 2100 && y > 880;
    const endplates = z > 1440 && x > 875 && X < 940 && y > 640;
    const vanes = z > 1850 && x > 520 && y < 225 && Y < 630;
    const strut = z > 2110 && X < 42;
    const floor = Y < 230 && y < 125;
    const splitter = Z < -1720 && Y < 290;
    if (wing || endplates || vanes || strut || floor || splitter) for (const i of ids) body.zones[i] = ZONE.CARBON;
  });
}

// Keep the shell from growing over recessed lights when the mesh is
// simplified. One rim vertex per 25 mm cell shared with an emitter is
// enough for the projector arrays and tail strips. These pins stay at bake time.
function lampRims({ positions: p, zones }) {
  const cell = i => Math.round(p[3*i] / 0.025) + 512 * (Math.round(p[3*i+1] / 0.025) + 512 * Math.round(p[3*i+2] / 0.025));
  const lit = new Set(), pins = [];
  zones.forEach((z, i) => { if (z === ZONE.HEADLIGHT || z === ZONE.TAILLIGHT) lit.add(cell(i)); });
  const rim = new Set([ZONE.PAINT, ZONE.TRIM, ZONE.TEX, ZONE.MACHINED, ZONE.METAL]);
  zones.forEach((z, i) => { if (rim.has(z) && lit.delete(cell(i))) pins.push(i); });
  return pins;
}

export { fitWings, gtBodywork, prototypeBodywork, lampRims };
