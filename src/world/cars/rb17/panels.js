// Trimmed bicubic panels: the paint skins of the RB17. A panel is one stiff control net plus the loops that cut it; every
// cut edge is rolled over and returned, so a shut line is a real gap between two formed edges.
import { NurbsSurface, clamp, vAdd, vCross, vDot, vLen, vNorm, vScale, vSub } from './cad.js';

// The fit stores first differences along each row in units of 1e-5 m. In the frozen asset (rb17_panels.bin, the nets
// one after another, deflated), each difference is predicted by the same column of the preceding row; the residuals
// are zigzagged signed integers encoded as unsigned LEB128. A net names its bytes there as packed: [start, length].
function decodeNet({ nu, nv, ku, kv, packed: [start, length], offset: translation = [0, 0, 0] }, netBytes) {
  const bytes = netBytes.subarray(start, start + length), stride = 3 * nv, c = new Int32Array(nu * stride);
  if (bytes.length !== length) throw new Error('RB17 control net outside the panel asset');
  let offset = 0;
  for (let i = 0; i < c.length; i++) {
    let value = 0, shift = 0, byte;
    do {
      if (offset === bytes.length || shift > 28) throw new Error('Invalid RB17 control net');
      byte = bytes[offset++];
      value |= (byte & 127) << shift;
      shift += 7;
    } while (byte & 128);
    c[i] = ((value >>> 1) ^ -(value & 1)) + (i >= stride ? c[i - stride] : 0);
  }
  if (offset !== bytes.length) throw new Error('Unexpected bytes after RB17 control net');
  const grid = [];
  let k = 0;
  for (let i = 0; i < nu; i++) {
    const row = [];
    // Apply a shared net's translation in the original integer units before scaling.
    let [s, w, h] = translation;
    for (let j = 0; j < nv; j++, k += 3) {
      s += c[k]; w += c[k + 1]; h += c[k + 2];
      row.push([s * 1e-5, w * 1e-5, h * 1e-5]);
    }
    grid.push(row);
  }
  return new NurbsSurface(grid, 3, 3, ku, kv);
}

// Parameter lines close enough together that the flat facets stay within `tol` of the surface.
function adaptiveLines(surface, axis, { tol = 1e-4, min = 0.005, max = 0.026, probes = 24 } = {}) {
  const [u0, u1, v0, v1] = surface.domain;
  const a0 = axis ? v0 : u0, a1 = axis ? v1 : u1, b0 = axis ? u0 : v0, b1 = axis ? u1 : v1;
  const steps = 240, want = [];
  for (let i = 0; i < steps; i++) {
    const at = a0 + (a1 - a0) * (i + 0.5) / steps, e = (a1 - a0) / steps * 0.5, need = [];
    for (let j = 0; j < probes; j++) {
      const b = b0 + (b1 - b0) * (j + 0.5) / probes;
      const p = axis ? surface.frame(b, at - e) : surface.frame(at - e, b);
      const q = axis ? surface.frame(b, at + e) : surface.frame(at + e, b);
      const len = vLen(vSub(q.p, p.p)), turn = Math.acos(clamp(vDot(p.n, q.n), -1, 1));
      const step = clamp(Math.sqrt(8 * tol * len / Math.max(turn, 1e-6)), min, max);
      need.push(len / step); // facets needed over this slice
    }
    need.sort((x, y) => y - x);
    want.push(need[Math.floor(probes * 0.1)]);
  }
  // A short run of tight curvature should not jump to coarse facets at once.
  for (let pass = 0; pass < 3; pass++) {
    for (let i = 1; i < steps; i++) want[i] = Math.max(want[i], want[i - 1] * 0.93);
    for (let i = steps - 2; i >= 0; i--) want[i] = Math.max(want[i], want[i + 1] * 0.93);
  }
  const total = want.reduce((x, y) => x + y, 0), n = Math.max(2, Math.ceil(total)), lines = [a0];
  let acc = 0, target = total / n;
  for (let i = 0; i < steps; i++) {
    while (acc + want[i] >= target - 1e-9 && lines.length < n) {
      lines.push(a0 + (a1 - a0) * (i + (target - acc) / want[i]) / steps);
      target += total / n;
    }
    acc += want[i];
  }
  lines.push(a1);
  return lines;
}

// Cuts a region (outlines anticlockwise, holes clockwise, so the paint is always on the left) along one parameter line
// into the part below and the part above. Points are [u, v, tag]; the tag is the edge style of the segment that follows.
// No outline vertex may lie on the line (see offLines).
function splitRegion(loops, axis, value) {
  const below = [], above = [], cuts = [], open = [];
  for (const loop of loops) {
    const n = loop.length, side = loop.map(p => p[axis] > value);
    const first = side.findIndex((up, i) => up !== side[(i + n - 1) % n]);
    if (first < 0) { (side[0] ? above : below).push(loop); continue; }
    let chain = null, start = null;
    for (let k = 0; k <= n; k++) {
      const i = (first + k) % n, h = (i + n - 1) % n;
      if (side[i] !== side[h]) {
        const a = loop[h], b = loop[i], t = (value - a[axis]) / (b[axis] - a[axis]), p = [0, 0, a[2]];
        p[axis] = value; p[1 - axis] = a[1 - axis] + (b[1 - axis] - a[1 - axis]) * t;
        const cut = { p, at: p[1 - axis], into: null, from: null, pair: null };
        cuts.push(cut);
        if (chain) { chain.end = cut; cut.from = chain; open.push(chain); } else start = cut;
        if (k < n) { chain = { pts: [p], up: side[i], end: null, used: false }; cut.into = chain; } else { chain = null; cuts.pop(); start.from = open[open.length - 1]; start.from.end = start; }
      }
      if (k < n) chain.pts.push(loop[i]);
    }
  }
  cuts.sort((a, b) => a.at - b.at);
  for (let i = 0; i + 1 < cuts.length; i += 2) { cuts[i].pair = cuts[i + 1]; cuts[i + 1].pair = cuts[i]; }
  for (const seed of open) {
    if (seed.used) continue;
    const out = [];
    let c = seed;
    while (c && !c.used) {
      c.used = true;
      out.push(...c.pts, [c.end.p[0], c.end.p[1], -1]);
      c = c.end.pair?.into;
    }
    if (out.length > 2) (seed.up ? above : below).push(out);
  }
  return [below, above];
}

// Moves outline vertices off the facet lines by a hair, so every cut is a clean crossing.
function offLines(loop, us, vs) {
  const near = (lines, x) => {
    let a = 0, b = lines.length - 1;
    while (b - a > 1) { const m = (a + b) >> 1; if (lines[m] <= x) a = m; else b = m; }
    return Math.abs(lines[a] - x) < 1e-9 ? x + 2e-9 : Math.abs(lines[b] - x) < 1e-9 ? x - 2e-9 : x;
  };
  return loop.map(p => [near(us, p[0]), near(vs, p[1]), p[2]]);
}

const area2 = (a, b, c) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);

// Ear clipping for the few-sided facets along a cut; pinched and touching outlines are allowed.
function ears(poly, emit) {
  const p = poly.slice();
  for (let i = 0; i < p.length && p.length > 3;) { // spikes left by two pieces joined along a cell side
    const a = p[(i + p.length - 1) % p.length], b = p[i], c = p[(i + 1) % p.length];
    if ((a[0] === c[0] && a[1] === c[1]) || (a[0] === b[0] && a[1] === b[1])) { p.splice(i, 1); i = Math.max(0, i - 2); } else i++;
  }
  let guard = p.length * p.length + 8, i = 0;
  while (p.length > 3 && guard-- > 0) {
    const n = p.length, ia = (i + n - 1) % n, ic = (i + 1) % n, a = p[ia], b = p[i % n], c = p[ic % n];
    const ar = area2(a, b, c);
    let ok = ar > 1e-16;
    if (ok) for (let k = 0; k < n && ok; k++) {
      const q = p[k];
      if (q === a || q === b || q === c) continue;
      if ((q[0] === a[0] && q[1] === a[1]) || (q[0] === b[0] && q[1] === b[1]) || (q[0] === c[0] && q[1] === c[1])) continue;
      if (area2(a, b, q) >= 0 && area2(b, c, q) >= 0 && area2(c, a, q) >= 0) ok = false;
    }
    if (ok) { emit(a, b, c); p.splice(i % n, 1); i = (i + p.length - 1) % p.length; } else if (Math.abs(ar) <= 1e-16 && guard < n * 4) { p.splice(i % n, 1); } else i = (i + 1) % n;
  }
  if (p.length === 3 && area2(p[0], p[1], p[2]) > 1e-16) emit(p[0], p[1], p[2]);
}

const signedArea = (loop) => {
  let a = 0;
  for (let i = 0; i < loop.length; i++) { const p = loop[i], q = loop[(i + 1) % loop.length]; a += p[0] * q[1] - p[1] * q[0]; }
  return a / 2;
};

// Reversed loop; the style of each segment stays with the segment.
const retag = (loop) => loop.map((p, i) => [p[0], p[1], loop[(i + loop.length - 1) % loop.length][2]]).reverse();

// One outline with its holes joined to it by zero-width cuts.
function keyhole(outer, holes) {
  let poly = outer.slice();
  const sorted = holes.map(h => ({ h, i: h.reduce((m, p, k) => (p[0] < h[m][0] ? k : m), 0) })).sort((a, b) => a.h[a.i][0] - b.h[b.i][0]);
  for (const { h, i } of sorted) {
    const p = h[i];
    let best = -1;
    const crosses = (q) => {
      for (let k = 0; k < poly.length; k++) {
        const a = poly[k], b = poly[(k + 1) % poly.length];
        if (a === q || b === q) continue;
        if (area2(p, q, a) * area2(p, q, b) < 0 && area2(a, b, p) * area2(a, b, q) < 0) return true;
      }
      return false;
    };
    const order = poly.map((q, k) => [((q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2), k]).sort((a, b) => a[0] - b[0]);
    for (const [, k] of order) { if (!crosses(poly[k])) { best = k; break; } }
    if (best < 0) best = order[0][1];
    const ring = [...h.slice(i), ...h.slice(0, i)];
    poly = [...poly.slice(0, best + 1), ...ring, ring[0], ...poly.slice(best)];
  }
  return poly;
}

// Facets of one trimmed face. Returns its edge chains, each vertex carrying its surface frame and edge style.
function emitFace(mesh, surface, us, vs, face, { zone, aoAt = null, flip = false }) {
  const ccw = (l) => (signedArea(l) > 0 ? l : retag(l)), cw = (l) => (signedArea(l) < 0 ? l : retag(l));
  let column = [ccw(offLines(face.outer, us, vs)), ...face.holes.map(h => cw(offLines(h, us, vs)))];
  const verts = new Map(), info = [], edges = new Map();
  const vertex = (p) => {
    const key = `${Math.round(p[0] * 1e9)},${Math.round(p[1] * 1e9)}`;
    let id = verts.get(key);
    if (id === undefined) {
      const f = surface.frame(p[0], p[1]), n = flip ? vScale(f.n, -1) : f.n;
      id = mesh.v(f.p, n, zone, aoAt ? aoAt(f.p) : 1, p[0], p[1]);
      verts.set(key, id);
      info[id] = { p: f.p, n, tag: p[2] };
    } else if (p[2] >= 0) info[id].tag = p[2];
    return id;
  };
  const tri = (a, b, c) => {
    const ia = vertex(a), ib = vertex(b), ic = vertex(c);
    if (ia === ib || ib === ic || ic === ia) return;
    if (flip) mesh.tri(ia, ic, ib); else mesh.tri(ia, ib, ic);
    for (const [x, y] of [[ia, ib], [ib, ic], [ic, ia]]) {
      const back = `${y}_${x}`;
      if (edges.has(back)) edges.delete(back); else edges.set(`${x}_${y}`, [x, y]);
    }
  };
  for (let i = 0; i + 1 < us.length && column.length; i++) {
    let strip = column;
    if (i + 2 < us.length) [strip, column] = splitRegion(column, 0, us[i + 1]);
    for (let j = 0; j + 1 < vs.length && strip.length; j++) {
      let cell = strip;
      if (j + 2 < vs.length) [cell, strip] = splitRegion(strip, 1, vs[j + 1]);
      if (!cell.length) continue;
      const box = (us[i + 1] - us[i]) * (vs[j + 1] - vs[j]);
      if (cell.length === 1 && signedArea(cell[0]) > box * (1 - 1e-9) && cell[0].every(p => (p[0] === us[i] || p[0] === us[i + 1]) && (p[1] === vs[j] || p[1] === vs[j + 1]))) {
        const a = [us[i], vs[j], -1], b = [us[i + 1], vs[j], -1], c = [us[i + 1], vs[j + 1], -1], d = [us[i], vs[j + 1], -1];
        const fa = info[vertex(a)], fb = info[vertex(b)], fc = info[vertex(c)], fd = info[vertex(d)];
        if (vLen(vSub(fa.p, fc.p)) <= vLen(vSub(fb.p, fd.p))) { tri(a, b, c); tri(a, c, d); } else { tri(a, b, d); tri(b, c, d); }
        continue;
      }
      const outer = cell.filter(l => signedArea(l) > 0), holes = cell.filter(l => signedArea(l) <= 0);
      if (holes.length && outer.length === 1) ears(keyhole(outer[0], holes), tri);
      else for (const l of outer) ears(l, tri);
    }
  }
  const next = new Map([...edges.values()].map(([a, b]) => [a, b])), chains = [];
  while (next.size) {
    const start = next.keys().next().value, chain = [];
    let at = start;
    while (next.has(at)) { chain.push(at); const to = next.get(at); next.delete(at); at = to; }
    if (chain.length > 2) chains.push({ closed: at === start, pts: chain.map(id => ({ id, ...info[id] })) });
  }
  return chains;
}

// How much of its edge radius each vertex keeps: styles with `fade` die away over that length at both ends of
// their run, or with `fadeJoint` only where the skin runs on into a joint.
function fadeOut(pts, closed, edge) {
  const n = pts.length, keep = new Array(n).fill(1);
  for (const dir of [1, -1]) {
    let run = Infinity;
    for (let k = 0; k < (closed ? 2 * n : n); k++) {
      const i = dir > 0 ? k % n : (2 * n - 1 - k) % n, prev = dir > 0 ? (i + n - 1) % n : (i + 1) % n;
      const st = edge(i) ?? edge(prev);
      if (!st?.fade) { run = Infinity; continue; }
      // a run starts where the style is on one side of the vertex only
      const a = edge(i), b = edge((i + n - 1) % n), other = a === st ? b : a;
      if (a !== b && !(st.fadeJoint && other)) run = 0; else if (run < Infinity) run += vLen(vSub(pts[i].p, pts[prev].p));
      if (run < st.fade) { const x = run / st.fade; keep[i] = Math.min(keep[i], 0.08 + 0.92 * x * x * (3 - 2 * x)); }
    }
  }
  return keep;
}

// Rolls the cut edges of a face. Styles: { r, turn (radians), depth, fade, ao, segs } — the edge rolls through `turn` at radius r,
// then runs straight on for `depth`, in zone `inner`, lit as `ao` says.
function rollEdges(mesh, chains, styles, { zone, innerZone = zone, segs: optSegs = 0 }) {
  for (const { closed, pts } of chains) {
    const n = pts.length, segs = optSegs || pts.reduce((m, p) => Math.max(m, styles[p.tag]?.segs ?? 0), 5);
    const at = (i) => pts[closed ? (i + n) % n : clamp(i, 0, n - 1)];
    const edge = (i) => styles[pts[i].tag] ?? null;
    const out = pts.map((p, i) => {
      // the kept paint lies to the left of the chain, so T x N points out of the material
      const a = vNorm(vSub(p.p, at(i - 1).p)), b = vNorm(vSub(at(i + 1).p, p.p));
      const ta = vLen(vSub(p.p, at(i - 1).p)) ? a : b, tb = vLen(vSub(at(i + 1).p, p.p)) ? b : a;
      const ea = vNorm(vCross(ta, p.n)), eb = vNorm(vCross(tb, p.n)), e = vNorm(vAdd(ea, eb));
      // where a rolled edge runs into a joint, the next panel carries the roll on: no mitre
      const ra = edge(closed ? (i + n - 1) % n : Math.max(i - 1, 0))?.r, rb = edge(i)?.r;
      if (!ra !== !rb) return { e: ra ? ea : eb };
      return { e: vScale(e, 1 / Math.max(0.6, vDot(e, ea))) };
    });
    const fades = fadeOut(pts, closed, edge);
    const rows = pts.map((p, i) => {
      const st = edge(i) ?? edge((i + 1) % n) ?? edge((i + n - 1) % n);
      if (!st || !st.r) return null;
      const { e } = out[i], row = [p.id], turn = st.turn ?? Math.PI / 2, r = st.r * fades[i], ao = st.ao ?? 0.6;
      for (let j = 1; j <= segs; j++) {
        const a = turn * j / segs, dir = vAdd(vScale(p.n, Math.cos(a)), vScale(e, Math.sin(a)));
        const pos = vAdd(vAdd(p.p, vScale(p.n, -r)), vScale(dir, r));
        row.push(mesh.v(pos, vNorm(dir), zone, 1 - 0.35 * j / segs));
      }
      const nrm = vNorm(vAdd(vScale(p.n, Math.cos(turn)), vScale(e, Math.sin(turn))));
      const last = vAdd(vAdd(p.p, vScale(p.n, -r)), vScale(nrm, r));
      const run = vNorm(vAdd(vScale(p.n, -Math.sin(turn)), vScale(e, Math.cos(turn))));
      const inner = st.inner ?? innerZone;
      row.push(mesh.v(last, nrm, inner, ao));
      for (let j = 1; j <= 2; j++) row.push(mesh.v(vAdd(last, vScale(run, st.depth * fades[i] * j / 2)), nrm, inner, ao * (1 - 0.37 * j)));
      return row;
    });
    for (let i = 0; i + (closed ? 0 : 1) < n; i++) {
      const a = rows[i], b = rows[(i + 1) % n];
      if (!a || !b || !edge(i)?.r) continue;
      for (let j = 0; j + 1 < a.length; j++) {
        if (j === segs) continue; // paint and return flange share the place, not the vertex
        mesh.quad(a[j], a[j + 1], b[j + 1], b[j]);
      }
    }
  }
}

function emitPanel(mesh, panel, opts = {}) {
  const { zone = 0, innerZone = zone, styles = [], flip = !!panel.flip, mirror = true, aoAt = null, tess = {} } = opts;
  const surface = panel.surface;
  const us = adaptiveLines(surface, 0, tess), vs = adaptiveLines(surface, 1, tess);
  const vStart = mesh.vertexCount, iStart = mesh.i.length;
  for (const face of panel.faces) {
    const chains = emitFace(mesh, surface, us, vs, face, { zone, aoAt, flip });
    rollEdges(mesh, chains, styles, { zone, innerZone });
  }
  if (mirror) mesh.mirrorRange(vStart, iStart);
  return { us, vs };
}

// Loop text: u, v in 1e-6 of the parameter, then the edge style; first differences.
function decodeLoop(data) {
  const out = [];
  let u = 0, v = 0;
  for (let i = 0; i < data.length; i += 3) { u += data[i]; v += data[i + 1]; out.push([u * 1e-6, v * 1e-6, data[i + 2]]); }
  return out;
}
const decodePanel = (d, netBytes) => ({ flip: d.flip, surface: decodeNet(d.net, netBytes), faces: d.faces.map(f => ({ outer: decodeLoop(f[0]), holes: f.slice(1).map(decodeLoop) })) });

export { decodePanel, emitPanel, emitFace, rollEdges };
