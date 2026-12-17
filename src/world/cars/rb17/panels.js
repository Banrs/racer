// Trimmed bicubic panels: the paint skins of the RB17. A panel is one stiff control net plus the loops that cut it; every
// cut edge is rolled over and returned, so a shut line is a real gap between two formed edges.
import { surfaceMesh } from './surfaceMesh.js';
import { BicubicSurface, clamp, vAdd, vCross, vDot, vLen, vNorm, vScale, vSub } from './cad.js';

// Cuts a region (outlines anticlockwise, holes clockwise, so the paint is always on the left) along one parameter line
// into the parts below and above. The metal inlay uses [u, v] outlines.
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
        const a = loop[h], b = loop[i], t = (value - a[axis]) / (b[axis] - a[axis]), p = [0, 0];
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
      out.push(...c.pts, c.end.p);
      c = c.end.pair?.into;
    }
    if (out.length > 2) (seed.up ? above : below).push(out);
  }
  return [below, above];
}

// Moves outline vertices off the facet lines by a hair, so every cut is a clean crossing.
function offLines(loop, lines) {
  const near = x => {
    let a = 0, b = lines.length - 1;
    while (b - a > 1) { const m = (a + b) >> 1; if (lines[m] <= x) a = m; else b = m; }
    return Math.abs(lines[a] - x) < 1e-9 ? x + 2e-9 : Math.abs(lines[b] - x) < 1e-9 ? x - 2e-9 : x;
  };
  return loop.map(p => [near(p[0]), near(p[1])]);
}

const area2 = (a, b, c) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);

// Ear clipping for the few-sided facets along a cut; pinched and touching outlines are allowed.
function ears(poly, emit, at, flip, limit = 24) {
  const p = poly.filter((a, i) => at(a) !== at(poly[(i + 1) % poly.length]));
  for (let i = 0; i < p.length && p.length > 3;) { // spikes left by two pieces joined along a cell side
    const a = p[(i + p.length - 1) % p.length], b = p[i], c = p[(i + 1) % p.length];
    if ((a[0] === c[0] && a[1] === c[1]) || (a[0] === b[0] && a[1] === b[1])) { p.splice(i, 1); i = Math.max(0, i - 2); } else i++;
  }
  // On small cells consider all diagonals. Clipping the first available ear can
  // strand three nearly collinear points along a trim. That facet can vanish on
  // the float32 grid and leave a crack against the roll. Maximise the quality
  // of the worst triangle, preserving every original point of the boundary.
  const n = p.length;
  if (n >= 4 && n <= limit) {
    const quality = new Float64Array(n * n), cut = new Uint8Array(n * n);
    // A very narrow ear can be positive in parameter space and inverted
    // on the car. Rank legal diagonals using the three surface positions
    // and their tangent planes, including the shared frames at a joint.
    const points = p.map(at);
    const dist2 = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2;
    for (let i = 0; i + 1 < n; i++) quality[i * n + i + 1] = 1;
    for (let width = 2; width < n; width++) for (let i = 0; i + width < n; i++) {
      const j = i + width, cell = i * n + j;
      const a = points[i], c = points[j], base = dist2(a.p, c.p);
      for (let k = i + 1; k < j; k++) {
        if (area2(p[i], p[k], p[j]) <= 1e-16) continue;
        const b = points[k];
        const cross = vCross(vSub(b.p, a.p), vSub(c.p, a.p));
        const normal = flip ? vScale(cross, -1) : cross;
        const twice = Math.min(vDot(normal, a.n), vDot(normal, b.n), vDot(normal, c.n));
        if (twice <= 0) continue;
        const q = Math.min(quality[i * n + k], quality[k * n + j], twice / Math.max(base, dist2(a.p, b.p), dist2(b.p, c.p)));
        if (q > quality[cell]) { cut[cell] = k; quality[cell] = q; }
      }
    }
    if (quality[n - 1] > 0) {
      const triangulate = (i, j) => {
        if (j - i < 2) return;
        const k = cut[i * n + j];
        emit(p[i], p[k], p[j]);
        triangulate(i, k);
        triangulate(k, j);
      };
      triangulate(0, n - 1);
      return;
    }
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
    const crosses = q => {
      for (let k = 0; k < poly.length; k++) {
        const a = poly[k], b = poly[(k + 1) % poly.length];
        if (a === q || b === q) continue;
        if (area2(p, q, a) * area2(p, q, b) < 0 && area2(a, b, p) * area2(a, b, q) < 0) return true;
      }
      return false;
    };
    const order = poly.map((q, k) => [((q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2), k]).sort((a, b) => a[0] - b[0]);
    const [, best] = order.find(([, k]) => !crosses(poly[k])) ?? order[0];
    const ring = [...h.slice(i), ...h.slice(0, i)];
    poly = [...poly.slice(0, best + 1), ...ring, ring[0], ...poly.slice(best)];
  }
  return poly;
}

// A trim point is measured on the skin. Refine a long or curved span
// once, with the same fractions on either side of a shared cut.
const pointKey = p => `${Math.round(p[0] * 1e9)},${Math.round(p[1] * 1e9)}`;
function boundaryFrames(panel, plan, faceIndex, style, span) {
  const loop = panel.faces[faceIndex].outer;
  const size = loop.length;
  let first, count;
  if (span) [first, count] = span;
  else {
    first = loop.findIndex((p, i) => p[2] === style && loop[(i + size - 1) % size][2] !== style);
    if (first < 0) throw new Error(`No distinct boundary with style ${style}`);
    count = 1;
    while (count < size && loop[(first + count) % size][2] === style) count++;
  }
  const frames = [];
  const append = q => {
    if (plan.omit.has(q)) return;
    const [u, v] = q,
      joint = plan.frames.get(pointKey(q));
    const { p, n } = joint ?? panel.surface.frame(u, v);
    frames.push({ u, v, p, n: panel.flip && !joint ? vScale(n, -1) : n });
  };
  for (let i = 0; i < count; i++) {
    const q = loop[(first + i) % size];
    append(q);
    for (const s of plan.extra.get(q) ?? []) append(s);
  }
  append(loop[(first + count) % size]);
  return frames;
}

// The trim stations are authoring data. Space the mesh by the path in
// metres and the rotation of the tangent plane. At a joint the two UV
// curves must keep exactly the same set of stations.
function spaceTrims(panels, plans, fixed, styles) {
  const groups = new Map();
  for (const [name, plan] of Object.entries(plans)) {
    plan.omit = new Set();
    const surface = panels[name].surface,
      flip = panels[name].flip;
    for (const { outer, holes } of plan.faces)
      for (const loop of [outer, ...holes]) {
        const chain = loop.map(q => {
          const common = plan.frames.get(pointKey(q));
          const { p, n } = common ?? surface.frame(q[0], q[1]);
          const node = { p, n: flip && !common ? vScale(n, -1) : n, q, surface, flip, plan };
          const key = common ?? q;
          if (!groups.has(key)) groups.set(key, []);
          groups.get(key).push(node);
          return node;
        });
        for (const [i, x] of chain.entries()) {
          x.left = chain.at(i - 1);
          x.right = x.next = chain[(i + 1) % chain.length];
          const k = x.q[2];
          x.fixed = k !== x.left.q[2] || !i || chain.length < 29 || fixed.has(k);
        }
        // A straight trim can still carry a tapering roll. Sample
        // the deepest part of that roll as well as the outside chord.
        if (chain.some(x => styles[x.q[2]]?.toPoint)) {
          const sizes = fadeOut(chain, true, i => styles[chain[i].q[2]]);
          for (const [j, node] of chain.entries()) {
            const before = styles[node.left.q[2]], after = styles[node.q[2]];
            const style = before?.toPoint ? before : after;
            if (style?.toPoint) node.reach = sizes[j] * (style.r * 2 + (typeof style.depth === 'number' ? style.depth : 0));
          }
        }
      }
  }
  function penalty(x) {
    if (x.fixed || x.plan.omit.has(x.q)) return Infinity;
    const a = x.left,
      b = x.right,
      d = vSub(b.p, a.p),
      l = vDot(d, d);
    if (a === b || l < 1e-14 || l > 0.019 ** 2) return Infinity;
    const tol = !a.q[2] ? 0.000069 : 0.000039;
    let cost = Math.max(l / 0.019 ** 2, (1 - vDot(a.n, b.n)) / 0.0075);
    const deviation = (p, n, reach) => {
      const u = vSub(p, a.p),
        k = vDot(u, d) / l;
      if (k <= 0 || k >= 1) return Infinity;
      if (reach != null && a.reach != null && b.reach != null) {
        const span = a.reach + k * (b.reach - a.reach);
        if (Math.abs(reach - span) > Math.min(tol, .19 * reach + .000004)) return Infinity;
      }
      const r = vSub(u, vScale(d, k)),
        m = vNorm(vAdd(vScale(a.n, 1 - k), vScale(b.n, k)));
      return Math.max(vDot(r, r) / (tol * tol), (1 - vDot(n, m)) / 0.0000075);
    };
    for (let i = a.next; i !== b && cost <= 1; i = i.next) cost = Math.max(cost, deviation(i.p, i.n, i.reach));
    if (cost > 1) return cost;
    // Even on a straight hem a strongly warped UV can miss its path
    // between the ends. Check the new span on the original surface.
    const f = x.surface.frame((a.q[0] + b.q[0]) * 0.5, (a.q[1] + b.q[1]) * 0.5);
    return Math.max(cost, deviation(f.p, x.flip ? vScale(f.n, -1) : f.n));
  }
  for (const g of groups.values())
    for (const x of g)
      if (x.q[2] !== x.left.q[2]) {
        x.left.fixed = true;
        x.right.fixed = true;
      }
  const candidates = [];
  for (const g of groups.values()) {
    if (g.length > 2 || g.some(x => x.fixed)) continue;
    if (g.length === 2 && g[0].left.p !== g[1].right.p) continue;
    if (g.length === 2 && g[0].right.p !== g[1].left.p) continue;
    const cost = Math.max(...g.map(penalty));
    if (cost <= 1) candidates.push({ g, cost });
  }
  candidates.sort((a, b) => a.cost - b.cost);
  for (const { g } of candidates) {
    if (g.some(x => penalty(x) > 1)) continue;
    for (const x of g) {
      x.left.right = x.right;
      x.right.left = x.left;
      x.plan.omit.add(x.q);
    }
  }
  for (const plan of Object.values(plans)) {
    const compact = l => l.filter(p => !plan.omit.has(p));
    for (const f of plan.faces) {
      f.outer = compact(f.outer);
      f.holes = f.holes.map(compact);
    }
  }
}

function prepareJoints(panels, joints, styles) {
  // Preserve the common pitch on both sides of a tapering aperture,
  // the moulded strut feet and the two profiles used to start carbon
  // lofts in sideCarbon.js. All other outlines can follow curvature.
  const fixed = new Set([7, 26]);
  const tags = Object.keys(styles).map(Number);
  for (const tag of tags) if (styles[tag]?.paired) fixed.add(tag);
  const plans = {},
    segments = new Map();
  for (const [name, panel] of Object.entries(panels)) {
    const frames = new Map(),
      extra = new Map();
    const loops = panel.faces.map(f => [f.outer, ...f.holes]);
    plans[name] = { loops, extra, frames };
    for (const face of loops)
      for (const loop of face) {
        const fs = loop.map(([u, v]) => {
          const { p, n } = panel.surface.frame(u, v);
          return { p, n: panel.flip ? vScale(n, -1) : n };
        });
        for (let i = 0; i < loop.length; i++) {
          const a = loop[i],
            b = loop[(i + 1) % loop.length];
          const at = t => {
            const q = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2]];
            const { p, n } = panel.surface.frame(q[0], q[1]);
            return { q, p, n: panel.flip ? vScale(n, -1) : n };
          };
          const prev = loop[(i + loop.length - 1) % loop.length];
          const near = a[2] && !styles[a[2]]?.paired && (a[2] !== b[2] || prev[2] !== a[2]);
          segments.set(a, { a, b, near, l: fs[i], r: fs[(i + 1) % loop.length], at, extra, frames });
        }
      }
  }
  const edge = ([name, face, hole, start], i) => {
    const loop = plans[name].loops[face][hole];
    return segments.get(loop[(start + i + loop.length) % loop.length]);
  };
  const share = (a, b, l, r, x, y) => {
    if (vLen(vSub(l.p, r.p)) > 0.0002 || vDot(l.n, r.n) < 0.995) {
      throw new Error('Discontinuous panel joint at ' + l.p.join(', '));
    }
    const ka = pointKey(x),
      kb = pointKey(y);
    const f = a.frames.get(ka) ?? b.frames.get(kb) ?? { p: vScale(vAdd(l.p, r.p), 0.5), n: vNorm(vAdd(l.n, r.n)) };
    a.frames.set(ka, f);
    b.frames.set(kb, f);
    return f;
  };
  const commonHem = (a, b) => a && a === b;
  for (const [left, right, count] of joints)
    for (let i = 0; i < count; i++) {
      const a = edge(left, i),
        b = edge(right, -i - 1);
      a.other = b;
      b.other = a;
      const f = share(a, b, a.l, b.r, a.a, b.b);
      const g = share(a, b, a.r, b.l, a.b, b.a);
      // Sweep a continuous hem in the same section plane on both sides.
      if (!i) {
        const c = edge(left, -1),
          d = edge(right, 0);
        if (commonHem(c.a[2], d.a[2])) f.hem = vNorm(vCross(vSub(c.l.p, d.r.p), f.n));
      }
      if (i === count - 1) {
        const c = edge(left, count),
          d = edge(right, -count - 1);
        if (commonHem(c.a[2], d.a[2])) g.hem = vNorm(vCross(vSub(c.r.p, d.l.p), g.n));
      }
    }
  const add = (a, q) => {
    if (!a.extra.has(a.a)) a.extra.set(a.a, []);
    a.extra.get(a.a).push(q);
  };
  const refine = (a, l, r, t0, t1) => {
    const d = vSub(r.p, l.p),
      size = vDot(d, d);
    if (size < 0.00068 ** 2 || t1 - t0 < 1 / 256) return;
    const t = (t0 + t1) * 0.5,
      m = a.at(t),
      u = vSub(m.p, l.p);
    const k = clamp(vDot(u, d) / size, 0, 1);
    const n = vNorm(vAdd(vScale(l.n, 1 - k), vScale(r.n, k)));
    const pos = vSub(u, vScale(d, k));
    if (
      size < (a.near ? 0.003 : 0.02) ** 2 &&
      vDot(l.n, r.n) > 0.984 &&
      vDot(n, m.n) > 0.999974 &&
      vDot(pos, pos) < 0.00009 ** 2
    )
      return;
    refine(a, l, m, t0, t);
    add(a, m.q);
    if (styles[a.a[2]]?.paired) (a.cuts ??= []).push(t);
    if (a.other) {
      const b = a.other,
        w = b.at(1 - t);
      add(b, w.q);
      share(a, b, m, w, m.q, w.q);
    }
    refine(a, m, r, t, t1);
  };
  for (const a of segments.values()) {
    if (a.other?.done) continue;
    refine(a, a.l, a.r, 0, 1);
    if (a.other) a.other.extra.get(a.other.a)?.reverse();
    a.done = true;
  }
  // A folded opening has two distinct boundaries. Subdivide a span
  // on either one at every station required by its opposite edge. Only
  // their sampling is shared here, with the full depth between them.
  const group = tag => Array.from(segments.values()).filter(a => a.a[2] === tag);
  for (const tag of tags) {
    const style = styles[tag];
    if (!style?.opposite) continue;
    const top = group(tag), bottom = group(style.opposite).reverse();
    if (top.length !== bottom.length) throw new Error('Missing span on folded edge ' + tag);
    for (const [i, a] of top.entries()) {
      const b = bottom[i];
      if (!a.cuts && !b.cuts) continue;
      const cuts = new Set([...(a.cuts ?? []), ...(b.cuts ?? []).map(t => 1 - t)]);
      const t = Array.from(cuts).sort((x, y) => x - y);
      a.extra.set(a.a, t.map(x => a.at(x).q));
      b.extra.set(b.a, t.map(x => b.at(1 - x).q).reverse());
    }
  }
  for (const plan of Object.values(plans)) {
    const append = l => l.flatMap(p => [p, ...(plan.extra.get(p) ?? [])]);
    plan.faces = plan.loops.map(([outer, ...holes]) => ({ outer: append(outer), holes: holes.map(append) }));
    delete plan.loops;
  }
  spaceTrims(panels, plans, fixed, styles);
  return plans;
}

// Facets of one trimmed face. Returns its edge chains, each vertex carrying its surface frame and edge style.
function emitSkin(mesh, surface, face, { zone, ao = 1, flip = false, frames = null, pitch }) {
  const ccw = l => (signedArea(l) > 0 ? l : retag(l)),
    cw = l => (signedArea(l) < 0 ? l : retag(l));
  const sample = (u, v, tag, joint) => {
    const { p, n } = joint ?? surface.frame(u, v);
    return { p, n: flip && !joint ? vScale(n, -1) : n, hem: joint?.hem, id: -1, u, v, tag };
  };
  const loops = [ccw(face.outer), ...face.holes.map(cw)].map(l =>
    l.map(q => sample(q[0], q[1], q[2], frames?.get(pointKey(q)))),
  );
  const id = f => {
    if (f.id < 0) f.id = mesh.v(f.p, f.n, zone, ao, f.u, f.v);
    return f.id;
  };
  surfaceMesh(
    loops,
    sample,
    (a, b, c) => {
      if (flip) mesh.tri(id(a), id(c), id(b));
      else mesh.tri(id(a), id(b), id(c));
    },
    flip, pitch,
  );
  return loops.map(pts => ({ closed: true, pts }));
}

// Lay a metal inlay over the curved nose. Split the artwork on a small
// grid first so the interior follows the bonnet as closely as its outline.
function emitInlay(mesh, surface, grid, outlines, zone) {
  let column = outlines.map((line, i) => {
    const ring = offLines(line, grid);
    return (signedArea(ring) > 0) === (i === 0) ? ring : ring.reverse();
  });
  const vertices = new Map();
  function frameAt(q) {
    const key = pointKey(q);
    let f = vertices.get(key);
    if (!f) {
      const { p, n } = surface.frame(...q);
      f = { p, n, id: mesh.v(p, n, zone, 1, ...q) };
      vertices.set(key, f);
    }
    return f;
  }
  const tri = (a, b, c) => mesh.tri(frameAt(a).id, frameAt(b).id, frameAt(c).id);
  const last = grid.length - 1;
  for (let i = 0; i < last && column.length; i++) {
    const u0 = grid[i], u1 = grid[i + 1];
    let strip = column;
    if (i + 1 < last) [strip, column] = splitRegion(column, 0, u1);
    for (let j = 0; j < last && strip.length; j++) {
      const v0 = grid[j], v1 = grid[j + 1];
      let cell = strip;
      if (j + 1 < last) [cell, strip] = splitRegion(strip, 1, v1);
      if (!cell.length) continue;
      if (cell.length === 1 && signedArea(cell[0]) > (u1 - u0) * (v1 - v0) * (1 - 1e-9)
        && cell[0].every(([u, v]) => (u === u0 || u === u1) && (v === v0 || v === v1))) {
        const [a, b, c, d] = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]].map(frameAt);
        if (vLen(vSub(a.p, c.p)) <= vLen(vSub(b.p, d.p))) mesh.quad(a.id, b.id, c.id, d.id);
        else { mesh.tri(a.id, b.id, d.id); mesh.tri(b.id, c.id, d.id); }
        continue;
      }
      const outer = cell.filter(l => signedArea(l) > 0), holes = cell.filter(l => signedArea(l) <= 0);
      if (holes.length && outer.length === 1) ears(keyhole(outer[0], holes), tri, frameAt, false);
      else for (const loop of outer) ears(loop, tri, frameAt, false);
    }
  }
}

// How much of its edge radius each vertex keeps: styles with `fade` die away over that length at both ends of
// their run, or with `fadeJoint` only where the skin runs on into a joint.
function fadeOut(pts, closed, edge) {
  const n = pts.length, keep = new Array(n).fill(1);
  for (const dir of [1, -1]) {
    let run = Infinity;
    for (let k = 0; k < (closed ? 2 * n : n); k++) {
      const i = dir > 0 ? k % n : (2 * n - 1 - k) % n, prev = dir > 0 ? (i + n - 1) % n : (i + 1) % n;
      const a = edge(i), b = edge((i + n - 1) % n), st = a ?? b;
      if (!st?.fade) {
        run = Infinity;
        continue;
      }
      // a run starts where the style is on one side of the vertex only
      const other = a === st ? b : a;
      if (a !== b && !(st.fadeJoint && other)) run = 0; else if (run < Infinity) run += vLen(vSub(pts[i].p, pts[prev].p));
      if (run < st.fade) { const x = run / st.fade; keep[i] = Math.min(keep[i], st.toPoint ? x * x * x * (10 - 15 * x + 6 * x * x) : 0.08 + 0.92 * x * x * (3 - 2 * x)); }
    }
  }
  return keep;
}

// Cut a socket into a strip of return flange. In plan each bay consists
// of two quads. Use those triangles to locate the seat in three dimensions,
// preserving the boundary the rest of the roll already uses.
function socketInReturn(mesh, strip, socket) {
  const point = id => [mesh.p[3 * id + 2], mesh.p[3 * id], mesh.p[3 * id + 1]];
  const frame = id => ({ id, p: point(id), n: [mesh.n[3 * id + 2], mesh.n[3 * id], mesh.n[3 * id + 1]] });
  const rows = strip.map(ids => ids.map(frame));
  const outside = [...rows.map(r => r[0]), rows.at(-1)[1], ...rows.map(r => r[2]).reverse(), rows[0][1]];
  const facets = [];
  for (let i = 1; i < rows.length; i++) for (let j = 0; j < 2; j++) {
    const a = rows[i - 1], b = rows[i];
    facets.push([a[j], a[j + 1], b[j + 1]], [a[j], b[j + 1], b[j]]);
  }
  const inside = socket.rim().map(p => {
    for (const [a, b, c] of facets) {
      const area = area2(a.p, b.p, c.p);
      const u = area2(p, b.p, c.p) / area, v = area2(a.p, p, c.p) / area, t = 1 - u - v;
      if (Math.min(u, v, t) < -1e-8) continue;
      const blend = key => vAdd(vScale(a[key], u), vAdd(vScale(b[key], v), vScale(c[key], t)));
      const pos = blend('p'), n = vNorm(blend('n'));
      return { p: pos, n, id: mesh.v(pos, n, mesh.zone[a.id], .42) };
    }
    throw new Error(`Mount lies outside flange at ${p}`);
  });
  const loop = arr => arr.map(f => [f.p[0], f.p[1], f]);
  const border = loop(outside), hole = loop(inside);
  if (signedArea(border) < 0) border.reverse();
  if (signedArea(hole) > 0) hole.reverse();
  ears(keyhole(border, [hole]), (a, b, c) => mesh.tri(a[2].id, c[2].id, b[2].id), a => a[2], true, 64);
  socket.attach(mesh, inside.map(f => f.p));
}

// Rolls the cut edges of a face. Styles: { r, turn (radians), depth, fade, ao } — the edge rolls through `turn` at radius r,
// then runs straight on for `depth`, in zone `inner`, lit as `ao` says.
function rollEdges(mesh, chains, styles, { zone, innerZone = zone }) {
  for (const { closed, pts } of chains) {
    const n = pts.length;
    const edge = (i) => styles[pts[i].tag] ?? null;
    // A shut line that crosses the radius of the suspension opening
    // follows the roll all the way down the inside of the rim.
    const crossRim = (a, b) => (a?.rim && b?.bead) || (a?.bead && b?.rim);
    // Closely spaced stations occur where the shut lines cross over.
    // Define the plane of a return over a physical length of trim, so that
    // the shortest local edge cannot twist the return.
    const chord = (index, dir, distance, reach) => {
      const start = pts[index].p;
      let p = start, prev;

      for (let j = 0; j + 1 < n; j++) {
        const next = (index + dir + n) % n;
        if ((!closed && Math.abs(next - index) > 1) || !edge(dir < 0 ? next : index)?.r) break;
        const style = edge(dir < 0 ? next : index);
        if (crossRim(prev, style)) break;
        prev = style;
        const q = pts[next].p;
        const delta = vSub(q, p), len = vLen(delta);
        if (len >= distance) {
          p = vAdd(p, vScale(delta, distance / len));
          distance = 0;
          break;
        }
        distance -= len;
        index = next;
        p = q;
      }
      if (reach && pts[index].hem) reach.short = Math.max(reach.short, distance);
      return vScale(vSub(p, start), dir);
    };
    const out = pts.map((p, i) => {
      // Kept material lies on the left, so T x N points out of the cut.
      const ra = edge(closed ? (i + n - 1) % n : Math.max(i - 1, 0))?.r, rb = edge(i)?.r;
      if (!ra && !rb) return null;
      const span = clamp(1.8 * Math.max(ra || 0, rb || 0), .0025, .015);
      const reach = { short: 0 };
      const a = chord(i, -1, span, reach), b = chord(i, 1, span, reach);
      const left = edge((i + n - 1) % n), right = edge(i);
      if (crossRim(left, right)) {
        const rim = left.rim ? left : right;
        // When a transverse cut reaches a tight opening, the secants of
        // the aperture on opposite sides of the gap can point towards
        // each other. Continue the tangent of the cut across the return.
        const d = left.rim ? -1 : 1;
        const t = rim.squareCut && chord(i, -d, .004);
        const e = t ? vScale(vNorm(vSub(t, vScale(p.n, vDot(t, p.n)))), d)
          : vNorm(vCross(left.rim ? a : b, p.n));
        const side = vScale(vCross(p.n, e), left.rim ? 1 : -1);
        return { e, side, rim: left.rim ? left : right, bead: left.bead ? left : right, rimFirst: !!left.rim };
      }
      // When a continuation ends inside this chord, keep its centre at
      // the current station. Otherwise a small wrap near a joint
      // points past the next section and folds the underside back.
      const radius = span - reach.short;
      const axis = reach.short && radius > 1e-6
        ? vAdd(chord(i, -1, radius), chord(i, 1, radius))
        : vAdd(a, b);
      // A transverse return through the symmetry plane has a reflected
      // second half. The one-sided chord would tilt the wall across it.
      const transverse = Math.abs(p.p[1]) < 1e-9 && (!ra || !rb) && Math.abs(axis[1]) > 1e-9;
      const tangent = transverse ? [0, Math.sign(axis[1]), 0] : axis;
      const dir = vNorm(vCross(tangent, p.n));
      if (p.hem) return { e: vDot(p.hem, dir) > 0 ? p.hem : vScale(p.hem, -1) };
      return { e: dir };
    });
    // Derive the local rolling axis from the two adjacent chords on
    // the tunnel cut. A long chord across the tightest turn would
    // run the first row back through the corner radius.
    for (let i = 0; i < n; i++) {
      const frame = out[i];
      if (!frame || frame.rim || !edge(i)?.squareCut || !edge((i + n - 1) % n)?.squareCut) continue;
      const p = pts[i], a = vSub(p.p, pts[(i + n - 1) % n].p), b = vSub(pts[(i + 1) % n].p, p.p);
      const axis = vAdd(vScale(vNorm(a), vLen(b)), vScale(vNorm(b), vLen(a)));
      frame.e = vNorm(vCross(axis, p.n));
    }
    // A large-radius return meets the much smaller shut-line bead at the
    // corners of the apertures. Ease its section down to the small bead
    // before the corner, including the inner wall, rather than trying to
    // join the two sections across one facet.
    const depthOf = (style, p) => typeof style.depth === 'function' ? style.depth(p) : style.depth;
    const section = pts.map(({ p }, i) => {
      const left = edge((i + n - 1) % n), right = edge(i);
      const st = left?.r && (!right?.r || left.r < right.r) ? left : right;
      if (!st?.r) return null;
      // A wheel opening must return into its tub across the car. Turning 90°
      // from a sloping fender would leave a shelf hanging into the tyre.
      let turn = st.wallTurn?.(p, pts[i].n, out[i].e) ?? st.turn ?? Math.PI / 2;
      if (st.wheelLip) {
        const across = Math.atan2(pts[i].n[1], -out[i].e[1]);
        turn += st.wheelLip(p) * (across - turn);
      }
      return { st, r: st.r, turn, depth: depthOf(st, p) };
    });
    for (let i = 0; i < n; i++) {
      const left = edge((i + n - 1) % n), right = edge(i);
      if (!left?.r || !right?.r || left === right || out[i]?.rim || left.returnSkin || right.returnSkin) continue;
      const dir = left.r > right.r ? -1 : 1;
      const large = dir === 1 ? right : left, small = section[i];
      const span = Math.max(large.r * 3, .010);
      let length = 0;
      for (let j = i; ; ) {
        const k = (j + dir + n) % n;
        length += vLen(vSub(pts[j].p, pts[k].p));
        if (length >= span || section[k]?.st !== large || k === i) break;
        const f = length / span, blend = f * f * (3 - 2 * f);
        for (const key of ['r', 'turn', 'depth']) section[k][key] = small[key] + (section[k][key] - small[key]) * blend;
        j = k;
      }
    }
    const fades = fadeOut(pts, closed, edge);
    // The radial normal of a constant section misses the pitch of a
    // tapered lip. Differentiate the actual swept circle at the same
    // section angle before projecting out its longitudinal component.
    function rollNormal(i, angle, dir, pos) {
      const style = section[i].st;
      if (!style.toPoint) return vNorm(dir);
      const k = (i + n - 1) % n, l = (i + 1) % n;
      if (section[k]?.st !== style || section[l]?.st !== style) return vNorm(dir);
      const p = pts[i], axis = vNorm(vCross(p.n, out[i].e));
      const chordAt = j => {
        const u = pts[j], radius = section[j].r * fades[j] * (style.scale?.(u.p) ?? 1);
        const a = vAdd(vScale(out[j].e, Math.sin(angle)), vScale(u.n, Math.cos(angle) - 1));
        return vSub(vAdd(u.p, vScale(a, radius)), pos);
      };
      const before = chordAt(k), after = chordAt(l);
      const a = vDot(axis, before), b = vDot(axis, after);
      if (a * b >= -1e-14) return vNorm(dir);
      const slope = (b * vDot(dir, before) / a - a * vDot(dir, after) / b) / (b - a);
      return vNorm(vSub(dir, vScale(axis, slope)));
    }
    const roundedCorner = (p, { e, side, rim, bead, rimFirst }) => {
      const segs = 5;
      const center = vSub(p.p, vScale(p.n, rim.r));
      const quarter = Math.PI * .5 / segs;
      const patch = [], wall = [];
      const quad = (a, b, c, d) => rimFirst ? mesh.quad(a, b, c, d) : mesh.quad(a, d, c, b);
      // Cross section of the small bead swept over the large bend.
      for (let j = 0; j <= segs; j++) {
        const a = quarter * j;
        const normal = vAdd(vScale(p.n, Math.cos(a)), vScale(e, Math.sin(a)));
        const root = vAdd(center, vScale(normal, rim.r - bead.r));
        const row = [];
        for (let k = 0; k <= segs; k++) {
          const b = quarter * k;
          const dir = vAdd(vScale(normal, Math.cos(b)), vScale(side, Math.sin(b)));
          const at = vAdd(root, vScale(dir, bead.r));
          row.push(j || k ? mesh.v(at, dir, zone, 1 - .35 * (j + k) / segs) : p.id);
          if (j && k) quad(patch[j - 1][k - 1], row[k - 1], row[k], patch[j - 1][k]);
        }
        wall.push(mesh.v(vAdd(root, vScale(side, bead.r)), side, bead.inner ?? innerZone, bead.ao ?? .6));
        patch.push(row);
      }
      const short = patch[0], long = patch.map(r => r[0]);
      const zr = rim.inner ?? innerZone, zs = bead.inner ?? innerZone;
      const tip = vAdd(center, vScale(e, rim.r)), foot = vAdd(vSub(p.p, vScale(p.n, bead.r)), vScale(side, bead.r));
      short.push(wall[0]);
      long.push(mesh.v(tip, e, zr, rim.ao));
      const ends = [];
      for (let k = 1; k <= 2; k++) {
        const t = k / 2, offset = vScale(p.n, -t * depthOf(rim, p.p));
        long.push(mesh.v(vAdd(tip, offset), e, zr, rim.ao * (1 - .37 * k)));
        short.push(mesh.v(vSub(foot, vScale(p.n, t * depthOf(bead, p.p))), side, zs, (bead.ao ?? .6) * (1 - .37 * k)));
        ends.push(offset);
      }
      const end = short.at(-1);
      // Interior of the cut, down to the edge of the smaller return.
      for (let j = 0; j < segs; j++) {
        if (!j) quad(wall[1], end, short.at(-2), wall[0]);
        else quad(wall[j], wall[j + 1], end, end);
      }
      const lower = patch[segs];
      let prev = lower;
      for (let k = 0; k < ends.length; k++) {
        const next = [long[segs + 2 + k]];
        for (let j = 1; j <= segs; j++) {
          const b = j * quarter, dir = vAdd(vScale(e, Math.cos(b)), vScale(side, Math.sin(b)));
          const at = vAdd(vAdd(center, ends[k]), vAdd(vScale(e, rim.r - bead.r), vScale(dir, bead.r)));
          next.push(mesh.v(at, dir, zr, rim.ao * (1 - .37 * (k + 1))));
          quad(prev[j - 1], next[j - 1], next[j], prev[j]);
        }
        if (!k) quad(wall.at(-1), next.at(-1), end, end);
        prev = next;
      }
      const outer = { ids: long, segs }, inner = { ids: short, segs };
      return rimFirst ? { incoming: outer, outgoing: inner } : { incoming: inner, outgoing: outer };
    };
    // A cut across a folded edge exposes the end of the laminate. Sweep
    // the shut-line radius around that end and back along the underside,
    // following the actual course of the side cut.
    const folded = new Map();
    for (let i = 0; i < n; i++) {
      const frame = out[i];
      if (!frame?.rim || frame.rim.turn !== Math.PI) continue;
      const { rim, bead, rimFirst } = frame;
      const sign = rimFirst ? 1 : -1;
      const run = depthOf(rim, pts[i].p);
      const path = [];
      for (let step = 1; step < n; step++) {
        const j = (i + sign * step + n) % n;
        if (section[j]?.st !== bead || out[j]?.rim) break;
        const span = vLen(vSub(pts[j].p, pts[i].p));
        if (span > 1.34 * run && path.length) break;
        section[j].depth = 2 * (rim.r - bead.r);
        path.push(j);
        if (span >= run * 0.85) break;
      }
      folded.set(i, path);
    }
    const cap = (i, path) => {
      const { rim, bead, rimFirst, e, side } = out[i];
      const p = pts[i],
        r = rim.r,
        b = bead.r;
      const quad = (a, b, c, d) => (rimFirst ? mesh.quad(a, b, c, d) : mesh.quad(a, d, c, b));
      const segs = Math.ceil((0.5 * Math.PI) / Math.acos(1 - 0.00006 / r)),
        fillet = 3;
      const join = (before, row) => {
        for (let k = 1; k < row.length; k++) quad(before[k - 1], row[k - 1], row[k], before[k]);
      };
      const center = vSub(p.p, vScale(p.n, r));
      const cross = (c, normal, axis, start) => {
        const base = vAdd(c, vScale(normal, r - b));
        const row = [];
        for (let k = 0; k <= fillet; k++) {
          const angle = (k * Math.PI) / (2 * fillet);
          const dir = vAdd(vScale(normal, Math.cos(angle)), vScale(axis, Math.sin(angle)));
          row.push(start != null && !k ? start : mesh.v(vAdd(base, vScale(dir, b)), dir, zone, 1 - (0.45 * k) / fillet));
        }
        return row;
      };
      let previous, first;
      const arc = [],
        end = [];
      for (let j = 0; j <= segs; j++) {
        const angle = (j * Math.PI) / segs;
        const dir = vAdd(vScale(p.n, Math.cos(angle)), vScale(e, Math.sin(angle)));
        const row = cross(center, dir, side, j === 0 ? p.id : null);
        if (j) join(previous, row);
        else first = row;
        end.push(row.at(-1));
        if (j > 1) quad(end[j - 1], end[j], end[0], end[0]);
        arc.push(row[0]);
        previous = row;
      }
      const short = first.slice();
      // Match the seam row on the upright face with its two ends on
      // the swept arc. The hidden end face is a half disc.
      short.push(end[0], end.at(-1));
      arc.push(arc.at(-1));
      for (const j of path) {
        const f = pts[j];
        const row = cross(vSub(f.p, vScale(f.n, r)), vScale(f.n, -1), out[j].e);
        join(previous, row);
        arc.push(row[0]);
        previous = row;
      }
      const a = { ids: arc, segs },
        bRow = { ids: short, segs: fillet };
      return rimFirst ? { incoming: a, outgoing: bRow } : { incoming: bRow, outgoing: a };
    };
    const rows = pts.map((p, i) => {
      if (folded.has(i)) return cap(i, folded.get(i));
      if (out[i]?.rim) return roundedCorner(p, out[i]);
      const st = section[i]?.st;
      if (!st || !st.r) return null;
      const scale = fades[i] * (st.scale?.(p.p) ?? 1);
      const { e } = out[i], row = [p.id], { turn, depth } = section[i], r = section[i].r * scale, ao = st.ao ?? 0.6;
      // The number of facets belongs to this section, not the longest
      // return on its entire panel. Bound the radial chord error. A
      // matching radius on the next panel gets the same vertex layout.
      const delta = 2 * Math.acos(clamp(1 - .000095 / Math.max(r, .00001), -1, 1));
      const segs = Math.max(2, Math.ceil(turn / delta));
      if (r < 1e-6 || (st.toPoint && r < .000005)) {
        // At the point of a tapered edge each sector has its own
        // limiting normal, including the faces turned below the lip.
        return {
          apex(t, flange) {
            const angle = turn * t;
            const dir = vAdd(vScale(p.n, Math.cos(angle)), vScale(e, Math.sin(angle)));
            return mesh.v(p.p, vNorm(dir), flange ? st.inner ?? innerZone : zone, flange ? ao : 1);
          },
        };
      }
      // On a joggled edge the return first steps down into the panel seat.
      // Build up to the bend from the actual cut so the whole section has
      // one tangent field and shares its upper vertices with the skin.
      let origin = p.p;
      if (st.seat) {
        const fold = st.seat(p.p);
        for (const [width, drop, angle] of fold) {
          origin = vAdd(p.p, vAdd(vScale(e, width), vScale(p.n, -drop)));
          const dir = vAdd(vScale(p.n, Math.cos(angle)), vScale(e, Math.sin(angle)));
          row.push(mesh.v(origin, dir, zone, 1));
        }
      }
      const steps = row.length - 1;
      for (let j = 1; j <= segs; j++) {
        const a = turn * j / segs, dir = vAdd(vScale(p.n, Math.cos(a)), vScale(e, Math.sin(a)));
        const pos = vAdd(vAdd(origin, vScale(p.n, -r)), vScale(dir, r));
        row.push(mesh.v(pos, rollNormal(i, a, dir, pos), zone, 1 - 0.35 * j / segs));
      }
      if (st.returnSkin) return { ids: row, segs: segs + steps };
      const radial = vNorm(vAdd(vScale(p.n, Math.cos(turn)), vScale(e, Math.sin(turn))));
      const last = vAdd(vAdd(origin, vScale(p.n, -r)), vScale(radial, r));
      const nrm = rollNormal(i, turn, radial, last);
      const run = vNorm(vAdd(vScale(p.n, -Math.sin(turn)), vScale(e, Math.cos(turn))));
      const inner = st.inner ?? innerZone;
      row.push(mesh.v(last, nrm, inner, ao));
      // Keep the middle station where a support actually cuts through
      // this flange. The remaining straight runs need only their two ends.
      if (st.relief) {
        const d = st.relief(last, run, depth);
        const tip = vAdd(last, vScale(run, d));
        row.push(mesh.v(tip, nrm, inner, ao * .26));
        return { ids: row, segs: segs + steps, wall: { last, run, nrm, depth, tip, ao, inner } };
      }
      const splits = st.sockets?.some(q => p.p[0] >= q.from - .030 && p.p[0] <= q.to + .030) ? 2 : 1;
      for (let j = 1; j <= splits; j++) {
        const t = j / splits;
        row.push(mesh.v(vAdd(last, vScale(run, depth * scale * t)), nrm, inner, ao * (1 - .74 * t)));
      }
      return { ids: row, segs: segs + steps };
    });
    // Join two complete arcs or flanges, which may have different
    // sampling at a change of radius. Both boundary rows remain intact.
    const link = (a, b, flange) => {
      const r = a.ids, s = b.ids;
      const i0 = flange ? a.segs + 1 : 0, j0 = flange ? b.segs + 1 : 0;
      const m = r ? (flange ? r.length - i0 - 1 : a.segs) : 0;
      const n = s ? (flange ? s.length - j0 - 1 : b.segs) : 0;
      if (!r || !s) {
        for (let k = 0; k < m; k++) mesh.tri(r[i0 + k], r[i0 + k + 1], b.apex(flange ? 1 : (k + .5) / m, flange));
        for (let k = 0; k < n; k++) mesh.tri(a.apex(flange ? 1 : (k + .5) / n, flange), s[j0 + k + 1], s[j0 + k]);
        return;
      }
      let i = 0, j = 0;
      while (i < m || j < n) {
        const step = (2 * i + 1) * n - (2 * j + 1) * m;
        const u = r[i0 + i], v = s[j0 + j];
        if (step < 0) mesh.tri(u, r[i0 + ++i], v);
        else if (step > 0) mesh.tri(u, s[j0 + ++j], v);
        else mesh.quad(u, r[i0 + ++i], s[j0 + ++j], v);
      }
    };
    // Refine a curved cut at the bottom of a return on its own. It has
    // no reason to send narrow bands of facets through the painted skin.
    const reliefWall = (a, b, relief) => {
      const u = a.wall, v = b.wall;
      const top = [a.ids.at(-2), b.ids.at(-2)];
      const blend = (p, q, t) => vAdd(p, vScale(vSub(q, p), t));
      const bottom = [a.ids.at(-1)];
      function part(x, p, y, q, depth) {
        const t = (x + y) / 2, start = blend(u.last, v.last, t), dir = vNorm(blend(u.run, v.run, t));
        const pos = vAdd(start, vScale(dir, relief(start, dir, u.depth * (1 - t) + v.depth * t)));
        if (depth === 4 || vLen(vSub(pos, blend(p, q, .5))) < .00012) return;
        part(x, p, t, pos, depth + 1);
        bottom.push(mesh.v(pos, blend(u.nrm, v.nrm, t), u.inner, u.ao * .26));
        part(t, pos, y, q, depth + 1);
      }
      part(0, u.tip, 1, v.tip, 0);
      bottom.push(b.ids.at(-1));
      const split = bottom.length >> 1;
      for (let j = 1; j < bottom.length; j++) mesh.tri(top[j <= split ? 0 : 1], bottom[j - 1], bottom[j]);
      mesh.tri(top[0], bottom[split], top[1]);
    };
    const sockets = new Map();
    for (let i = 0; i + (closed ? 0 : 1) < n; i++) {
      const r = rows[i], s = rows[(i + 1) % n];
      const a = r?.outgoing ?? r, b = s?.incoming ?? s;
      if (!a || !b || !edge(i)?.r) continue;
      if (a.apex && b.apex) continue;
      const station = (pts[i].p[0] + pts[(i + 1) % n].p[0]) * .5;
      const socket = edge(i).sockets?.find(q => q.from <= station && station < q.to);
      link(a, b, false);
      if (edge(i).returnSkin) continue;
      if (socket) {
        if (!sockets.has(socket)) sockets.set(socket, [a.ids.slice(a.segs + 1)]);
        sockets.get(socket).push(b.ids.slice(b.segs + 1));
      } else if (a.wall && b.wall) reliefWall(a, b, edge(i).relief);
      else link(a, b, true);
    }
    for (let i = 0; i < n; i++) {
      const st = edge(i);
      if (!st?.returnSkin || st === edge((i + n - 1) % n)) continue;
      const land = [];
      let j = i;
      do {
        land.push({ point: pts[j], row: rows[j] });
        if (edge(j) !== st) break;
        j = (j + 1) % n;
      } while (j !== i);
      st.returnSkin(mesh, land.reverse());
    }
    for (const [socket, strip] of sockets) socketInReturn(mesh, strip, socket);
  }
}

// Loop text: u, v in 1e-6 of the parameter, then the edge style; first differences.
function decodeLoop(data) {
  const out = [];
  let u = 0, v = 0;
  for (let i = 0; i < data.length; i += 3) { u += data[i]; v += data[i + 1]; out.push([u * 1e-6, v * 1e-6, data[i + 2]]); }
  return out;
}
function decodePanel({ net, flip, faces }) {
  return {
    surface: new BicubicSurface(net),
    flip,
    faces: faces.map(([outer, ...holes]) => ({ outer: decodeLoop(outer), holes: holes.map(decodeLoop) })),
  };
}

export { boundaryFrames, prepareJoints, decodePanel, emitInlay, rollEdges, emitSkin };
