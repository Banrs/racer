// Triangulate in the parameter plane, then choose density and diagonals
// on the car. Trims are mandatory edges and never pick up grid crossings.
import { vDot, vSub, vAdd, vScale, vNorm, vCross, clamp } from './cad.js';

const next = e => (e % 3 === 2 ? e - 2 : e + 1);
const prev = e => (e % 3 === 0 ? e + 2 : e - 1);
const orient = (a, b, c) => (b.u - a.u) * (c.v - a.v) - (b.v - a.v) * (c.u - a.u);

// When the quadrilateral is cyclic keep the current diagonal. Avoid
// repeatedly swapping the diagonals of a rectangular lattice.
function encroaches(a, b, c, d) {
  const x = a.u - d.u,
    y = a.v - d.v,
    i = b.u - d.u,
    j = b.v - d.v;
  const k = c.u - d.u,
    l = c.v - d.v;
  const p = (x * x + y * y) * (i * l - j * k);
  const q = (i * i + j * j) * (k * y - l * x);
  const r = (k * k + l * l) * (x * j - y * i);
  return p + q + r > 1e-12 * (Math.abs(p) + Math.abs(q) + Math.abs(r));
}

// Half edges. Each triplet is counterclockwise, and the link across an
// edge is -1 at a cut. All three indices of a triangle remain consecutive.
class Triangulation {
  constructor() {
    this.vertex = [
      { u: -4, v: -4 },
      { u: 7, v: -4 },
      { u: -4, v: 7 },
    ];
    this.start = [0, 1, 2];
    this.opposite = [-1, -1, -1];
    this.stack = [];
    this.last = 0;
    this.live = [];
  }
  put(e, i) {
    this.start[e] = i;
    this.vertex[i].edge = e;
  }
  link(e, f) {
    this.opposite[e] = f;
    if (f >= 0) this.opposite[f] = e;
  }
  flip(e, f) {
    const a = next(e),
      b = prev(e),
      c = next(f),
      d = prev(f);
    const p = this.start,
      t = this.opposite;
    const ab = p[e],
      ba = p[f],
      l = p[b],
      r = p[d];
    const bc = t[a],
      ca = t[b],
      ad = t[c],
      db = t[d];
    this.put(e, l);
    this.put(a, r);
    this.put(b, ba);
    this.put(f, r);
    this.put(c, l);
    this.put(d, ab);
    this.link(a, db);
    this.link(b, bc);
    this.link(c, ca);
    this.link(d, ad);
  }
  insert(point) {
    const p = this.start,
      t = this.opposite,
      v = this.vertex;
    let e = this.last;
    for (let j = 0; ; j++) {
      if (e < 0 || j > p.length) throw new Error('Invalid panel triangulation');
      const a = next(e),
        b = prev(e);
      if (orient(v[p[e]], v[p[a]], point) < -1e-17) e = t[e];
      else if (orient(v[p[a]], v[p[b]], point) < -1e-17) e = t[a];
      else if (orient(v[p[b]], v[p[e]], point) < -1e-17) e = t[b];
      else break;
    }
    const i = v.push(point) - 1,
      j = next(e),
      k = prev(e),
      h = p.length;
    const a = p[e],
      b = p[j],
      c = p[k];
    this.put(h, b);
    this.put(h + 1, c);
    this.put(h + 2, i);
    this.put(h + 3, c);
    this.put(h + 4, a);
    this.put(h + 5, i);
    this.put(k, i);
    this.link(h, t[j]);
    this.link(h + 3, t[k]);
    this.link(j, h + 2);
    this.link(k, h + 4);
    this.link(h + 1, h + 5);
    const check = this.stack;
    check.push(e, h, h + 3);
    while (check.length) {
      const q = check.pop(),
        r = t[q];
      if (r < 0) continue;
      const x = v[p[q]],
        y = v[p[r]],
        z = v[p[prev(r)]];
      if (x.to === p[r] || y.to === p[q]) continue;
      if (encroaches(x, y, point, z) && orient(point, z, y) > 0 && orient(z, point, x) > 0) {
        this.flip(q, r);
        check.push(next(q), prev(r));
      }
    }
    this.last = point.edge;
    return i;
  }
  // Recover a trim segment by walking along it, exchanging crossing
  // diagonals of convex quadrilaterals until its ends are neighbours.
  constrain(i, j) {
    const p = this.start,
      t = this.opposite,
      v = this.vertex;
    const a = v[i],
      b = v[j];
    for (let iter = 0; iter < 512; iter++) {
      let q = a.edge;
      do {
        if (p[next(q)] === j) {
          return q;
        }
        if (orient(a, v[p[next(q)]], b) > 0 && orient(a, b, v[p[prev(q)]]) > 0) break;
        q = t[prev(q)];
      } while (q >= 0 && q !== a.edge);
      let e = next(q),
        exchanged = false;
      for (let k = 0; k < p.length; k++) {
        const f = t[e];
        if (f < 0) break;
        const x = v[p[e]],
          y = v[p[f]],
          c = v[p[prev(e)]],
          d = v[p[prev(f)]];
        if (
          orient(c, d, y) > 1e-16 &&
          orient(d, c, x) > 1e-16 &&
          (c === a || d === b || orient(a, b, c) * orient(a, b, d) >= 0)
        ) {
          this.flip(e, f);
          exchanged = true;
          break;
        }
        if (d === b) break;
        e = orient(a, b, d) > 0 ? next(f) : prev(f);
      }
      if (!exchanged) break;
    }
    throw new Error('Could not recover trim from ' + [a.u, a.v, b.u, b.v]);
  }
  boundary(loops) {
    const v = this.vertex;
    for (const l of loops)
      for (let i = 0; i < l.length; i++) {
        const a = l[i],
          b = l[(i + 1) % l.length];
        this.constrain(a, b);
        v[a].to = b;
      }
  }
  interior(loops) {
    // Remove adjacencies across all trims at once. The region on the
    // left of the anticlockwise outline is connected up to its holes.
    const first = this.constrain(loops[0][0], loops[0][1]);
    const v = this.vertex,
      t = this.opposite,
      p = this.start,
      live = this.live;
    for (let e = 0; e < p.length; e++) {
      if (v[p[e]].to === p[next(e)]) {
        t[t[e]] = -1;
        t[e] = -1;
      }
    }
    const check = [Math.floor(first / 3)];
    while (check.length) {
      const i = check.pop();
      if (live[i]) continue;
      live[i] = true;
      for (let j = 3 * i; j < 3 * i + 3; j++) if (t[j] >= 0) check.push(Math.floor(t[j] / 3));
    }
  }
}

// Squared length in a local sizing field. On a circular arc the normal
// difference dotted with the chord is eight times the mid-chord sag.
function metric(a, b) {
  const d = vSub(b.p, a.p),
    n = vSub(b.n, a.n);
  return Math.max(vDot(d, d) / 0.037 ** 2, Math.abs(vDot(d, n)) / (0.00015 * 8), vDot(n, n) / 0.21 ** 2);
}
function error(a, b, mid) {
  const d = vSub(b.p, a.p),
    m = vSub(mid.p, a.p);
  // A spline need not have constant speed. Interpolate at the actual
  // fraction of the chord, especially around tightly rolled edges.
  const t = clamp(vDot(m, d) / Math.max(1e-24, vDot(d, d)), 0, 1);
  const dist = Math.abs(vDot(mid.n, vSub(m, vScale(d, t))));
  const n = vNorm(vAdd(vScale(a.n, 1 - t), vScale(b.n, t)));
  const dn = vSub(n, mid.n);
  // A small angular error in a shallow crown moves a long highlight.
  // Spend the finer normal spacing there and bound sag on rolled lips.
  const turn = vSub(b.n, a.n);
  const limit = .003 + .004 * Math.min(1, vDot(turn, turn) / .058 ** 2);
  return Math.max(dist / .00015, Math.sqrt(vDot(dn, dn)) / limit, metric(a, b));
}

// Subdivide only where the surface turns. Test longitudinal and
// transverse spans separately so a narrow roll can be a single long
// strip without spreading fine stations across a whole bonnet.
function seed(dt, loops, sample, pitch) {
  const v = dt.vertex,
    ext = loops[0].map(i => v[i]);
  const xs = ext.map(p => p.u),
    ys = ext.map(p => p.v);
  const u0 = Math.min(...xs),
    u1 = Math.max(...xs),
    v0 = Math.min(...ys),
    v1 = Math.max(...ys);
  const n = 128;
  const bins = Array.from({ length: n }, () => []);
  const bin = y => clamp(Math.floor((n * (y - v0)) / (v1 - v0)), 0, n - 1);
  const edgeSet = [];
  for (const loop of loops)
    for (const i of loop) {
      const a = v[i],
        b = v[a.to],
        lo = Math.min(a.v, b.v),
        hi = Math.max(a.v, b.v);
      const edge = { a, b, lo, hi };
      edgeSet.push(edge);
      for (let k = bin(lo); k <= bin(hi); k++) bins[k].push(edge);
    }
  const inside = (x, y) => {
    let inFace = false;
    for (const { a, b, lo, hi } of bins[bin(y)]) {
      if (y >= lo && y < hi && x < a.u + ((y - a.v) * (b.u - a.u)) / (b.v - a.v)) inFace = !inFace;
    }
    return inFace;
  };
  // Narrow reflector strips and lens sheets have separate trim loops
  // at each optical element. Place whole courses only inside the strip.
  // This avoids evaluating the extrapolated reflector outside its housing.
  if (pitch) {
    const rows = Math.ceil((v1 - v0) / pitch);
    for (let i = 0; i < rows; i++) {
      const y = v0 + ((i + .5) / rows) * (v1 - v0);
      const near = edgeSet.filter(e => e.lo <= y + pitch && e.hi >= y - pitch);
      const clear = x => near.every(({ a, b }) => {
        const s = b.u - a.u, t = b.v - a.v;
        const u = x - a.u, v = y - a.v;
        const q = clamp((u * s + v * t) / (s * s + t * t), 0, 1);
        return (u - q * s) ** 2 + (v - q * t) ** 2 > (pitch * .44) ** 2;
      });
      for (let x = u0 + (i % 2) * pitch * .5; x < u1; x += pitch)
        if (inside(x, y) && clear(x)) dt.insert(sample(x, y));
    }
    return;
  }
  const stations = new Set();
  const steps = 65536,
    cache = new Map();
  const dx = (u1 - u0) / steps,
    dy = (v1 - v0) / steps;
  const at = (i, j) => {
    const k = i * (steps + 1) + j;
    let f = cache.get(k);
    if (f === undefined) {
      f = sample(u0 + i * dx, v0 + j * dy);
      cache.set(k, f);
    }
    return f;
  };
  function split(i, j, w, h, edges) {
    const x = i + w / 2,
      y = j + h / 2,
      right = i + w,
      bottom = j + h;
    const p = at(x, y);

    const a = at(i, j),
      b = at(right, j),
      c = at(right, bottom),
      d = at(i, bottom);
    const u = at(x, j),
      r = at(right, y),
      s = at(x, bottom),
      t = at(i, y);
    const du = Math.max(error(a, b, u), error(t, r, p), error(d, c, s));
    const dv = Math.max(error(a, d, t), error(u, s, p), error(b, c, r));
    let across = w > 2 && du > 1.69,
      down = h > 2 && dv > 1.69;
    if (edges.length) {
      // Grade the spacing in the first row beside a cut. Leave a
      // close pitch on tiny details local to the opening.
      const spanU = vSub(t.p, r.p),
        spanV = vSub(s.p, u.p);
      const x2 = vDot(spanU, spanU),
        y2 = vDot(spanV, spanV);
      for (const { a, b } of edges) {
        const edge = vSub(a.p, b.p),
          scale = Math.max(0.0039 ** 2, vDot(edge, edge));
        const ux = (a.u - b.u) / (w * dx),
          vy = (a.v - b.v) / (h * dy);
        if (ux * ux + vy * vy > 0.147) continue;
        if (x2 > scale * 5.8 && w > 2) across = true;
        if (y2 > scale * 5.8 && h > 2) down = true;
      }
    }
    if (!across && !down && w > 2 && h > 2 && !edges.length) {
      // A diagonal can run across two curvatures. Refine the coarser
      // course here instead of scattering midpoints across the strip.
      if (Math.min(du, dv) > .19 && Math.min(error(a, c, p), error(b, d, p)) > 1.13) {
        if (du >= dv) across = true; else down = true;
      }
    }
    if (across || down) {
      const stepX = across ? w / 2 : w,
        stepY = down ? h / 2 : h;
      for (let m = i; m < right; m += stepX)
        for (let l = j; l < bottom; l += stepY) {
          if (!edges.length) {
            split(m, l, stepX, stepY, edges);
            continue;
          }
          const left = u0 + m * dx,
            top = v0 + l * dy;
          const subset = edges.filter(
            ({ a, b, lo, hi }) =>
              lo <= top + stepY * dy && hi >= top && Math.min(a.u, b.u) <= left + stepX * dx && Math.max(a.u, b.u) >= left,
          );
          if (subset.length || inside(left + stepX * dx * 0.5, top + stepY * dy * 0.5)) split(m, l, stepX, stepY, subset);
        }
    } else {
      // Keep the sample rows continuous through changes of pitch. At
      // the cut use the actual trim stations as the boundary row.
      for (const q of [a, b, c, d]) {
        if (stations.has(q) || !inside(q.u, q.v)) continue;
        let clear = true;
        const du = dx * w, dv = dy * h;
        for (let k = bin(q.v - dv * .55); k <= bin(q.v + dv * .55) && clear; k++) {
          for (const { a, b, lo, hi } of bins[k]) {
            if (lo > q.v + dv * .55 || hi < q.v - dv * .55) continue;
            const ax = (a.u - q.u) / du, ay = (a.v - q.v) / dv;
            const bx = (b.u - a.u) / du, by = (b.v - a.v) / dv;
            const f = clamp(-(ax * bx + ay * by) / (bx * bx + by * by), 0, 1);
            if ((ax + bx * f) ** 2 + (ay + by * f) ** 2 < .55 ** 2) { clear = false; break; }
          }
        }
        if (clear) stations.add(q);
      }
    }
  }
  split(0, 0, steps, steps, edgeSet);
  for (const q of stations) dt.insert(q);
}

// Prefer the shorter diagonal in the surface metric. In tight features
// the least distorted diagonal in parameter space may even turn a
// triangle inside out in three dimensions.
function relax(dt, flip) {
  const { start: p, opposite: t, vertex: v, live } = dt;
  const shape = (a, b) => {
    const d = vSub(a.p, b.p),
      n = vSub(a.n, b.n);
    return vDot(d, d) / 0.03 ** 2 + vDot(n, n) / 0.155 ** 2;
  };
  const quality = (a, b, c) => {
    const m = vCross(vSub(b.p, a.p), vSub(c.p, a.p));
    const l = 1 / Math.sqrt(Math.max(1e-34, vDot(m, m)));
    const x = vDot(m, a.n),
      y = vDot(m, b.n),
      z = vDot(m, c.n);
    return (flip ? -Math.max(x, y, z) : Math.min(x, y, z)) * l;
  };
  for (let pass = 0; pass < 6; pass++) {
    let changed = false;
    for (let e = 0; e < p.length; e++) {
      const f = t[e];
      if (f < e || !live[Math.floor(e / 3)]) continue;
      const a = v[p[e]],
        b = v[p[f]],
        c = v[p[prev(e)]],
        d = v[p[prev(f)]];
      if (orient(c, d, b) <= 1e-16 || orient(d, c, a) <= 1e-16) continue;
      const before = Math.min(quality(a, b, c), quality(b, a, d));
      const after = Math.min(quality(c, d, b), quality(d, c, a));
      const ab = shape(a, b),
        cd = shape(c, d);
      const ac = shape(a, c),
        bc = shape(b, c),
        ad = shape(a, d),
        bd = shape(b, d);
      const x = (ac + bc - ab) / Math.sqrt(Math.max(1e-24, ac * bc)) + (ad + bd - ab) / Math.sqrt(Math.max(1e-24, ad * bd));
      const y = (ac + ad - cd) / Math.sqrt(Math.max(1e-24, ac * ad)) + (bc + bd - cd) / Math.sqrt(Math.max(1e-24, bc * bd));
      const delta = (metric(a, b) - metric(c, d)) / (metric(a, b) + metric(c, d) + 0.13);
      // Keep the longitudinal and transverse edges on the regular
      // spans. Prefer a consistent split between near-equal diagonals.
      const along = (a, b) => a.u === b.u || a.v === b.v ? 1.05 : .65 * Math.sign((b.u - a.u) * (b.v - a.v));
      const flow = along(c, d) - along(a, b);
      const da = vSub(a.p, b.p), db = vSub(c.p, d.p);
      const d1 = vDot(da, da), d2 = vDot(db, db);
      const length = (d1 - d2) / (d1 + d2 + 1e-14);
      if (Math.min(after, 0.94) > Math.min(before, 0.94) + 0.00001 || (after >= 0.94 && y - x + delta * .63 + length * 1.8 + flow > .012)) {
        dt.flip(e, f);
        changed = true;
      }
    }
    if (!changed) break;
  }
}

// Split the two triangles incident on an interior edge, with a new
// position and tangent evaluated directly on the spline.
function divide(dt, e, mid) {
  const { start: p, opposite: t, live } = dt;
  const f = t[e],
    a = p[e],
    b = p[f],
    c = p[prev(e)],
    d = p[prev(f)];
  const x = dt.vertex.push(mid) - 1,
    h = p.length;
  // a-b-c, b-a-d become a-x-c, b-x-d, x-b-c, x-a-d
  dt.put(next(e), x);
  dt.put(next(f), x);
  dt.put(h, x);
  dt.put(h + 1, b);
  dt.put(h + 2, c);
  dt.put(h + 3, x);
  dt.put(h + 4, a);
  dt.put(h + 5, d);
  dt.link(h + 1, t[next(e)]);
  dt.link(h + 4, t[next(f)]);
  dt.link(e, h + 3);
  dt.link(f, h);
  dt.link(next(e), h + 2);
  dt.link(next(f), h + 5);
  live[h / 3] = true;
  live[h / 3 + 1] = true;
}

// Relax the sampling lattice on the original skin. Never average the
// mesh positions or normals. Boundary and junction stations stay fixed.
function distribute(dt, sample, flip) {
  const { start: p, opposite: t, vertex: v, live } = dt;
  for (let i = 3; i < v.length; i++) {
    const a = v[i];
    if (a.to !== undefined) continue;
    let e = a.edge;
    if (!live[Math.floor(e / 3)]) continue;
    let same = 0;
    let du = 0,
      dv = 0,
      count = 0;
    do {
      const b = v[p[next(e)]];
      if (a.u === b.u || a.v === b.v) same++;
      du += b.u - a.u;
      dv += b.v - a.v;
      count++;
      e = t[prev(e)];
    } while (e >= 0 && e !== a.edge);
    if (e < 0 || same >= 3) continue;
    const u = a.u + (0.67 * du) / count,
      w = a.v + (0.67 * dv) / count;
    if (Math.abs(a.u - u) + Math.abs(a.v - w) < 1e-8) continue;
    const m = sample(u, w);
    if (metric(a, m) > 0.17) continue;
    let ok = true;
    do {
      const b = v[p[next(e)]],
        c = v[p[prev(e)]];
      if (orient(m, b, c) < 0.42 * orient(a, b, c)) {
        ok = false;
        break;
      }
      const q = vCross(vSub(b.p, m.p), vSub(c.p, m.p));
      if (vDot(q, m.n) * (flip ? -1 : 1) < 0.92 * Math.sqrt(vDot(q, q))) {
        ok = false;
        break;
      }
      e = t[prev(e)];
    } while (e !== a.edge);
    if (ok) {
      m.edge = a.edge;
      v[i] = m;
    }
  }
}

function improve(dt, sample, flip) {
  const { start: p, opposite: t, vertex: v, live } = dt;
  const test = new Map();
  for (let pass = 0; pass < 6; pass++) {
    relax(dt, flip);
    const up = [];
    for (let e = 0; e < p.length; e++) {
      const f = t[e];
      if (f < e || !live[Math.floor(e / 3)]) continue;
      const a = v[p[e]],
        b = v[p[f]];
      const d = vSub(b.p, a.p);
      if (vDot(d, d) < 0.0004 ** 2) continue;
      const key = Math.min(p[e], p[f]) * 1e7 + Math.max(p[e], p[f]);
      if (test.has(key) && test.get(key) === null) continue;
      let m = test.get(key);
      if (m === undefined) {
        m = sample((a.u + b.u) * 0.5, (a.v + b.v) * 0.5);
        m.score = error(a, b, m);
        if (m.score < 1.13) m = null;
        test.set(key, m);
      }
      if (m) up.push({ e, f, m });
    }
    if (!up.length) break;
    up.sort((a, b) => b.m.score - a.m.score);
    const taken = new Uint8Array(p.length / 3);
    let changed = 0;
    for (const { e, f, m } of up) {
      const i = Math.floor(e / 3),
        j = Math.floor(f / 3);
      if (taken[i] || taken[j]) continue;
      const a = v[p[prev(e)]],
        b = v[p[prev(f)]];
      if (Math.min(metric(a, m), metric(b, m)) < 0.025 && m.score < 2.2) continue;
      divide(dt, e, m);
      taken[i] = taken[j] = 1;
      changed++;
    }
    if (!changed) return;
  }
  relax(dt, flip);
}

// A very slender triangle in the parameter plane can fold across a
// curved chord even when the normal interpolation error is small. Split
// its longest free edge and reconsider the diagonals in the new patch.
// Never move trim points or reverse a single face to conceal a fold.
function resolveFolds(dt, sample, flip) {
  const { start: p, opposite: t, vertex: v, live } = dt;
  const sign = flip ? -1 : 1;
  for (let pass = 0; pass < 6; pass++) {
    let divided = 0;
    for (let i = 0, end = p.length; i < end; i += 3) {
      if (!live[i / 3]) continue;
      const a = v[p[i]], b = v[p[i + 1]], c = v[p[i + 2]];
      const face = vCross(vSub(b.p, a.p), vSub(c.p, a.p));
      if (sign * vDot(face, vAdd(vAdd(a.n, b.n), c.n)) > 0) continue;
      let edge = -1, length = 0;
      for (let j = i; j < i + 3; j++) {
        if (t[j] < 0) continue;
        const d = vSub(v[p[j]].p, v[p[next(j)]].p);
        const size = vDot(d, d);
        if (size > length) {
          length = size;
          edge = j;
        }
      }
      if (edge < 0) continue;
      const x = v[p[edge]], y = v[p[next(edge)]];
      divide(dt, edge, sample((x.u + y.u) / 2, (x.v + y.v) / 2));
      divided++;
    }
    if (!divided) return;
    relax(dt, flip);
  }
}

function surfaceMesh(rings, sample, emit, flip, pitch) {
  const dt = new Triangulation();
  const loops = rings.map(ring => ring.map(f => dt.insert(f)));
  dt.boundary(loops);
  seed(dt, loops, sample, pitch);
  dt.interior(loops);
  for (let i = 0; i < 2; i++) {
    relax(dt, flip);
    distribute(dt, sample, flip);
  }
  if (!pitch) improve(dt, sample, flip);
  resolveFolds(dt, sample, flip);
  const { start, vertex, live } = dt;
  for (let i = 0; i < start.length; i += 3) {
    if (live[i / 3]) emit(vertex[start[i]], vertex[start[i + 1]], vertex[start[i + 2]]);
  }
}

export { surfaceMesh };
