// The ground of the venues: earthworks and paving, worked out on the CPU before the land is baked (terraingen.js).
//
// Pads: under every stand and paddock the land is brought to the building's own level, with a level promenade behind it,
// and graded back into the natural slope over a distance that suits the difference in height.
// Paving: at the surveyed circuits the paddocks, service roads, car parks and paths beyond the barriers come from the
// orthophotos (tools/reconstruction/landcover.py); at the first circuit from its own plan (venue.paving).
import { clamp } from '../../core/math.js';
import { gsWorld } from '../trackside/grandstands.js';
import { planLodge, pitPlan, venueStands, frameAt } from '../trackside/placing.js';
import { pt } from '../geom.js';

const PROMENADE = 13;                     // paved behind a stand (m)
const REACH = 50;                         // how far beyond a pad's edge the land is graded at most (m)
const ASPHALT = 0, SLABS = 1;             // paving

// A pad: quads of four [x, y, z] corners around, paved with `kind` (null: grass).
function pads(track, pits) {
  const out = [];
  for (const { B } of venueStands(track)) {
    const quads = [], back = B.K.depth + (B.K.roof ? PROMENADE : 3), at = (k, l) => { const p = gsWorld(B, k, l), i = clamp(Math.round(k), 0, B.nb); return [p[0], B.st[i].g - 0.04, p[2]]; };
    // (a bay's length past either end: the stairs come down there)
    const end = (k, l) => {
      if (k >= 0 && k <= B.nb) return at(k, l);
      const p = at(k < 0 ? 0 : B.nb, l), q = at(k < 0 ? 1 : B.nb - 1, l);
      return [2 * p[0] - q[0], p[1], 2 * p[2] - q[2]];
    };
    for (let k = -1; k <= B.nb; k++) quads.push([end(k, -2.6), end(k + 1, -2.6), end(k + 1, back), end(k, back)]);
    out.push({ quads, kind: SLABS });
  }
  const lodge = planLodge(track);
  if (lodge) out.push({ quads: lodge.quads, kind: SLABS });
  if (pits) {
    const { F, a0, a1, deep } = pits;
    const quads = [];
    for (let a = a0 - 14; a < a1 + 34; a += 12) quads.push([pt(F, a, 44, 0), pt(F, a + 12, 44, 0), pt(F, a + 12, deep, 0), pt(F, a, deep, 0)].map((p) => [p[0], p[1] - 0.04, p[2]]));
    out.push({ quads, kind: ASPHALT });
  }
  return out;
}

// Signed distance from (x, z) to a convex quad (negative inside) and the height of its plane there.
function quadAt(Q, x, z, o) {
  const E = Q.edges;
  let d = -Infinity, near = Infinity;
  for (let i = 0; i < 20; i += 5) {
    const ax = x - E[i], az = z - E[i + 1], ex = E[i + 2], ez = E[i + 3], out = ax * ez - az * ex;      // (along and across a unit edge)
    d = Math.max(d, out);
    const t = clamp(ax * ex + az * ez, 0, E[i + 4]), nx = ax - ex * t, nz = az - ez * t;
    near = Math.min(near, nx * nx + nz * nz);
  }
  o.d = d > 0 ? Math.sqrt(near) : d;
  // (the plane runs on at most as far as the quad's own corners reach)
  o.y = clamp(Q.y + Q.gx * (x - Q.cx) + Q.gz * (z - Q.cz), Q.lo, Q.hi);
}
function plane(p) {
  const c = [0, 1, 2].map((i) => (p[0][i] + p[1][i] + p[2][i] + p[3][i]) / 4);
  const u = [0, 1, 2].map((i) => p[1][i] + p[2][i] - p[0][i] - p[3][i]), v = [0, 1, 2].map((i) => p[2][i] + p[3][i] - p[0][i] - p[1][i]);
  const det = u[0] * v[2] - u[2] * v[0], ys = p.map((q) => q[1]);
  // each side: a corner, the unit way along it that has the quad's inside on its left, and its length
  const edges = Float64Array.from(p.flatMap((A, i) => {
    const B = p[(i + 1) & 3], [a, b] = det > 0 ? [A, B] : [B, A], ex = b[0] - a[0], ez = b[2] - a[2], len = Math.hypot(ex, ez) || 1e-6;
    return [a[0], a[2], ex / len, ez / len, len];
  }));
  return { p, cx: c[0], y: c[1], cz: c[2], gx: (u[1] * v[2] - v[1] * u[2]) / det, gz: (u[0] * v[1] - v[0] * u[1]) / det, lo: Math.min(...ys), hi: Math.max(...ys), edges };
}

// Calls fn(index, x, z) for every texel of a res x res raster within `reach` of the quad.
function texels(Q, T, res, reach, fn) {
  const step = T.nearSize / res, col = (v, o) => (v - o) / step - 0.5, xs = Q.p.map((q) => q[0]), zs = Q.p.map((q) => q[2]);
  const x0 = Math.max(0, Math.ceil(col(Math.min(...xs) - reach, T.nearOrigin[0]))), x1 = Math.min(res - 1, Math.floor(col(Math.max(...xs) + reach, T.nearOrigin[0])));
  const z0 = Math.max(0, Math.ceil(col(Math.min(...zs) - reach, T.nearOrigin[1]))), z1 = Math.min(res - 1, Math.floor(col(Math.max(...zs) + reach, T.nearOrigin[1])));
  for (let j = z0; j <= z1; j++) for (let i = x0; i <= x1; i++) fn(j * res + i, T.nearOrigin[0] + (i + 0.5) * step, T.nearOrigin[1] + (j + 0.5) * step);
}

// Decode two rows at a time in survey order (opposite world Z). Each nibble
// is the difference from the row above, in fifteenths of paved coverage.
function* photographed(h, T, res, paving) {
  const { nx, ny, x0, y0, spacing } = h.paved, stride = (nx + 1) >> 1, [ox, oy] = h.offset;
  const step = T.nearSize / res, rows = [new Uint8Array(nx), new Uint8Array(nx)];
  const cols = Float64Array.from({ length: res }, (_, i) => (T.nearOrigin[0] + (i + 0.5) * step + ox - x0) / spacing - 0.5);
  let row = 0;
  for (let j = res - 1; j >= 0; j--, yield) {
    const z = T.nearOrigin[1] + (j + 0.5) * step, v = (oy - z - y0) / spacing - 0.5, y = Math.floor(v);
    if (y < 0 || y >= ny - 1) continue;
    for (; row <= y + 1; row++) {
      const dst = rows[row & 1], prev = rows[1 - (row & 1)];
      for (let i = 0; i < nx; i++) {
        const b = h.pavedBytes[row * stride + (i >> 1)];
        dst[i] = (prev[i] + (i & 1 ? b >> 4 : b)) & 15;
      }
    }
    const a = rows[y & 1], b = rows[1 - (y & 1)], g = v - y;
    for (let i = 0; i < res; i++) {
      const x = Math.floor(cols[i]), f = cols[i] - x;
      if (x < 0 || x >= nx - 1) continue;
      const cover = (a[x] * (1 - f) + a[x + 1] * f) * (1 - g) + (b[x] * (1 - f) + b[x + 1] * f) * g;
      paving[(j * res + i) * 2] = Math.round(cover / 15 * 255);
    }
  }
}

// { pads: Float32Array of [height, metres outside the pad] over the near map's texels, paving: Uint8Array of [share paved,
// kind], pavingRes } for the extents T (terraingen.js TERRAIN).
// (a job: core/pieces.js)
function* layGrounds(track, T) {
  const res = T.nearRes, pavingRes = Math.min(4096, Math.max(res, Math.round(T.nearSize / 2.5)));
  const level = new Float32Array(res * res * 2), paving = new Uint8Array(pavingRes * pavingRes * 2), o = {};
  // Only the promenade and pits need weights. Allocate strips on first contact.
  const weights = new Array(Math.ceil(res * res / 64));
  for (let i = 1; i < level.length; i += 2) level[i] = 1e3;
  const step = T.nearSize / pavingRes, photo = track.def.env.heightfield;
  yield;
  if (photo?.pavedBytes) yield* photographed(photo, T, pavingRes, paving);
  // (one half lies on the edge itself, whatever the texel)
  const lay = (Q, kind) => texels(Q, T, pavingRes, 2 * step, (q, x, z) => {
    quadAt(Q, x, z, o);
    const v = Math.round(255 * clamp(0.5 - o.d / (2 * step), 0, 1));
    paving[q * 2] = Math.max(paving[q * 2], v);
    if (v > 100) paving[q * 2 + 1] = kind * 255;
  });
  // Modelled hard surfaces hide the terrain, but grass roots sample this map.
  // Keep their footprint paved without grading the surveyed road again.
  const pits = pitPlan(track);
  if (pits) {
    const { F, a0, a1, lane: [start, end] } = pits;
    const pave = (a, b, l, r) => lay(plane([pt(F, a, l, 0), pt(F, b, l, 0), pt(F, b, r, 0), pt(F, a, r, 0)]), ASPHALT);
    if (!track.surveyRoad) pave(start, end, 9.8, 82);
    else pave(a0 - 1, a1 + 1, 25.5, 46);
  }
  for (const pad of pads(track, pits)) for (const p of pad.quads) {
    const Q = plane(p);
    // Where pads meet, or stand near one another, each counts by its nearness.
    texels(Q, T, res, REACH, (q, x, z) => {
      quadAt(Q, x, z, o);
      const strip = weights[q >> 6] ??= new Float64Array(64);
      const d = Math.max(0, o.d), near = 0.4 + d, w = 1 / (near * near * near * near), had = strip[q & 63];
      level[q * 2] = (level[q * 2] * had + o.y * w) / (had + w);
      level[q * 2 + 1] = Math.min(level[q * 2 + 1], d);
      strip[q & 63] = had + w;
    });
    lay(Q, pad.kind);
    yield;
  }
  // the first circuit's plan, in metres along the start straight and to the left of it: areas and roads of a width
  const F = frameAt(track, 0), at = ([a, l]) => pt(F, a, l, 0);
  for (const { area, road, width = 6, kind = ASPHALT } of track.def.venue.paving || []) {
    if (area) lay(plane(area.map(at)), kind);
    for (let i = 0; road && i + 1 < road.length; i++) {
      const [a, b] = [road[i], road[i + 1]], n = Math.hypot(b[0] - a[0], b[1] - a[1]), t = [(b[0] - a[0]) / n, (b[1] - a[1]) / n], w = width / 2, e = w * 0.6;
      const c = (p, s, k) => at([p[0] + t[0] * e * s - t[1] * w * k, p[1] + t[1] * e * s + t[0] * w * k]);
      lay(plane([c(a, -1, -1), c(b, 1, -1), c(b, 1, 1), c(a, -1, 1)]), kind);
    }
  }
  return { pads: level, paving, pavingRes };
}

export { layGrounds };
