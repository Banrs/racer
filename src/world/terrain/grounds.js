// The ground of the venues: earthworks and paving, worked out on the CPU before the land is baked (terraingen.js).
//
// Pads: under every stand and paddock the land is brought to the building's own level, with a level promenade behind it,
// and graded back into the natural slope over a distance that suits the difference in height.
// Paving: at the surveyed circuits the paddocks, service roads, car parks and paths beyond the barriers come from the
// orthophotos (tools/reconstruction/landcover.py); at the first circuit from its own plan (venue.paving).
import { clamp } from '../../core/math.js';
import { gsWorld } from '../trackside/grandstands.js';
import { planLodge, venueStands, frameAt, shift } from '../trackside/placing.js';
import { pt } from '../geom.js';

const PROMENADE = 13;                     // paved behind a stand (m)
const REACH = 50;                         // how far beyond a pad's edge the land is graded at most (m)
const ASPHALT = 0, SLABS = 1;             // paving

// A pad: quads of four [x, y, z] corners around, paved with `kind` (null: grass).
function pads(track) {
  const out = [], V = track.def.venue;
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
  const garage = track.surveyRoad?.garage;
  if (V.pits) {
    const F = garage ? shift(garage, 0, -27) : frameAt(track, 0, true), a0 = garage ? 0 : V.pits.a0, a1 = garage ? garage.length : V.pits.a1, deep = V.pits.paddock || 78;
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

// The photographs' paving, 0 .. 1, at a world point: { at(x, z) }. Two cells to a byte, each row's difference from the one
// before it, in fifteenths.
function photographed(h) {
  if (!h?.pavedBytes) return null;
  const { nx, ny, x0, y0, spacing } = h.paved, row = (nx + 1) >> 1, a = new Uint8Array(nx * ny), [ox, oy] = h.offset;
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const b = h.pavedBytes[j * row + (i >> 1)], q = j * nx + i;
    a[q] = ((i & 1 ? b >> 4 : b & 15) + (j ? a[q - nx] : 0)) & 15;
  }
  return (x, z) => {
    const u = (x + ox - x0) / spacing - 0.5, v = (oy - z - y0) / spacing - 0.5, i = Math.floor(u), j = Math.floor(v);
    if (i < 0 || j < 0 || i >= nx - 1 || j >= ny - 1) return 0;
    const f = u - i, g = v - j, q = j * nx + i;
    return ((a[q] * (1 - f) + a[q + 1] * f) * (1 - g) + (a[q + nx] * (1 - f) + a[q + nx + 1] * f) * g) / 15;
  };
}

// { pads: Float32Array of [height, metres outside the pad] over the near map's texels, paving: Uint8Array of [share paved,
// kind], pavingRes } for the extents T (terraingen.js TERRAIN).
// (a job: core/pieces.js)
function* layGrounds(track, T) {
  const res = T.nearRes, pavingRes = Math.min(4096, Math.max(res, Math.round(T.nearSize / 2.5)));
  const level = new Float32Array(res * res * 2), weight = new Float64Array(res * res), paving = new Uint8Array(pavingRes * pavingRes * 2), o = {};
  for (let i = 1; i < level.length; i += 2) level[i] = 1e3;
  const step = T.nearSize / pavingRes, photo = photographed(track.def.env.heightfield);
  yield;
  if (photo) for (let j = 0; j < pavingRes; j++, yield) for (let i = 0; i < pavingRes; i++) {
    const v = photo(T.nearOrigin[0] + (i + 0.5) * step, T.nearOrigin[1] + (j + 0.5) * step);
    if (v > 0) paving[(j * pavingRes + i) * 2] = Math.round(v * 255);
  }
  // (one half lies on the edge itself, whatever the texel)
  const lay = (Q, kind) => texels(Q, T, pavingRes, 2 * step, (q, x, z) => {
    quadAt(Q, x, z, o);
    const v = Math.round(255 * clamp(0.5 - o.d / (2 * step), 0, 1));
    paving[q * 2] = Math.max(paving[q * 2], v);
    if (v > 100) paving[q * 2 + 1] = kind * 255;
  });
  for (const pad of pads(track)) for (const p of pad.quads) {
    const Q = plane(p);
    // Where pads meet, or stand near one another, each counts by its nearness.
    texels(Q, T, res, REACH, (q, x, z) => {
      quadAt(Q, x, z, o);
      const d = Math.max(0, o.d), near = 0.4 + d, w = 1 / (near * near * near * near), had = weight[q];
      level[q * 2] = (level[q * 2] * had + o.y * w) / (had + w);
      level[q * 2 + 1] = Math.min(level[q * 2 + 1], d);
      weight[q] = had + w;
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
