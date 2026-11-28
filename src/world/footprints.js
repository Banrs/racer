// Surveyed footprints (grandstands, banks, buildings) placed against the track. A footprint's corners are taken
// into track coordinates (s along the lap, dd metres out from the centreline on one side), cut back so nothing
// reaches inside the barrier line plus a margin, and given a level base height from the track beside it. The
// terrain platform (terraingen) and the structure built on it (trackside) both start from prepareFootprint(), so
// they always agree. Plain math only: runs in Node for the tests.

// Closest centreline projection: { s, d } with d metres left of the centreline (+) or right (-).
const _loc = {};
function trackCoords(track, x, z) {
  track.locate(x, z, -1, _loc);
  return { s: _loc.s, d: _loc.d };
}

// Sutherland-Hodgman: keep the part of polygon P ([u, dd] points) with dd >= c.
function clipBelow(P, c) {
  const out = [];
  for (let i = 0; i < P.length; i++) {
    const A = P[i], B = P[(i + 1) % P.length], ia = A[1] >= c, ib = B[1] >= c;
    if (ia) out.push(A);
    if (ia !== ib) { const t = (c - A[1]) / (B[1] - A[1]); out.push([A[0] + t * (B[0] - A[0]), c]); }
  }
  return out;
}

const area = (P) => { let a = 0; for (let i = 0; i < P.length; i++) { const p = P[i], q = P[(i + 1) % P.length]; a += p[0] * q[1] - q[0] * p[1]; } return a / 2; };

// Points every `step` metres around polygon P (closed).
function densify(P, step) {
  const out = [];
  for (let i = 0; i < P.length; i++) {
    const a = P[i], b = P[(i + 1) % P.length], n = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / step));
    for (let j = 0; j < n; j++) out.push([a[0] + (b[0] - a[0]) * j / n, a[1] + (b[1] - a[1]) * j / n]);
  }
  return out;
}

// pts: [[x, z], ...] world footprint. margin: metres kept clear behind the barrier line.
// The footprint gets its own straight frame at the closest point of the track to its centre: u along the track
// there, dd straight away from it, so the surveyed shape is kept exactly and its rows face that piece of track.
// Returns null when nothing is left, else
// { sg (+1 left, -1 right), side (0 left, 1 right), s0 (lap position of the frame), poly: [[u, dd]] counter-clockwise,
//   dd0 / dd1 (front / back), u0 / u1, y (base height), clipped (metres cut from the front), axes { ox, oz, tx, tz, ax, az },
//   world(u, dd, h) }.
function prepareFootprint(track, pts, margin = 6) {
  let cx = 0, cz = 0;
  for (const p of pts) { cx += p[0] / pts.length; cz += p[1] / pts.length; }
  const c = trackCoords(track, cx, cz), sg = c.d >= 0 ? 1 : -1, side = sg > 0 ? 0 : 1, s0 = track.wrapS(c.s);
  const f = track.frame(s0, {});
  const ox = f.x, oz = f.z, tx = f.tx, tz = f.tz, ax = f.lx * sg, az = f.lz * sg;
  const local = ([x, z]) => [(x - ox) * tx + (z - oz) * tz, (x - ox) * ax + (z - oz) * az];
  const world = (u, dd, h = 0) => [ox + tx * u + ax * dd, y + h, oz + tz * u + az * dd];
  let poly = pts.map(local);
  if (area(poly) < 0) poly.reverse();
  // cut the front back until every point is `margin` behind the barrier line of the track beside it
  let cut = -Infinity, clipped = 0;
  const front0 = Math.min(...poly.map((p) => p[1]));
  for (let it = 0; it < 6; it++) {
    let need = -Infinity;
    for (const [u, dd] of densify(poly, 2)) {
      const p = [ox + tx * u + ax * dd, oz + tz * u + az * dd], q = trackCoords(track, p[0], p[1]);
      const k = Math.round(track.wrapS(q.s) / track.ds) % track.n, ps = q.d >= 0 ? 0 : 1;
      const short = (ps === side ? track.wall[side][k] + margin - Math.abs(q.d) : track.wall[side][k] + margin + Math.abs(q.d));
      if (short > 0) need = Math.max(need, dd + short + 0.2);
    }
    if (need === -Infinity) break;
    cut = Math.max(cut, need);
    poly = clipBelow(poly, cut);
    if (poly.length < 3 || Math.abs(area(poly)) < 20) return null;
  }
  if (poly.length < 3 || Math.abs(area(poly)) < 20) return null;
  let dd0 = Infinity, dd1 = -Infinity, u0 = Infinity, u1 = -Infinity;
  for (const p of poly) { dd0 = Math.min(dd0, p[1]); dd1 = Math.max(dd1, p[1]); u0 = Math.min(u0, p[0]); u1 = Math.max(u1, p[0]); }
  clipped = Math.max(0, dd0 - front0);
  const y = f.y;
  return { sg, side, s0, poly, dd0, dd1, u0, u1, y, clipped, axes: { ox, oz, tx, tz, ax, az }, world };
}

// The footprint outline in world x/z, edges subdivided every `step` metres.
function outlineWorld(F, step = 4) {
  const out = [];
  for (let i = 0; i < F.poly.length; i++) {
    const A = F.poly[i], B = F.poly[(i + 1) % F.poly.length];
    const n = Math.max(1, Math.ceil(Math.hypot(B[0] - A[0], B[1] - A[1]) / step));
    for (let j = 0; j < n; j++) { const t = j / n, p = F.world(A[0] + t * (B[0] - A[0]), A[1] + t * (B[1] - A[1])); out.push([p[0], p[2]]); }
  }
  return out;
}

// [u, u'] intervals where the footprint covers distance dd (scanline through the polygon).
function spansAt(F, dd) {
  const xs = [];
  for (let i = 0; i < F.poly.length; i++) {
    const A = F.poly[i], B = F.poly[(i + 1) % F.poly.length];
    if ((A[1] <= dd) !== (B[1] <= dd)) xs.push(A[0] + (dd - A[1]) / (B[1] - A[1]) * (B[0] - A[0]));
  }
  xs.sort((a, b) => a - b);
  const out = [];
  for (let i = 0; i + 1 < xs.length; i += 2) if (xs[i + 1] - xs[i] > 0.3) out.push([xs[i], xs[i + 1]]);
  return out;
}

// An embankment line [[x, z], ...] as a strip footprint `width` metres wide on its far side from the track,
// or an oval { centre, radius: [along, across] } oriented to the track.
function bankFootprint(track, b, width = 9) {
  if (b.line) {
    const P = b.line, N = [];
    for (let i = 0; i < P.length; i++) {
      const a = P[Math.max(0, i - 1)], c = P[Math.min(P.length - 1, i + 1)];
      const nx = -(c[1] - a[1]), nz = c[0] - a[0], l = Math.hypot(nx, nz) || 1;
      N.push([nx / l, nz / l]);
    }
    // one side for the whole strip: the side that leads away from the track on average
    let away = 0;
    for (let i = 0; i < P.length; i++) away += Math.abs(trackCoords(track, P[i][0] + N[i][0] * 4, P[i][1] + N[i][1] * 4).d) - Math.abs(trackCoords(track, P[i][0] - N[i][0] * 4, P[i][1] - N[i][1] * 4).d);
    const sg = away >= 0 ? 1 : -1;
    return [...P, ...P.map((p, i) => [p[0] + sg * N[i][0] * width, p[1] + sg * N[i][1] * width]).reverse()];
  }
  const c = trackCoords(track, b.centre[0], b.centre[1]), f = track.frame(track.wrapS(c.s), {}), out = [];
  for (let k = 0; k < 16; k++) {
    const a = k / 16 * Math.PI * 2, ca = Math.cos(a) * b.radius[0], sa = Math.sin(a) * b.radius[1];
    out.push([b.centre[0] + f.tx * ca + f.lx * sa, b.centre[1] + f.tz * ca + f.lz * sa]);
  }
  return out;
}

export { trackCoords, prepareFootprint, outlineWorld, spansAt, bankFootprint };
