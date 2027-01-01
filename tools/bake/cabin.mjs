// What the renderer needs to know of a closed cockpit, read off the model's glass and bodywork, and the parts that its
// vertex shader moves by themselves.
import { clamp } from '../../src/core/math.js';
import { BELT, BRAKE, THROTTLE, WIPER } from '../../src/render/cabinMotion.js';
import { ZONE } from '../../src/world/carslot.js';

// The cabin of a closed-cockpit model for Cars.cabinOf, read off its glass (ZONE.GLASS in the body, and the separate
// glazing mesh if it has one): the box from below the driver's eye up to the top of the glass, as wide as the panes or
// the bodywork's inside (the wider), cut at the front by the windscreen: the plane through the front edge of the glass
// on the centreline, at its foot and at its top (the front-most points, so that glass inside the cabin, such as a
// display's, does not count).
function cabinFromGlass(m) {
  const eye = m.anchors?.cockpit ?? m.anchors?.driverEye;
  if (!eye) return null;
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  const mid = [], all = [];
  const take = (p, i) => {
    const x = p[i], y = p[i + 1], z = p[i + 2];
    if (y < eye[1] - 0.5 || Math.abs(x) > 1.1 || Math.abs(z - eye[2]) > 2.2) return;     // lamp glass and the like
    all.push(x, y, z);
    if (x < lo[0]) lo[0] = x; if (y < lo[1]) lo[1] = y; if (z < lo[2]) lo[2] = z;
    if (x > hi[0]) hi[0] = x; if (y > hi[1]) hi[1] = y; if (z > hi[2]) hi[2] = z;
    if (Math.abs(x) < 0.3 && z < eye[2] - 0.2) mid.push(y, z);
  };
  const B = m.body;
  if (B?.zones) for (let v = 0; v < B.zones.length; v++) if (B.zones[v] === ZONE.GLASS) take(B.positions, v * 3);
  const G = m.glazing?.positions;
  if (G) for (let i = 0; i < G.length; i += 3) take(G, i);
  const roof = (m.anchors.tcam?.[1] ?? eye[1] + 0.5) - 0.1;
  const glass = hi[1] > lo[1];
  const inner = (m.dims?.bodyworkWidth || m.dims?.width || 2) * 0.5 - 0.3;
  const box = {
    lo: [Math.min(glass ? lo[0] - 0.02 : 0, -inner), eye[1] - 0.6, glass ? lo[2] - 0.02 : eye[2] - 1.0],
    hi: [Math.max(glass ? hi[0] + 0.02 : 0, inner), glass ? Math.min(hi[1], roof + 0.08) + 0.02 : roof, eye[2] + 0.85],
    cut: [0, 0, 0, -1],
  };
  // the windscreen's foot: its front-most point; its top: the front-most point within 8 cm of its highest
  let base = null, top = null, yMax = -Infinity;
  for (let k = 0; k < mid.length; k += 2) yMax = Math.max(yMax, mid[k]);
  for (let k = 0; k < mid.length; k += 2) {
    const y = mid[k], z = mid[k + 1];
    if (!base || z < base[1]) base = [y, z];
    if (y > yMax - 0.08 && (!top || z < top[1])) top = [y, z];
  }
  if (base && top && top[0] - base[0] > 0.1 && top[1] > base[1]) {
    let a = top[1] - base[1], b = -(top[0] - base[0]);
    const l = Math.hypot(a, b); a /= l; b /= l;
    // Outward normal (0, a, b) with -0.015 m outward margin so rain/spray never pierces behind the curved canopy
    box.cut = [0, a, b, -(a * base[0] + b * base[1]) - 0.015];
    let L = l, xl = 0, xh = 0;
    for (let k = 0; k < all.length; k += 3) {
      const dy = all[k + 1] - base[0], dz = all[k + 2] - base[1], d = Math.abs(a * dy + b * dz), w = -b * dy + a * dz;
      if (d < 0.06) L = Math.max(L, w);
      if (d < 0.22 && w > -0.05 && w < L + 0.12) { xl = Math.min(xl, all[k]); xh = Math.max(xh, all[k]); }
    }
    // Use the spindle's plane for a rigged blade. In this projection the contact
    // points move on radial lines even where the glass curves away under the tip.
    const axis = m.wiper?.axis;
    box.glass = [base[0], base[1], axis ? -axis[2] : -b, axis ? axis[1] : a, xl, xh, Math.min(L, 1.65), 1];
    box.curve = fitGlassCurve(all, box.glass);
    box.windows = doorGlass(m);
  }
  return box;
}

// Fit |x| = a y + b z + c to just the moving door glazing. The two panes
// have opposite outward normals and share one metric simulation atlas.
function doorGlass(m) {
  const hinges = ['door', 'passengerDoor'].map(channel => m.articulations?.find(a => a.channel === channel));
  const left = hinges[0]?.part, right = hinges[1]?.part;
  const g = m.glazing;
  if (!left || !right || !g?.parts) return null;
  let n = 0, y0 = Infinity, y1 = -Infinity, z0 = Infinity, z1 = -Infinity;
  let X = 0, Y = 0, Z = 0, YY = 0, ZZ = 0, YZ = 0, XY = 0, XZ = 0;
  for (let i = 0; i < g.parts.length; i++) {
    if (g.parts[i] !== left && g.parts[i] !== right) continue;
    const x = Math.abs(g.positions[3 * i]), y = g.positions[3 * i + 1], z = g.positions[3 * i + 2];
    y0 = Math.min(y0, y); y1 = Math.max(y1, y);
    z0 = Math.min(z0, z); z1 = Math.max(z1, z);
    n++; X += x; Y += y; Z += z;
    YY += y * y; ZZ += z * z; YZ += y * z; XY += x * y; XZ += x * z;
  }
  if (!n) return null;
  YY -= Y * Y / n; ZZ -= Z * Z / n; YZ -= Y * Z / n;
  XY -= X * Y / n; XZ -= X * Z / n;
  const det = YY * ZZ - YZ * YZ;
  if (det < 1e-8) return null;
  const a = (XY * ZZ - XZ * YZ) / det, b = (XZ * YY - XY * YZ) / det;
  // A dry gap separates the two door edges in the simulation.
  const dz = z1 - z0 + 0.04, dy = y1 - y0;
  return { left, right, hinges, z0: z0 - 0.02, y0, dz, dy, a, b,
    span: 2 * dz * Math.hypot(1, b), height: dy * Math.hypot(1, a) };
}

// Least-squares quadratic fit h(u, v) = c0 + c1*u^2 + c2*v + c3*v^2 + c4*u^2*v of the curved canopy surface
// relative to the tangent glass plane, used to keep the animated wiper blade hugging curved windscreens.
function fitGlassCurve(pts, g) {
  const [by, bz, sy, sz, xlo, xhi, L] = g;
  const A = new Float64Array(25), rhs = new Float64Array(5);
  let cnt = 0;
  for (let k = 0; k < pts.length; k += 3) {
    const u = pts[k], dy = pts[k + 1] - by, dz = pts[k + 2] - bz;
    const v = sy * dy + sz * dz, h = sz * dy - sy * dz;
    if (u < xlo - 0.02 || u > xhi + 0.02 || v < -0.02 || v > L + 0.05 || h < -0.35 || h > 0.12) continue;
    const u2 = u * u, b = [1, u2, v, v * v, u2 * v];
    for (let r = 0; r < 5; r++) {
      rhs[r] += b[r] * h;
      for (let c = 0; c < 5; c++) A[r * 5 + c] += b[r] * b[c];
    }
    cnt++;
  }
  if (cnt < 12) return [0, 0, 0, 0, 0];
  for (let i = 0; i < 5; i++) A[i * 5 + i] += 1e-5; // Tikhonov regularization for flat/low-curvature screens
  // 5x5 Gaussian elimination with partial pivoting
  const M = Array.from({ length: 5 }, (_, r) => [A[r * 5], A[r * 5 + 1], A[r * 5 + 2], A[r * 5 + 3], A[r * 5 + 4], rhs[r]]);
  for (let c = 0; c < 5; c++) {
    let piv = c;
    for (let r = c + 1; r < 5; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    [M[c], M[piv]] = [M[piv], M[c]];
    const div = M[c][c];
    if (Math.abs(div) < 1e-12) return [0, 0, 0, 0, 0];
    for (let j = c; j <= 5; j++) M[c][j] /= div;
    for (let r = 0; r < 5; r++) {
      if (r === c) continue;
      const f = M[r][c];
      for (let j = c; j <= 5; j++) M[r][j] -= f * M[c][j];
    }
  }
  return M.map((row) => clamp(row[5], -2.5, 2.5));
}

// Connected pieces by shared indices, independent of vertex and triangle order.
export function meshIslands({ zones, indices: I }) {
  const n = zones.length;
  const par = new Int32Array(n);
  for (let i = 0; i < n; i++) par[i] = i;
  const root = (x) => { while (par[x] !== x) { par[x] = par[par[x]]; x = par[x]; } return x; };
  for (let t = 0; t < I.length; t += 3) { const a = root(I[t]); par[root(I[t + 1])] = a; par[root(I[t + 2])] = a; }
  return root;
}

// The windscreen's wiper in a model's body, to swing it in the rain (WIPER_PART, the vertex shader's wiperTurn): the
// pieces lying along the glass (up to 10 cm off its plane, and at most 3 cm under it, where the real pane curves
// away from the plane, but for the arm's drop into the cowl to its spindle below the foot of the glass; none of it
// glass) wholly within 2.5 cm of the line of the longest such piece, parked along it. Its pivot:
// just below the lowest of them. Null when the model has none.
function findWiper(m, g) {
  const B = m.body, P = B.positions, Z = B.zones, I = B.indices, n = Z.length;
  if (!P || !I) return null;
  const [by, bz, sy, sz, xlo, xhi, L] = g;
  const root = meshIslands(B);
  const comps = new Map(), uv = new Float32Array(n * 2);
  for (let v = 0; v < n; v++) {
    const r = root(v), dy = P[v * 3 + 1] - by, dz = P[v * 3 + 2] - bz, d = sz * dy - sy * dz, w = sy * dy + sz * dz, u = P[v * 3];
    uv[v * 2] = u; uv[v * 2 + 1] = w;
    let c = comps.get(r);
    if (!c) comps.set(r, c = { ok: true, out: true, u0: 1e9, u1: -1e9, v0: 1e9, v1: -1e9, verts: [] });
    if (d < 0) c.out = false;
    if (Z[v] === ZONE.GLASS || d < -0.05 || d > 0.1 || (d < -0.03 && w > 0.02) || u < xlo - 0.05 || u > xhi + 0.05 || w < -0.25 || w > L + 0.1) c.ok = false;
    if (!c.ok) continue;
    c.u0 = Math.min(c.u0, u); c.u1 = Math.max(c.u1, u); c.v0 = Math.min(c.v0, w); c.v1 = Math.max(c.v1, w); c.verts.push(v);
  }
  const cand = [...comps.values()].filter((c) => c.ok && c.v1 > 0.05);
  if (!cand.length) return null;
  // the longest piece wholly outside the glass (the blade) sets the line, through its ends
  let main = null;
  for (const c of cand) if (c.out && (!main || Math.hypot(c.u1 - c.u0, c.v1 - c.v0) > Math.hypot(main.u1 - main.u0, main.v1 - main.v0))) main = c;
  if (!main || Math.hypot(main.u1 - main.u0, main.v1 - main.v0) < 0.15) return null;
  let e0 = null, e1 = null;
  for (const v of main.verts) { const w = uv[v * 2 + 1]; if (!e0 || w < e0[1]) e0 = [uv[v * 2], w]; if (!e1 || w > e1[1]) e1 = [uv[v * 2], w]; }
  const du = e1[0] - e0[0], dw = e1[1] - e0[1], dl = Math.hypot(du, dw), tu = du / dl, tw = dw / dl;
  // the pieces on that line, each with its span along it; the wiper is the run of them joined to the blade's (gaps
  // under 3 cm), so that a fitting further up the same line is left alone
  const along = (v) => (uv[v * 2] - e0[0]) * tu + (uv[v * 2 + 1] - e0[1]) * tw;
  const onLine = cand.filter((c) => !c.verts.some((v) => Math.abs((uv[v * 2] - e0[0]) * tw - (uv[v * 2 + 1] - e0[1]) * tu) > 0.025))
    .map((c) => { let t0 = Infinity, t1 = -Infinity; for (const v of c.verts) { const t = along(v); t0 = Math.min(t0, t); t1 = Math.max(t1, t); } return { c, t0, t1 }; });
  const seed = onLine.find((p) => p.c === main);
  if (!seed) return null;
  let lo = seed.t0, hi = seed.t1;
  const taken = new Set([seed]);
  for (let grew = true; grew;) {
    grew = false;
    for (const p of onLine) if (!taken.has(p) && p.t0 < hi + 0.03 && p.t1 > lo - 0.03) { taken.add(p); lo = Math.min(lo, p.t0); hi = Math.max(hi, p.t1); grew = true; }
  }
  const verts = [];
  for (const p of taken) for (const v of p.c.verts) verts.push(v);
  // pivot (glass u, v) a little below the lowest piece, on the line; the arm reaches to the highest
  const pu = e0[0] + tu * (lo - 0.02), pv = e0[1] + tw * (lo - 0.02), len = hi - lo + 0.02;
  const half = Math.max(Math.abs(xlo - pu), Math.abs(xhi - pu));
  return {
    verts, pivot: [pu, by + sy * pv, bz + sz * pv], u: pu, v: pv, len, park: Math.atan2(tu, tw),
    amp: Math.min(1.2, Math.asin(Math.min(0.95, half / len))), s: [0, sy, sz], n: [0, sz, -sy],
  };
}

// The cabin of a model with its wiper, unless it has a rig for that (model.wiper), and the body's parts with the wiper, the
// pedals and the driver's belts numbered on their own.
function fitCabin(model) {
  const cabin = model.interiorCut ? cabinFromGlass(model) : null, parts = model.body.parts?.slice() ?? new Uint8Array(model.body.zones.length);
  const { verts, ...wiper } = (!model.wiper && cabin?.glass && findWiper(model, cabin.glass)) || {};
  for (const v of verts ?? []) parts[v] = WIPER;
  if (cabin && verts) cabin.wiper = wiper;
  const { pedals, belt } = model.driverRig ?? {};
  if (pedals) for (const [{ first, count }, part] of [[pedals[0], BRAKE], [pedals[1], THROTTLE], [belt, BELT]]) parts.fill(part, first, first + count);
  return { cabin, parts };
}

export { cabinFromGlass, fitCabin };
