// Class-A procedural Greenhouse, Carbon Roof Hoop & Engine Coaming, Dorsal Roof Scoop,
// Shark Fin, Split-Oval Titanium Exhaust, Swan-Neck Mirrors, Centre Wiper, Fuel Flaps,
// and Door Handle Recesses for the Red Bull RB17 (3.150 m wheelbase).
// Authoring Car Frame: [s, w, h] in metres (s = aft from axle midpoint, w = right, h = up).
import { ZONE } from '../../carslot.js';
import { TAU, clamp, lerp, sstep5, vAdd, vSub, vScale, vDot, vCross, vLen, vNorm, vLerp, linspace, pchipPts, cubicPts, CubicSpline1D, analyticSurface, sdfPolygon, emitSurface, emitTrimFlange } from './cad.js';
import { GH_S0, GH_S1, greenhouseEdge, greenhouseSpineH } from './package.js';
import { panelHeight, skinHeight, topFrame } from './body.js';
import { addSpine, coverHeight, creaseEdge, dishDepth, sdfGill, sdfPipe } from './spine.js';

// ---- Utility: merge piecewise-dense sorted 1D sample grids -----------------------------------------
function gridRanges(segs) {
  const out = [];
  for (let k = 0; k < segs.length; k++) {
    const [a, b, n] = segs[k];
    const start = k === 0 ? 0 : 1;
    for (let i = start; i < n; i++) out.push(a + (b - a) * (i / (n - 1)));
  }
  return out;
}

// Parallel-transport swept solid with 100% aligned analytical outward normals & triangle winding.
function emitSmoothTube(mesh, spine, sectionFn, opts = {}) {
  const { nSect = 16, zone = 0, ao = 1, mirror = true, capStart = true, capEnd = true, refUp = [0, 0, 1] } = opts;
  const n = spine.length;
  if (n < 2) return;
  const vStart = mesh.vertexCount, iStart = mesh.i.length;
  const Ts = new Array(n), Ns = new Array(n), Bs = new Array(n);
  for (let i = 0; i < n; i++) {
    Ts[i] = vNorm(vSub(spine[Math.min(n - 1, i + 1)], spine[Math.max(0, i - 1)]));
  }
  const up = Math.abs(vDot(Ts[0], refUp)) > 0.92 ? [1, 0, 0] : refUp;
  Bs[0] = vNorm(vCross(Ts[0], up));
  Ns[0] = vNorm(vCross(Bs[0], Ts[0]));
  for (let i = 1; i < n; i++) {
    const axis = vCross(Ts[i - 1], Ts[i]);
    const sinA = vLen(axis);
    if (sinA < 1e-8) { Ns[i] = Ns[i - 1]; Bs[i] = Bs[i - 1]; }
    else {
      const k = vScale(axis, 1 / sinA);
      const ang = Math.atan2(sinA, vDot(Ts[i - 1], Ts[i]));
      const c = Math.cos(ang), s = Math.sin(ang);
      const rot = (v) => vAdd(vAdd(vScale(v, c), vScale(vCross(k, v), s)), vScale(k, vDot(k, v) * (1 - c)));
      Ns[i] = vNorm(rot(Ns[i - 1]));
      Bs[i] = vNorm(vCross(Ts[i], Ns[i]));
    }
  }
  const rings = Array.from({ length: n }, (_, i) => {
    const t = i / (n - 1);
    const r3 = new Array(nSect);
    for (let k = 0; k < nSect; k++) {
      const p2 = sectionFn(t, (k / nSect) * TAU);
      r3[k] = [
        spine[i][0] + Ns[i][0] * p2[0] + Bs[i][0] * p2[1],
        spine[i][1] + Ns[i][1] * p2[0] + Bs[i][1] * p2[1],
        spine[i][2] + Ns[i][2] * p2[0] + Bs[i][2] * p2[1],
      ];
    }
    return r3;
  });
  const base = mesh.vertexCount;
  for (let i = 0; i < n; i++) {
    const i0 = Math.max(0, i - 1), i1 = Math.min(n - 1, i + 1);
    for (let k = 0; k < nSect; k++) {
      const k0 = (k - 1 + nSect) % nSect, k1 = (k + 1) % nSect;
      const ti = vSub(rings[i1][k], rings[i0][k]);
      const tk = vSub(rings[i][k1], rings[i][k0]);
      // Matches quad(i/k, i/k2, i+1/k2, i+1/k) whose geometric normal is tk x ti!
      const nrm = vNorm(vCross(tk, ti));
      mesh.v(rings[i][k], nrm, zone, ao, i / (n - 1), k / nSect);
    }
  }
  for (let i = 0; i < n - 1; i++) {
    for (let k = 0; k < nSect; k++) {
      const k2 = (k + 1) % nSect;
      mesh.quad(base + i * nSect + k, base + i * nSect + k2, base + (i + 1) * nSect + k2, base + (i + 1) * nSect + k);
    }
  }
  if (capStart) {
    const n0 = vScale(Ts[0], -1);
    const c = mesh.v(spine[0], n0, zone, ao * 0.85);
    const b0 = mesh.vertexCount;
    for (let k = 0; k < nSect; k++) mesh.v(rings[0][k], n0, zone, ao * 0.85);
    for (let k = 0; k < nSect; k++) mesh.tri(c, b0 + (k + 1) % nSect, b0 + k);
  }
  if (capEnd) {
    const n1 = Ts[n - 1];
    const c = mesh.v(spine[n - 1], n1, zone, ao * 0.85);
    const b1 = mesh.vertexCount;
    for (let k = 0; k < nSect; k++) mesh.v(rings[n - 1][k], n1, zone, ao * 0.85);
    for (let k = 0; k < nSect; k++) mesh.tri(c, b1 + k, b1 + (k + 1) % nSect);
  }
  mesh.orientOutward(vStart, iStart, spine[n >> 1]);
  if (mirror) mesh.mirrorRange(vStart, iStart);
}

// Filter near-coincident bisected vertices along a trim loop so emitTrimFlange tangents stay smooth & fold-free.
function cleanTrimLoop(surf, loop, minDist3D = 0.0035) {
  const pts = loop.pts;
  if (pts.length < 3) return loop;
  const out = [pts[0]];
  let lastP = surf.frame(pts[0].u, pts[0].v).p;
  for (let i = 1; i < pts.length; i++) {
    const p = surf.frame(pts[i].u, pts[i].v).p;
    if (vLen(vSub(p, lastP)) >= minDist3D) {
      out.push(pts[i]);
      lastP = p;
    }
  }
  if (loop.closed && out.length > 3) {
    const p0 = surf.frame(out[0].u, out[0].v).p;
    if (vLen(vSub(p0, lastP)) < minDist3D * 0.85) out.pop();
  }
  return { closed: loop.closed, pts: out };
}

// ---- Master C2 Analytical Canopy & Engine Coaming Surface (s in [GH_S0, +2.190], v in [0, 1]) -----
// Meets greenhouseSpineH(s) at v = 0 (w = 0, exact symmetry tangent dh/dw = 0) and
// greenhouseEdge(s) at v = 1 to 0.000 mm along the entire 4.092 m run.
const _c1Sp = pchipPts([
  [GH_S0, 0.000], [-1.580, 0.005], [-1.395, 0.067], [-1.206, 0.095],
  [-0.971, 0.106], [-0.692, 0.127], [-0.514, 0.130], [-0.359, 0.123],
  [-0.178, 0.106], [-0.026, 0.091], [ 0.159, 0.072], [ 0.348, 0.045],
  [ 0.524, 0.034], [ 0.913, 0.038], [ 1.242, 0.028], [ 1.575, 0.018],
  [ 1.779, 0.007], [ 1.924, 0.000], [ 2.190, 0.000],
]);
const _c2Sp = pchipPts([
  [GH_S0,  0.000], [-1.580,  0.000], [-1.395, -0.019], [-1.090, -0.023],
  [-0.692, -0.026], [-0.514, -0.028], [-0.178, -0.023], [ 0.159, -0.014],
  [ 0.348, -0.010], [ 1.054, -0.009], [ 1.575, -0.006], [ 1.924,  0.000],
  [ 2.190,  0.000],
]);
const _k0Sp = pchipPts([
  [GH_S0, -0.30], [-1.395, -0.22], [-1.090,  0.26], [-0.841,  0.40],
  [-0.692,  0.40], [-0.514,  0.27], [-0.178,  0.03], [ 0.159,  0.06],
  [ 0.348, -0.07], [ 0.524, -0.45], [ 0.913, -0.16], [ 1.384, -0.05],
  [ 1.575, -0.31], [ 1.924, -0.50], [ 2.190, -0.50],
]);
const _k1Sp = pchipPts([
  [GH_S0, -2.50], [-1.395, -4.23], [-1.090, -4.91], [-0.841, -5.23],
  [-0.692, -4.98], [-0.514, -4.17], [-0.178, -3.04], [ 0.159, -2.79],
  [ 0.348, -1.87], [ 0.524, -0.94], [ 0.913, -1.72], [ 1.384, -3.15],
  [ 1.575, -4.00], [ 1.924, -1.50], [ 2.190, -1.50],
]);
const _k2Sp = pchipPts([
  [GH_S0, 3.50], [-1.395, 6.92], [-1.090, 6.82], [-0.841, 6.68],
  [-0.692, 6.13], [-0.514, 4.94], [-0.178, 3.10], [ 0.159, 2.65],
  [ 0.348, 2.84], [ 0.524, 3.08], [ 0.913, 3.57], [ 1.384, 5.29],
  [ 1.575, 6.80], [ 1.924, 3.50], [ 2.190, 3.50],
]);

// Height offsets through the upper windscreen surround. 005 fixes the breadth
// of each station; the same carbon-to-glass join in 002 gives its height.
const screenSection = cubicPts([[0, -.0112], [.05, -.0103], [.15, -.0038],
  [.24, 0], [.33, 0], [.45, -.010], [.59, -.033], [.70, -.042],
  [.80, -.043], [.88, -.036], [.93, -.029], [.97, -.013], [1, 0]]);
// Breadth at a station. Aft of the doors the middle of the parameter follows the crease beside the duct.
function widthAt(s, v) {
  const ge = greenhouseEdge(s), cover = sstep5(.135, .34, s);
  const roof = cover < 1 ? ge.w * (v + _c1Sp.eval(s) * Math.sin(Math.PI * v) + _c2Sp.eval(s) * Math.sin(TAU * v)) : 0;
  if (cover === 0) return roof;
  const crease = creaseEdge(s), deck = v < .5 ? crease * v * 2 : crease + (ge.w - crease) * (v * 2 - 1);
  return lerp(roof, deck, cover);
}
// The cowl swells to a low hood over the wiper's root (003, highlights along its sides in 005 and 012).
function cowlHood(s, w) {
  if (s < -1.92 || s > -1.56 || w > .105) return 0;
  return .0120 * sstep5(-1.92, -1.655, s) * (1 - sstep5(-1.640, -1.560, s)) * (1 - sstep5(.022, .105, w));
}
function ghPoint(s, v) {
  const sc = clamp(s, GH_S0, GH_S1);
  const vc = clamp(v, 0, 1);
  const ge = greenhouseEdge(sc);
  const h0 = greenhouseSpineH(sc);
  const w = widthAt(sc, vc);
  const cover = sstep5(-.03, .20, sc);
  let h = 0;
  if (cover < 1) {
    const u = 1 - vc;
    const hn = vc * vc * (1 + _k0Sp.eval(sc) * u + _k1Sp.eval(sc) * u * u + _k2Sp.eval(sc) * u * u * u);
    const screen = sstep5(-1.48, -.92, sc) * (1 - sstep5(-.565, -.12, sc));
    const offset = screen * Math.min(1, (h0 - ge.h) / .277) * screenSection.eval(vc);
    h = h0 - (h0 - ge.h) * hn + offset;
    // The rear of the roof carries a flat crown into the intake (silhouettes in 002 and 004).
    h += .0088 * sstep5(-.74, -.50, sc) * (1 - sstep5(-.02, .11, sc)) * (1 - sstep5(.88, 1, vc));
    h -= .0212 * sstep5(-.45, -.04, sc) * (1 - sstep5(.04, .185, w));
  }
  if (cover > 0) h = lerp(h, coverHeight(sc, w, ge), cover);
  if (sc > -.05 && sc < .16) h -= dishDepth(sc, w);
  return [sc, w, h + cowlHood(sc, w)];
}

// Analytical surface frame on master envelope with exact symmetry at v = 0 and pole-safe nose at s = -1.902.
const GH_SURF = {
  frame(s, v) {
    const sc = clamp(s, GH_S0, GH_S1);
    const vc = clamp(v, 0, 1);
    const p = ghPoint(sc, vc);
    const ds = 2e-4, dv = 2e-4;
    const s0 = Math.max(GH_S0, sc - ds), s1 = Math.min(GH_S1, sc + ds);
    const pS0 = ghPoint(s0, vc), pS1 = ghPoint(s1, vc);
    const invS = 1 / (s1 - s0);
    const su = [(pS1[0] - pS0[0]) * invS, (pS1[1] - pS0[1]) * invS, (pS1[2] - pS0[2]) * invS];

    // Exact centreline symmetry normal (nw = 0) at v = 0 or forward tip pole s = -1.902
    if (vc < 1e-4 || greenhouseEdge(sc).w < 1e-3) {
      const sv = [0, 1, 0];
      const n = vNorm([-su[2], 0, 1]);
      return { p, su, sv, n };
    }
    const v0 = Math.max(0, vc - dv), v1 = Math.min(1, vc + dv);
    const pV0 = ghPoint(sc, v0), pV1 = ghPoint(sc, v1);
    const invV = 1 / (v1 - v0);
    const sv = [(pV1[0] - pV0[0]) * invV, (pV1[1] - pV0[1]) * invV, (pV1[2] - pV0[2]) * invV];
    const cr = vCross(su, sv);
    const n = vLen(cr) > 1e-10 ? vNorm(cr) : vNorm([-su[2], 0, 1]);
    return { p, su, sv, n };
  },
};

// Offset surface shifted by `off` metres along the analytical outward normal of GH_SURF
function makeOffsetGhSurf(off) {
  return {
    frame(s, v) {
      const fr = GH_SURF.frame(s, v);
      return {
        p: [fr.p[0] + fr.n[0] * off, fr.p[1] + fr.n[1] * off, fr.p[2] + fr.n[2] * off],
        su: fr.su,
        sv: fr.sv,
        n: fr.n,
      };
    },
  };
}

// Invert w(s, v) = wTarget on GH_SURF (fast 10-iter bisection; wn(v) is strictly monotone!)
function ghEvalAtSW(s, wTarget) {
  const sc = clamp(s, GH_S0, GH_S1);
  const ge = greenhouseEdge(sc);
  const wa = Math.abs(wTarget);
  if (ge.w < 1e-5 || wa <= 0) {
    const fr = GH_SURF.frame(sc, 0);
    return { v: 0, h: fr.p[2], n: fr.n, p: fr.p };
  }
  if (wa >= ge.w) {
    const fr = GH_SURF.frame(sc, 1);
    return { v: 1, h: fr.p[2], n: fr.n, p: fr.p };
  }
  let lo = 0, hi = 1;
  for (let it = 0; it < 29; it++) {
    const mid = 0.5 * (lo + hi);
    if (widthAt(sc, mid) < wa) lo = mid; else hi = mid;
  }
  const v = 0.5 * (lo + hi);
  const fr = GH_SURF.frame(sc, v);
  return { v, h: fr.p[2], n: fr.n, p: fr.p };
}

// ---- Outlines on the canopy -----------------------------------------------------------------------
// 004, 005 and 012 see the same lines from the side, from above and from ahead. Put on this surface they agree within 4 mm,
// and the tables are their mean. A unit of v is close to .63 m over the doors, which makes widths and radii true in (s, v * V_SCALE).
const V_SCALE = 0.63;
const toSV = (pts) => pts.map(([s, v]) => [s, v * V_SCALE]);

// A smooth line through the points, sampled every `step` metres.
function through(points, step = .008) {
  const q = toSV(points).map((p, i, all) => (i === 0 || i === all.length - 1 ? p : [0, 1].map(k => .25 * all[i - 1][k] + .5 * p[k] + .25 * all[i + 1][k])));
  const t = [0];
  for (let i = 1; i < q.length; i++) t.push(t[i - 1] + Math.hypot(q[i][0] - q[i - 1][0], q[i][1] - q[i - 1][1]));
  const x = cubicPts(t.map((k, i) => [k, q[i][0]])), y = cubicPts(t.map((k, i) => [k, q[i][1]]));
  return linspace(0, t.at(-1), Math.max(2, Math.ceil(t.at(-1) / step))).map(k => [x.eval(k), y.eval(k)]);
}

// 1. The door's shut line, up the screen pillar, over the roof and down to the sill.
const DOOR_PILLAR = [[-.7735, 1], [-.7725, .9820], [-.7700, .9439], [-.7590, .9033], [-.7465, .8632], [-.7330, .8240], [-.7150, .7805], [-.6970, .7383],
  [-.6820, .7008], [-.6665, .6579], [-.6520, .6233], [-.6395, .5929], [-.6305, .5689], [-.6190, .5397], [-.6050, .5031], [-.5950, .4699], [-.5875, .4446]];
const DOOR_ROOF = [[-.5875, .4446], [-.5790, .4152], [-.5720, .3866], [-.5650, .3590], [-.5570, .3314], [-.5460, .2973], [-.5335, .2542], [-.5195, .2138],
  [-.5000, .1765], [-.4755, .1458], [-.4490, .1302], [-.4230, .1225], [-.3700, .1205], [-.2870, .1205], [-.2050, .1225], [-.1640, .1285],
  [-.1230, .1395], [-.0900, .156], [-.0565, .177], [-.0280, .196], [-.0059, .214], [.0090, .231], [.0210, .252], [.0300, .275],
  [.0365, .300], [.0410, .324], [.0437, .350], [.0450, .390], [.0453, .430], [.0454, .6025], [.0461, .720], [.0468, .850], [.0475, .975], [.0476, 1]];
const _pillar = through(DOOR_PILLAR), _doorTop = through(DOOR_ROOF);
const _doorPath = [..._pillar, ..._doorTop.slice(1)];
const _doorPanelPoly = [[-.774, 1.25 * V_SCALE], ..._doorPath, [.048, 1.25 * V_SCALE]];
const sdfDoorPanel = (s, v) => sdfPolygon(s, v * V_SCALE, _doorPanelPoly);
const SHUT = .00165, EDGE_R = .0010;                   // half the open gap, and the radius of its carbon edges

// 2. The panes. The screen runs under the woven roof's forward edge and back to the shut line, and the side window starts there.
// There is no pillar between them on the outside: it stands behind the black border of the glass.
const paneBow = (rows, samples) => {
  const curve = pchipPts(rows);
  return linspace(rows[0][0], rows.at(-1)[0], samples).map(v => [curve.eval(v), v]);
};
const FRONT_BOW = [[0, -1.564], [.29, -1.562], [.455, -1.555], [.60, -1.543], [.687, -1.527], [.757, -1.508], [.868, -1.467], [.916, -1.418]];
const ROOF_BOW = [[-.5875, .4446], [-.604, .4338], [-.6225, .4207], [-.652, .3973], [-.679, .3695], [-.703, .3356], [-.7255, .3013], [-.742, .2628],
  [-.755, .2283], [-.7665, .1876], [-.7765, .1387], [-.7835, .0816], [-.788, .0408], [-.790, 0]];
const mirrored = half => [...half, ...half.slice(1, -1).reverse().map(([s, y]) => [s, -y])];
const _wsPoly = mirrored([...toSV(paneBow(FRONT_BOW, 34)), ...toSV([[-1.368, .925], [-1.275, .937], [-1.12, .945], [-.91, .9661], [-.7725, .9820]]),
  ..._pillar.filter(([, y]) => y < .94 * V_SCALE), ...through(ROOF_BOW).slice(1)]);
const sdfWindscreen = (s, v) => sdfPolygon(s, v * V_SCALE, _wsPoly);

const ROOF_SIDE = [[-.5875, .4446], [-.561, .4638], [-.538, .4782], [-.500, .5000], [-.458, .5208], [-.412, .5425], [-.370, .557], [-.329, .573],
  [-.288, .585], [-.247, .5945], [-.212, .6055], [-.185, .6215], [-.156, .650], [-.135, .673], [-.110, .706], [-.0815, .753], [-.0585, .802],
  [-.020, .882], [.010, .937], [.0270, .966], [.0310, .975]];
const _sideGlassPoly = [...through(ROOF_SIDE), ...toSV([[.0310, .978], [-.12, .979], [-.30, .977], [-.45, .9730], [-.60, .9820], [-.772, .9820]]),
  ..._pillar.filter(([, y]) => y < .94 * V_SCALE).slice(0, -1)];
const sdfSideGlass = (s, v) => sdfPolygon(s, v * V_SCALE, _sideGlassPoly);

// The clear part of each pane inside its black border.
const _clearFront = mirrored([...toSV(paneBow(FRONT_BOW.map(([v, s]) => [v * .955, s + .040 + .03 * v * v]), 30)), ...toSV([[-1.26, .893], [-1.10, .903], [-.96, .9098]]),
  ...through([[-.905, .8983], [-.877, .8838], [-.839, .8598], [-.808, .8269], [-.775, .7784], [-.747, .7197], [-.724, .6583], [-.705, .6169], [-.6860, .5734],
    [-.6745, .5192], [-.6705, .4832], [-.6765, .4465], [-.6930, .4149], [-.7160, .3796], [-.7420, .3412], [-.7690, .2895], [-.7860, .2609], [-.8060, .2178],
    [-.8270, .1880], [-.8510, .1628], [-.8730, .1489], [-.8960, .1335], [-.9130, .1121], [-.9220, .0858], [-.9265, .0505], [-.9280, 0]])]);
const sdfClearFront = (s, v) => sdfPolygon(s, v * V_SCALE, _clearFront);
const _clearSide = through([[-.690, .9391], [-.6620, .8733], [-.6390, .8040], [-.6200, .7470], [-.5980, .6755], [-.5775, .6145], [-.5620, .5693], [-.5510, .5476], [-.5350, .5340],
  [-.5150, .5311], [-.4880, .5374], [-.4480, .5548], [-.4000, .572], [-.3500, .587], [-.3090, .600], [-.2680, .613], [-.2265, .631], [-.1985, .6495],
  [-.1740, .672], [-.1490, .7025], [-.1270, .745], [-.1050, .790], [-.0830, .828], [-.0600, .865], [-.0480, .889], [-.0460, .908], [-.0530, .927],
  [-.0720, .9385], [-.110, .942], [-.300, .943], [-.480, .9417], [-.600, .9561], [-.660, .9566], [-.6860, .9519], [-.6930, .9457], [-.690, .9391]]);
const sdfClearSide = (s, v) => sdfPolygon(s, v * V_SCALE, _clearSide);

// 3. The cover over each roof hinge, crossing the shut line, with the release lever standing on it.
const _hingePoly = through([[-.672, .2921], [-.658, .3073], [-.632, .3370], [-.592, .3738], [-.553, .4023], [-.515, .4250], [-.472, .4468], [-.4320, .4665],
  [-.4215, .4750], [-.4180, .487], [-.4225, .499], [-.4340, .5020], [-.456, .4943], [-.498, .4729], [-.540, .4495], [-.580, .4229], [-.620, .3922],
  [-.654, .3596], [-.6800, .3323], [-.6895, .3202], [-.6910, .3070], [-.6840, .2947], [-.672, .2921]], .005);
const sdfHinge = (s, v) => sdfPolygon(s, v * V_SCALE, _hingePoly);

// 4. The handle: a flush paddle in the door's rear edge, and a scoop behind the shut line to reach under it.
const _paddlePoly = [...through([[.060, .7045], [.044, .7055], [.025, .7050], [.0065, .7035], [-.0030, .7070], [-.0080, .7165], [-.0062, .7270], [.0030, .7530],
  [.0145, .7785], [.0245, .7985], [.0330, .8065], [.046, .808], [.060, .808]], .004)];
const sdfPaddle = (s, v) => sdfPolygon(s, v * V_SCALE, _paddlePoly);
const _scoopTop = through([[.030, .7020], [.049, .703], [.078, .708], [.106, .7165], [.130, .7320], [.1440, .7510], [.1515, .7700], [.1520, .7800]], .004);
const _scoopFoot = through([[.030, .8085], [.049, .807], [.070, .802], [.090, .7985], [.120, .794], [.1400, .7910], [.1495, .7870], [.1520, .7800]], .004);
const _scoopPoly = [..._scoopTop, ..._scoopFoot.slice(0, -1).reverse()];
const sdfScoop = (s, v) => sdfPolygon(s, v * V_SCALE, _scoopPoly);

// The cowl ends in a lip over the wiper's root; behind it the surface drops into a lens-shaped trough (005 and 012).
const TROUGH_LIP = pchipPts([[0, -1.6466], [.029, -1.6464], [.0400, -1.6440], [.0466, -1.6403], [.0558, -1.6295], [.0625, -1.6150], [.0660, -1.6055]]);
const TROUGH_AFT = pchipPts([[0, -1.5890], [.030, -1.5895], [.040, -1.5920], [.053, -1.5995], [.0660, -1.6050]]);
const _troughHalf = [...linspace(0, .0660, 24).map(w => [TROUGH_LIP.eval(w), w]), ...linspace(.0660, 0, 24).map(w => [TROUGH_AFT.eval(w), w]).slice(1)];
const _troughPoly = [..._troughHalf, ..._troughHalf.slice(1, -1).reverse().map(([s, w]) => [s, -w])];
const sdfTrough = (s, w) => (s > -1.70 && s < -1.55 ? sdfPolygon(s, w, _troughPoly) : .05);

// 5. Flush circular fuel filler flap, placed from 004 and 005
const FUEL_S = .209, FUEL_W = .340;
const FUEL_R_DISC = 0.0780;
const FUEL_R_HOLE = 0.0804;
const _fuelCenterFr = GH_SURF.frame(FUEL_S, ghEvalAtSW(FUEL_S, FUEL_W).v);
const sdfFuelHole3D = (p) => vLen(vSub(p, _fuelCenterFr.p)) - FUEL_R_HOLE;

// 6. Shut line between the cover's legs and the channel
const sdfLegGap = (s, w) => Math.max(Math.abs(w - creaseEdge(s)) - .0005, 1.731 - s);

const GLASS_SINK = .0003;       // the glazing sits this far below the canopy's master surface

// The two optical faces share one trimmed footprint. Join them along its
// perimeter, including any edge where the trim leaves the parameter grid.
function addLaminatedPane(mesh, solid, stations, widths, aperture) {
  const { vStart, iStart } = emitSurface(mesh, makeOffsetGhSurf(-GLASS_SINK), stations, widths, {
    trim: (s, v) => -aperture(s, v), zone: ZONE.GLASS, mirror: false,
  });
  const count = mesh.vertexCount - vStart, end = mesh.i.length;
  const inner = makeOffsetGhSurf(-GLASS_SINK - .0042), edges = new Map();
  for (let i = vStart; i < vStart + count; i++) {
    const u = mesh.uv[2 * i], v = mesh.uv[2 * i + 1], f = inner.frame(u, v);
    mesh.v(f.p, vScale(f.n, -1), ZONE.GLASS, 1, u, v);
  }
  function edge(a, b) {
    const key = (Math.min(a, b) - vStart) * count + Math.max(a, b) - vStart;
    if (!edges.delete(key)) edges.set(key, [a, b]);
  }
  for (let i = iStart; i < end; i += 3) {
    const [a, b, c] = mesh.i.slice(i, i + 3);
    mesh.tri(a + count, c + count, b + count);
    edge(a, b); edge(b, c); edge(c, a);
  }
  // The blackened edge is opaque, so it does not shine through the next pane.
  const solidV = solid.vertexCount, solidI = solid.i.length;
  const p = i => [mesh.p[i * 3 + 2], mesh.p[i * 3], mesh.p[i * 3 + 1]];
  for (const [a, b] of edges.values()) {
    if (mesh.uv[2 * a + 1] === 0 && mesh.uv[2 * b + 1] === 0) continue;
    const outsideA = p(a), outsideB = p(b), insideA = p(a + count), insideB = p(b + count);
    const n = vNorm(vCross(vSub(outsideA, outsideB), vSub(insideA, outsideA)));
    solid.quad(...[outsideB, outsideA, insideA, insideB].map(point => solid.v(point, n, ZONE.TRIM, .4)));
  }
  mesh.mirrorRange(vStart, iStart);
  solid.mirrorRange(solidV, solidI);
}

// ---- Assembly 1: Master Teardrop Canopy, Carbon Roof Hoop, Glazing, Door Shutline & Features -------
function addMasterCanopyAndCoaming(mesh, glazing = mesh) {
  const sGridMain = gridRanges([
    [GH_S0, -1.870, 12],      // the wiper housing's half-round nose
    [-1.870, -1.66, 10],
    [-1.66, -1.58, 20],
    [-1.58, -1.52, 3],
    [-1.52,  -0.80, 20],
    [-0.80,  -0.61, 22],
    [-0.61,  -0.565, 18],
    [-0.565, -0.40, 18],
    [-0.40,  -0.06, 16],
    [-0.06,   0.036, 8],
    [ 0.036,  0.056, 10],
    [ 0.056,  0.16, 16],
    [ 0.16,   0.36, 22],
    [ 0.36,   1.34, 40],
    [ 1.34,   1.42, 6],
    [ 1.42,   1.56, 54],
    [ 1.56,   1.76, 50],
    [ 1.76,   GH_S1, 24],
  ]);
  const vGridMain = gridRanges([
    [0.00, 0.10, 5],
    [0.10, 0.30, 13],
    [0.30, 0.362, 4],
    [0.362, 0.446, 18],
    [0.446, 0.492, 3],
    [0.492, 0.508, 3],
    [0.508, 0.696, 12],
    [0.696, 0.712, 5],
    [0.712, 0.798, 6],
    [0.798, 0.814, 5],
    [0.814, 1.00, 13],
  ]);

  const carbonAo = (s, v) => {
    const beltFade = 1 - 0.10 * sstep5(0.88, 1.0, v);
    const rearFade = 1 - 0.08 * sstep5(1.30, 2.19, s);
    return 0.96 * beltFade * rearFade;
  };
  const GROOVE = .0015, SEAT = .0008;      // half of a cover's groove, and the gap round a pane
  const inDoor = (s, v) => -sdfDoorPanel(s, v) - SHUT - EDGE_R, outDoor = (s, v) => sdfDoorPanel(s, v) - SHUT - EDGE_R;

  // Roll the carbon over at every edge that one of `edges` cuts, and turn it down into the gap.
  const finish = (loops, edges, opts) => {
    for (const loop of loops) {
      const near = loop.pts.map(q => edges.some(f => Math.abs(f(q.u, q.v)) < 2e-4));
      if (loop.closed && near.every(Boolean)) { emitTrimFlange(mesh, GH_SURF, loop, opts); continue; }
      let pts = loop.pts, on = near;
      if (loop.closed) { const k = near.indexOf(false); pts = [...pts.slice(k), ...pts.slice(0, k)]; on = [...near.slice(k), ...near.slice(0, k)]; }
      let run = [];
      for (let i = 0; i <= pts.length; i++) {
        if (i < pts.length && on[i]) { run.push(pts[i]); continue; }
        if (run.length > 1) emitTrimFlange(mesh, GH_SURF, { closed: false, pts: run }, opts);
        run = [];
      }
    }
  };
  const shutEdge = { rollR: EDGE_R, depth: .0070, rollSegs: 3, depthSegs: 1, zone: ZONE.CARBON, innerZone: ZONE.TRIM, aoStart: .92, aoEnd: .25, mirror: true };
  const fineEdge = { rollR: .0005, depth: .0050, rollSegs: 2, depthSegs: 1, zone: ZONE.CARBON, innerZone: ZONE.TRIM, aoStart: .90, aoEnd: .25, mirror: true };

  // The fixed shell: cowl tongue, roof, belt and engine cover.
  const aroundScreen = (s, v) => sdfWindscreen(s, v) - SEAT, aroundHinge = (s, v) => sdfHinge(s, v) - GROOVE;
  const aroundScoop = (s, v) => sdfScoop(s, v);
  const fixedRes = emitSurface(mesh, GH_SURF, sGridMain, vGridMain, {
    trim: (s, v, p) => Math.min(aroundScreen(s, v), outDoor(s, v), aroundHinge(s, v), aroundScoop(s, v), sdfFuelHole3D(p), sdfTrough(s, p[1]),
      sdfPipe(s, p[1]), sdfLegGap(s, p[1]), sdfGill(s, p[1]), Math.max(.16 - s, s - 1.50, p[1] - creaseEdge(s) + .005)),
    zone: ZONE.CARBON, ao: carbonAo, mirror: true,
  });
  finish(fixedRes.loops, [outDoor], shutEdge);
  finish(fixedRes.loops, [aroundScreen, aroundHinge], fineEdge);
  finish(fixedRes.loops, [(s, v) => sdfTrough(s, widthAt(s, v))], { ...fineEdge, rollR: .0018, depth: .0040, rollSegs: 5, innerZone: ZONE.CARBON, aoEnd: .6 });
  finish(fixedRes.loops, [aroundScoop], { ...fineEdge, rollR: .0016, depth: .0030, rollSegs: 4, innerZone: ZONE.CARBON, aoEnd: .6 });

  // The door's woven skin.
  const aroundSide = (s, v) => sdfSideGlass(s, v) - SEAT, aroundPaddle = (s, v) => sdfPaddle(s, v) - .0009;
  const doorRes = emitSurface(mesh, GH_SURF, gridRanges([[-.80, -.61, 18], [-.61, -.565, 18], [-.565, -.40, 18], [-.40, -.05, 22], [-.05, .036, 10], [.036, .052, 8]]), gridRanges([[.11, .30, 13], [.30, .362, 4], [.362, .446, 18], [.446, .696, 18], [.696, .712, 5], [.712, .798, 6], [.798, .814, 5], [.814, 1.00, 13]]), {
    trim: (s, v) => Math.min(inDoor(s, v), aroundSide(s, v), aroundHinge(s, v), aroundPaddle(s, v)), zone: ZONE.CARBON, ao: carbonAo, mirror: true,
  });
  finish(doorRes.loops, [inDoor], shutEdge);
  finish(doorRes.loops, [aroundSide, aroundHinge, aroundPaddle], fineEdge);

  // A dark seal under the shut line. Across the scoop it lies at the bottom of the recess.
  {
    const vStart = mesh.vertexCount, iStart = mesh.i.length, rows = [];
    const path = _doorPath.map(([s, y]) => [s, y / V_SCALE]);
    path.forEach(([s, v], i) => {
      const f = GH_SURF.frame(s, v), before = GH_SURF.frame(...path[Math.max(0, i - 1)]).p, after = GH_SURF.frame(...path[Math.min(path.length - 1, i + 1)]).p;
      const side = vNorm(vCross(f.n, vNorm(vSub(after, before)))), base = vAdd(f.p, vScale(f.n, sdfScoop(s, v) < -.001 ? -.0195 : -.0066));
      rows.push([-.0065, 0, .0065].map((k, j) => mesh.v(vAdd(base, vScale(side, k)), f.n, ZONE.TRIM, j === 1 ? .14 : .22)));
    });
    for (let i = 1; i < rows.length; i++) for (const j of [0, 1]) mesh.quad(rows[i - 1][j], rows[i][j], rows[i][j + 1], rows[i - 1][j + 1]);
    mesh.mirrorRange(vStart, iStart);
  }

  const screenS = gridRanges([[-1.59, -.95, 20], [-.95, -.62, 16], [-.62, -.56, 14]]), screenV = gridRanges([[0, .37, 13], [.37, .45, 14], [.45, .985, 22]]);
  const sideS = gridRanges([[-.80, -.62, 12], [-.62, -.56, 14], [-.56, -.02, 24], [-.02, .045, 8]]), sideV = gridRanges([[.42, .47, 8], [.47, .94, 22], [.94, .99, 6]]);
  // The panes, flush with the carbon, and the black border printed on their inner face. It hides the screen pillar.
  addLaminatedPane(glazing, mesh, screenS, screenV, (s, v) => Math.max(sdfWindscreen(s, v) + SEAT, -outDoor(s, v) - EDGE_R));
  addLaminatedPane(glazing, mesh, sideS, sideV, (s, v) => Math.max(sdfSideGlass(s, v) + SEAT, -inDoor(s, v) - EDGE_R));
  const printed = makeOffsetGhSurf(-GLASS_SINK - .0046);
  const border = (us, vs, pane, clear) => {
    const { loops } = emitSurface(mesh, printed, us, vs, { trim: (s, v) => Math.min(.004 - pane(s, v), clear(s, v)), zone: ZONE.TRIM, ao: .80, mirror: true });
    for (const loop of loops) if (loop.pts.every(q => Math.abs(clear(q.u, q.v)) < 3e-4)) {
      emitTrimFlange(mesh, printed, loop, { rollR: .0004, depth: .0150, rollSegs: 1, depthSegs: 1, zone: ZONE.TRIM, aoStart: .6, aoEnd: .3, mirror: true });
    }
  };
  border(screenS, screenV, sdfWindscreen, sdfClearFront);
  border(sideS, sideV, sdfSideGlass, sdfClearSide);

  // The structure behind, faced inwards to the cabin.
  emitSurface(mesh, makeOffsetGhSurf(-0.020), linspace(-1.65, 0.24, 50), linspace(0.0, 0.99, 30), {
    trim: (s, v) => Math.min(sdfClearFront(s, v), sdfClearSide(s, v)), flip: true, zone: ZONE.CARBON, ao: 0.44, mirror: true,
  });

  addFuelFillerFlap(mesh, fixedRes.loops);
  addDoorFurniture(mesh, finish, fineEdge, shutEdge, inDoor, outDoor, GROOVE);
}

// A disc lying on the canopy: a fastener through the glass, or a screw sunk in the carbon.
function addStud(mesh, s, v, rings) {
  const f = GH_SURF.frame(s, v), e1 = vNorm(f.su), e2 = vNorm(vCross(f.n, e1)), vStart = mesh.vertexCount, iStart = mesh.i.length, n = 20;
  const at = (r, h, a) => vAdd(f.p, vAdd(vScale(f.n, h), vAdd(vScale(e1, r * Math.cos(a)), vScale(e2, r * Math.sin(a)))));
  for (let k = 1; k < rings.length; k++) {
    const [r0, h0, zone] = rings[k - 1], [r1, h1] = rings[k], l = Math.hypot(r1 - r0, h1 - h0) || 1;
    const row = (r, h) => linspace(0, TAU, n + 1).map(a => mesh.v(at(r, h, a), vNorm(vAdd(vScale(f.n, (r0 - r1) / l), vScale(vAdd(vScale(e1, Math.cos(a)), vScale(e2, Math.sin(a))), (h1 - h0) / l))), zone, .85));
    const a = row(r0, h0), b = row(r1, h1);
    for (let i = 0; i < n; i++) mesh.quad(a[i], a[i + 1], b[i + 1], b[i]);
  }
  mesh.mirrorRange(vStart, iStart);
}

// The release lever on a hinge cover: a rod leaning outboard and a little forward from a low tab.
function addLever(mesh, f, zone) {
  const aft = vNorm(vSub([1, 0, 0], vScale(f.n, f.n[0]))), out = vNorm(vCross(f.n, aft)), base = vAdd(f.p, vScale(f.n, .0008));
  const lean = vNorm(vAdd(vScale(f.n, .85), vAdd(vScale(out, .46), vScale(aft, -.20)))), round = (x, from) => (x > from ? Math.sqrt(Math.max(.04, 1 - ((x - from) / (1 - from)) ** 2)) : 1);
  emitSmoothTube(mesh, linspace(-1, 1, 11).map(x => vAdd(base, vAdd(vScale(aft, .0075 * x + .002), vScale(f.n, .0012)))), (u, a) => { const k = round(Math.abs(2 * u - 1), .55); return [.0042 * k * Math.cos(a), .0034 * k * Math.sin(a)]; },
    { nSect: 16, zone, ao: .75, mirror: true, refUp: f.n });
  emitSmoothTube(mesh, linspace(0, 1, 14).map(x => vAdd(base, vScale(lean, .0285 * x))), (u, a) => { const k = round(u, .9); return [.0040 * k * Math.cos(a), .0040 * k * Math.sin(a)]; },
    { nSect: 16, zone, ao: .9, mirror: true, refUp: aft });
}

// The painted skins still end on the earlier, 10 mm wider outline of the canopy between the screen and the door. This strip carries the paint
// on to the carbon edge, just below the skins' own level.
const SKIN_EDGE = pchipPts([[-1.02, .4176], [-.96, .4412], [-.9, .4632], [-.85, .4808], [-.8, .4968], [-.75, .5098], [-.7, .5200], [-.65, .5294], [-.6, .5361], [-.52, .5423], [-.45, .5466]]);
// The skins' nets stop at that outline and at the door's shut line; `onSkin` carries them on straight.
function onSkin(s, w, lift = 0) {
  const { p, n } = topFrame(s, w);
  return { p: [s, w, p[2] - ((s - p[0]) * n[0] + (w - p[1]) * n[1]) / n[2] + lift], n };
}
function addSillFill(mesh) {
  const vStart = mesh.vertexCount, iStart = mesh.i.length, R = .0012;
  const at = (s, w) => onSkin(s, w, -.0003);
  for (const [a, b] of [[-1.02, -.7735 - SHUT], [-.7735 + SHUT, -.45]]) {
    const rows = linspace(a, b, Math.ceil((b - a) / .012) + 1).map(s => {
      const inner = greenhouseEdge(s).w + .0010, outer = Math.max(inner + R + .0002, SKIN_EDGE.eval(s) + .0008);
      const rim = at(s, inner + R), low = vSub(rim.p, vScale(rim.n, R)), side = vNorm([0, -rim.n[2], rim.n[1]]);
      const roll = [2.2, 1.6, 1.05, .5].map(k => { const n = vAdd(vScale(rim.n, Math.cos(k)), vScale(side, Math.sin(k))); return mesh.v(vAdd(low, vScale(n, R)), n, ZONE.PAINT, .9); });
      return [...roll, ...linspace(0, 1, 4).map(t => { const f = at(s, lerp(inner + R, outer, t)); return mesh.v(f.p, f.n, ZONE.PAINT, 1); })];
    });
    for (let i = 1; i < rows.length; i++) for (let j = 1; j < rows[0].length; j++) mesh.quad(rows[i - 1][j - 1], rows[i][j - 1], rows[i][j], rows[i - 1][j]);
  }
  mesh.mirrorRange(vStart, iStart);
}

// The second hinge cover of each door lies on the painted shoulder (005 and 012). The panel there is not cut:
// the cover stands a little proud of it, over the shut line, and the groove is drawn round it.
function addShoulderCover(mesh) {
  const outer = [[-.8505, .5010], [-.8300, .5080], [-.8056, .5152], [-.7790, .5222], [-.7509, .5286], [-.7225, .5348], [-.6963, .5414], [-.6700, .5470], [-.6460, .5520]];
  const inner = [[-.6370, .5300], [-.6640, .5235], [-.6963, .5160], [-.7225, .5095], [-.7509, .5025], [-.7790, .4965], [-.8056, .4900], [-.8300, .4845], [-.8430, .4820]]
    .map(([s, w]) => [s, Math.max(w, greenhouseEdge(s).w + .0045)]);
  // Two skins meet under the cover, a few millimetres apart in places: it follows the higher one past the shut line.
  const JOIN = -.7735, clam = (s, w) => { const f = onSkin(Math.max(s, -.7799), w); return f.p[2] - (s - f.p[0]) * f.n[0] / f.n[2]; };
  const bonnet = (s, w) => panelHeight('bonnet', s, w) ?? clam(s, w);
  const height = (s, w) => {
    if (s < JOIN - .07) return bonnet(s, w);
    if (s > JOIN + .06) return clam(s, w);
    const step = sstep5(-.0015, .0015, bonnet(JOIN, w) - clam(JOIN, w));
    return lerp(bonnet(s, w), clam(s, w), lerp(sstep5(JOIN - .06, JOIN, s), sstep5(JOIN, JOIN + .05, s), step));
  };
  const skin = (s, w) => {
    const e = .002;
    return { p: [s, w, height(s, w)], n: vNorm([-(height(s + e, w) - height(s - e, w)) / (2 * e), -(height(s, w + e) - height(s, w - e)) / (2 * e), 1]) };
  };
  const corner = (a, b, c, r) => {                       // a fillet between two sides of the loop
    const u = vNorm([a[0] - b[0], a[1] - b[1], 0]), v = vNorm([c[0] - b[0], c[1] - b[1], 0]);
    return linspace(0, 1, 7).map(t => [0, 1].map(k => (1 - t) ** 2 * (b[k] + u[k] * r) + 2 * t * (1 - t) * b[k] + t * t * (b[k] + v[k] * r)));
  };
  const loop = [], all = [...outer, ...inner], sharp = new Set([0, outer.length - 1, outer.length, all.length - 1]);
  all.forEach((q, i) => loop.push(...(sharp.has(i) ? corner(all.at(i - 1), q, all[(i + 1) % all.length], .0085) : [q])));
  const vStart = mesh.vertexCount, iStart = mesh.i.length, n = loop.length;
  const rows = loop.map((q, i) => {
    const f = skin(...q), a = loop.at(i - 1), b = loop[(i + 1) % n], t = vNorm(vSub(skin(...b).p, skin(...a).p)), side = vNorm(vCross(f.n, t));
    return [-.0016, 0, .0016].map(k => mesh.v(vAdd(vAdd(f.p, vScale(f.n, .0017)), vScale(side, k)), f.n, ZONE.TRIM, .18));
  });
  for (let i = 0; i < n; i++) for (const j of [0, 1]) mesh.quad(rows[i][j], rows[(i + 1) % n][j], rows[(i + 1) % n][j + 1], rows[i][j + 1]);
  // the cover itself, from its inner to its outer side
  const rail = (k) => { const c = [0, 1].map(x => pchipPts(linspace(0, 1, k.length).map((t, i) => [t, k[i][x]]))); return t => c.map(q => q.eval(t)); };
  const lo = rail([...inner].reverse()), hi = rail(outer), inside = (s, w) => sdfPolygon(s, w, loop);
  const plate = analyticSurface((t, k) => { const a = lo(clamp(t, 0, 1)), b = hi(clamp(t, 0, 1)), f = skin(lerp(a[0], b[0], k), lerp(a[1], b[1], k)); return vAdd(f.p, vScale(f.n, .0010)); }, 1e-3, 1e-3);
  emitSurface(mesh, plate, linspace(0, 1, 31), linspace(0, 1, 9), { trim: (t, k, p) => -inside(p[0], p[1]) - .0010, zone: ZONE.PAINT, ao: 1, flip: plate.frame(.5, .5).n[2] < 0, mirror: false });
  mesh.mirrorRange(vStart, iStart);
  addLever(mesh, skin(-.7030, .5262), ZONE.MACHINED);
}

// Hinge covers with their levers, the handle, the fasteners and the panel joint on the roof.
function addDoorFurniture(mesh, finish, fineEdge, shutEdge, inDoor, outDoor, groove) {
  const darkBed = (poly, us, vs, grow, depth) => emitSurface(mesh, makeOffsetGhSurf(-depth), us, vs, { trim: (s, v) => grow - poly(s, v), zone: ZONE.TRIM, ao: .18, mirror: true });

  const inHinge = (s, v) => -sdfHinge(s, v) - groove;
  const hingeS = linspace(-.700, -.408, 60), hingeV = linspace(.270, .515, 34);
  const cover = emitSurface(mesh, GH_SURF, hingeS, hingeV, { trim: inHinge, zone: ZONE.CARBON, ao: .92, mirror: true });
  finish(cover.loops, [inHinge], fineEdge);
  darkBed(sdfHinge, hingeS, hingeV, .004, .0044);
  addLever(mesh, GH_SURF.frame(-.4845, .4645), ZONE.TRIM);
  addShoulderCover(mesh);

  const inPaddle = (s, v) => -sdfPaddle(s, v) - .0009;
  const paddleS = linspace(-.012, .0475, 40), paddleV = linspace(.695, .816, 34);
  const paddle = emitSurface(mesh, GH_SURF, paddleS, paddleV, { trim: (s, v) => Math.min(inPaddle(s, v), inDoor(s, v)), zone: ZONE.CARBON, ao: .94, mirror: true });
  finish(paddle.loops, [inPaddle], fineEdge);
  finish(paddle.loops, [inDoor], { ...shutEdge, depth: .0200, depthSegs: 2 });
  emitSurface(mesh, makeOffsetGhSurf(-.0046), paddleS, paddleV, { trim: (s, v) => Math.min(.003 - sdfPaddle(s, v), inDoor(s, v)), zone: ZONE.TRIM, ao: .18, mirror: true });

  // The scoop runs from edge to edge, deepest at the shut line and under its upper lip, and shallows to the tail.
  const along = line => { const n = line.length - 1; return u => { const x = clamp(u, 0, 1) * n, i = Math.min(n - 1, Math.floor(x)); return [0, 1].map(k => lerp(line[i][k], line[i + 1][k], x - i)); }; };
  const upper = along(_scoopTop), foot = along(_scoopFoot);
  const sunk = (u, t) => {
    const a = upper(u), b = foot(u), s = lerp(a[0], b[0], t), v = lerp(a[1], b[1], t) / V_SCALE, f = GH_SURF.frame(s, v), k = 2 * clamp(t, 0, 1) ** .80 - 1;
    const tail = clamp((s - .046) / .106, 0, 1);
    return [s, v, f, .0016 + .0175 * (1 - tail ** 1.5) * (1 - Math.abs(k) ** 3.0)];
  };
  const scoop = analyticSurface((u, t) => { const [, , f, d] = sunk(u, t); return vAdd(f.p, vScale(f.n, -d)); }, 2e-3, 4e-3);
  const first = (() => { let u = 0; while (u < .5 && outDoor(...sunk(u, .5).slice(0, 2)) < -EDGE_R) u += .002; return u; })();
  emitSurface(mesh, scoop, linspace(first, 1, 34), linspace(0, 1, 25), { zone: ZONE.CARBON, ao: (u, t) => 1 - 26 * sunk(u, t)[3], mirror: true });

  for (const [s, v] of [[-.6355, .4475], [-.7865, .1755], [-.7015, .671], [-.794, .867]]) {
    addStud(mesh, s, v, [[.0068, -.0008, ZONE.METAL], [.0068, .0036, ZONE.METAL], [.0060, .0044, ZONE.METAL], [.0022, .0044, ZONE.TRIM], [.0014, .0036, ZONE.TRIM], [0, .0036, ZONE.TRIM]]);
  }
  for (const [s, v] of [[-.5685, .3340], [-.7200, .2730], [-.5960, .4225], [-.0180, .7700]]) {
    addStud(mesh, s, v, [[.0046, .00005, ZONE.TRIM], [.0042, .00025, ZONE.METAL], [.0014, .0003, ZONE.TRIM], [0, .0003, ZONE.TRIM]]);
  }

  // The joint between the roof's forward corner piece and the roof.
  const joint = through([[-.5615, .3290], [-.585, .3040], [-.6090, .2860], [-.645, .2670], [-.692, .2585], [-.7395, .2625]], .010).map(([s, y]) => GH_SURF.frame(s, y / V_SCALE));
  const vStart = mesh.vertexCount, iStart = mesh.i.length;
  const rows = joint.map((f, i) => {
    const side = vNorm(vCross(f.n, vSub(joint[Math.min(i + 1, joint.length - 1)].p, joint[Math.max(i - 1, 0)].p))), p = vAdd(f.p, vScale(f.n, .00015));
    return [-1, 1].map(k => mesh.v(vAdd(p, vScale(side, k * .0006)), f.n, ZONE.TRIM, .3));
  });
  for (let i = 1; i < rows.length; i++) mesh.quad(rows[i - 1][0], rows[i][0], rows[i][1], rows[i - 1][1]);
  mesh.mirrorRange(vStart, iStart);
}

// Flush circular carbon fuel filler cap with crisp 2.7 mm chamfered dark ring groove (Top Gear 015 & 016)
function addFuelFillerFlap(mesh, fixedLoops) {
  // 1. Chamfered ring wall on the cutout loop around the fuel flap
  for (const lp of fixedLoops) {
    if (!lp.closed || lp.pts.length < 8) continue;
    const fr0 = GH_SURF.frame(lp.pts[0].u, lp.pts[0].v);
    if (vLen(vSub(fr0.p, _fuelCenterFr.p)) < FUEL_R_HOLE + 0.015) {
      emitTrimFlange(mesh, GH_SURF, lp, {
        rollR: 0.0010, depth: 0.0045, rollSegs: 2, depthSegs: 1,
        zone: ZONE.CARBON, innerZone: ZONE.TRIM, aoStart: 0.90, aoEnd: 0.22, mirror: true,
      });
    }
  }

  // Build local orthonormal tangent frame at fuel flap center on GH_SURF (e1 x e2 = +n!)
  const cFr = _fuelCenterFr;
  const e1 = vNorm(cFr.su);
  const e2 = vNorm(vCross(cFr.n, e1));
  const vStart = mesh.vertexCount, iStart = mesh.i.length;

  // The point of the skin at a true distance from the centre, so the flap stays round on the slope.
  const evalOnGh = (x, y, normalOff = 0) => {
    const radius = Math.hypot(x, y);
    let k = 1, hit;
    for (let i = 0; i < 5; i++) {
      const target = vAdd(cFr.p, vAdd(vScale(e1, x * k), vScale(e2, y * k)));
      hit = ghEvalAtSW(target[0], target[1]);
      if (radius > 1e-6) k *= radius / vLen(vSub(hit.p, cFr.p));
    }
    return { p: vAdd(hit.p, vScale(hit.n, normalOff)), n: hit.n };
  };

  // 2. Annular dark recessed groove channel floor ONLY beneath the 2.7 mm ring gap (zero overlap under cap center!)
  const nSeg = 56;
  const gIn = [], gOut = [];
  for (let k = 0; k < nSeg; k++) {
    const a = (k / nSeg) * TAU;
    const ca = Math.cos(a), sa = Math.sin(a);
    const qi = evalOnGh((FUEL_R_DISC - 0.003) * ca, (FUEL_R_DISC - 0.003) * sa, -0.0042);
    const qo = evalOnGh((FUEL_R_HOLE + 0.003) * ca, (FUEL_R_HOLE + 0.003) * sa, -0.0042);
    gIn.push(mesh.v(qi.p, qi.n, ZONE.TRIM, 0.14));
    gOut.push(mesh.v(qo.p, qo.n, ZONE.TRIM, 0.14));
  }
  for (let k = 0; k < nSeg; k++) {
    const k2 = (k + 1) % nSeg;
    mesh.quad(gIn[k], gOut[k], gOut[k2], gIn[k2]);
  }

  // 3. Flush sculpted carbon fuel flap disc with crisp 1.2 mm rolled chamfered rim
  const rings = [0.24, 0.50, 0.76, 0.945, 0.985, 1.00, 1.00];
  const offN  = [0.000, 0.000, 0.000, 0.000, -0.0004, -0.0014, -0.0042];
  const ctrTop = evalOnGh(0, 0, 0);
  const cTopId = mesh.v(ctrTop.p, ctrTop.n, ZONE.CARBON, 0.96);
  const rGrid = [];
  for (let r = 0; r < rings.length; r++) {
    const row = [];
    const rad = FUEL_R_DISC * rings[r];
    for (let k = 0; k < nSeg; k++) {
      const a = (k / nSeg) * TAU;
      const ca = Math.cos(a), sa = Math.sin(a);
      const q = evalOnGh(rad * ca, rad * sa, offN[r]);
      const radDir = vNorm(vAdd(vScale(e1, ca), vScale(e2, sa)));
      const nrm = r <= 3 ? q.n : (r === 4 ? vNorm(vLerp(q.n, radDir, 0.35)) : (r === 5 ? vNorm(vLerp(q.n, radDir, 0.78)) : radDir));
      const z = r >= 6 ? ZONE.TRIM : ZONE.CARBON;
      const ao = r <= 3 ? 0.96 : (r === 4 ? 0.88 : (r === 5 ? 0.60 : 0.25));
      row.push(mesh.v(q.p, nrm, z, ao));
    }
    rGrid.push(row);
  }
  for (let k = 0; k < nSeg; k++) mesh.tri(cTopId, rGrid[0][k], rGrid[0][(k + 1) % nSeg]);
  for (let r = 0; r < rings.length - 1; r++) {
    for (let k = 0; k < nSeg; k++) {
      const k2 = (k + 1) % nSeg;
      mesh.quad(rGrid[r][k], rGrid[r + 1][k], rGrid[r + 1][k2], rGrid[r][k2]);
    }
  }
  mesh.mirrorRange(vStart, iStart);
}

// Form the stalk and housing on sections square to the bend. The chord stays
// in the fore-aft direction and the rear-facing glass has one optical surface.
// 001/004 constrain the rise and roll, 005 the chord and sweep. 003 and 011
// show how the blade thickens into the head and how the frame carries the pane.
function addSwanNeckMirrors(mesh) {
  // Centre breadth and height, half-thickness, trailing edge, leading edge (m): a flat blade up from its base on the
  // fender, bent over into a pod with a recessed glass (edges from 004 and 005, thickness and bend from 001).
  const sections = [
    [.8330, .6720, .0050, -.8942, -.9758], [.8355, .6880, .0048, -.8912, -.9680], [.8398, .7080, .0047, -.8876, -.9590],
    [.8445, .7280, .0046, -.8840, -.9500], [.8495, .7475, .0046, -.8802, -.9412], [.8545, .7635, .0050, -.8764, -.9338],
    [.8607, .7758, .0062, -.8726, -.9272], [.8693, .7852, .0082, -.8684, -.9222], [.8822, .7910, .0118, -.8636, -.9186],
    [.8998, .7932, .0182, -.8578, -.9153], [.9250, .7930, .0252, -.8497, -.9120], [.9530, .7928, .0293, -.8408, -.9092],
    [.9830, .7930, .0303, -.8314, -.9026], [1.0080, .7933, .0284, -.8243, -.8890], [1.0250, .7935, .0244, -.8203, -.8700],
    [1.0360, .7938, .0188, -.8180, -.8512], [1.0415, .7940, .0122, -.8169, -.8365], [1.0438, .7940, 0, -.8163, -.8163],
  ];
  const arc = [0];
  for (let i = 1; i < sections.length; i++) arc.push(arc[i - 1] + Math.hypot(sections[i][0] - sections[i - 1][0], sections[i][1] - sections[i - 1][1]));
  // Sampling by angle at the outer tip gives the rolled end a finite radius.
  const length = arc.at(-1), uAt = d => 1 - Math.sqrt(Math.max(0, 1 - d / length));
  const distances = arc.map(uAt);
  const [breadth, elevation, radius, trailing, leading] = [0, 1, 2, 3, 4].map((axis) =>
    new CubicSpline1D(distances, sections.map(row => row[axis]), null, axis < 2 ? 0 : null));
  const podded = u => sstep5(.862, .905, breadth.eval(clamp(u, 0, 1)));
  const cutAt = u => 1.08 * podded(u);
  const ringPoint = (u, across, nose) => {
    const t = clamp(u, 0, 1), at = Math.min(t, .999), dw = breadth.deriv(at), dh = elevation.deriv(at), speed = Math.hypot(dw, dh);
    const offset = Math.max(0, radius.eval(t)) * across;
    return [lerp(trailing.eval(t), leading.eval(t), nose), breadth.eval(t) - offset * dh / speed, elevation.eval(t) + offset * dw / speed];
  };
  const shellPoint = (u, v) => {
    const cut = cutAt(u), a = lerp(cut, TAU - cut, v), e = lerp(.60, 1, podded(u)), power = x => Math.sign(x) * Math.abs(x) ** e;
    const c = Math.cos(cut), k = power(Math.cos(a));
    return ringPoint(u, power(Math.sin(a)), (c - k) / (1 + c));
  };
  const aftPoint = (u, y) => ringPoint(u, y * Math.sin(cutAt(u)) ** lerp(.60, 1, podded(u)), 0);
  // The glass: where its frame starts and ends along the pod, and the frame's half-height there.
  const uOf = w => { let lo = 0, hi = 1; for (let k = 0; k < 50; k++) { const m = (lo + hi) / 2; if (breadth.eval(m) < w) lo = m; else hi = m; } return (lo + hi) / 2; };
  const W0 = .8950, W1 = 1.0388;
  const paneWidth = w => .94 * Math.max(0, 1 - Math.abs(2 * (w - W0) / (W1 - W0) - 1) ** 2.7) ** (1 / 2.7);
  const paneW = linspace(0, Math.PI, 41).map(a => lerp(W0, W1, (1 - Math.cos(a)) / 2)), paneU = paneW.map(uOf);
  const ug = linspace(0, 1, 90), stations = [...ug.filter(u => u < paneU[0] - .004), ...paneU, ...ug.filter(u => u > paneU.at(-1) + .004)];
  const meridian = linspace(0, 1, 37);
  emitSurface(mesh, analyticSurface(shellPoint, .0002, .0002), stations, meridian, { zone: ZONE.PAINT });
  const aft = analyticSurface(aftPoint, .0002, .0002);
  for (const range of [stations.filter((u, i) => u <= paneU[0] && cutAt(stations[i + 1]) > 0), stations.filter(u => u >= paneU.at(-1) && u < .9995)]) {
    emitSurface(mesh, aft, range, linspace(-1, 1, 9), { zone: ZONE.PAINT });
  }
  for (const sign of [-1, 1]) {
    const lip = analyticSurface((u, t) => aftPoint(u, sign * lerp(paneWidth(breadth.eval(clamp(u, 0, 1))), 1, t)), .0002, .0002);
    emitSurface(mesh, lip, paneU, linspace(0, 1, 4), { flip: sign < 0, zone: ZONE.PAINT });
  }
  // Frame: the lip rolls in, a wall runs forward, a dark gap, and the glass 9 mm back.
  const first = mesh.vertexCount, indices = mesh.i.length;
  const rim = [...paneU.map((u, i) => [u, paneWidth(paneW[i])]), ...[...paneU.keys()].reverse().slice(1, -1).map(i => [paneU[i], -paneWidth(paneW[i])])];
  const centre = [.5 * (W0 + W1), .7932];
  const ring = (inset, depth) => rim.map(([u, y]) => {
    const p = aftPoint(u, y), dw = centre[0] - p[1], dh = centre[1] - p[2], l = Math.hypot(dw, dh * 2.4) || 1;
    return [p[0] - depth, p[1] + inset * dw / l, p[2] + inset * dh * 2.4 / l];
  });
  const roll = .0022, frame = [
    ...linspace(0, Math.PI / 2, 5).map(a => ({ p: ring(roll * Math.sin(a), roll * (1 - Math.cos(a))), a, zone: ZONE.PAINT, ao: lerp(1, .8, a / 1.57) })),
    { p: ring(roll + .0003, .0085), a: Math.PI / 2, zone: ZONE.PAINT, ao: .55 },
    { p: ring(roll + .0003, .0085), a: 0, zone: ZONE.TRIM, ao: .2, seam: true }, { p: ring(roll + .0014, .0094), a: 0, zone: ZONE.TRIM, ao: .1 },
    { p: ring(roll + .0014, .0094), a: -.5, zone: ZONE.CHROME, ao: .9, seam: true }, { p: ring(roll + .0022, .0086), a: -.2, zone: ZONE.CHROME, ao: 1 },
  ];
  const facing = [.957, -.29, 0], rows = frame.map(({ p, a, zone, ao }) => p.map((q, k) => {
    const inDir = vNorm([0, centre[0] - q[1], (centre[1] - q[2]) * 2.4]);
    return mesh.v(q, vNorm(vAdd(vScale(facing, Math.cos(a)), vScale(inDir, Math.sin(a)))), zone, ao);
  }));
  for (let r = 1; r < rows.length; r++) if (!frame[r].seam) for (let k = 0; k < rim.length; k++) {
    const m = (k + 1) % rim.length;
    mesh.quad(rows[r - 1][k], rows[r - 1][m], rows[r][m], rows[r][k]);
  }
  // (the glass itself: the mirror's reflective face, flat, render/mirrors.js)
  const glass = ring(roll + .0022, .0086), hub = mesh.v(glass.reduce((c, p) => vAdd(c, vScale(p, 1 / glass.length)), [0, 0, 0]), facing, ZONE.MIRROR, 1);
  const pane = glass.map(p => mesh.v(p, facing, ZONE.MIRROR, 1));
  for (let k = 0; k < pane.length; k++) mesh.tri(hub, pane[k], pane[(k + 1) % pane.length]);
  mesh.mirrorRange(first, indices);

  // Base: a separate plinth on the fender, its egg-shaped shut line around it, filleted up into the blade.
  const oval = (v, out = 0) => {
    const a = TAU * v, c = Math.cos(a), s = -.9400 + (.0578 + out) * c, w = .8278 + .0016 * c - (.0178 + out) * (1 - .16 * c) * Math.sin(a);
    return [s, w, skinHeight(s, w) + .0002];
  };
  const skirt = patch2((t, v) => {
    const o = oval(v), r = shellPoint(0, v), up = vNorm(vSub(shellPoint(.02, v), r)), rise = r[2] - o[2];
    const b = vAdd(o, [.60 * (r[0] - o[0]), .60 * (r[1] - o[1]), .0012]), c = vSub(r, vScale(up, Math.max(.004, .75 * rise))), q = 1 - t;
    return [0, 1, 2].map(k => q * q * q * o[k] + 3 * q * q * t * b[k] + 3 * q * t * t * c[k] + t * t * t * r[k]);
  });
  emitSurface(mesh, skirt, linspace(0, 1, 13), linspace(0, 1, 49), { zone: ZONE.PAINT });
  const shut = patch2((t, v) => oval(v, lerp(.0014, 0, t)));
  emitSurface(mesh, shut, [0, 1], linspace(0, 1, 49), { zone: ZONE.TRIM, ao: .25 });
}
// Frames of a patch by central differences inside u, v in [0, 1]; closed in v.
const patch2 = fn => ({
  frame(u, v) {
    const d = 1e-4, wrap = x => x < 0 ? x + 1 : x > 1 ? x - 1 : x, u0 = Math.max(0, u - d), u1 = Math.min(1, u + d);
    const p = fn(u, v), su = vSub(fn(u1, v), fn(u0, v)), sv = vSub(fn(u, wrap(v + d)), fn(u, wrap(v - d)));
    return { p, n: vNorm(vCross(su, sv)) };
  },
});

// ---- Assembly 5: Wiper housing details and the centre wiper (photos 002, 004, 005) -----------------
// The carbon cowl ahead of the windscreen carries the bonnet latch and ends in a lip over a trough, out of which the single wiper stands.
// It lies parked along the centre line of the screen, to its tip at s = -0.87.
// the joint, as s over w
const cowlJoint = pchipPts([[.0640, -1.6060], [.0745, -1.5905], [.0840, -1.5760], [.1000, -1.5580], [.1160, -1.5425]]);
function addCentreWiper(mesh) {
  const oval = (hw, hh) => (_t, phi) => [hw * Math.cos(phi), hh * Math.sin(phi)];

  // The trough: a glossy scoop under the lip, then a dark well, then the apron's front edge.
  {
    const floor = analyticSurface((w, x) => {
      const y = Math.abs(w), a = TROUGH_LIP.eval(y) - .0016, c = TROUGH_AFT.eval(y) + .0016, gap = clamp((c - a) / .058, 0, 1), s = lerp(a, c, x);
      const drop = (x < .58 ? .021 * (1 - (1 - x / .58) ** 2.2) : lerp(.021, .004, sstep5(.80, 1, x))) * gap ** .8 + .0034;
      const e = ghEvalAtSW(s, y);
      return [s, w, e.h - drop];
    }, 4e-4, 2e-3);
    const ws = linspace(-.0655, .0655, 41), up = floor.frame(0, .5).n[2] < 0;
    emitSurface(mesh, floor, ws, linspace(0, .44, 11), { zone: ZONE.CARBON, ao: .55, flip: up, mirror: false });
    emitSurface(mesh, floor, ws, linspace(.44, 1, 12), { zone: ZONE.TRIM, ao: .3, flip: up, mirror: false });
  }
  const onHousing = (s, w, lift) => {
    const e = ghEvalAtSW(s, Math.abs(w)), n = w < 0 ? [e.n[0], -e.n[1], e.n[2]] : e.n;
    return { p: vAdd([s, w, e.h], vScale(n, lift)), n };
  };
  const ribbon = (line, half, lift, closed) => {
    const n = line.length, rows = line.map((q, i) => {
      const f = onHousing(...q, lift), A = line[closed ? (i + n - 1) % n : Math.max(0, i - 1)], B = line[closed ? (i + 1) % n : Math.min(n - 1, i + 1)];
      const side = vNorm(vCross(f.n, [B[0] - A[0], B[1] - A[1], 0]));
      return [-half, half].map(k => mesh.v(vAdd(f.p, vScale(side, k)), f.n, ZONE.TRIM, .2));
    });
    for (let i = 0; i + (closed ? 0 : 1) < n; i++) { const a = rows[i], c = rows[(i + 1) % n]; mesh.quad(a[0], c[0], c[1], a[1]); }
  };
  // The joint between the cowl and the apron under the glass runs out from the trough's corners.
  for (const sign of [1, -1]) ribbon(linspace(0, 1, 16).map(t => {
    const w = lerp(.0650, .1160, t);
    return [cowlJoint.eval(w), sign * w];
  }), .0008, .0003, false);

  // The latch on the tongue: a tapered bezel round two dark wells, with the lever standing in the front one.
  const track = (s0, r0, s1, r1) => {                    // two rounded ends of different width, joined straight
    const out = [], corner = .75;
    for (const [s, r, from] of [[s0, r0, .5], [s1, r1, -.5]]) for (const k of linspace(0, 1, 15)) {
      const a = Math.PI * (from + k), c = Math.cos(a), q = Math.sin(a), e = corner;
      out.push([s + (from > 0 ? r : -r) + r * Math.sign(c) * Math.abs(c) ** e, r * Math.sign(q) * Math.abs(q) ** e]);
    }
    return out.flatMap((p, i) => { const q = out[(i + 1) % out.length], n = Math.max(1, Math.round(Math.hypot(q[0] - p[0], q[1] - p[1]) / .006)); return linspace(0, 1, n + 1).slice(0, -1).map(k => [lerp(p[0], q[0], k), lerp(p[1], q[1], k)]); });
  };
  const fill = (loop, lift, zone) => {
    const v = loop.map(q => { const f = onHousing(...q, lift); return mesh.v(f.p, f.n, zone, .3); });
    const c = loop.reduce((m, q) => [m[0] + q[0] / loop.length, m[1] + q[1] / loop.length], [0, 0]), f = onHousing(...c, lift), m = mesh.v(f.p, f.n, zone, .3);
    for (let i = 0; i < v.length; i++) mesh.tri(m, v[(i + 1) % v.length], v[i]);
  };
  const bead = (loop, r, zone) => emitSmoothTube(mesh, [...loop, loop[0]].map(q => onHousing(...q, r * .35).p), oval(r, r), { nSect: 8, zone, ao: .9, mirror: false, capStart: false, capEnd: false, refUp: [0, 0, 1] });
  ribbon(track(-1.8447, .0128, -1.7027, .0177), .0013, .0003, true);
  bead(track(-1.8421, .0106, -1.7053, .0153), .0011, ZONE.METAL);
  for (const well of [track(-1.8356, .0082, -1.7654, .0113), track(-1.7560, .0128, -1.7110, .0131)]) { fill(well, .0003, ZONE.TRIM); bead(well, .0009, ZONE.METAL); }
  const lever = (rows) => {                              // rows: s, height over the housing, depth along the arc
    const spine = rows.map(([s, h]) => { const f = onHousing(s, 0, 0); return [s, -.0015, f.p[2] + h]; });
    const depth = pchipPts(rows.map((r, i) => [i / (rows.length - 1), r[2] / 2]));
    const c = [0, 1, 2].map(k => pchipPts(spine.map((p, i) => [i / (spine.length - 1), p[k]])));
    emitSmoothTube(mesh, linspace(0, 1, 22).map(u => c.map(q => q.eval(u))), (u, phi) => [.0024 * Math.cos(phi), depth.eval(u) * Math.sin(phi)],
      { nSect: 12, zone: ZONE.TRIM, ao: .9, mirror: false, refUp: [0, 1, 0] });
  };
  lever([[-1.838, -.002, .009], [-1.829, .0065, .009], [-1.815, .0130, .0075], [-1.800, .0165, .0055], [-1.785, .0180, .0016]]);
  lever([[-1.814, -.002, .006], [-1.8105, .0055, .0055], [-1.802, .0105, .005], [-1.790, .0122, .005], [-1.779, .0102, .0055], [-1.772, .005, .006], [-1.769, -.002, .007]]);

  // Arm: from the spindle up to its ride height, then along the screen to the knuckle.
  // Seen from the side (003 and 004) both the arm and the blade are deep, thin fairings. A fairing is ruled between its upper and its lower edge.
  const fairing = (rows, half, zone, n, ao = .85) => {       // rows: u, upper s and h, lower s and h
    const c = [1, 2, 3, 4].map(k => pchipPts(rows.map(r => [r[0], r[k]]))), u0 = rows[0][0], u1 = rows.at(-1)[0];
    const surf = analyticSurface((u, phi) => {
      const x = clamp(u, u0, u1), [s1, h1, s0, h0] = c.map(q => q.eval(x)), v = Math.sin(phi), e = Math.cos(phi), y = .5 + .5 * Math.sign(v) * Math.abs(v) ** .8;
      return [lerp(s0, s1, y), half(x) * Math.sign(e) * Math.abs(e) ** .55, lerp(h0, h1, y)];
    }, 1e-3, 1e-3);
    const f = surf.frame(lerp(u0, u1, .6), .01);
    emitSurface(mesh, surf, linspace(u0, u1, n), linspace(0, TAU, 29), { zone, ao, flip: f.n[1] < 0, mirror: false });
    for (const u of [u0, u1]) {
      const ring = linspace(0, TAU, 29).slice(0, -1).map(p => surf.frame(u, p).p), m = ring.reduce((q, r) => vAdd(q, vScale(r, 1 / ring.length)), [0, 0, 0]), nn = u === u0 ? [-1, 0, 0] : [1, 0, 0];
      const c0 = mesh.v(m, nn, zone, ao), ids = ring.map(r => mesh.v(r, nn, zone, ao));
      for (let i = 0; i < ids.length; i++) { const q = ids[(i + 1) % ids.length]; mesh.tri(c0, u === u0 ? q : ids[i], u === u0 ? ids[i] : q); }
    }
  };
  fairing([[-.06, -1.6270, .6400, -1.5900, .6400], [0, -1.6307, .6571, -1.5844, .6612], [.06, -1.6353, .6736, -1.5768, .6715], [.11, -1.6330, .6866, -1.5652, .6833], [.16, -1.6280, .6945, -1.5520, .6930],
    [.21, -1.6198, .7007, -1.5400, .7003], [.30, -1.5685, .7233, -1.5150, .7145], [.40, -1.5086, .7490, -1.4790, .7320], [.52, -1.4248, .7845, -1.4130, .7590], [.64, -1.3404, .8172, -1.3340, .7925],
    [.76, -1.2554, .8510, -1.2483, .8278], [.86, -1.2040, .8712, -1.1937, .8506], [.90, -1.1834, .8793, -1.1851, .8529], [.93, -1.1730, .8827, -1.1765, .8505], [.96, -1.1627, .8818, -1.1690, .8465],
    [.98, -1.1524, .8760, -1.1625, .8432], [1, -1.1386, .8686, -1.1559, .8402], [1.03, -1.1172, .8590, -1.1450, .8450]], u => lerp(.0052, .0042, clamp(u / .4, 0, 1)), ZONE.CARBON, 90);
  const glass = (s) => GH_SURF.frame(s, 0).p[2], blade = [[-1.4735, .7094], [-1.3828, .7478], [-1.3107, .7792], [-1.2471, .8062], [-1.1645, .8390], [-1.1070, .8629], [-1.0128, .8970], [-.9422, .9212], [-.8680, .9425]];
  const foot = pchipPts(blade), crown = pchipPts([[-1.4735, .7110], [-1.4651, .7227], [-1.4551, .7325], [-1.4467, .7380], [-1.4181, .7550], [-1.3777, .7728], [-1.3065, .8022], [-1.2383, .8302], [-1.1937, .8488], [-1.1382, .8691],
    [-1.0943, .8855], [-1.0408, .9050], [-.9871, .9229], [-.9331, .9399], [-.9114, .9453], [-.8978, .9466], [-.8843, .9464], [-.8740, .9452], [-.8680, .9432]]);
  fairing(linspace(-1.4735, -.8680, 60).map(s => [s, s, crown.eval(s), s, Math.min(foot.eval(s), crown.eval(s) - .0006)]), () => .0027, ZONE.CARBON, 100);
  fairing(linspace(-1.4700, -.8660, 50).map(s => [s, s, foot.eval(Math.min(s, -.868)) + .002, s, glass(s) + .0004]), () => .0017, ZONE.TRIM, 70, .5);
}

// The carbon strip along the edge of the engine cover, the cover's rear end and its fasteners. 005, 007, 008 and 013 agree
// within 3 mm.
function addTailJoints(mesh) {
  const on = (s, w) => ghEvalAtSW(s, w);
  const line = (points, step, half) => {
    const width = pchipPts(points), s0 = points[0][0], s1 = points.at(-1)[0];
    const path = linspace(s0, s1, Math.ceil((s1 - s0) / step) + 1).map(s => on(s, width.eval(s))), vStart = mesh.vertexCount, iStart = mesh.i.length;
    const rows = path.map((f, i) => {
      const side = vNorm(vCross(f.n, vSub(path[Math.min(i + 1, path.length - 1)].p, path[Math.max(i - 1, 0)].p)));
      return [-1, 1].map(k => mesh.v(vAdd(f.p, vAdd(vScale(side, k * half), vScale(f.n, .00022))), f.n, ZONE.TRIM, .3));
    });
    for (let i = 1; i < rows.length; i++) mesh.quad(rows[i - 1][0], rows[i][0], rows[i][1], rows[i - 1][1]);
    mesh.mirrorRange(vStart, iStart);
  };
  line([[1.300, .2050], [1.400, .1970], [1.498, .1895], [1.575, .1848], [1.660, .1788], [1.705, .1769], [1.750, .1746], [1.795, .1722], [1.846, .1692], [1.930, .1661], [1.990, .1641], [2.060, .1605], [2.140, .1553]], .012, .0007);
  line([[1.8758, .1066], [1.8800, .1120], [1.8920, .1246], [1.9056, .1378], [1.9191, .1511], [1.9335, .1658]], .004, .0006);
  for (const [s, w] of [[1.4113, .1865], [1.6630, .1692], [1.9102, .1563], [1.8757, .1222]]) {
    addStud(mesh, s, on(s, w).v, [[.0046, .00025, ZONE.TRIM], [.0042, .0004, ZONE.TRIM], [.0014, .0004, ZONE.TRIM], [.0012, -.0004, ZONE.METAL], [0, -.0004, ZONE.METAL]]);
  }
}

function addGreenhouse(mesh, glazing = mesh) {
  addSillFill(mesh);
  addMasterCanopyAndCoaming(mesh, glazing);
  addSpine(mesh, (s, w) => ghEvalAtSW(s, w).h);
  addTailJoints(mesh);
  addSwanNeckMirrors(mesh);
  addCentreWiper(mesh);
}

export { addGreenhouse, ghEvalAtSW };
