// Class-A procedural Greenhouse, Carbon Roof Hoop & Engine Coaming, Dorsal Roof Scoop,
// Shark Fin, Split-Oval Titanium Exhaust, Swan-Neck Mirrors, Centre Wiper, Fuel Flaps,
// and Door Handle Recesses for the Red Bull RB17 (3.150 m wheelbase).
// Authoring Car Frame: [s, w, h] in metres (s = aft from axle midpoint, w = right, h = up).
import { ZONE } from '../../carslot.js';
import { TAU, clamp, lerp, sstep, sstep5, vAdd, vSub, vScale, vDot, vCross, vLen, vNorm, vLerp, linspace, pchipPts, cubicPts, NurbsCurve, analyticSurface, sdfCapsule, sdfPolygon, roundPolygon2D, emitSurface, emitTrimFlange, emitRevolve } from './cad.js';
import { GH_S0, SCALE_FROM_R57, greenhouseEdge, greenhouseSpineH } from './package.js';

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
const exhaustCentre = [1.6137, 0, .6875];
const exhaustRun = .0681, exhaustRise = .0645, exhaustBreadth = .0830;
const outletRadius = (s, w) => (Math.abs((s - exhaustCentre[0]) / exhaustRun) ** 2.56
  + Math.abs(w / exhaustBreadth) ** 2.56) ** (1 / 2.56);
const troughFloor = pchipPts([[1.40,.736], [1.50,.695], [1.57,.663], [1.63,.639],
  [1.682,.621], [1.76,.601], [1.88,.578], [2.03,.547], [2.13,.529], [2.19,.5194]]);

function ghPoint(s, v, shapeTrough = true) {
  const sc = clamp(s, GH_S0, 2.190);
  const vc = clamp(v, 0, 1);
  const ge = greenhouseEdge(sc);
  const h0 = greenhouseSpineH(sc);
  const wn = vc + _c1Sp.eval(sc) * Math.sin(Math.PI * vc) + _c2Sp.eval(sc) * Math.sin(TAU * vc);
  const u = 1 - vc;
  const hn = vc * vc * (1 + _k0Sp.eval(sc) * u + _k1Sp.eval(sc) * u * u + _k2Sp.eval(sc) * u * u * u);
  const screen = sstep5(-1.48, -.92, sc) * (1 - sstep5(-.565, -.12, sc));
  const offset = screen * Math.min(1, (h0 - ge.h) / .277) * screenSection.eval(vc);
  const w = ge.w * wn;
  let h = h0 - (h0 - ge.h) * hn + offset;
  if (shapeTrough && sc > 1.40) {
    // The centre of the trailing clam falls between two shoulders. Its
    // last cross section meets the scallop observed directly in 009.
    const middle = troughFloor.eval(sc), y = w / ge.w;
    const trough = lerp(middle + .040 * y * y, ge.h, y ** 3);
    const rail = .007 * Math.exp(-(((w - .107) / .016) ** 2))
      * sstep5(1.59,1.72,sc) * (1 - sstep5(2.06,2.19,sc)) * (1 - sstep5(.82,1,y));
    h = lerp(h, trough + rail, sstep5(1.4,1.58,sc));
    // The floor sweeps up to the underside of the tube. The upstream
    // overhanging cover is a separate skin with its own rolled rear edge.
    const r = outletRadius(sc, w);
    const plane = exhaustCentre[2] - (sc - exhaustCentre[0]) * exhaustRise / exhaustRun;
    const socket = (1 - sstep5(1.015,1.80,r)) * (1 - sstep5(.78,1,y));
    h = lerp(h, plane - .0018 - .003 * sstep5(1.02,1.24,r), socket);
  }
  return [sc, w, h];
}

// Analytical surface frame on master envelope with exact symmetry at v = 0 and pole-safe nose at s = -1.902.
const GH_SURF = {
  frame(s, v) {
    const sc = clamp(s, GH_S0, 2.190);
    const vc = clamp(v, 0, 1);
    const p = ghPoint(sc, vc);
    const ds = 2e-4, dv = 2e-4;
    const s0 = Math.max(GH_S0, sc - ds), s1 = Math.min(2.190, sc + ds);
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
  const sc = clamp(s, GH_S0, 2.190);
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
  const c1 = _c1Sp.eval(sc), c2 = _c2Sp.eval(sc), targetWn = wa / ge.w;
  let lo = 0, hi = 1;
  for (let it = 0; it < 29; it++) {
    const mid = 0.5 * (lo + hi);
    const wn = mid + c1 * Math.sin(Math.PI * mid) + c2 * Math.sin(TAU * mid);
    if (wn < targetWn) lo = mid; else hi = mid;
  }
  const v = 0.5 * (lo + hi);
  const fr = GH_SURF.frame(sc, v);
  return { v, h: fr.p[2], n: fr.n, p: fr.p };
}

// The rear edge of the dorsal shell is an open horseshoe. In plan 005
// its centre ends first. Both shoulders turn around the metal pipe and
// run aft along the low channel seen in the original 013 close-up.
const hoodRim = pchipPts([[0,1.528], [.28,1.529], [.48,1.535], [.64,1.547],
  [.76,1.569], [.84,1.601], [.89,1.647], [.95,1.697], [1,1.714]]);
const coverSection = pchipPts([[0,1], [.17,.995], [.36,.969], [.52,.906],
  [.68,.785], [.79,.605], [.88,.354], [.95,.103], [1,0]]);
const hoodReturn = pchipPts([[0,.0125], [.42,.0135], [.65,.012], [.82,.0085],
  [.91,.004], [1,0]]);
const plenumEndAt = t => hoodRim.eval(clamp(t, 0, 1));

function roofDuctPoint(s, t) {
  const v = clamp(t, 0, 1), end = plenumEndAt(v), sc = clamp(s, -.02, end);
  const w = _plenumHalfW.eval(sc) * v, foot = ghEvalAtSW(sc, w);
  const reference = (at, point) => at <= 1.40 ? point.h
    : lerp(ghPoint(at, point.v, false)[2], point.h, sstep5(.84, 1, v));
  const base = reference(sc, foot);
  const q = 1 - v * v, round = q * q * (1 + 1.60 * v * v);
  const section = lerp(round, coverSection.eval(v), sstep5(.86,1.38,sc));
  let h = lerp(base, _plenumCrownH.eval(sc), section);
  if (sc > 1.28) {
    const endFoot = ghEvalAtSW(end, _plenumHalfW.eval(end) * v);
    const natural = lerp(reference(end, endFoot), _plenumCrownH.eval(end), coverSection.eval(v));
    h += (endFoot.h + hoodReturn.eval(v) - natural) * sstep5(1.28,1.49,sc);
  }
  return [sc, w, h];
}

// ---- Exact Parametric SDFs for Glazing, Gullwing Door, Handle Pocket, Fuel Flap & Exhaust ----------
// Metric scaling V_SCALE ~ 0.55 m/unit makes corner radii and gap widths isotropic in (s, v * V_SCALE).
const V_SCALE = 0.55;
const toSV = (pts) => pts.map(([s, v]) => [s, v * V_SCALE]);

// 1. Wraparound Windscreen polygon (symmetric across v = 0 -> ZERO seam cut down centreline!)
// The pivot sits forward of the pane, on the woven cowl. The other end
// of the pane is the forward edge of the woven roof, visible across 005.
// Follow that same edge around the roof corner and down its pillar in 002.
const paneBow = (rows, samples) => {
  const curve = pchipPts(rows);
  return linspace(rows[0][0], rows.at(-1)[0], samples).map(v => [curve.eval(v), v]);
};
const frontBow = paneBow([[0,-1.564], [.29,-1.562], [.455,-1.555], [.60,-1.543],
  [.687,-1.527], [.757,-1.508], [.868,-1.467], [.916,-1.418]], 34);
const rearBow = paneBow([[0,-.794], [.079,-.790], [.147,-.782], [.212,-.768],
  [.275,-.747], [.334,-.719], [.390,-.675], [.419,-.637], [.447,-.599]], 26);
const screenPost = paneBow([[.447,-.599], [.516,-.623], [.595,-.657], [.687,-.693],
  [.803,-.736], [.930,-.773]], 24);
const _wsHalf = [...frontBow, [-1.368,.925], [-1.275,.937], [-1.12,.945], [-.91,.946],
  ...screenPost.slice().reverse(), ...rearBow.slice(0,-1).reverse()];
const _wsPolyRaw = [
  ..._wsHalf,
  ..._wsHalf.slice(1, -1).reverse().map(([s, v]) => [s, -v]),
];
const _wsPoly = roundPolygon2D(toSV(_wsPolyRaw), .0055, 3);
const sdfWindscreen = (s, v) => sdfPolygon(s, v * V_SCALE, _wsPoly);

// 2. Gullwing Door Side Window polygon (exact glassRearEdge from cockpit-features.json!)
const _sideGlassRaw = [
  [-0.735, 0.942], [-0.645, 0.79], [-0.552, 0.62], [-0.478, 0.538],
  [-0.355, 0.545], [-0.222, 0.571], [-0.169, 0.610], [-0.119, 0.672],
  [-0.079, 0.753], [-0.041, 0.830], [-0.008, 0.912], [ 0.006, 0.942],
  [-0.220, 0.942], [-0.480, 0.942],
];
const _sideGlassPoly = roundPolygon2D(toSV(_sideGlassRaw), _sideGlassRaw.map((_, i) => (
  (i === 0 || i === 3 || i === 5 || i === 11) ? 0.022 : 0.008
)), 5);
const sdfSideGlass = (s, v) => sdfPolygon(s, v * V_SCALE, _sideGlassPoly);

// 3. Gullwing Door Outer Panel Shutline (exact doorShutline from cockpit-features.json + roof hinge)
//    Extends past v = 1.0 (to v = 1.25) so beltline seam v = 1.0 is NEVER cut!
const _doorPanelRaw = [
  [-0.780, 1.25], [-0.768, 0.96], [-0.680, 0.78], [-0.590, 0.58], [-0.535, 0.300],
  [-0.250, 0.300], [ 0.0122, 0.300], [ 0.0168, 0.390], [ 0.0207, 0.568],
  [ 0.0243, 0.720], [ 0.0269, 0.830], [ 0.0292, 0.933], [ 0.0308, 1.000], [ 0.0320, 1.25],
];
const _doorPanelPoly = roundPolygon2D(toSV(_doorPanelRaw), _doorPanelRaw.map((_, i) => (
  (i === 4 || i === 6) ? 0.034 : 0.006
)), 5);
const sdfDoorPanel = (s, v) => sdfPolygon(s, v * V_SCALE, _doorPanelPoly);

// 4. Recessed Teardrop Door Handle Pocket (exact handlePocket loop from cockpit-features.json)
const _handleRawSV = [
  [-0.0262, 0.6868], [-0.0185, 0.6745], [-0.0051, 0.6713], [ 0.0145, 0.6780],
  [ 0.0327, 0.6845], [ 0.0602, 0.6898], [ 0.0882, 0.7018], [ 0.1163, 0.7239],
  [ 0.1268, 0.7520], [ 0.1214, 0.7806], [ 0.0931, 0.7870], [ 0.0634, 0.7820],
  [ 0.0346, 0.7916], [ 0.0064, 0.7898], [-0.0099, 0.7549], [-0.0197, 0.7175],
];
const _handlePoly = roundPolygon2D(toSV(_handleRawSV), 0.006, 3);
const sdfHandlePocket = (s, v) => sdfPolygon(s, v * V_SCALE, _handlePoly);

// 5. Flush Circular Fuel Filler Flap (cockpit-features.json: s = 0.184, v = 0.605, true 3D circle!)
const FUEL_S = 0.184;
const FUEL_V = 0.605;
const FUEL_R_DISC = 0.0585;
const FUEL_R_HOLE = 0.0612;
const _fuelCenterFr = GH_SURF.frame(FUEL_S, FUEL_V);
const sdfFuelHole3D = (p) => vLen(vSub(p, _fuelCenterFr.p)) - FUEL_R_HOLE;

// 6. Hooked Exhaust-Deck Through-Openings (upper-openings.json scaled to 3.150 m)
const _hookVentSW = [
  [1.4263, 0.1673], [1.4520, 0.1615], [1.4782, 0.1531], [1.4868, 0.1453],
  [1.4917, 0.1326], [1.4983, 0.1206], [1.5085, 0.1208], [1.5159, 0.1238],
  [1.5163, 0.1279], [1.5081, 0.1485], [1.4995, 0.1588], [1.4803, 0.1626],
  [1.4480, 0.1654],
].map(([s, w]) => [s * SCALE_FROM_R57, w * SCALE_FROM_R57]);
const _hookVentPoly = roundPolygon2D(_hookVentSW, 0.0025, 3);
const sdfHookVent = (s, w) => sdfPolygon(s, w, _hookVentPoly);

// 7. Split-Oval Exhaust Opening Cutout on Master Coaming (symmetric across w = 0)
function sdfExhaustCut(s, w) {
  return (outletRadius(s,w) - 1.012) * exhaustBreadth;
}

// ---- Dorsal Airbox Scoop Crown & Shark Fin Curves (calibrated to spine_fin_profile & 004_side) -----
const _plenumCrownH = cubicPts([
  [-0.02, 1.070], [0.06, 1.073], [0.14, 1.064], [0.22, 1.050],
  [ 0.34, 1.034], [0.46, 1.018], [0.62, 0.992], [0.78, 0.970],
  [ 0.94, 0.939], [1.10, 0.908], [1.26, 0.868], [1.40, 0.826],
  [ 1.48, 0.795], [1.546, 0.762], [1.613, 0.701],
  [ 1.680, 0.640], [1.700, 0.630],
]);
const _plenumHalfW = pchipPts([
  [-0.02, 0.180], [0.08, 0.182], [0.35, 0.176], [0.65, 0.168],
  [ 0.95, 0.156], [1.25, 0.142], [1.45, 0.125], [1.56, 0.108],
  [ 1.68, 0.095], [1.70, 0.095],
]);
// Taut straight upper spine to s=1.05 (h=1.099), tight ~11 cm upper-rear shoulder corner (s=1.05..1.18),
// then dead-straight ~46 deg trailing sweep (dh/ds ~ -1.03) down to the measured exhaust mouth (s=1.48).
const _finTopH = pchipPts([
  [0.06, 1.074], [0.14, 1.082], [0.32, 1.087], [0.56, 1.093],
  [0.80, 1.0978], [0.96, 1.0992], [1.04, 1.0990], [1.09, 1.0955],
  [1.13, 1.0865], [1.165, 1.0705], [1.20, 1.0445], [1.28, 0.9625],
  [1.36, 0.8805], [1.44, 0.818], [1.48, 0.7935], [1.511, 0.776],
]);

// 4 paired transverse crown bleed slots on the dorsal airbox scoop (greenhouse_spec.json)
const SCOOP_SLOTS = [
  { ax: 0.1637, ay: 0.0132, bx: 0.1983, by: 0.1052, r: 0.0050 },
  { ax: 0.2186, ay: 0.0163, bx: 0.2528, by: 0.1082, r: 0.0054 },
  { ax: 0.2771, ay: 0.0173, bx: 0.3150, by: 0.1117, r: 0.0054 },
  { ax: 0.3364, ay: 0.0151, bx: 0.3783, by: 0.1152, r: 0.0050 },
];

// The two optical faces share one trimmed footprint. Join them along its
// perimeter, including any edge where the trim leaves the parameter grid.
function addLaminatedPane(mesh, stations, widths, aperture) {
  const { vStart, iStart } = emitSurface(mesh, makeOffsetGhSurf(-.0025), stations, widths, {
    trim: (s, v) => .006 - aperture(s, v), zone: ZONE.GLASS, mirror: false,
  });
  const count = mesh.vertexCount - vStart, end = mesh.i.length;
  const inner = makeOffsetGhSurf(-.0057), edges = new Map();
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
  const p = i => [mesh.p[i * 3 + 2], mesh.p[i * 3], mesh.p[i * 3 + 1]];
  for (const [a, b] of edges.values()) {
    if (mesh.uv[2 * a + 1] === 0 && mesh.uv[2 * b + 1] === 0) continue;
    const outsideA = p(a), outsideB = p(b), insideA = p(a + count), insideB = p(b + count);
    const n = vNorm(vCross(vSub(outsideA, outsideB), vSub(insideA, outsideA)));
    mesh.quad(...[outsideB, outsideA, insideA, insideB].map(point => mesh.v(point, n, ZONE.GLASS)));
  }
  mesh.mirrorRange(vStart, iStart);
}

// ---- Assembly 1: Master Teardrop Canopy, Carbon Roof Hoop, Glazing, Door Shutline & Features -------
function addMasterCanopyAndCoaming(mesh, glazing = mesh) {
  const sGridMain = gridRanges([
    [GH_S0, -1.870, 12],      // the wiper housing's half-round nose
    [-1.870, -1.52, 16],
    [-1.52,  -0.505, 42],
    [-0.505, -0.06, 20],
    [-0.06,   0.30, 30],
    [ 0.30,   1.34, 22],
    [ 1.34,   1.45, 15],
    [ 1.45,   1.74, 85],
    [ 1.74,   1.76, 5],
    [ 1.76,   2.19, 14],
  ]);
  const vGridMain = gridRanges([
    [0.00, 0.26, 10],
    [0.26, 0.68, 22],
    [0.68, 1.00, 20],
  ]);

  const carbonAo = (s, v) => {
    const beltFade = 1 - 0.10 * sstep5(0.88, 1.0, v);
    const rearFade = 1 - 0.08 * sstep5(1.30, 2.19, s);
    return 0.96 * beltFade * rearFade;
  };

  // Pass 1A: Fixed Carbon Shell (cowl tongue, A-pillar outer leg, central roof spine, engine coaming)
  const fixedTrim = (s, v, p) => {
    const dWS = sdfWindscreen(s, v);
    const dDoor = sdfDoorPanel(s, v) - 0.0012;
    const dHand = sdfHandlePocket(s, v);
    const dFuel = sdfFuelHole3D(p);
    const dExh = sdfExhaustCut(s, p[1]);
    const dHook = sdfHookVent(s, p[1]);
    return Math.min(dWS, dDoor, dHand, dFuel, dExh, dHook);
  };
  const fixedRes = emitSurface(mesh, GH_SURF, sGridMain, vGridMain, {
    trim: fixedTrim, zone: ZONE.CARBON, ao: carbonAo, mirror: true,
  });

  // Pass 1B: Flush Gullwing Door Carbon Frame (trimmed cleanly with 2.4 mm physical gap vs Fixed Shell!)
  const sGridDoor = gridRanges([
    [-0.84, -0.44, 22],
    [-0.44, -0.05, 22],
    [-0.05,  0.06, 12],
  ]);
  const vGridDoor = gridRanges([
    [0.26, 0.56, 18],
    [0.56, 1.00, 24],
  ]);
  const doorTrim = (s, v) => {
    const inDoor = -(sdfDoorPanel(s, v) + 0.0012);
    const outGlass = sdfSideGlass(s, v);
    const outHand = sdfHandlePocket(s, v);
    return Math.min(inDoor, outGlass, outHand);
  };
  emitSurface(mesh, GH_SURF, sGridDoor, vGridDoor, {
    trim: doorTrim, zone: ZONE.CARBON, ao: carbonAo, mirror: true,
  });

  // Pass 1C: Recessed Dark Door Shutline Weatherseal Backing Ribbon (underneath the 2.4 mm door gap!)
  // Built as a clean non-self-intersecting open chain from rear beltline -> roof hinge -> forward A-pillar!
  const sealCtrl = [
    [ 0.0308, 1.000], [ 0.0292, 0.933], [ 0.0269, 0.830], [ 0.0243, 0.720],
    [ 0.0207, 0.568], [ 0.0168, 0.390], [ 0.0140, 0.335], [ 0.0020, 0.304],
    [-0.0260, 0.300], [-0.1400, 0.300], [-0.2800, 0.300], [-0.4200, 0.300],
    [-0.5050, 0.300], [-0.5300, 0.312], [-0.5420, 0.348], [-0.5640, 0.455],
    [-0.5900, 0.580], [-0.6800, 0.780], [-0.7680, 0.960], [-0.7740, 1.000],
  ];
  // Uniformly resample open polyline by arc length for smooth, fold-free weatherseal quads
  const sealOpen = [];
  for (let i = 0; i < sealCtrl.length - 1; i++) {
    const a = sealCtrl[i], b = sealCtrl[i + 1];
    const segLen = Math.hypot(b[0] - a[0], (b[1] - a[1]) * V_SCALE);
    const steps = Math.max(2, Math.ceil(segLen / 0.025));
    for (let k = (i === 0 ? 0 : 1); k <= steps; k++) {
      const f = k / steps;
      sealOpen.push([lerp(a[0], b[0], f), lerp(a[1], b[1], f)]);
    }
  }
  const addSealRibbon = () => {
    const vStart = mesh.vertexCount, iStart = mesh.i.length;
    const nPts = sealOpen.length;
    const halfW = 0.0060, depthOff = -0.0032;
    const rows = [];
    for (let i = 0; i < nPts; i++) {
      const [sc, vc] = sealOpen[i];
      if (sdfHandlePocket(sc, vc) < -0.002) { rows.push(null); continue; }
      const fr = GH_SURF.frame(sc, vc);
      const pPrev = GH_SURF.frame(sealOpen[Math.max(0, i - 1)][0], sealOpen[Math.max(0, i - 1)][1]).p;
      const pNext = GH_SURF.frame(sealOpen[Math.min(nPts - 1, i + 1)][0], sealOpen[Math.min(nPts - 1, i + 1)][1]).p;
      const tang = vNorm(vSub(pNext, pPrev));
      const side = vNorm(vCross(fr.n, tang));
      const base = vAdd(fr.p, vScale(fr.n, depthOff));
      const idL = mesh.v(vAdd(base, vScale(side, -halfW)), fr.n, ZONE.TRIM, 0.22);
      const idC = mesh.v(base, fr.n, ZONE.TRIM, 0.14);
      const idR = mesh.v(vAdd(base, vScale(side,  halfW)), fr.n, ZONE.TRIM, 0.22);
      rows.push([idL, idC, idR]);
    }
    for (let i = 0; i < nPts - 1; i++) {
      if (!rows[i] || !rows[i + 1]) continue;
      // tang x side = tang x (n x tang) = +n -> matches quad(L_i, L_{i+1}, C_{i+1}, C_i)!
      mesh.quad(rows[i][0], rows[i + 1][0], rows[i + 1][1], rows[i][1]);
      mesh.quad(rows[i][1], rows[i + 1][1], rows[i + 1][2], rows[i][2]);
    }
    mesh.mirrorRange(vStart, iStart);
  };
  addSealRibbon();

  addLaminatedPane(glazing, linspace(-1.58, -.57, 61), linspace(0, .98, 43), sdfWindscreen);
  addLaminatedPane(glazing, linspace(-.77, .04, 42), linspace(.49, .98, 30), sdfSideGlass);

  // Structural A-pillar / roof-hoop window surround return flanges (20 mm deep -> meets inner liner!)
  const emitParamLoopFlange = (polySV, openCentreline, opts) => {
    const pts = [];
    for (let i = 0; i < polySV.length; i++) {
      const [sx, vy] = polySV[i];
      const vv = vy / V_SCALE;
      if (openCentreline && vv < -1e-4) continue;
      pts.push({ u: sx, v: clamp(vv, 0, 1) });
    }
    if (pts.length < 3) return;
    emitTrimFlange(mesh, GH_SURF, { closed: !openCentreline, pts }, opts);
  };
  emitParamLoopFlange(_wsPoly, true, {
    rollR: 0.0022, depth: 0.018, rollSegs: 3, depthSegs: 2,
    zone: ZONE.CARBON, innerZone: ZONE.TRIM, aoStart: 0.92, aoEnd: 0.35, mirror: true, inwardSign: 1,
  });
  emitParamLoopFlange(_sideGlassPoly, false, {
    rollR: 0.0022, depth: 0.018, rollSegs: 3, depthSegs: 2,
    zone: ZONE.CARBON, innerZone: ZONE.TRIM, aoStart: 0.92, aoEnd: 0.35, mirror: true, inwardSign: -1,
  });

  // Pass 1F: Structural Inner A-Pillar & Roof Hoop Liner (offset -20 mm inward, faces into cockpit!)
  const ghInnerSurf = makeOffsetGhSurf(-0.020);
  const sGridIn = linspace(-1.65, 0.24, 46);
  const vGridIn = linspace(0.0, 0.99, 28);
  emitSurface(mesh, ghInnerSurf, sGridIn, vGridIn, {
    trim: (s, v) => Math.min(sdfWindscreen(s, v), sdfSideGlass(s, v)),
    flip: true,
    zone: ZONE.CARBON,
    ao: 0.44,
    mirror: true,
  });

  // Pass 1G: Flush Circular Fuel Filler Flap (s = 0.184, v = 0.605, r = 58.5 mm inside 61.2 mm hole)
  addFuelFillerFlap(mesh, fixedRes.loops);

  // Pass 1H: Recessed Teardrop Door Handle Pocket & Internal Pull Paddle (s in [-0.026, +0.127])
  addDoorHandlePocket(mesh);

  // Pass 1I: Hooked Exhaust-Deck Through-Openings (flanges + dark engine-bay recessed backing)
  addHookedExhaustVents(mesh, fixedRes.loops);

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

  const evalOnGh = (x, y, normalOff = 0) => {
    const target = vAdd(cFr.p, vAdd(vScale(e1, x), vScale(e2, y)));
    const hit = ghEvalAtSW(target[0], target[1]);
    return {
      p: vAdd(hit.p, vScale(hit.n, normalOff)),
      n: hit.n,
    };
  };

  // 2. Annular dark recessed groove channel floor ONLY beneath the 2.7 mm ring gap (zero overlap under cap center!)
  const nSeg = 36;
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

  // 3. Flush sculpted carbon fuel flap disc (r = 58.5 mm) with crisp 1.2 mm rolled chamfered rim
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

// Recessed sculpted teardrop door handle pocket + internal release pull paddle (Top Gear 004 & 015)
function addDoorHandlePocket(mesh) {
  const n = _handlePoly.length;
  const pts = _handlePoly.map(([s, vy]) => ({ u: s, v: clamp(vy / V_SCALE, 0, 1) }));
  // Verify loop winding so emitTrimFlange rolls INWARD into the pocket
  let area = 0;
  for (let i = 0; i < n; i++) {
    const a = _handlePoly[i], b = _handlePoly[(i + 1) % n];
    area += a[0] * b[1] - b[0] * a[1];
  }
  const inwardSign = area > 0 ? -1 : 1;
  emitTrimFlange(mesh, GH_SURF, { closed: true, pts }, {
    rollR: 0.004, depth: 0.020, rollSegs: 4, depthSegs: 2,
    zone: ZONE.CARBON, innerZone: ZONE.TRIM, aoStart: 0.90, aoEnd: 0.22,
    mirror: true, inwardSign,
  });

  // Recessed dark backing floor (-22 mm along -n) spanning the teardrop pocket
  const ghBack = makeOffsetGhSurf(-0.022);
  emitSurface(mesh, ghBack, linspace(-0.032, 0.132, 16), linspace(0.665, 0.802, 12), {
    trim: (s, v) => -sdfHandlePocket(s, v) + 0.005,
    zone: ZONE.TRIM, ao: 0.22, mirror: true,
  });

  // Sleek anodized/carbon flush door-release pull paddle tucked cleanly inside the recessed pocket
  const padSpine = linspace(0, 1, 10).map((t) => {
    const sc = lerp(-0.006, 0.088, t);
    const vc = lerp(0.736, 0.744, t);
    const fr = GH_SURF.frame(sc, vc);
    return vAdd(fr.p, vScale(fr.n, -0.011 - 0.003 * Math.sin(Math.PI * t)));
  });
  emitSmoothTube(mesh, padSpine, (t, phi) => {
    const taper = 0.65 + 0.35 * Math.sin(Math.PI * t);
    return [0.0042 * taper * Math.cos(phi), 0.010 * taper * Math.sin(phi)];
  }, { nSect: 10, zone: ZONE.METAL, ao: 0.58, mirror: true });
}

// Hooked exhaust-deck through-openings flanking the V10 exhaust (Top Gear 005 & 013)
function addHookedExhaustVents(mesh, fixedLoops) {
  for (const lp of fixedLoops) {
    if (!lp.closed || lp.pts.length < 6) continue;
    const p0 = GH_SURF.frame(lp.pts[0].u, lp.pts[0].v).p;
    if (p0[0] > 1.38 && p0[0] < 1.54 && p0[1] > 0.10 && p0[1] < 0.18) {
      const clp = cleanTrimLoop(GH_SURF, lp, 0.0040);
      emitTrimFlange(mesh, GH_SURF, clp, {
        rollR: 0.0006, depth: 0.022, rollSegs: 2, depthSegs: 2,
        zone: ZONE.CARBON, innerZone: ZONE.TRIM, aoStart: 0.88, aoEnd: 0.18, mirror: true,
      });
    }
  }
  // Dark recessed backing baffle underneath the hooked vent so nothing leaks through
  const ghVentBack = makeOffsetGhSurf(-0.025);
  emitSurface(mesh, ghVentBack, linspace(1.40, 1.515, 10), linspace(0.56, 0.92, 10), {
    trim: (s, v, p) => -sdfHookVent(s, p[1]) + 0.008,
    zone: ZONE.TRIM, ao: 0.14, mirror: true,
  });
}

// ---- Assembly 2: Dorsal Roof Airbox Scoop, 4 Paired Bleed Slots & Tall Shark Fin -------------------
function addRoofScoopAndSharkFin(mesh) {
  // Leading edge sweep sLE(t): arches slightly forward at crown (s = -0.015), sweeps back to +0.020 at root
  const sScoopLE = (t) => -0.014 + 0.034 * sstep5(0.25, 1.0, t);

  // Pure C-infinity polynomial cross-section: (1 - t^2)^2 * (1 + 1.6 * t^2)
  // Exact symmetry dh/dt = 0 at t = 0 AND exact G1 tangent blend onto GH_SURF at t = 1 (ZERO ripples!)
  const plenumPoint = (s, t) => {
    return roofDuctPoint(s, t);
  };

  // Parameterize u in [0, 1] -> s from sScoopLE(t) to the matched aft-keel boundary.
  const plenumSurf = {
    frame(u, t) {
      const s0 = sScoopLE(t);
      const sEnd = plenumEndAt(t);
      const s = lerp(s0, sEnd, u);
      const p = plenumPoint(s, t);
      const du = 2e-4, dt = 2e-4;
      const uA = Math.max(0, u - du), uB = Math.min(1, u + du);
      const tA = Math.max(0, t - dt), tB = Math.min(1, t + dt);
      const pUA = plenumPoint(lerp(s0, sEnd, uA), t);
      const pUB = plenumPoint(lerp(s0, sEnd, uB), t);
      const su = vScale(vSub(pUB, pUA), 1 / (uB - uA));
      if (t < 1e-4) {
        const n = vNorm([-su[2], 0, su[0]]);
        return { p, su, sv: [0, 1, 0], n };
      }
      const pTA = plenumPoint(lerp(sScoopLE(tA), plenumEndAt(tA), u), tA);
      const pTB = plenumPoint(lerp(sScoopLE(tB), plenumEndAt(tB), u), tB);
      const sv = vScale(vSub(pTB, pTA), 1 / (tB - tA));
      const cr = vCross(su, sv);
      const n = vLen(cr) > 1e-10 ? vNorm(cr) : vNorm([-su[2], 0, su[0]]);
      return { p, su, sv, n };
    },
  };

  // Dense u sampling across the 4 paired crown bleed slots (s in [0.14, 0.40] -> u in [0.10, 0.27])
  const uGridPlenum = gridRanges([
    [0.000, 0.095, 10],
    [0.095, 0.270, 56], // ~4.8 mm resolution -> cleanly resolves all 4 x 10.5 mm wide slots!
    [0.270, 0.720, 22],
    [0.720, 0.900, 38],
    [0.900, 1.000, 45],
  ]);
  const tGridPlenum = gridRanges([
    [0.00, 0.72, 38],
    [0.72, 1.00, 31],
  ]);

  const sdfScoopTrim = (u, t, p) => {
    const s = p[0], w = p[1];
    let d = Infinity;
    for (let i = 0; i < SCOOP_SLOTS.length; i++) {
      const sl = SCOOP_SLOTS[i];
      const di = sdfCapsule(s, w, sl.ax, sl.ay, sl.bx, sl.by, sl.r);
      if (di < d) d = di;
    }
    return d;
  };

  const flipPlenum = plenumSurf.frame(0.5, 0.4).n[2] < 0;
  const plRes = emitSurface(mesh, plenumSurf, uGridPlenum, tGridPlenum, {
    trim: sdfScoopTrim,
    flip: flipPlenum,
    zone: ZONE.CARBON,
    ao: (u, t) => lerp(0.97, 0.82, sstep5(0.75, 1.0, t)),
    mirror: true,
  });

  // Follow the real swept end of the cover down to its return. Beyond
  // this edge the exposed trough runs unbroken to the back of the car.
  const lip = analyticSurface((v, u) => {
    const end = plenumEndAt(v), top = roofDuctPoint(end, v);
    const sink = hoodReturn.eval(v) + .0006;
    const roll = Math.min(.0014, sink * .30);
    return [end + roll * Math.sin(Math.PI * u), top[1], top[2] - sink * u];
  });
  emitSurface(mesh, lip, linspace(0,1,84), linspace(0,1,9), { flip: true, zone: ZONE.CARBON });

  // Rolled carbon lips on all 4 paired crown bleed slots + dark recessed plenum backing tray underneath!
  for (const lp of plRes.loops) {
    if (!lp.closed || lp.pts.length < 5) continue;
    const p0 = plenumSurf.frame(lp.pts[0].u, lp.pts[0].v).p;
    if (p0[0] > 0.50) continue; // skip rear exhaust boundary
    const clp = cleanTrimLoop(plenumSurf, lp, 0.0038);
    emitTrimFlange(mesh, plenumSurf, clp, {
      flip: flipPlenum, rollR: 0.0005, depth: 0.015, rollSegs: 2, depthSegs: 1,
      zone: ZONE.CARBON, innerZone: ZONE.TRIM, aoStart: 0.90, aoEnd: 0.16, mirror: true,
    });
  }
  const plenumTray = {
    frame(u, t) {
      const fr = plenumSurf.frame(u, t);
      const n = flipPlenum ? vScale(fr.n, -1) : fr.n;
      return { p: vAdd(fr.p, vScale(n, -0.016)), su: fr.su, sv: fr.sv, n };
    },
  };
  emitSurface(mesh, plenumTray, linspace(0.095, 0.275, 16), linspace(0.04, 0.74, 14), {
    zone: ZONE.TRIM, ao: 0.12, mirror: true,
  });

  // 2B: Forward Sculpted Oval Airbox Intake Lip & Deep Recessed Dark Throat (Top Gear 001, 002, 016)
  addAirboxIntakeMouth(mesh, plenumPoint, sScoopLE);

  // 2C: Tall Razor-Taut Aerodynamic Shark Fin Blade (s in [0.06, 1.545], peaks at h = 1.099 m!)
  addSharkFinBlade(mesh, plenumPoint);
}

function addAirboxIntakeMouth(mesh, plenumPoint, sScoopLE) {
  const nArc = 32;
  // Smooth C1 closed-arch outer perimeter (right half, phi in [0..PI]: top crown -> rounded outer cheek -> roof floor)
  // Smooth super-oval arch avoids sharp lower-outer corner folds while hugging the plenum leading edge seamlessly!
  const sRoofC = -0.015;
  const hRoofC = ghEvalAtSW(sRoofC, 0).h + 0.002;
  const hCrown = _plenumCrownH.eval(sScoopLE(0));
  const cH = 0.5 * (hCrown + hRoofC);
  const rH = 0.5 * (hCrown - hRoofC);
  const rW = _plenumHalfW.eval(0.01) * 0.96;

  const mouthOuter = [];
  for (let j = 0; j <= nArc; j++) {
    const phi = (j / nArc) * Math.PI; // 0 = top crown, PI/2 = outer cheek, PI = bottom floor centre
    const c = Math.cos(phi), sn = Math.sin(phi);
    // Smooth rounded-trapezoid super-oval matching RB17 overhead scoop (Top Gear 001, 002, 016)
    const expW = 0.72, expH = 0.80;
    const wNorm = Math.pow(Math.max(0, sn), expW);
    const hNorm = Math.sign(c) * Math.pow(Math.abs(c), expH);
    const s = lerp(sScoopLE(0), sScoopLE(1), wNorm * 0.85);
    const w = rW * wNorm;
    // Upper half hugs plenumPoint; lower half gently arches above roof crown
    const hOval = cH + rH * hNorm;
    const base = ghEvalAtSW(s, w);
    const h = Math.max(hOval, base.h + 0.0015 * (1 - 0.5 * wNorm));
    mouthOuter.push([s, w, h]);
  }

  // Longitudinal stations along smooth 9 mm bullnose carbon lip -> deep dark internal airbox duct
  const lipStations = [
    { ds:  0.000, shrink: 0.00, zone: ZONE.CARBON, ao: 0.96 },
    { ds: -0.005, shrink: 0.04, zone: ZONE.CARBON, ao: 0.98 },
    { ds: -0.008, shrink: 0.11, zone: ZONE.CARBON, ao: 0.96 },
    { ds: -0.005, shrink: 0.18, zone: ZONE.CARBON, ao: 0.84 },
    { ds:  0.006, shrink: 0.23, zone: ZONE.CARBON, ao: 0.62 },
    { ds:  0.038, shrink: 0.26, zone: ZONE.TRIM,   ao: 0.36 },
    { ds:  0.115, shrink: 0.30, zone: ZONE.TRIM,   ao: 0.18 },
    { ds:  0.240, shrink: 0.36, zone: ZONE.TRIM,   ao: 0.07 },
  ];

  const m = lipStations.length;
  const ringPts = Array.from({ length: m }, () => new Array(nArc + 1));
  for (let i = 0; i < m; i++) {
    const st = lipStations[i];
    for (let j = 0; j <= nArc; j++) {
      const po = mouthOuter[j];
      const rw = po[1] * (1 - st.shrink * 0.80);
      const rh = lerp(po[2], cH, st.shrink * 0.92);
      ringPts[i][j] = [po[0] + st.ds, rw, rh];
    }
  }

  const vStart = mesh.vertexCount, iStart = mesh.i.length;
  const grid = new Int32Array(m * (nArc + 1));
  for (let i = 0; i < m; i++) {
    const i0 = Math.max(0, i - 1), i1 = Math.min(m - 1, i + 1);
    for (let j = 0; j <= nArc; j++) {
      const j0 = Math.max(0, j - 1), j1 = Math.min(nArc, j + 1);
      const ti = vSub(ringPts[i1][j], ringPts[i0][j]);
      const tj = vSub(ringPts[i][j1], ringPts[i][j0]);
      // Matches quad(a, b, c, d) whose geometric normal is ti x tj!
      let n = vCross(ti, tj);
      if (j === 0 || j === nArc) n = [n[0], 0, n[2]];
      n = vLen(n) > 1e-10 ? vNorm(n) : [-1, 0, 0];
      grid[i * (nArc + 1) + j] = mesh.v(ringPts[i][j], n, lipStations[i].zone, lipStations[i].ao);
    }
  }
  // Check orientation at frontmost nose apex (i=2, j=0): forward normal must have ns < 0 (MODEL z < 0)
  const noseIdx = grid[2 * (nArc + 1)];
  const needFlip = mesh.n[noseIdx * 3 + 2] > 0;
  if (needFlip) {
    for (let k = vStart; k < mesh.vertexCount; k++) {
      mesh.n[k * 3] = -mesh.n[k * 3];
      mesh.n[k * 3 + 1] = -mesh.n[k * 3 + 1];
      mesh.n[k * 3 + 2] = -mesh.n[k * 3 + 2];
    }
  }
  for (let i = 0; i < m - 1; i++) {
    for (let j = 0; j < nArc; j++) {
      const a = grid[i * (nArc + 1) + j];
      const b = grid[(i + 1) * (nArc + 1) + j];
      const c = grid[(i + 1) * (nArc + 1) + j + 1];
      const d = grid[i * (nArc + 1) + j + 1];
      if (needFlip) mesh.quad(a, d, c, b); else mesh.quad(a, b, c, d);
    }
  }

  // Solid pitch-dark internal bulkhead closing the back of the intake throat at s = 0.24
  const nBack = [-1, 0, 0];
  const cBack = mesh.v([0.245, 0, cH], nBack, ZONE.TRIM, 0.06);
  const backIds = [];
  for (let j = 0; j <= nArc; j++) backIds.push(mesh.v(ringPts[m - 1][j], nBack, ZONE.TRIM, 0.06));
  for (let j = 0; j < nArc; j++) mesh.tri(cBack, backIds[j], backIds[j + 1]);

  mesh.mirrorRange(vStart, iStart);
}

function addSharkFinBlade(mesh, plenumPoint) {
  const sGrid = gridRanges([
    [0.065, 0.45, 16],
    [0.45,  1.00, 18],
    [1.00,  1.22, 22], // crisp tight ~11 cm upper-rear shoulder corner!
    [1.22,  1.511, 24], // dead-straight ~46 deg trailing sweep cleanly into exhaust base
  ]);
  const vGrid = linspace(0, 1, 12);

  // Subtle aerodynamic root fillet half-width (keeps clear of the 4 crown bleed slots in s in [0.16, 0.38]!)
  const wRootAt = (s) => {
    const slotClear = 1 - 0.30 * Math.exp(-Math.pow((s - 0.27) / 0.14, 2));
    const tailTaper = 1 - 0.55 * sstep5(1.28, 1.511, s);
    return 0.0155 * slotClear * tailTaper;
  };
  const wTopAt = (s) => lerp(0.0026, 0.0018, sstep5(1.06, 1.511, s));

  // Flank surface: v = 0 at plenum root fillet -> v = 1 at crisp top ridge shoulder
  const finFlank = analyticSurface((s, v) => {
    const vc = clamp(v, 0, 1);
    const hTop = _finTopH.eval(s);
    const wR = wRootAt(s);
    const wT = wTopAt(s);
    // Concave aerodynamic root fillet flaring smoothly into the plenum crown, taut sleek airfoil wall above
    const w = wT + (wR - wT) * Math.pow(Math.max(0, 1 - vc), 2.8);
    const tPlenum = clamp(w / _plenumHalfW.eval(s), 0, 1);
    const hBase = Math.min(hTop - 0.003, plenumPoint(s, tPlenum)[2] - 0.003);
    const h = lerp(hBase, hTop, vc);
    return [s, w, h];
  }, 1e-4, 1e-4);

  // Verify flank normal points outward (+w)
  const flipFlank = finFlank.frame(0.80, 0.5).n[1] < 0;
  emitSurface(mesh, finFlank, sGrid, vGrid, {
    flip: flipFlank,
    zone: ZONE.CARBON,
    ao: (s, v) => lerp(0.82, 0.98, sstep5(0, 0.35, v)),
    mirror: true,
  });

  // Explicit crisp-creased beveled top & swept trailing-edge ridge cap (5 mm wide carbon crest!)
  const vStart = mesh.vertexCount, iStart = mesh.i.length;
  const cIds = [], eIds = [];
  for (let i = 0; i < sGrid.length; i++) {
    const s = sGrid[i];
    const hTop = _finTopH.eval(s);
    const dhds = _finTopH.deriv(s);
    const wT = wTopAt(s);
    const nUp = vNorm([-dhds, 0, 1]);
    const nBevel = vNorm([-dhds, 0.22, 1]);
    cIds.push(mesh.v([s, 0, hTop + 0.0012], nUp, ZONE.CARBON, 1.0));
    eIds.push(mesh.v([s, wT, hTop], nBevel, ZONE.CARBON, 0.96));
  }
  for (let i = 0; i < sGrid.length - 1; i++) {
    mesh.quad(cIds[i], cIds[i + 1], eIds[i + 1], eIds[i]);
  }
  mesh.mirrorRange(vStart, iStart);
}

// ---- Assembly 3: Recessed Split-Oval Titanium V10 Exhaust Outlet (s in [1.546, 1.680], Top Gear 008 & 013)
function addSplitOvalExhaust(mesh) {
  // Front and aft ends of the steel mouth triangulated in 005 and 008.
  // The pipe rests within the lowered coaming behind the free carbon lip.
  const C = exhaustCentre, ru = Math.hypot(exhaustRun,exhaustRise), rw = exhaustBreadth;
  const eAxis = vNorm([exhaustRise,0,exhaustRun]);
  const eUp = vNorm([-exhaustRun,0,exhaustRise]), eW = [0,1,0], pExp = 2 / 2.56;
  // Super-oval rim point on right half: theta in [0, PI] (0 = top-forward, PI/2 = right cheek, PI = bottom-rear)
  const rimLocal = (theta, scaleW = 1, scaleU = 1) => {
    const c = Math.cos(theta), sn = Math.sin(theta);
    // Powered oval matches the trimmed deck aperture at every point, so the recessed lip has no free edge.
    const u = ru * scaleU * Math.sign(c) * Math.pow(Math.abs(c), pExp);
    const w = rw * scaleW * Math.pow(Math.max(0, sn), pExp);
    return [u, w];
  };
  const toCar = (u, w, ax) => [
    C[0] + eUp[0] * u + eAxis[0] * ax,
    w,
    C[2] + eUp[2] * u + eAxis[2] * ax,
  ];

  // 3A: Sculpted Carbon Exhaust Surround Collar (outer smooth fairing + crisp inner recess lip -> 0 folds!)
  const nTheta = 72;
  // 3B: Flush carbon seat, inset titanium lip and a real deep V10 throat.
  // Split into 3 smooth crease-separated segments: outer wall, chamfered metallic lip face, inner deep throat.
  const emitExhBand = (profile, flipHint) => {
    const vStart = mesh.vertexCount, iStart = mesh.i.length;
    const M = profile.length;
    const pts = Array.from({ length: M }, () => new Array(nTheta + 1));
    for (let i = 0; i < M; i++) {
      const pr = profile[i];
      for (let j = 0; j <= nTheta; j++) {
        const th = (j / nTheta) * Math.PI;
        const [u, w] = rimLocal(th, pr.sc, pr.sc);
        // On the way into the duct, the lower wall sweeps up into the
        // divided throat. In 013 its curvature obscures the lower septum.
        const rise = pr.rise || 0;
        const pPipe = toCar(u + rise * (1 - u / ru) * .5, w, pr.ax);
        pts[i][j] = pPipe;
      }
    }
    const grid = new Int32Array(M * (nTheta + 1));
    for (let i = 0; i < M; i++) {
      const i0 = Math.max(0, i - 1), i1 = Math.min(M - 1, i + 1);
      for (let j = 0; j <= nTheta; j++) {
        const j0 = Math.max(0, j - 1), j1 = Math.min(nTheta, j + 1);
        const ti = vSub(pts[i1][j], pts[i0][j]);
        const tj = vSub(pts[i][j1], pts[i][j0]);
        let n = vCross(ti, tj);
        if (j === 0 || j === nTheta) n = [n[0], 0, n[2]];
        n = vLen(n) > 1e-10 ? vNorm(n) : eAxis;
        grid[i * (nTheta + 1) + j] = mesh.v(pts[i][j], n, profile[i].zone, profile[i].ao);
      }
    }
    // Check desired orientation against flipHint direction at mid-band right side (j = nTheta/2)
    const midId = grid[((M >> 1)) * (nTheta + 1) + (nTheta >> 1)];
    const nCar = [mesh.n[midId * 3 + 2], mesh.n[midId * 3], mesh.n[midId * 3 + 1]];
    const flip = vDot(nCar, flipHint) < 0;
    if (flip) {
      for (let k = vStart; k < mesh.vertexCount; k++) {
        mesh.n[k * 3] = -mesh.n[k * 3]; mesh.n[k * 3 + 1] = -mesh.n[k * 3 + 1]; mesh.n[k * 3 + 2] = -mesh.n[k * 3 + 2];
      }
    }
    for (let i = 0; i < M - 1; i++) {
      for (let j = 0; j < nTheta; j++) {
        const a = grid[i * (nTheta + 1) + j], b = grid[(i + 1) * (nTheta + 1) + j];
        const c = grid[(i + 1) * (nTheta + 1) + j + 1], d = grid[i * (nTheta + 1) + j + 1];
        if (flip) mesh.quad(a, d, c, b); else mesh.quad(a, b, c, d);
      }
    }
    mesh.mirrorRange(vStart, iStart);
  };

  // Slightly flared pipe wall inside the carbon seat. Its bright edge is
  // thin even where the surrounding dark return is clearly visible.
  emitExhBand([
    { sc: 1.018, ax: -.0042, zone: ZONE.METAL, ao: .74 },
    { sc: 1.010, ax: -.0008, zone: ZONE.METAL, ao: .92 },
    { sc: 1.000, ax: 0, zone: ZONE.CHROME, ao: 1 },
    { sc: .986, ax: -.0006, zone: ZONE.CHROME, ao: .98 },
    { sc: .973, ax: -.0030, zone: ZONE.METAL, ao: .92 },
    { sc: .950, ax: -.008, zone: ZONE.METAL, ao: .85 },
  ], eAxis);
  // Band 3: Inner metallic lip transitioning smoothly into deep soot-dark V10 exhaust throat (points inward -w!)
  emitExhBand([
    { sc: 0.950, ax: -0.008, zone: ZONE.METAL, ao: 0.75 },
    { sc: 0.942, ax: -0.018, rise: .0020, zone: ZONE.METAL, ao: 0.73 },
    { sc: 0.937, ax: -0.030, rise: .0085, zone: ZONE.METAL, ao: 0.67 },
    { sc: 0.934, ax: -0.043, rise: .0190, zone: ZONE.METAL, ao: 0.60 },
    { sc: 0.930, ax: -0.059, rise: .0335, zone: ZONE.METAL, ao: 0.52 },
    { sc: 0.918, ax: -0.079, rise: .0490, zone: ZONE.METAL, ao: 0.43 },
    { sc: 0.900, ax: -0.101, rise: .0600, zone: ZONE.METAL, ao: 0.30 },
    { sc: 0.860, ax: -0.138, rise: .0700, zone: ZONE.METAL, ao: 0.14 },
  ], [-1, -1, 0]);

  // Solid dark internal end-cap closing the bottom of the exhaust throat at ax = -0.138 (stays tucked above h = 0.54!)
  {
    const vStart = mesh.vertexCount, iStart = mesh.i.length;
    const cId = mesh.v(toCar(.035, 0, -.138), eAxis, ZONE.TRIM, .05);
    const ids = [];
    for (let j = 0; j <= nTheta; j++) {
      const [u, w] = rimLocal((j / nTheta) * Math.PI, .860, .860);
      ids.push(mesh.v(toCar(u + .035 * (1 - u / ru), w, -.138), eAxis, ZONE.TRIM, .05));
    }
    for (let j = 0; j < nTheta; j++) mesh.tri(cId, ids[j + 1], ids[j]);
    mesh.mirrorRange(vStart, iStart);
  }

  // 3C: Signature Welded Vertical Central Titanium Divider Vane (w = 0, Top Gear 008, 009, 013!)
  // Thin 3.6 mm vertical septum splitting the oval outlet in two, with crisp bright metallic trailing edge!
  {
    const vStart = mesh.vertexCount, iStart = mesh.i.length;
    const nU = 18;
    const halfT = 0.00095;
    const uMax = ru * 0.965;
    // 013 shows the septum diving into the lower half of the throat.
    const axLip = f => -.0015 - .082 * (1 - sstep5(.06,.71,f));
    const axMid = f => lerp(axLip(f), -.134, .37);
    const axBack = -0.134;

    // Right side flank of divider vane (mirrored to left!)
    const fLipIds = [], fMidIds = [], fBackIds = [];
    for (let i = 0; i <= nU; i++) {
      const f = i / nU;
      const u = lerp(-.034, uMax, f);
      const ax0 = axLip(f);
      fLipIds.push(mesh.v(toCar(u, halfT, ax0), eW, ZONE.CHROME, 0.90));
      fMidIds.push(mesh.v(toCar(u, halfT, axMid(f)), eW, ZONE.METAL, 0.42));
      fBackIds.push(mesh.v(toCar(u, halfT, axBack), eW, ZONE.TRIM, 0.08));
    }
    for (let i = 0; i < nU; i++) {
      mesh.quad(fLipIds[i], fMidIds[i], fMidIds[i + 1], fLipIds[i + 1]);
      mesh.quad(fMidIds[i], fBackIds[i], fBackIds[i + 1], fMidIds[i + 1]);
    }

    // Crisp bright rounded-chamfer trailing edge of the vertical titanium divider (faces out +eAxis!)
    const eCtrIds = [], eSideIds = [];
    for (let i = 0; i <= nU; i++) {
      const f = i / nU;
      const u = lerp(-.034, uMax, f);
      const ax0 = axLip(f);
      eCtrIds.push(mesh.v(toCar(u, 0, ax0 + 0.0016), eAxis, ZONE.CHROME, 1.0));
      eSideIds.push(mesh.v(toCar(u, halfT, ax0), vNorm(vAdd(eAxis, vScale(eW, 0.45))), ZONE.CHROME, 0.96));
    }
    for (let i = 0; i < nU; i++) {
      mesh.quad(eCtrIds[i], eSideIds[i], eSideIds[i + 1], eCtrIds[i + 1]);
    }
    mesh.mirrorRange(vStart, iStart);
  }
}

// ---- Assembly 4: Side mirrors on swan-neck stalks (photos 001, 002, 004, 005, 011) -----------------
// Measured in the three square-on photographs: the head is a slim plate, 140 mm wide and 52 mm tall, about
// 30 to 45 mm deep, swept so its outboard end sits 40 mm further aft; it spans w 0.92 to 1.06 at h 0.81.
// Its rear face is the glass inside a thin bright rim (photo 011), its front a shallow dome (photo 001).
// A tapering blade of a stalk rises from the fender's tail to its inboard end.
function addSwanNeckMirrors(mesh) {
  const stalkCurve = new NurbsCurve([
    [-0.930, 0.800, 0.640], // inside the fender's tail
    [-0.926, 0.808, 0.692],
    [-0.912, 0.838, 0.750],
    [-0.895, 0.880, 0.795],
    [-0.872, 0.941, 0.811], // overlaps the inboard cheek of the mirror
  ], 3);
  const stalkPts = linspace(0, 1, 28).map((t) => stalkCurve.eval(t));
  emitSmoothTube(mesh, stalkPts, (t, phi) => {
    const c = Math.cos(phi), sn = Math.sin(phi);
    // Streamlined airfoil-oval cross-section flaring smoothly at fender root for seamless blend
    const rootFlare = 1 + 0.45 * Math.pow(Math.max(0, 1 - t / 0.22), 2);
    const halfThick = lerp(0.0056, 0.0036, t) * rootFlare;
    const halfChord = lerp(0.0300, 0.0140, t) * rootFlare;
    // The transported first axis follows the fore-aft chord.
    return [halfChord * c, halfThick * sn];
  }, { nSect: 24, zone: ZONE.PAINT, ao: 0.94, mirror: true, refUp: [1, 0, 0] });

  // 4B: Razor-Sleek Sculpted Teardrop Mirror Shell (ZONE.PAINT) + Recessed Dark Bezel + Mirror Glass (ZONE.CHROME)
  // Aft rim plane centered at M0, yawed 14 deg inward so glass faces driver's eyes!
  const yaw = 16 * Math.PI / 180;
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const mAft = [cy, -sy, 0];  // aft-inboard normal of mirror glass
  const mOut = [sy,  cy, 0];  // outboard axis along bezel
  const mUp  = [0,   0,  1];
  const M0   = [-0.846, 0.990, 0.812];
  const rw   = 0.070;
  const rh   = 0.026;
  const noseLen = 0.046;

  // Almond-oval bezel profile (full inboard, tapering to razor-sleek aerodynamic tip outboard!)
  const bezelOffset = (phi, scale = 1) => {
    const c = Math.cos(phi), sn = Math.sin(phi);
    const tipPinch = 1 - 0.20 * sstep5(0.0, 1.0, c);
    const lw = rw * scale * c;
    const lh = rh * scale * sn * tipPinch;
    return [lw, lh];
  };

  // Sculpted ellipsoidal/teardrop aero pod (broad rounded leading edge, ZERO cone tip in plan view!)
  const shellPoint = (u, phi) => {
    const theta = u * Math.PI * 0.5;
    const radScale = Math.pow(Math.sin(theta), 0.44) * (1 + 0.06 * Math.sin(Math.PI * u));
    const [lw, lh] = bezelOffset(phi, radScale);
    const nosePos = [M0[0] - noseLen, M0[1] - 0.004, M0[2] + 0.002];
    const rimPos  = [
      M0[0] + mOut[0] * lw,
      M0[1] + mOut[1] * lw,
      M0[2] + lh,
    ];
    // Ellipsoidal axial progress (1 - cos(theta)) gives a smooth blunt aerodynamic bullet dome!
    const axProg = 1 - Math.cos(theta);
    return [
      lerp(nosePos[0], rimPos[0], axProg),
      lerp(nosePos[1], rimPos[1], u) + (1 - u) * mOut[1] * lw * 0.55,
      lerp(nosePos[2], rimPos[2], u) + (1 - u) * lh * 0.55,
    ];
  };

  const nU = 24, nPhi = 40;
  const vStart = mesh.vertexCount, iStart = mesh.i.length;

  // Build outer teardrop painted shell with exact pole tip at u = 0 (outward normal = tp x tu)
  const nosePos = shellPoint(0, 0);
  const noseId = mesh.v(nosePos, [-1, 0, 0], ZONE.PAINT, 0.98);
  const shellPts = Array.from({ length: nU }, () => new Array(nPhi));
  const uVals = linspace(0.03, 1.0, nU);
  for (let i = 0; i < nU; i++) {
    for (let j = 0; j < nPhi; j++) {
      shellPts[i][j] = shellPoint(uVals[i], (j / nPhi) * TAU);
    }
  }
  const sGrid = new Int32Array(nU * nPhi);
  for (let i = 0; i < nU; i++) {
    const i0 = Math.max(0, i - 1), i1 = Math.min(nU - 1, i + 1);
    for (let j = 0; j < nPhi; j++) {
      const j0 = (j - 1 + nPhi) % nPhi, j1 = (j + 1) % nPhi;
      const tu = vSub(shellPts[i1][j], i === 0 ? nosePos : shellPts[i0][j]);
      const tp = vSub(shellPts[i][j1], shellPts[i][j0]);
      const n = vNorm(vCross(tp, tu));
      sGrid[i * nPhi + j] = mesh.v(shellPts[i][j], n, ZONE.PAINT, lerp(0.98, 0.92, i / (nU - 1)));
    }
  }
  for (let j = 0; j < nPhi; j++) mesh.tri(noseId, sGrid[(j + 1) % nPhi], sGrid[j]);
  for (let i = 0; i < nU - 1; i++) {
    for (let j = 0; j < nPhi; j++) {
      const j2 = (j + 1) % nPhi;
      mesh.quad(sGrid[i * nPhi + j], sGrid[i * nPhi + j2], sGrid[(i + 1) * nPhi + j2], sGrid[(i + 1) * nPhi + j]);
    }
  }

  // Smooth 6-step rolled painted aft bezel lip -> 8 mm recessed dark inner housing (ZONE.TRIM)
  const rimProf = [
    { sc: 1.000, ax:  0.0000, zone: ZONE.PAINT, ao: 0.92 },
    { sc: 0.992, ax:  0.0014, zone: ZONE.PAINT, ao: 0.92 },
    { sc: 0.976, ax:  0.0020, zone: ZONE.PAINT, ao: 0.90 },
    { sc: 0.958, ax:  0.0012, zone: ZONE.PAINT, ao: 0.84 },
    { sc: 0.945, ax: -0.0005, zone: ZONE.PAINT, ao: 0.74 },
    { sc: 0.935, ax: -0.0020, zone: ZONE.PAINT, ao: 0.50 },
    { sc: 0.922, ax: -0.0034, zone: ZONE.TRIM,  ao: 0.30 },
  ];
  const R = rimProf.length;
  const rPts = Array.from({ length: R }, () => new Array(nPhi));
  for (let r = 0; r < R; r++) {
    const rp = rimProf[r];
    for (let j = 0; j < nPhi; j++) {
      const [lw, lh] = bezelOffset((j / nPhi) * TAU, rp.sc);
      rPts[r][j] = [
        M0[0] + mOut[0] * lw + mAft[0] * rp.ax,
        M0[1] + mOut[1] * lw + mAft[1] * rp.ax,
        M0[2] + lh,
      ];
    }
  }
  const rGrid = new Int32Array(R * nPhi);
  for (let r = 0; r < R; r++) {
    const r0 = Math.max(0, r - 1), r1 = Math.min(R - 1, r + 1);
    for (let j = 0; j < nPhi; j++) {
      const j0 = (j - 1 + nPhi) % nPhi, j1 = (j + 1) % nPhi;
      const tr = vSub(rPts[r1][j], rPts[r0][j]);
      const tp = vSub(rPts[r][j1], rPts[r][j0]);
      const n = vNorm(vCross(tp, tr));
      rGrid[r * nPhi + j] = mesh.v(rPts[r][j], n, rimProf[r].zone, rimProf[r].ao);
    }
  }
  for (let r = 0; r < R - 1; r++) {
    for (let j = 0; j < nPhi; j++) {
      const j2 = (j + 1) % nPhi;
      mesh.quad(rGrid[r * nPhi + j], rGrid[r * nPhi + j2], rGrid[(r + 1) * nPhi + j2], rGrid[(r + 1) * nPhi + j]);
    }
  }

  // Gently convex reflective mirror glass face (ZONE.CHROME) seated cleanly inside recessed housing!
  const gCtrPos = vAdd(M0, vScale(mAft, -0.0022));
  const gCtrId = mesh.v(gCtrPos, mAft, ZONE.CHROME, 0.98);
  const gRing = [];
  for (let j = 0; j < nPhi; j++) {
    const [lw, lh] = bezelOffset((j / nPhi) * TAU, 0.922);
    const gp = [
      M0[0] + mOut[0] * lw + mAft[0] * -0.0034,
      M0[1] + mOut[1] * lw + mAft[1] * -0.0034,
      M0[2] + lh,
    ];
    const gn = vNorm(vAdd(mAft, vAdd(vScale(mOut, lw * 0.4), vScale(mUp, lh * 0.4))));
    gRing.push(mesh.v(gp, gn, ZONE.CHROME, 0.94));
  }
  for (let j = 0; j < nPhi; j++) mesh.tri(gCtrId, gRing[j], gRing[(j + 1) % nPhi]);

  mesh.mirrorRange(vStart, iStart);
}

// ---- Assembly 5: Wiper housing details and the centre wiper (photos 002, 004, 005) -----------------
// On the carbon housing ahead of the windscreen: a slim bright emblem on the centre line and, at the glass's
// front tip, the faired wiper pivot. The single wiper lies parked along the centre line of the screen, from the
// pivot at s = -1.645 to its tip at s = -0.90. It follows the glass (the screen is convex, and so is the wiper):
// the arm rides about 20 mm off the glass to a knuckle at s = -1.18, and the blade hangs from there with its
// rubber on the glass and a bright spine along its back.
const WIPER_PIVOT_S = -1.645, WIPER_KNUCKLE_S = -1.18, WIPER_TIP_S = -0.900, WIPER_BLADE_S0 = -1.470;
const GLASS_SINK = 0.0025;       // the glazing sits this far below the canopy's master surface
// A point on the centre line of the canopy, `lift` above the glass.
function onScreen(s, lift) {
  const fr = GH_SURF.frame(s, 0);
  return vAdd(fr.p, vScale(fr.n, lift - GLASS_SINK));
}
function addCentreWiper(mesh) {
  const oval = (hw, hh) => (_t, phi) => [hw * Math.cos(phi), hh * Math.sin(phi)];

  // Emblem: a slim double loop of bright wire, 134 x 20 mm, lying on the housing.
  const E0 = -1.843, E1 = -1.709, EW = 0.0100, ER = 0.0013;
  const emblemPoint = (s, w) => {
    const e = ghEvalAtSW(s, Math.abs(w)), p = vAdd(e.p, vScale(e.n, ER * 0.6));
    return w < 0 ? [p[0], -p[1], p[2]] : p;
  };
  const loop = (s0, s1) => {
    const pts = [], r = EW, n = 10;
    for (let k = 0; k <= n; k++) { const a = Math.PI * (0.5 + k / n); pts.push([s0 + r + r * Math.cos(a), r * Math.sin(a)]); }
    for (let k = 0; k <= n; k++) { const a = Math.PI * (-0.5 + k / n); pts.push([s1 - r + r * Math.cos(a), r * Math.sin(a)]); }
    pts.push(pts[0]);
    return pts.map(([s, w]) => emblemPoint(s, w));
  };
  const mid = lerp(E0, E1, 0.54);
  for (const [a, b] of [[E0, mid - 0.004], [mid + 0.004, E1]]) {
    emitSmoothTube(mesh, loop(a, b), oval(ER, ER), { nSect: 8, zone: ZONE.CHROME, ao: 0.95, mirror: false, capStart: false, capEnd: false, refUp: [0, 0, 1] });
  }

  // Pivot fairing: a low teardrop on the housing where the glass begins, with the spindle's cap on top.
  const fairing = linspace(0, 1, 14).map((u) => onScreen(lerp(-1.682, -1.612, u), 0.0045));
  emitSmoothTube(mesh, fairing, (u, phi) => {
    const k = Math.sqrt(Math.max(0.02, Math.sin(Math.PI * u)));
    return [0.017 * k * Math.cos(phi), 0.0085 * k * Math.sin(phi)];
  }, { nSect: 18, zone: ZONE.CARBON, ao: 0.82, mirror: false, refUp: [0, 1, 0] });
  const cap = onScreen(WIPER_PIVOT_S, 0.012);
  emitRevolve(mesh, [cap[0], 0, cap[2]], 'h', [
    { r: 0.0075, a: 0.000, sharp: true,  zone: ZONE.METAL, ao: 0.80 },
    { r: 0.0075, a: 0.005, sharp: true,  zone: ZONE.METAL, ao: 0.92 },
    { r: 0.0050, a: 0.007, sharp: false, zone: ZONE.METAL, ao: 0.95 },
    { r: 0.0008, a: 0.0075, sharp: true, zone: ZONE.METAL, ao: 0.95 },
  ], 18, { mirror: false, closedProfile: false });

  // Arm: from the spindle up to its ride height, then along the screen to the knuckle.
  const armLift = (s) => lerp(0.016, 0.0215, sstep5(WIPER_PIVOT_S, WIPER_PIVOT_S + 0.14, s));
  const arm = linspace(WIPER_PIVOT_S, WIPER_KNUCKLE_S, 40).map((s) => onScreen(s, armLift(s)));
  emitSmoothTube(mesh, arm, (u, phi) => {
    const hw = lerp(0.0036, 0.0022, u), hh = lerp(0.0042, 0.0030, u);
    return [hw * Math.cos(phi), hh * Math.sin(phi)];
  }, { nSect: 10, zone: ZONE.METAL, ao: 0.92, mirror: false, refUp: [0, 1, 0] });

  // Knuckle: the block that carries the blade.
  const knuckle = linspace(WIPER_KNUCKLE_S - 0.016, WIPER_KNUCKLE_S + 0.016, 6).map((s) => onScreen(s, 0.0185));
  emitSmoothTube(mesh, knuckle, oval(0.0048, 0.0058), { nSect: 10, zone: ZONE.METAL, ao: 0.88, mirror: false, refUp: [0, 1, 0] });

  // Blade: a tall slim beam from just above the glass up to the arm's height, its rubber on the glass.
  const bladeTop = (s) => 0.0175 * (0.72 + 0.28 * Math.sin(Math.PI * (s - WIPER_BLADE_S0) / (WIPER_TIP_S - WIPER_BLADE_S0)));
  const blade = linspace(WIPER_BLADE_S0, WIPER_TIP_S, 60).map((s) => onScreen(s, 0.5 * bladeTop(s) + 0.0006));
  emitSmoothTube(mesh, blade, (u, phi) => {
    const s = lerp(WIPER_BLADE_S0, WIPER_TIP_S, u), c = Math.cos(phi), sn = Math.sin(phi);
    const hh = 0.5 * bladeTop(s);
    // slim toward the glass, like a blade's rubber; fuller at its back
    const hw = 0.0030 * (0.55 + 0.45 * Math.max(0, sn)) * (0.75 + 0.25 * Math.sin(Math.PI * u));
    return [hw * c, hh * sn];
  }, { nSect: 12, zone: ZONE.TRIM, ao: 0.70, mirror: false, refUp: [0, 1, 0] });
  // and the bright spine along its back, which is what shows from above
  const spine = linspace(WIPER_BLADE_S0 + 0.004, WIPER_TIP_S - 0.004, 60).map((s) => onScreen(s, bladeTop(s) + 0.0012));
  emitSmoothTube(mesh, spine, oval(0.0024, 0.0016), { nSect: 8, zone: ZONE.METAL, ao: 0.95, mirror: false, refUp: [0, 1, 0] });
}

function addGreenhouse(mesh, glazing = mesh) {
  addMasterCanopyAndCoaming(mesh, glazing);
  addRoofScoopAndSharkFin(mesh);
  addSplitOvalExhaust(mesh);
  addSwanNeckMirrors(mesh);
  addCentreWiper(mesh);
}

export { addGreenhouse };
