// Procedural hero wheels, Michelin competition slicks, ventilated carbon-carbon brakes,
// 6-piston monoblock calipers, wheel uprights, and spun carbon wheelhouse liners for Red Bull RB17.
// Authoring Car Frame: [s, w, h] in metres (s = aft, w = right, h = up) -> MODEL [x = w, y = h, z = s].
import { ZONE } from '../../carslot.js';
import { makeCarParams } from '../../../sim/params.js';
import { TAU, clamp, lerp, sstep, sstep5, vAdd, vSub, vScale, vDot, vCross, vLen, vNorm, vLerp, analyticSurface, emitThickSurface, linspace, pchipPts, CarMesh } from './cad.js';
import { PKG, SUSP_PTS, frontArchRadius } from './package.js';
import { wheelCover } from './body.js';

// ---- Self-consistent local CAD primitives (guaranteed dot(geoN, vertN) > 0 & outward normals) ------

// Mirror a vertex/triangle range across w = 0 (MODEL x = 0), optionally reassigning the mirrored part ID
// (critical for left/right uprights so FL/FR and RL/RR articulate independently under suspension/steer).
function mirrorRangeWithPart(mesh, vStart, iStart, mirroredPart = null) {
  const vEnd = mesh.vertexCount;
  const iEnd = mesh.i.length;
  const offset = vEnd - vStart;
  for (let k = vStart; k < vEnd; k++) {
    mesh.p.push(-mesh.p[k * 3], mesh.p[k * 3 + 1], mesh.p[k * 3 + 2]);
    mesh.n.push(-mesh.n[k * 3], mesh.n[k * 3 + 1], mesh.n[k * 3 + 2]);
    mesh.zone.push(mesh.zone[k]);
    mesh.ao.push(mesh.ao[k]);
    mesh.part.push(mirroredPart !== null ? mirroredPart : mesh.part[k]);
    mesh.uv.push(mesh.uv[k * 2], mesh.uv[k * 2 + 1]);
  }
  for (let t = iStart; t < iEnd; t += 3) {
    mesh.i.push(mesh.i[t] + offset, mesh.i[t + 2] + offset, mesh.i[t + 1] + offset);
  }
}

// Analytical surface of revolution around the w-axis (axle along w, radius r in (s, h) plane, axial offset a along w).
// Walking CCW around a solid cross-section in (a, r) (+a right, +r up) yields exact outward vertex normals AND
// matching CCW triangle winding (dot(geoN, vertN) === +1).
// Profile stations: { r, a, zone?, ao?, sharp? }. Avoid r === 0 in quad strips (use revolveCapW for center caps).
function revolveW(mesh, center, profile, segments, opts = {}) {
  const {
    zone = ZONE.ALLOY, ao = 1, part = mesh.curPart,
    phiStart = 0, phiEnd = TAU, closedProfile = false, flip = false,
  } = opts;
  const fullCircle = Math.abs((phiEnd - phiStart) - TAU) < 1e-6;
  const nPhi = fullCircle ? segments : segments + 1;
  const m = profile.length;

  // Split profile into smooth crease-bounded segments
  const segs = [];
  let cur = [];
  for (let k = 0; k < m; k++) {
    cur.push(profile[k]);
    if (profile[k].sharp && cur.length >= 2) {
      segs.push(cur);
      cur = [profile[k]];
    }
  }
  if (closedProfile && cur.length >= 1) {
    cur.push(profile[0]);
    segs.push(cur);
  } else if (cur.length >= 2) {
    segs.push(cur);
  }

  const sign = flip ? -1 : 1;
  const evalZone = typeof zone === 'function' ? zone : () => zone;
  const evalAo = typeof ao === 'function' ? ao : () => ao;

  for (const seg of segs) {
    const L = seg.length;
    if (L < 2) continue;
    // Arc-length-weighted smooth meridian normals: for (a, r) tangent (da, dr), outward normal is (nr = -da, na = +dr).
    const nrs = new Float64Array(L);
    const nas = new Float64Array(L);
    for (let k = 0; k < L; k++) {
      let nr = 0, na = 0;
      if (k > 0) {
        const dr = seg[k].r - seg[k - 1].r, da = seg[k].a - seg[k - 1].a;
        const l = Math.hypot(dr, da);
        if (l > 1e-9) { nr += -da / l; na += dr / l; }
      }
      if (k < L - 1) {
        const dr = seg[k + 1].r - seg[k].r, da = seg[k + 1].a - seg[k].a;
        const l = Math.hypot(dr, da);
        if (l > 1e-9) { nr += -da / l; na += dr / l; }
      }
      const nl = Math.hypot(nr, na) || 1;
      nrs[k] = (nr / nl) * sign;
      nas[k] = (na / nl) * sign;
    }

    const base = mesh.vertexCount;
    for (let s = 0; s < nPhi; s++) {
      const phi = phiStart + (phiEnd - phiStart) * (s / segments);
      const c = Math.cos(phi), sn = Math.sin(phi);
      for (let k = 0; k < L; k++) {
        const st = seg[k];
        const p = [center[0] + st.r * c, center[1] + st.a, center[2] + st.r * sn];
        const n = [nrs[k] * c, nas[k], nrs[k] * sn];
        const z = st.zone !== undefined ? st.zone : evalZone(phi, st.r, st.a, p);
        const av = st.ao !== undefined ? st.ao : evalAo(phi, st.r, st.a, p);
        mesh.v(p, n, z, av, s / segments, k / (L - 1), part);
      }
    }
    for (let s = 0; s < segments; s++) {
      const sNext = fullCircle ? (s + 1) % segments : s + 1;
      for (let k = 0; k < L - 1; k++) {
        const a0 = base + s * L + k, a1 = a0 + 1;
        const b0 = base + sNext * L + k, b1 = b0 + 1;
        if (flip) mesh.quad(a0, a1, b1, b0); else mesh.quad(a0, b0, b1, a1);
      }
    }
  }
}

// Flat or gently domed circular cap around the w-axis from r = 0 to rOuter (zero degenerate triangles).
// dir = +1 faces +w (outboard), dir = -1 faces -w (inboard).
function revolveCapW(mesh, center, aCenter, rOuter, aOuter, segments, dir, zone, aoCenter, aoOuter, part = mesh.curPart) {
  const cIdx = mesh.v([center[0], center[1] + aCenter, center[2]], [0, dir, 0], zone, aoCenter, 0.5, 0.5, part);
  const da = aOuter - aCenter;
  const dr = rOuter;
  const len = Math.hypot(dr, da) || 1;
  // Tangent from center to rim is (dr > 0, da); normal pointing toward dir*w is (-da/len * dir, +dr/len * dir)
  const nr = (-da / len) * dir;
  const na = (dr / len) * dir;
  const base = mesh.vertexCount;
  for (let s = 0; s < segments; s++) {
    const phi = (s / segments) * TAU;
    const c = Math.cos(phi), sn = Math.sin(phi);
    mesh.v(
      [center[0] + rOuter * c, center[1] + aOuter, center[2] + rOuter * sn],
      [nr * c, na, nr * sn],
      zone, aoOuter, 0.5 + 0.5 * c, 0.5 + 0.5 * sn, part,
    );
  }
  for (let s = 0; s < segments; s++) {
    const sNext = (s + 1) % segments;
    if (dir > 0) mesh.tri(cIdx, base + sNext, base + s);
    else mesh.tri(cIdx, base + s, base + sNext);
  }
}

// Smooth closed-section lofted solid along a 3D spine with exact consistent outward normals & winding.
// sectionFn(t, theta) -> [u_N, u_B] where increasing theta walks CCW around the cross-section in (N, B).
function emitSolidSweep(mesh, spine, sectionFn, opts = {}) {
  const {
    nSect = 14, zone = ZONE.METAL, ao = 0.8, part = mesh.curPart,
    capStart = true, capEnd = true, refUp = [0, 0, 1],
  } = opts;
  const n = spine.length;
  if (n < 2) return;

  // Bishop parallel-transport frame (T, N, B) with det([T, N, B]) = +1 (T x N = B)
  const Ts = new Array(n), Ns = new Array(n), Bs = new Array(n);
  for (let i = 0; i < n; i++) {
    const p0 = spine[Math.max(0, i - 1)], p1 = spine[Math.min(n - 1, i + 1)];
    Ts[i] = vNorm(vSub(p1, p0));
  }
  const up = Math.abs(vDot(Ts[0], refUp)) > 0.92 ? [1, 0, 0] : refUp;
  Bs[0] = vNorm(vCross(Ts[0], up));
  Ns[0] = vNorm(vCross(Bs[0], Ts[0]));
  for (let i = 1; i < n; i++) {
    const axis = vCross(Ts[i - 1], Ts[i]);
    const sinA = vLen(axis);
    if (sinA < 1e-8) {
      Ns[i] = Ns[i - 1]; Bs[i] = Bs[i - 1];
    } else {
      const k = vScale(axis, 1 / sinA);
      const ang = Math.atan2(sinA, vDot(Ts[i - 1], Ts[i]));
      const c = Math.cos(ang), s = Math.sin(ang);
      const rot = (v) => vAdd(vAdd(vScale(v, c), vScale(vCross(k, v), s)), vScale(k, vDot(k, v) * (1 - c)));
      Ns[i] = vNorm(rot(Ns[i - 1]));
      Bs[i] = vNorm(vCross(Ts[i], Ns[i]));
    }
  }

  const pts = new Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / (n - 1);
    const ring = new Array(nSect);
    for (let k = 0; k < nSect; k++) {
      const [un, ub] = sectionFn(t, (k / nSect) * TAU);
      ring[k] = [
        spine[i][0] + Ns[i][0] * un + Bs[i][0] * ub,
        spine[i][1] + Ns[i][1] * un + Bs[i][1] * ub,
        spine[i][2] + Ns[i][2] * un + Bs[i][2] * ub,
      ];
    }
    pts[i] = ring;
  }

  // Exact surface finite-difference normals: T_theta x T_spine points OUTWARD when (T, N, B) is right-handed
  // and section walks CCW in (N, B)!
  const evalAo = typeof ao === 'function' ? ao : () => ao;
  const base = mesh.vertexCount;
  for (let i = 0; i < n; i++) {
    const i0 = Math.max(0, i - 1), i1 = Math.min(n - 1, i + 1);
    for (let k = 0; k < nSect; k++) {
      const kPrev = (k - 1 + nSect) % nSect, kNext = (k + 1) % nSect;
      const tSpine = vSub(pts[i1][k], pts[i0][k]);
      const tTheta = vSub(pts[i][kNext], pts[i][kPrev]);
      const nrm = vNorm(vCross(tTheta, tSpine));
      mesh.v(pts[i][k], nrm, zone, evalAo(i / (n - 1), k / nSect, pts[i][k], nrm), i / (n - 1), k / nSect, part);
    }
  }
  // Quad winding matching tTheta x tSpine: (i, k) -> (i, k2) -> (i+1, k2) -> (i+1, k)
  for (let i = 0; i < n - 1; i++) {
    for (let k = 0; k < nSect; k++) {
      const k2 = (k + 1) % nSect;
      mesh.quad(base + i * nSect + k, base + i * nSect + k2, base + (i + 1) * nSect + k2, base + (i + 1) * nSect + k);
    }
  }

  if (capStart) {
    const n0 = vScale(Ts[0], -1);
    const c = mesh.v(spine[0], n0, zone, evalAo(0, 0, spine[0], n0) * 0.9, 0, 0, part);
    const b0 = mesh.vertexCount;
    for (let k = 0; k < nSect; k++) mesh.v(pts[0][k], n0, zone, evalAo(0, k / nSect, pts[0][k], n0) * 0.9, 0, 0, part);
    for (let k = 0; k < nSect; k++) mesh.tri(c, b0 + (k + 1) % nSect, b0 + k);
  }
  if (capEnd) {
    const n1 = Ts[n - 1];
    const c = mesh.v(spine[n - 1], n1, zone, evalAo(1, 0, spine[n - 1], n1) * 0.9, 1, 0, part);
    const b1 = mesh.vertexCount;
    for (let k = 0; k < nSect; k++) mesh.v(pts[n - 1][k], n1, zone, evalAo(1, k / nSect, pts[n - 1][k], n1) * 0.9, 1, 0, part);
    for (let k = 0; k < nSect; k++) mesh.tri(c, b1 + k, b1 + (k + 1) % nSect);
  }
}

// Oriented rounded-chamfer rectangular block / structural rib in Car Frame [s, w, h].
function emitBox(mesh, center, axisU, axisV, axisW, hu, hv, hw, zone, ao = 0.75, part = mesh.curPart) {
  const U = vNorm(axisU);
  const V = vNorm(vSub(axisV, vScale(U, vDot(axisV, U))));
  const W = vNorm(vCross(U, V));
  const pt = (su, sv, sw) => [
    center[0] + U[0] * (su * hu) + V[0] * (sv * hv) + W[0] * (sw * hw),
    center[1] + U[1] * (su * hu) + V[1] * (sv * hv) + W[1] * (sw * hw),
    center[2] + U[2] * (su * hu) + V[2] * (sv * hv) + W[2] * (sw * hw),
  ];
  const face = (c0, c1, c2, c3, nrm, faceAo) => {
    const a = mesh.v(c0, nrm, zone, faceAo, 0, 0, part);
    const b = mesh.v(c1, nrm, zone, faceAo, 1, 0, part);
    const c = mesh.v(c2, nrm, zone, faceAo, 1, 1, part);
    const d = mesh.v(c3, nrm, zone, faceAo, 0, 1, part);
    mesh.quad(a, b, c, d);
  };
  face(pt(1, -1, -1), pt(1, 1, -1), pt(1, 1, 1), pt(1, -1, 1), U, ao);
  face(pt(-1, 1, -1), pt(-1, -1, -1), pt(-1, -1, 1), pt(-1, 1, 1), vScale(U, -1), ao * 0.9);
  face(pt(1, 1, -1), pt(-1, 1, -1), pt(-1, 1, 1), pt(1, 1, 1), V, ao * 1.05);
  face(pt(-1, -1, -1), pt(1, -1, -1), pt(1, -1, 1), pt(-1, -1, 1), vScale(V, -1), ao * 0.85);
  face(pt(-1, -1, 1), pt(1, -1, 1), pt(1, 1, 1), pt(-1, 1, 1), W, ao);
  face(pt(1, -1, -1), pt(-1, -1, -1), pt(-1, 1, -1), pt(1, 1, -1), vScale(W, -1), ao * 0.8);
}

// ---- PART 1: Hero Procedural RB17 Wheel (Tyre + Carbon Barrel + 10 Spokes + Centre-Lock + Brake) ---

// Build exact Michelin competition slick profile (31/71-18 front, 34/73-18 rear) walking CCW in (a, r):
// outer bead (+a) -> outer sidewall -> outer shoulder -> flat-crowned tread -> inner shoulder -> inner sidewall -> inner bead (-a).
// From the widest place over the shoulder to the crown: [half width, depth below the crown]. 001 sees the front shoulder
// against the light, 009 the rear one; both are rounder than a square-edged slick.
const SHOULDER = {
  front: [[.1855, .0470], [.1830, .0385], [.1785, .0300], [.1720, .0222], [.1630, .0152], [.1510, .0096], [.1350, .0054], [.1080, .0023], [.0600, .0006]],
  rear: [[.1905, .0515], [.1848, .0430], [.1762, .0345], [.1655, .0264], [.1530, .0187], [.1385, .0120], [.1200, .0067], [.0950, .0032], [.0550, .0009]],
};
function buildTyreProfile(spec, isRear) {
  const R = spec.radius;
  const sw = spec.sectionHalfW;
  const rFlange = spec.rimFlangeR;
  const rBead = spec.rimBeadR;
  const rimHW = spec.rimHalfW;

  // Build one half-profile from outer bead (s=0) up to tread crown center (a=0, r=R),
  // then mirror cleanly to the inboard side so max(r) === R and max(|a|) === sw to floating-point exactness!
  const half = [];

  // 1. Bead seat tucked cleanly inside carbon flange (rBead -> rFlange)
  half.push({ a: rimHW - 0.010, r: rBead + 0.002, ao: 0.62 });
  half.push({ a: rimHW - 0.004, r: rFlange - 0.003, ao: 0.72 });
  half.push({ a: rimHW + 0.001, r: rFlange + 0.001, ao: 0.80 });

  // 2. Subtle Michelin bead-protector scuff rib & crisp sidewall undercut just above rim flange
  half.push({ a: rimHW + 0.0055, r: rFlange + 0.0055, ao: 0.90 });
  half.push({ a: rimHW + 0.0045, r: rFlange + 0.0105, ao: 0.82 });

  // 3. Taut motorsport convex sidewall peaking cleanly at EXACT a = sw around mid-sidewall
  const rSide0 = rFlange + 0.014;
  const rPeak = lerp(rFlange, R, 0.47);
  const nLower = 4;
  for (let i = 1; i <= nLower; i++) {
    const u = i / nLower; // 0 -> 1 from rSide0 to rPeak
    const r = lerp(rSide0, rPeak, u);
    const bulge = Math.sin(u * Math.PI * 0.5);
    const a = lerp(rimHW + 0.0050, sw, Math.pow(bulge, 0.82));
    half.push({ a: i === nLower ? sw : a, r, ao: lerp(0.88, 1.0, u) });
  }

  // 4. Over the shoulder to the crown (exact r = R at a = 0)
  for (const [a, below] of SHOULDER[isRear ? 'rear' : 'front']) half.push({ a, r: R - below, ao: lerp(0.94, 1, below / 0.05) });

  // 003 resolves a fine rib above the rim and three fine lines at the shoulder of the outer side.
  const outer = half.slice(), wall = pchipPts(half.filter(q => q.r > rSide0 - 0.001 && q.r < R - 0.004).map(q => [q.r, q.a]));
  for (const [r, lift] of [[rFlange + 0.0215, 0.0006], [R - 0.0400, -0.0007], [R - 0.0350, -0.0007], [R - 0.0300, -0.0007]]) {
    for (const [d, k] of [[-0.0011, 0], [-0.0004, 1], [0.0004, 1], [0.0011, 0]]) outer.push({ a: wall.eval(r + d) + lift * k, r: r + d - (lift < 0 ? 0.0005 * k : 0), ao: lift < 0 ? 0.94 - 0.14 * k : 0.96 });
  }
  outer.splice(0, outer.length, ...outer.slice(0, 5), ...outer.slice(5).sort((p, q) => p.r - q.r));

  // Combine outer half + center crown point + mirrored inner half (slightly darker inboard AO)
  const prof = [];
  for (let i = 0; i < outer.length; i++) {
    prof.push({ r: outer[i].r, a: outer[i].a, zone: ZONE.TYRE, ao: outer[i].ao });
  }
  prof.push({ r: R, a: 0, zone: ZONE.TYRE, ao: 0.94 });
  for (let i = half.length - 1; i >= 0; i--) {
    prof.push({ r: half[i].r, a: -half[i].a, zone: ZONE.TYRE, ao: half[i].ao * 0.86 });
  }
  return prof;
}

// The wheel is one carbon moulding: a flat rim ring, ten lands that fall to the hub, and ten deep windows between
// them. Front lands run flush into the ring; the rear spider sits behind a 23 mm lip. Axial heights are measured from
// the wheel's centre plane, radii from 003 (front) and 004/006 (rear).
const FACE = {
  front: {
    dish: pchipPts([[.0760, .1095], [.0785, .1095], [.0815, .1115], [.0850, .1155], [.0885, .1200], [.0920, .1235], [.0970, .1262], [.1100, .1300], [.1500, .1405], [.1900, .1510], [.2180, .1580], [.2300, .1594], [.2400, .1594]]),
    hubRing: .1175, outer: .2290, outerFillet: .0210, rim: .2297,
  },
  rear: {
    dish: pchipPts([[.0760, .0995], [.0785, .0995], [.0815, .1025], [.0850, .1085], [.0885, .1145], [.0920, .1180], [.0960, .1195], [.1100, .1205], [.1500, .1240], [.1900, .1285], [.2080, .1318], [.2160, .1365], [.2220, .1440], [.2243, .1480], [.2300, .1580]]),
    hubRing: .1040, outer: .2135, outerFillet: .0240, rim: .2243,
  },
};
const faceOf = isRear => isRear ? FACE.rear : FACE.front;
const SPOKES = 10, HALF_PITCH = Math.PI / SPOKES;
// Half a land's width grows from 7.8 mm at the hub to 9.8 mm at r = .19.
const LAND = .0056, LAND_TAPER = Math.atan(.022), WINDOW_IN = .0875, WINDOW_IN_FILLET = .0125, HUB_EDGE = .0785, WINDOW_DEPTH = .046, EDGE_ROLL = .0024;

function buildRimBarrelProfile(spec, isRear) {
  const { rimFlangeR: rFl, rimBeadR: rBead, rimHalfW: rimHW } = spec;
  const face = faceOf(isRear), back = face.dish.eval(face.outer) - WINDOW_DEPTH;
  const rBore = 0.214; // clears the calipers by 11 mm
  const bore = [
    { r: rBead, a: -rimHW + 0.011, ao: 0.35, sharp: true },
    { r: rFl, a: -rimHW + 0.004, ao: 0.48 },
    { r: rFl, a: -rimHW, ao: 0.55, sharp: true },
    { r: rFl - 0.006, a: -rimHW, ao: 0.58, sharp: true },
    { r: 0.226, a: -rimHW + 0.010, ao: 0.52, sharp: true },
    { r: 0.221, a: -rimHW + 0.030, ao: 0.44 },
    { r: rBore, a: -0.095, ao: 0.38 },
    { r: rBore, a: -0.005, ao: 0.40 },
    { r: rBore, a: back - .020, ao: 0.46 },
    { r: rBore + .0012, a: back + .001, ao: 0.52 },
  ];
  // The face's outer edge, rolled over the flange into the bead seat.
  const flange = [
    { r: rFl - .0030, a: rimHW, ao: .95 },
    { r: rFl - .0013, a: rimHW - .0004, ao: .95 },
    { r: rFl - .0003, a: rimHW - .0014, ao: .92 },
    { r: rFl, a: rimHW - .0028, ao: .86 },
    { r: rFl - .0004, a: rimHW - .0050, ao: .74 },
    { r: rFl - .0040, a: rimHW - .0085, ao: .60 },
    { r: rBead, a: rimHW - .0125, ao: .45 },
  ];
  const ring = isRear ? [
    { r: face.rim, a: face.dish.eval(face.rim), ao: .84, sharp: true },
    { r: .2256, a: .1490, ao: .95, sharp: true },
    { r: .2265, a: .1512, ao: .90 },
    { r: .2283, a: .1702, ao: .86 },
    { r: .2287, a: .1718, ao: .92 },
    { r: .2297, a: .1728, ao: .95 },
    { r: .2312, a: .1730, ao: .95 },
  ] : [
    { r: face.rim - .0001, a: .1592, ao: .80, sharp: true },
    { r: face.rim, a: .1602, ao: .86 },
    { r: face.rim + .0005, a: .1608, ao: .94 },
    { r: face.rim + .0014, a: .1610, ao: .95 },
  ];
  const carbon = p => ({ zone: ZONE.CARBON, ...p });
  return [bore.map(carbon), [...ring, ...flange].map(carbon)];
}

// Half the outline of a window, from its inner end to its outer end, as { r, p (angle from the window's centreline) } with
// the matching point on the edge of its cell: the hub's edge, the centreline of the spoke, then the rim.
function windowOutline(face) {
  const rows = [], add = (x, y, edgeR, edgeP) => rows.push({ r: Math.hypot(x, y), p: Math.atan2(x, y), edgeR, edgeP });
  const lean = HALF_PITCH - LAND_TAPER, side = [Math.cos(lean), -Math.sin(lean)];   // from the window to the land
  const corner = (radius, fillet, sign) => {
    const dist = radius + sign * fillet, angle = HALF_PITCH - LAND_TAPER - Math.asin((LAND * Math.cos(LAND_TAPER) + fillet) / dist);
    const x = dist * Math.sin(angle), y = dist * Math.cos(angle);
    return { x, y, angle, fillet, end: [x + fillet * side[0], y + fillet * side[1]] };
  };
  const a = corner(WINDOW_IN, WINDOW_IN_FILLET, 1), b = corner(face.outer, face.outerFillet, -1), spokeEdge = r => [r, HALF_PITCH];
  const arc = ({ x, y, fillet }, from, n, edge, outwards) => {
    const span = Math.acos(clamp(from[0] * side[0] + from[1] * side[1], -1, 1));
    for (const t of linspace(0, 1, n)) {
      const k = outwards ? 1 - t : t, s0 = Math.sin((1 - k) * span) / Math.sin(span), s1 = Math.sin(k * span) / Math.sin(span);
      add(x + fillet * (from[0] * s0 + side[0] * s1), y + fillet * (from[1] * s0 + side[1] * s1), ...edge(t));
    }
  };
  const inR = Math.hypot(...a.end), outR = Math.hypot(...b.end);
  for (const t of linspace(0, 1, 3).slice(0, -1)) add(WINDOW_IN * Math.sin(t * a.angle), WINDOW_IN * Math.cos(t * a.angle), HUB_EDGE, t * a.angle);
  arc(a, [-Math.sin(a.angle), -Math.cos(a.angle)], 11, t => t < .5 ? [HUB_EDGE, lerp(a.angle, HALF_PITCH, t * 2)] : spokeEdge(lerp(HUB_EDGE, inR, t * 2 - 1)), false);
  for (const t of linspace(0, 1, 4).slice(1, -1)) {
    const x = lerp(a.end[0], b.end[0], t), y = lerp(a.end[1], b.end[1], t);
    add(x, y, ...spokeEdge(Math.hypot(x, y)));
  }
  arc(b, [Math.sin(b.angle), Math.cos(b.angle)], 9, t => t < .5 ? spokeEdge(lerp(outR, face.rim, t * 2)) : [face.rim, lerp(HALF_PITCH, b.angle, t * 2 - 1)], true);
  for (const t of linspace(1, 0, 4).slice(1)) add(face.outer * Math.sin(t * b.angle), face.outer * Math.cos(t * b.angle), face.rim, t * b.angle);
  return rows;
}

// Face, rolled edge and drafted wall of the ten windows. Nothing sees the back, inside the barrel.
function emitSpider(mesh, isRear) {
  const face = faceOf(isRear), rows = windowOutline(face), n = rows.length;
  const plan = ({ r, p }) => [r * Math.sin(p), r * Math.cos(p)];
  const cells = rows.map((row, i) => {
    // Into the window: the outline runs round the opening with the window on its left.
    const before = i ? plan(rows[i - 1]) : [-plan(rows[1])[0], plan(rows[1])[1]], after = i < n - 1 ? plan(rows[i + 1]) : [-plan(rows[n - 2])[0], plan(rows[n - 2])[1]];
    const here = plan(row), dx = after[0] - before[0], dy = after[1] - before[1], l = Math.hypot(dx, dy), into = [-dy / l, dx / l];
    const radial = [Math.sin(row.p), Math.cos(row.p)], slopeAt = r => (face.dish.eval(r + 1e-4) - face.dish.eval(r - 1e-4)) / 2e-4;
    const normalAt = (r, p) => { const k = slopeAt(r); return vNorm([-k * Math.sin(p), 1, -k * Math.cos(p)]); };
    const column = [];
    for (const t of [0, .25, .5, .75, 1]) {
      const r = lerp(row.edgeR, row.r, t), p = lerp(row.edgeP, row.p, t);
      column.push({ p: [r * Math.sin(p), face.dish.eval(r), r * Math.cos(p)], n: normalAt(r, p), ao: .97 });
    }
    const top = column[column.length - 1], n0 = top.n, wall = [into[0], 0, into[1]], c = vSub(top.p, vScale(n0, EDGE_ROLL));
    const span = Math.acos(clamp(vDot(n0, wall), -1, 1));
    for (const t of linspace(0, 1, 4).slice(1)) {
      const dir = vNorm(vAdd(vScale(n0, Math.sin((1 - t) * span)), vScale(wall, Math.sin(t * span))));
      column.push({ p: vAdd(c, vScale(dir, EDGE_ROLL)), n: dir, ao: lerp(.96, .88, t) });
    }
    const foot = column[column.length - 1].p, radiality = (into[0] * radial[0] + into[1] * radial[1]) ** 2, draft = lerp(.0070, .0105, radiality);
    // The end at the hub opens out into a concave ramp.
    const ramp = .016 * radiality * sstep(.125, .105, row.r);
    for (const t of [.35, .70, 1]) {
      const b = draft * t ** 1.7, slope = draft * 1.7 * t ** .7 / WINDOW_DEPTH;
      const k = ramp * t ** 2.2, kn = ramp * 2.2 * t ** 1.2 / WINDOW_DEPTH;
      column.push({ p: [foot[0] + into[0] * b + radial[0] * k, foot[1] - (WINDOW_DEPTH - EDGE_ROLL) * t, foot[2] + into[1] * b + radial[1] * k], n: vNorm([into[0], slope + kn, into[1]]), ao: lerp(.86, .46, t), wall: true });
    }
    return column;
  });
  // The ramps shear the walls, so their normals come from the formed surface.
  const mirrored = q => ({ ...q, p: [-q.p[0], q.p[1], q.p[2]] });
  for (let i = 0; i < n; i++) for (let j = 0; j < cells[i].length; j++) {
    const q = cells[i][j];
    if (!q.wall) continue;
    const a = i ? cells[i - 1][j] : mirrored(cells[1][j]), b = i < n - 1 ? cells[i + 1][j] : mirrored(cells[n - 2][j]), below = cells[i][j + 1]?.wall ? cells[i][j + 1] : q;
    const normal = vNorm(vCross(vSub(cells[i][j - 1].p, below.p), vSub(b.p, a.p)));
    q.n = vDot(normal, q.n) < 0 ? vScale(normal, -1) : normal;
  }
  for (let k = 0; k < SPOKES; k++) for (const side of [1, -1]) {
    const mid = -Math.PI / 2 + k * 2 * HALF_PITCH, co = Math.cos(mid), sn = Math.sin(mid);
    // Window frame: second axis along the window's centreline, first across it.
    const place = ([x, a, y]) => [y * co - side * x * sn, a, y * sn + side * x * co];
    const grid = cells.map(column => column.map(q => mesh.v(place(q.p), place(q.n), ZONE.CARBON, q.ao, 0, 0, mesh.curPart)));
    for (let i = 1; i < n; i++) for (let j = 1; j < grid[0].length; j++) {
      const [a, b, c, d] = [grid[i - 1][j - 1], grid[i][j - 1], grid[i][j], grid[i - 1][j]];
      if (side > 0) mesh.quad(a, b, c, d); else mesh.quad(a, d, c, b);
    }
  }
}

// Centre-lock hub: a thin bright ring, a segmented bowl, a castellated seat with twenty slots, and the toothed cap of the
// nut standing level with the ring.
function emitCentreLockHub(mesh, isRear, aDiscCenter) {
  const top = faceOf(isRear).hubRing, seat = top - .0165;
  const metal = p => ({ zone: ZONE.METAL, ...p });
  revolveW(mesh, [0, 0, 0], [
    { r: .0518, a: seat + .0003, ao: .40 },
    { r: .0535, a: seat + .0010, ao: .58 },
    { r: .0580, a: seat + .0026, ao: .62 },
    { r: .0630, a: seat + .0064, ao: .68 },
    { r: .0670, a: seat + .0116, ao: .76 },
    { r: .0692, a: top - .0026, ao: .86 },
    { r: .0700, a: top - .0008, ao: .95 },
    { r: .0712, a: top, ao: 1 },
    { r: .0724, a: top - .0002, ao: 1 },
    { r: .0735, a: top - .0010, ao: .96 },
    { r: .0746, a: top - .0030, ao: .84 },
    { r: .0762, a: lerp(top - .0030, faceOf(isRear).dish.eval(HUB_EDGE), .75), ao: .70 },
    { r: HUB_EDGE + .0008, a: faceOf(isRear).dish.eval(HUB_EDGE) - .0002, ao: .66 },
  ].map(metal), 64, { closedProfile: false });
  // The bowl is ten inset segments, each outlined by a fine dark joint with round corners, with ribs left between them.
  const bowl = pchipPts([[.0535, seat + .0010], [.0580, seat + .0026], [.0630, seat + .0064], [.0670, seat + .0116], [.0692, top - .0026]]);
  for (let k = 0; k < 10; k++) {
    const r0 = .0545, r1 = .0686, corner = .0026, span = r => TAU / 20 - .0017 / r, loop = [];
    const turnAt = (r, p, ar, ap) => linspace(0, 1, 4).forEach(t => { const a = (ar + t) * Math.PI / 2; loop.push([r + corner * Math.cos(a) * 1, p + corner * Math.sin(a) / r * 1, ap]); });
    turnAt(r1 - corner, span(r1) - corner / r1, 0); for (const t of [.33, .67]) loop.push([lerp(r1, r0, t), span(lerp(r1, r0, t))]);
    turnAt(r0 + corner, span(r0) - corner / r0, 1); for (const t of linspace(1, -1, 5).slice(1, -1)) loop.push([r0, t * (span(r0) - corner / r0)]);
    turnAt(r0 + corner, -span(r0) + corner / r0, 2); for (const t of [.33, .67]) loop.push([lerp(r0, r1, t), -span(lerp(r0, r1, t))]);
    turnAt(r1 - corner, -span(r1) + corner / r1, 3); for (const t of linspace(-1, 1, 7).slice(1, -1)) loop.push([r1, t * (span(r1) - corner / r1)]);
    const phi = (k + .5) * TAU / 10, n = loop.length, flat = loop.map(([r, p]) => [r, p * r]);
    const rows = loop.map(([r, p], i) => {
      const a = flat[(i + n - 1) % n], b = flat[(i + 1) % n], l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, slope = bowl.deriv(r);
      return [-.00028, .00028].map(o => {
        const q = r - (b[1] - a[1]) / l * o, w = phi + p + (b[0] - a[0]) / l * o / r, c = Math.cos(w), sn = Math.sin(w);
        return mesh.v([q * c, bowl.eval(q) + .00045, q * sn], vNorm([-slope * c, 1, -slope * sn]), ZONE.TRIM, .2, 0, 0, mesh.curPart);
      });
    });
    for (let i = 0; i < n; i++) { const a = rows[i], b = rows[(i + 1) % n]; mesh.quad(a[0], a[1], b[1], b[0]); }
  }
  // The nut's castellated flange: a shallow cone with twenty notches cut in from its rim.
  const NOTCHES = 20, pitch = TAU / NOTCHES, root = .0404, rimR = .0515, tooth = .0019, thick = .0075, bevel = .0005;
  const coneAt = r => top + lerp(.0045, -.0035, (r - .0355) / (rimR - .0355)), coneSlope = -.0080 / (rimR - .0355);
  const half = r => .5 * pitch * r - tooth, outline = [];
  for (const t of linspace(0, 1, 5)) {
    const a = t * Math.PI / 2, w = half(root + .0036), r = root + .0036 * (1 - Math.cos(a));
    outline.push([r, w * Math.sin(a) / r]);
  }
  for (const t of linspace(0, 1, 4).slice(1)) { const r = lerp(root + .0036, rimR - .0010, t); outline.push([r, (half(r) - .0016 * t * t) / r]); }
  for (const t of linspace(0, 1, 3).slice(1)) { const a = t * Math.PI / 2, r = rimR - .0010 * (1 - Math.sin(a)); outline.push([r, pitch / 2 - (tooth + .0016 - .0010 * (1 - Math.cos(a))) / r]); }
  outline.push([rimR, pitch / 2]);
  for (let k = 0; k < NOTCHES; k++) for (const side of [1, -1]) {
    const phi = (k + .5) * pitch, turn = ([x, a, y]) => [y * Math.cos(phi) - side * x * Math.sin(phi), a, y * Math.sin(phi) + side * x * Math.cos(phi)];
    const v = (q, n, ao, zone = ZONE.METAL) => mesh.v(turn(q), turn(n), zone, ao, 0, 0, mesh.curPart);
    const flat = ([r, p]) => [r * Math.sin(p), r * Math.cos(p)];
    const strips = outline.map(([r, p], i) => {
      const a = i ? flat(outline[i - 1]) : [-flat(outline[1])[0], flat(outline[1])[1]], b = i < outline.length - 1 ? flat(outline[i + 1]) : [2 * flat(outline[i])[0] - flat(outline[i - 1])[0], flat(outline[i - 1])[1]];
      const l = Math.hypot(b[0] - a[0], b[1] - a[1]), wall = [-(b[1] - a[1]) / l, 0, (b[0] - a[0]) / l];
      const n = vNorm([-coneSlope * Math.sin(p), 1, -coneSlope * Math.cos(p)]), at = (rr, h, o = 0) => [rr * Math.sin(p) + wall[0] * o, h, rr * Math.cos(p) + wall[2] * o], chamfer = vNorm(vAdd(wall, n));
      const inner = .0345;
      return [v(at(inner, coneAt(inner)), n, .72), v(at(r, coneAt(r)), n, .94), v(at(r, coneAt(r)), chamfer, 1), v(at(r, coneAt(r) - bevel, bevel), chamfer, .92),
        v(at(r, coneAt(r) - bevel, bevel), wall, .74), v(at(r, coneAt(r) - thick, bevel), wall, .20)];
    });
    for (let i = 1; i < strips.length; i++) for (const j of [0, 2, 4]) {
      const q = [strips[i - 1][j], strips[i - 1][j + 1], strips[i][j + 1], strips[i][j]];
      if (side > 0) mesh.quad(q[0], q[1], q[2], q[3]); else mesh.quad(q[0], q[3], q[2], q[1]);
    }
  }
  revolveW(mesh, [0, 0, 0], [{ r: .0330, a: seat, ao: .12 }, { r: .0520, a: seat + .0003, ao: .30 }].map(p => ({ zone: ZONE.TRIM, ...p })), 48, { closedProfile: false });
  // The cap: its ring and, inside a toothed groove, the disc.
  const cap = top + (isRear ? .0110 : .0080);
  revolveW(mesh, [0, 0, 0], [
    { r: .0279, a: cap - .0020, ao: .3, sharp: true },
    { r: .0280, a: cap - .0002, ao: .95, sharp: true },
    { r: .0283, a: cap, ao: 1 },
    { r: .0336, a: cap, ao: 1 },
    { r: .0344, a: cap - .0004, ao: 1 },
    { r: .0348, a: cap - .0014, ao: .9 },
    { r: .0349, a: cap - .0036, ao: .7 },
    { r: .0345, a: top + .0040, ao: .55 },
  ].map(q => ({ zone: ZONE.CARBON, ...q })), 48, { closedProfile: false });
  const TEETH = 36, edge = [];
  for (let k = 0; k < TEETH * 2; k++) { const p = k * Math.PI / TEETH, r = k % 2 ? .0277 : .0262; edge.push([r, p]); }
  const disc = edge.map(([r, p]) => mesh.v([r * Math.cos(p), cap + .0002, r * Math.sin(p)], [0, 1, 0], ZONE.CARBON, 1, 0, 0, mesh.curPart));
  const centre = mesh.v([0, cap + .0002, 0], [0, 1, 0], ZONE.CARBON, 1, 0, 0, mesh.curPart);
  for (let k = 0; k < edge.length; k++) {
    const k2 = (k + 1) % edge.length, [ra, pa] = edge[k], [rb, pb] = edge[k2], pos = (r, p, a) => [r * Math.cos(p), a, r * Math.sin(p)];
    mesh.tri(centre, disc[k2], disc[k]);
    const A = pos(ra, pa, cap + .0002), B = pos(rb, pb, cap + .0002), C = pos(rb, pb, cap - .003), D = pos(ra, pa, cap - .003);
    const nrm = vNorm([B[2] - A[2], 0, A[0] - B[0]]), outward = nrm[0] * A[0] + nrm[2] * A[2] > 0 ? nrm : vScale(nrm, -1);
    const v = [A, B, C, D].map((p, i) => mesh.v(p, outward, ZONE.METAL, i < 2 ? .8 : .3, 0, 0, mesh.curPart));
    mesh.quad(v[0], v[1], v[2], v[3]);
    const g = [D, C, pos(.0281, pb, cap - .003), pos(.0281, pa, cap - .003)].map(p => mesh.v(p, [0, 1, 0], ZONE.TRIM, .25, 0, 0, mesh.curPart));
    mesh.quad(g[0], g[1], g[2], g[3]);
  }
  // Spindle behind the hub, down to the brake bell.
  revolveW(mesh, [0, 0, 0], [
    { r: .0760, a: top - .0120, ao: .4, sharp: true },
    { r: .0740, a: top - .0400, ao: .38, sharp: true },
    { r: .0660, a: aDiscCenter + .030, ao: .38 },
    { r: .0560, a: aDiscCenter - .024, ao: .34, sharp: true },
    { r: .0100, a: aDiscCenter - .024, ao: .30 },
  ].map(metal), 36, { closedProfile: false });
  revolveCapW(mesh, [0, 0, 0], aDiscCenter - 0.024, 0.010, aDiscCenter - 0.024, 36, -1, ZONE.METAL, 0.30, 0.30);
}

// Valve stem at 6 o'clock: on the rear's lip, on the wall of the front's window.
function emitValveStem(mesh, isRear) {
  const a = isRear ? .1560 : .1430, base = isRear ? .2276 : .2262;
  const stem = [[0, .0078], [.0030, .0074], [.0042, .0046], [.0120, .0036], [.0128, .0045], [.0250, .0041], [.0272, .0034]];
  const spine = stem.map(([d]) => [0, a, -base + d]);
  emitSolidSweep(mesh, spine, (t, th) => {
    const x = t * (stem.length - 1), i = Math.min(stem.length - 2, Math.floor(x)), r = lerp(stem[i][1], stem[i + 1][1], x - i);
    return [r * Math.cos(th), r * Math.sin(th)];
  }, { nSect: 12, zone: ZONE.METAL, ao: .9, capStart: false, capEnd: true, refUp: [1, 0, 0] });
}

// Spinning ventilated carbon-carbon brake disc (ZONE.DISC), anodized brake bell (ZONE.METAL),
// and 12 floating drive bobbins (ZONE.ALLOY).
function emitSpinningBrakeRotor(mesh, isRear) {
  const brk = isRear ? PKG.brakeR : PKG.brakeF;
  const rOut = brk.outerR;
  const rIn = brk.innerR;
  const ht = brk.thick * 0.5;
  const aC = -brk.wOffset; // inboard offset: -0.046 front, -0.044 rear
  const ventHalf = 0.0045;
  const ventDepth = 0.009;
  const cham = 0.0022;

  // 1. Ventilated dual-plate carbon-carbon brake rotor (CCW in (a, r) for exact outward normals)
  const discProf = [
    // Inner bore at inboard edge -> outboard friction face -> outer chamfer -> vent slot -> inboard friction face
    { r: rIn, a: aC + ht - cham, zone: ZONE.DISC, ao: 0.58, sharp: true },
    { r: rIn + cham, a: aC + ht, zone: ZONE.DISC, ao: 0.84, sharp: true },
    { r: rOut - cham, a: aC + ht, zone: ZONE.DISC, ao: 0.90, sharp: true },
    { r: rOut, a: aC + ht - cham, zone: ZONE.DISC, ao: 0.72, sharp: true },
    // Recessed circumferential cooling vent slot around outer perimeter
    { r: rOut, a: aC + ventHalf, zone: ZONE.DISC, ao: 0.55, sharp: true },
    { r: rOut - ventDepth, a: aC + ventHalf, zone: ZONE.DISC, ao: 0.30, sharp: true },
    { r: rOut - ventDepth, a: aC - ventHalf, zone: ZONE.DISC, ao: 0.30, sharp: true },
    { r: rOut, a: aC - ventHalf, zone: ZONE.DISC, ao: 0.55, sharp: true },
    // Inboard friction plate
    { r: rOut, a: aC - ht + cham, zone: ZONE.DISC, ao: 0.64, sharp: true },
    { r: rOut - cham, a: aC - ht, zone: ZONE.DISC, ao: 0.70, sharp: true },
    { r: rIn + cham, a: aC - ht, zone: ZONE.DISC, ao: 0.66, sharp: true },
    { r: rIn, a: aC - ht + cham, zone: ZONE.DISC, ao: 0.52, sharp: true },
  ];
  revolveW(mesh, [0, 0, 0], discProf, 56, { closedProfile: true });

  // 24 discrete radial cooling vane bridges spanning the perimeter vent slot
  const nVanes = 24;
  for (let k = 0; k < nVanes; k++) {
    const phi = (k / nVanes) * TAU;
    const c = Math.cos(phi), sn = Math.sin(phi);
    const rMid = rOut - ventDepth * 0.52;
    emitBox(
      mesh,
      [rMid * c, aC, rMid * sn],
      [c, 0, sn],           // radial
      [-sn, 0, c],          // tangential thickness
      [0, 1, 0],            // axial span across vent
      ventDepth * 0.48,
      0.0022,
      ventHalf * 1.02,
      ZONE.DISC, 0.48,
    );
  }

  // 2. Machined anodized aluminum top-hat brake bell bridging rotor inner flange to wheel hub
  const rBellOut = rIn + 0.007;
  const bellProf = [
    { r: 0.056, a: aC + 0.036, zone: ZONE.METAL, ao: 0.55, sharp: true },
    { r: 0.080, a: aC + 0.036, zone: ZONE.METAL, ao: 0.74, sharp: true },
    { r: 0.092, a: aC + 0.024, zone: ZONE.METAL, ao: 0.72 },
    { r: rIn - 0.004, a: aC + 0.011, zone: ZONE.METAL, ao: 0.68, sharp: true },
    { r: rBellOut, a: aC + 0.009, zone: ZONE.METAL, ao: 0.66, sharp: true },
    { r: rBellOut, a: aC - 0.009, zone: ZONE.METAL, ao: 0.56, sharp: true },
    { r: rIn - 0.008, a: aC - 0.011, zone: ZONE.METAL, ao: 0.48, sharp: true },
    { r: 0.082, a: aC + 0.018, zone: ZONE.METAL, ao: 0.42 },
    { r: 0.056, a: aC + 0.024, zone: ZONE.METAL, ao: 0.38 },
  ];
  revolveW(mesh, [0, 0, 0], bellProf, 40, { closedProfile: true });

  // 3. 12 machined floating drive bobbins around rotor-to-bell perimeter (ZONE.ALLOY glints behind spokes)
  const nBobbins = 12;
  const rBob = rIn + 0.002;
  for (let k = 0; k < nBobbins; k++) {
    const phi = (k / nBobbins) * TAU;
    const c = Math.cos(phi), sn = Math.sin(phi);
    emitSolidSweep(
      mesh,
      [[rBob * c, aC - 0.011, rBob * sn], [rBob * c, aC + 0.012, rBob * sn]],
      (_t, th) => [0.0058 * Math.cos(th), 0.0058 * Math.sin(th)],
      { nSect: 8, zone: ZONE.ALLOY, ao: 0.84, capStart: true, capEnd: true, refUp: [c, 0, sn] },
    );
  }
}

function buildWheelMesh(isRear) {
  const spec = isRear ? PKG.tyreR : PKG.tyreF;
  const brk = isRear ? PKG.brakeR : PKG.brakeF;
  const mesh = new CarMesh();

  // 1. Michelin competition slick (exact radius & section width, zero ground squish)
  revolveW(mesh, [0, 0, 0], buildTyreProfile(spec, isRear), 88, { closedProfile: false });

  // 2. Stepped laminated carbon rim barrel & chamfered bead flanges
  for (const profile of buildRimBarrelProfile(spec, isRear)) revolveW(mesh, [0, 0, 0], profile, 100, { closedProfile: false });

  // 3. Spider: ten lands and their windows
  emitSpider(mesh, isRear);

  // 4. Centre-lock hub
  emitCentreLockHub(mesh, isRear, -brk.wOffset);

  // 5. Machined 6 o'clock valve stem
  emitValveStem(mesh, isRear);

  // 6. Spinning ventilated carbon-carbon brake disc, brake bell & floating drive bobbins
  emitSpinningBrakeRotor(mesh, isRear);

  return mesh.build();
}

function buildFrontWheel() { return buildWheelMesh(false); }
function buildRearWheel() { return buildWheelMesh(true); }

// ---- PART 2: Stationary Spun Carbon Wheelhouse Liners, 6-Piston Monoblock Calipers & Uprights ------

// Form the liner between the wheel's swept envelope and the inside of the painted fender.
function emitWheelhouseLiner(mesh, opts) {
  const {
    sCenter, hCenter, rBaseFn, wIn, wOut, wTaperStart, taperDrop, innerRollDrop,
    tyre, bump, droop, lock = 0,
    thetaStart, thetaEnd, nTheta = 34, nW = 9, thickness = 0.004,
    bulkheadTheta0 = null, bulkheadWIn = 0.53, roof = null, returnDepth = 0, mouthWidth = null,
  } = opts;
  const vStart = mesh.vertexCount;
  const iStart = mesh.i.length;

  // Transverse stations from inboard suspension-bay lip (wIn) out to fender arch hem (wOut)
  const ths = new Float64Array(nTheta);
  for (let i = 0; i < nTheta; i++) {
    ths[i] = lerp(thetaStart, thetaEnd, i / (nTheta - 1));
  }

  // Evaluate inner (tyre-facing) shell point at (theta, w):
  // Tapers smoothly inward near the inboard suspension bay edge so it clears the sloping fender crown
  // (forebody_spec/rear_spec verified!) while wrapping cleanly around the tyre shoulder.
  const evalRadius = (theta, w) => {
    const c = Math.cos(theta), sn = Math.sin(theta);
    // Support of a steered slick in this radial direction, plus axle travel.
    // The wheel opening sets the outer return; the liner sits behind that lip.
    const axial = Math.min(Math.abs(c) * Math.sin(lock), tyre.sectionHalfW / Math.hypot(tyre.radius, tyre.sectionHalfW));
    const swept = tyre.radius * Math.sqrt(1 - axial * axial) + tyre.sectionHalfW * axial +
      Math.max(bump * sn, -droop * sn);
    const r0 = Math.max(rBaseFn(theta), swept + .006);
    const tIn = sstep(wTaperStart, wIn, w);
    const rDrop = taperDrop * tIn * tIn;
    const roll = innerRollDrop * Math.pow(sstep(wIn + 0.022, wIn, w), 1.8);
    const radius = r0 - rDrop - roll;
    if (!roof || sn <= 0) return radius;
    const behindLip = returnDepth * sstep(wIn + .031, wIn, w);
    const inside = r => {
      const s = sCenter + r * c;
      const ceiling = Math.min(roof(s, w), roof(s, w - thickness));
      return hCenter + r * sn + thickness + .0004 + behindLip <= ceiling;
    };
    if (inside(radius)) return radius;
    let lo = 0, hi = radius;
    for (let k = 0; k < 16; k++) {
      const r = (lo + hi) / 2;
      if (inside(r)) lo = r; else hi = r;
    }
    return lo;
  };

  const innerP = new Array(nTheta * nW);
  const outerP = new Array(nTheta * nW);
  const inN = new Array(nTheta * nW);
  const innerIdx = new Int32Array(nTheta * nW);
  const outerIdx = new Int32Array(nTheta * nW);

  for (let i = 0; i < nTheta; i++) {
    const th = ths[i], c = Math.cos(th), sn = Math.sin(th);
    const innerLip = mouthWidth ? mouthWidth(sCenter + rBaseFn(th) * c, wIn) : wIn;
    for (let j = 0; j < nW; j++) {
      const w = lerp(innerLip, wOut, j / (nW - 1));
      const r = evalRadius(th, w);
      innerP[i * nW + j] = [sCenter + r * c, w, hCenter + r * sn];
    }
  }

  // Compute exact analytical finite-difference normals pointing INWARD toward the tyre center
  for (let i = 0; i < nTheta; i++) {
    const i0 = Math.max(0, i - 1), i1 = Math.min(nTheta - 1, i + 1);
    for (let j = 0; j < nW; j++) {
      const j0 = Math.max(0, j - 1), j1 = Math.min(nW - 1, j + 1);
      const k = i * nW + j;
      const tTh = vSub(innerP[i1 * nW + j], innerP[i0 * nW + j]); // along increasing theta (CCW from aft -> top -> front)
      const tW = vSub(innerP[i * nW + j1], innerP[i * nW + j0]);  // along +w
      // Check orientation at theta = PI/2 (top): tTh = (-1, 0, 0), tW = (0, 1, 0) -> tTh x tW = (0, 0, -1) = INWARD (-h)!
      // Exact! tTh x tW points INWARD toward the tyre!
      const nIn = vNorm(vCross(tTh, tW));
      inN[k] = nIn;
      outerP[k] = vSub(innerP[k], vScale(nIn, thickness));

      const wFrac = j / (nW - 1);
      const crownDark = 1 - 0.25 * Math.max(0, Math.sin(ths[i]));
      const aoIn = clamp(lerp(0.28, 0.44, wFrac) * crownDark, 0.26, 0.45);
      const aoOut = clamp(lerp(0.32, 0.28, wFrac), 0.26, 0.38);

      innerIdx[k] = mesh.v(innerP[k], nIn, ZONE.CARBON, aoIn, i / (nTheta - 1), wFrac, PKG.PART.BODY);
      outerIdx[k] = mesh.v(outerP[k], vScale(nIn, -1), ZONE.CARBON, aoOut, i / (nTheta - 1), wFrac, PKG.PART.BODY);
    }
  }

  // Emit tyre-facing inner skin (winding matching tTh x tW: (i, j) -> (i+1, j) -> (i+1, j+1) -> (i, j+1))
  // and exterior backing skin (reversed winding)
  for (let i = 0; i < nTheta - 1; i++) {
    for (let j = 0; j < nW - 1; j++) {
      const a = i * nW + j, b = (i + 1) * nW + j, c = (i + 1) * nW + (j + 1), d = i * nW + (j + 1);
      mesh.quad(innerIdx[a], innerIdx[b], innerIdx[c], innerIdx[d]);
      mesh.quad(outerIdx[a], outerIdx[d], outerIdx[c], outerIdx[b]);
    }
  }

  // Join the two faces along all four perimeter edges.
  const closeRim = (list, flipDir) => {
    const L = list.length;
    const base = mesh.vertexCount;
    for (let t = 0; t < L; t++) {
      const k = list[t];
      const k0 = list[Math.max(0, t - 1)], k1 = list[Math.min(L - 1, t + 1)];
      const tang = vNorm(vSub(innerP[k1], innerP[k0]));
      const edgeN = vNorm(vCross(flipDir ? vScale(tang, -1) : tang, inN[k]));
      mesh.v(innerP[k], edgeN, ZONE.CARBON, 0.34, 0, 0, PKG.PART.BODY);
      mesh.v(outerP[k], edgeN, ZONE.CARBON, 0.30, 0, 0, PKG.PART.BODY);
    }
    for (let t = 0; t < L - 1; t++) {
      const a = base + t * 2, b = a + 1, c = a + 3, d = a + 2;
      if (flipDir) mesh.quad(a, d, c, b); else mesh.quad(a, b, c, d);
    }
  };
  closeRim(Array.from({ length: nTheta }, (_, i) => i * nW), false);                // inboard suspension-bay lip
  closeRim(Array.from({ length: nTheta }, (_, i) => i * nW + (nW - 1)), true);     // outboard fender hem lip
  closeRim(Array.from({ length: nW }, (_, j) => j), true);                         // aft exit lip
  closeRim(Array.from({ length: nW }, (_, j) => (nTheta - 1) * nW + j), false);    // forward lower lip

  // Forward inboard splash panel, with a returned edge at each end.
  if (bulkheadTheta0 !== null) {
    const splash = analyticSurface((th, u) => {
      const c = Math.cos(th), sn = Math.sin(th);
      const r = evalRadius(th, wIn) - 0.002;
      const inner = Math.min(r - 0.020, evalRadius(th, bulkheadWIn) - 0.002);
      const w = lerp(bulkheadWIn, wIn, u);
      const rad = Math.min(lerp(inner, r, u), evalRadius(th, w) - .003);
      return [sCenter + rad * c, w, hCenter + rad * sn];
    });
    emitThickSurface(mesh, splash, linspace(bulkheadTheta0, thetaEnd, 18), linspace(0, 1, 9), thickness,
      { zone: ZONE.CARBON, ao: .30, mirror: false });
  }

  mesh.mirrorRange(vStart, iStart);
}

// Sculpted 6-piston monoblock carbon/alloy brake caliper straddling the brake disc with guaranteed clearance!
// Emits right side with `partRight`, then mirrors cleanly to left side with `partLeft`.
function emitMonoblockCaliper(mesh, opts) {
  const {
    sHub, hHub, wDisc, rOut, rIn, halfThick,
    thetaStart, thetaEnd, partRight, partLeft,
  } = opts;
  const vStart = mesh.vertexCount;
  const iStart = mesh.i.length;

  const gapAxial = 0.0032; // 3.2 mm guaranteed air gap on both sides of brake rotor
  const gapRadial = 0.0040; // 4.0 mm guaranteed radial clearance above rotor OD
  const cheekThick = 0.023;
  const wIn0 = wDisc - halfThick - gapAxial - cheekThick;
  const wIn1 = wDisc - halfThick - gapAxial;
  const wOut0 = wDisc + halfThick + gapAxial;
  const wOut1 = wDisc + halfThick + gapAxial + cheekThick;
  const rInner = Math.max(rIn + 0.008, rOut - 0.064);
  const rBridgeIn = rOut + gapRadial;
  const rBridgeOut = rBridgeIn + 0.013;

  // Sweep a sculpted rounded cheek along the caliper arc (thetaStart -> thetaEnd)
  const emitCheek = (wA, wB, isOutboard) => {
    const nArc = 14;
    const spine = new Array(nArc);
    const wMid = 0.5 * (wA + wB);
    const hw = 0.5 * (wB - wA);
    const rMid = 0.5 * (rInner + rBridgeOut - 0.004);
    const hr = 0.5 * (rBridgeOut - 0.004 - rInner);
    for (let i = 0; i < nArc; i++) {
      const t = i / (nArc - 1);
      const th = lerp(thetaStart, thetaEnd, t);
      spine[i] = [sHub + rMid * Math.cos(th), wMid, hHub + rMid * Math.sin(th)];
    }
    emitSolidSweep(mesh, spine, (t, phi) => {
      // Taper leading & trailing ends smoothly like a forged monoblock racing caliper
      const endTaper = sstep(0, 0.14, t) * sstep(1, 0.86, t);
      const scaleR = lerp(0.68, 1.0, endTaper);
      const scaleW = lerp(0.72, 1.0, endTaper);
      // 3 sculpted opposing piston blisters along the outer face!
      const pWave = Math.pow(Math.max(0, Math.sin(clamp((t - 0.08) / 0.84, 0, 1) * Math.PI * 3)), 1.4);
      const cp = Math.cos(phi), sp = Math.sin(phi);
      const p = 3.2; // crisp chamfered billet profile
      const yn = (cp < 0 ? -1 : 1) * Math.pow(Math.abs(cp), 2 / p);
      const zn = (sp < 0 ? -1 : 1) * Math.pow(Math.abs(sp), 2 / p);
      // Note Bishop frame: spine lies in (s, h) plane with refUp = [0, 1, 0] (+w)!
      // T is tangent in (s, h), refUp = [0, 1, 0] -> B = T x [0,1,0] is radial in (s, h), N = B x T is along -w!
      const faceSign = isOutboard ? -1 : 1; // blister pushes away from disc
      const blister = (yn * faceSign > 0.25 ? 0.0032 * pWave * Math.max(0, yn * faceSign) : 0);
      return [yn * hw * scaleW + faceSign * blister, zn * hr * scaleR];
    }, {
      nSect: 14, zone: ZONE.METAL, ao: isOutboard ? 0.84 : 0.62,
      part: partRight, capStart: true, capEnd: true, refUp: [0, 1, 0],
    });
  };

  emitCheek(wIn0, wIn1, false);
  emitCheek(wOut0, wOut1, true);

  // 4 sculpted radial stiffening bridge ribs straddling over the brake rotor (leaving open cooling slots between them!)
  const ribFracs = [0.09, 0.36, 0.64, 0.91];
  const rBrMid = 0.5 * (rBridgeIn + rBridgeOut);
  const hrBr = 0.5 * (rBridgeOut - rBridgeIn);
  const wBrMid = 0.5 * (wIn0 + wOut1);
  const hwBr = 0.5 * (wOut1 - wIn0) - 0.002;
  for (let k = 0; k < ribFracs.length; k++) {
    const th = lerp(thetaStart, thetaEnd, ribFracs[k]);
    const c = Math.cos(th), sn = Math.sin(th);
    const halfArcLen = (k === 0 || k === ribFracs.length - 1) ? 0.011 : 0.0085;
    emitBox(
      mesh,
      [sHub + rBrMid * c, wBrMid, hHub + rBrMid * sn],
      [c, 0, sn],       // radial
      [0, 1, 0],        // axial across disc
      [-sn, 0, c],      // tangential rib width
      hrBr, hwBr, halfArcLen,
      ZONE.CARBON, 0.72, partRight,
    );
  }

  // 3 machined titanium piston-cap accents along the outboard face + metallic bleed nipple & crossover pipe
  for (let pIdx = 0; pIdx < 3; pIdx++) {
    const th = lerp(thetaStart, thetaEnd, 0.22 + pIdx * 0.28);
    const c = Math.cos(th), sn = Math.sin(th);
    const rP = lerp(rInner, rOut, 0.52);
    emitSolidSweep(
      mesh,
      [[sHub + rP * c, wOut1 - 0.003, hHub + rP * sn], [sHub + rP * c, wOut1 + 0.0035, hHub + rP * sn]],
      (_t, a) => [0.0115 * Math.cos(a), 0.0115 * Math.sin(a)],
      { nSect: 10, zone: ZONE.ALLOY, ao: 0.90, part: partRight, refUp: [c, 0, sn] },
    );
  }

  // 2 radial mounting ears bolting the inboard caliper cheek straight onto the upright carrier
  for (const frac of [0.22, 0.78]) {
    const th = lerp(thetaStart, thetaEnd, frac);
    const c = Math.cos(th), sn = Math.sin(th);
    const rEar = rInner + 0.006;
    emitSolidSweep(
      mesh,
      [[sHub + rEar * c, wIn0 - 0.016, hHub + rEar * sn], [sHub + rEar * c, wIn0 + 0.006, hHub + rEar * sn]],
      (_t, a) => [0.011 * Math.cos(a), 0.011 * Math.sin(a)],
      { nSect: 10, zone: ZONE.METAL, ao: 0.65, part: partRight, refUp: [c, 0, sn] },
    );
  }

  mirrorRangeWithPart(mesh, vStart, iStart, partLeft);
}

// Compact billet aluminum wheel upright / hub carrier bridging the brake caliper and suspension ball-joints.
function emitWheelUpright(mesh, opts) {
  const {
    sHub, hHub, wDisc, halfThick, rDiscOut,
    susp, isRear, calTheta0, calTheta1, partRight, partLeft,
  } = opts;
  const vStart = mesh.vertexCount;
  const iStart = mesh.i.length;

  const wHubOut = wDisc - halfThick - 0.003; // clears inboard face of spinning brake rotor by 3 mm!
  const wHubIn = wHubOut - 0.044;
  const wCore = 0.5 * (wHubIn + wHubOut);

  // 1. Machined wheel-bearing hub carrier barrel (inboard of brake disc)
  const carrierProf = [
    { r: 0.022, a: wHubOut, zone: ZONE.METAL, ao: 0.55, sharp: true },
    { r: 0.056, a: wHubOut, zone: ZONE.METAL, ao: 0.68, sharp: true },
    { r: 0.059, a: wCore, zone: ZONE.METAL, ao: 0.72 },
    { r: 0.056, a: wHubIn, zone: ZONE.METAL, ao: 0.62, sharp: true },
    { r: 0.022, a: wHubIn, zone: ZONE.METAL, ao: 0.48, sharp: true },
  ];
  revolveW(mesh, [sHub, 0, hHub], carrierProf, 28, { part: partRight, closedProfile: false });
  revolveCapW(mesh, [sHub, 0, hHub], wHubIn, 0.022, wHubIn, 28, -1, ZONE.METAL, 0.48, 0.48, partRight);

  // Helper to sweep a sculpted tapered structural upright arm from hub core to a suspension pickup ball-joint
  // Clamps outboard extent cleanly inboard of the spinning brake rotor (w <= wMaxInboard) for zero clipping!
  const wMaxInboard = wHubOut - 0.003;
  const emitArm = (pStart, pEnd, r0, r1, addBoss = true) => {
    const pClampedEnd = [pEnd[0], Math.min(pEnd[1], wMaxInboard - r1 * 0.8), pEnd[2]];
    const pMid = vLerp(pStart, pClampedEnd, 0.5);
    emitSolidSweep(
      mesh,
      [pStart, pMid, pClampedEnd],
      (t, th) => {
        const ra = lerp(r0, r1, t);
        return [ra * 0.72 * Math.cos(th), ra * 1.15 * Math.sin(th)];
      },
      { nSect: 10, zone: ZONE.METAL, ao: 0.74, part: partRight, refUp: [0, 1, 0] },
    );
    if (addBoss) {
      // Machined spherical ball-joint clevis housing tucked cleanly inboard of brake rotor
      const wBossOut = Math.min(pEnd[1] + 0.006, wMaxInboard);
      const wBossIn = wBossOut - 0.020;
      emitSolidSweep(
        mesh,
        [[pEnd[0], wBossIn, pEnd[2]], [pEnd[0], wBossOut, pEnd[2]]],
        (_t, th) => [0.0135 * Math.cos(th), 0.0135 * Math.sin(th)],
        { nSect: 10, zone: ZONE.ALLOY, ao: 0.85, part: partRight, refUp: [1, 0, 0] },
      );
    }
  };

  const hubCore = [sHub, wCore, hHub];
  // 2. Upper wishbone tower -> upperOut
  emitArm([sHub, wCore, hHub + 0.030], susp.upperOut, 0.024, 0.014, true);
  // 3. Lower wishbone arm -> lowerOut
  emitArm([sHub, wCore, hHub - 0.028], susp.lowerOut, 0.024, 0.014, true);
  // 4. Pushrod clevis bracket -> pushOut
  emitArm([sHub, wCore - 0.008, hHub - 0.024], susp.pushOut, 0.018, 0.012, true);
  // 5. Steering track-rod (front) or toe-link (rear) forged horn
  const steerPt = isRear ? susp.toeLinkOut : susp.trackRodOut;
  emitArm([sHub + (isRear ? 0.024 : -0.024), wCore - 0.006, hHub - 0.022], steerPt, 0.019, 0.012, true);

  // 6. Twin forged radial caliper mounting legs linking bearing hub to the caliper mounting ears
  const rEar = Math.max((isRear ? PKG.brakeR.innerR : PKG.brakeF.innerR) + 0.014, rDiscOut - 0.058);
  const wCalIn = wDisc - halfThick - 0.0032 - 0.023 - 0.006;
  for (const frac of [0.22, 0.78]) {
    const th = lerp(calTheta0, calTheta1, frac);
    const earPt = [sHub + rEar * Math.cos(th), wCalIn, hHub + rEar * Math.sin(th)];
    emitArm(hubCore, earPt, 0.021, 0.012, false);
  }

  // 7. Compact carbon brake cooling shroud / inner backing plate tucked inboard of rotor (CCW in (a, r) -> outward normals!)
  const wShroud = wHubOut - 0.006;
  const rShIn = 0.068;
  const rShOut = rDiscOut - 0.014;
  const shStart = calTheta1 + 0.18;
  const shEnd = calTheta0 + TAU - 0.18;
  const shroudProf = [
    { r: rShIn, a: wShroud + 0.001, zone: ZONE.CARBON, ao: 0.44, sharp: true },
    { r: rShOut, a: wShroud + 0.001, zone: ZONE.CARBON, ao: 0.48, sharp: true },
    { r: rShOut, a: wShroud - 0.003, zone: ZONE.CARBON, ao: 0.42, sharp: true },
    { r: rShIn, a: wShroud - 0.003, zone: ZONE.CARBON, ao: 0.36, sharp: true },
  ];
  revolveW(mesh, [sHub, 0, hHub], shroudProf, 20, {
    part: partRight, phiStart: shStart, phiEnd: shEnd, closedProfile: true,
  });

  mirrorRangeWithPart(mesh, vStart, iStart, partLeft);
}

// Add spun carbon wheelhouse liners, 6-piston monoblock brake calipers, and uprights to bodyMesh.
function addWheelhouseAndBrakes(bodyMesh) {
  const prevPart = bodyMesh.curPart;
  bodyMesh.curPart = PKG.PART.BODY;
  const { bumpF, bumpR, droop, steerLock } = makeCarParams();

  // 1. Front Spun Carbon Wheelhouse Liner (mirrors automatically across w = 0)
  //    Follow the surveyed wheel opening and keep the inboard return
  //    underneath the formed shoulder on the same shell as the arch.
  emitWheelhouseLiner(bodyMesh, {
    sCenter: PKG.archF.s,
    hCenter: PKG.archF.h,
    tyre: PKG.tyreF, bump: bumpF, droop, lock: steerLock,
    rBaseFn: theta => frontArchRadius(theta) + .004,
    wIn: 0.6275,
    wOut: 0.970,
    wTaperStart: 0.74,
    taperDrop: 0.022,
    innerRollDrop: 0.020,
    thetaStart: 0.62,             // ~35.5 deg upper-aft -> leaves front wheel-exit wake tunnel open!
    thetaEnd: 3.58,               // ~205 deg forward-low -> seals front nose/splitter cavity
    nTheta: 80,
    nW: 28,
    roof: wheelCover,
    thickness: 0.0012,
  });

  // 2. Rear Spun Carbon Wheelhouse Liner (mirrors automatically across w = 0)
  //    Follows rearArchPoint(theta) forward-upper flare (+14 mm around 135 deg) + 4 mm clearance,
  //    seals sidepod trailing edge & upper haunch while keeping rear suspension bay & lower exit open!
  emitWheelhouseLiner(bodyMesh, {
    sCenter: PKG.archR.s,
    hCenter: PKG.archR.h,
    tyre: PKG.tyreR, bump: bumpR, droop,
    rBaseFn: (theta) => PKG.archR.r + 0.014 * Math.exp(-Math.pow((theta - 2.35) / 0.55, 2)) + 0.004,
    wIn: 0.615,
    wOut: 0.972,
    wTaperStart: 0.73,
    taperDrop: 0.018,
    innerRollDrop: 0.018,
    thetaStart: 0.95,             // the tail is open: 006 and 009 see the tyre up to the edge of the deck
    thetaEnd: 3.76,               // ~215 deg forward-low -> seals sidepod trailing edge
    nTheta: 72,
    nW: 49,
    roof: wheelCover,
    returnDepth: .016,
    thickness: 0.0018,
    bulkheadTheta0: 2.55,         // forward of rear suspension bay only (~146..215 deg)
    bulkheadWIn: 0.555,
  });

  // 3. Front 6-Piston Monoblock Brake Calipers (aft-low ~4-5 o'clock: -82 deg to -14 deg) & Uprights
  const wDiscF = PKG.halfTrackF - PKG.brakeF.wOffset;
  const fCalT0 = -1.43; // -82 deg (low-aft)
  const fCalT1 = -0.24; // -14 deg (mid-aft)
  emitMonoblockCaliper(bodyMesh, {
    sHub: PKG.sFront,
    hHub: PKG.tyreF.radius,
    wDisc: wDiscF,
    rOut: PKG.brakeF.outerR,
    rIn: PKG.brakeF.innerR,
    halfThick: PKG.brakeF.thick * 0.5,
    thetaStart: fCalT0,
    thetaEnd: fCalT1,
    partRight: PKG.PART.UPRIGHT_FR,
    partLeft: PKG.PART.UPRIGHT_FL,
  });
  emitWheelUpright(bodyMesh, {
    sHub: PKG.sFront,
    hHub: PKG.tyreF.radius,
    wDisc: wDiscF,
    halfThick: PKG.brakeF.thick * 0.5,
    rDiscOut: PKG.brakeF.outerR,
    susp: SUSP_PTS.front,
    isRear: false,
    calTheta0: fCalT0,
    calTheta1: fCalT1,
    partRight: PKG.PART.UPRIGHT_FR,
    partLeft: PKG.PART.UPRIGHT_FL,
  });

  // 4. Rear 6-Piston Monoblock Brake Calipers (inboard forward-low ~7-8 o'clock: 192 deg to 260 deg) & Uprights
  const wDiscR = PKG.halfTrackR - PKG.brakeR.wOffset;
  const rCalT0 = 3.35;  // 192 deg (mid-forward)
  const rCalT1 = 4.54;  // 260 deg (low-forward)
  emitMonoblockCaliper(bodyMesh, {
    sHub: PKG.sRear,
    hHub: PKG.tyreR.radius,
    wDisc: wDiscR,
    rOut: PKG.brakeR.outerR,
    rIn: PKG.brakeR.innerR,
    halfThick: PKG.brakeR.thick * 0.5,
    thetaStart: rCalT0,
    thetaEnd: rCalT1,
    partRight: PKG.PART.UPRIGHT_RR,
    partLeft: PKG.PART.UPRIGHT_RL,
  });
  emitWheelUpright(bodyMesh, {
    sHub: PKG.sRear,
    hHub: PKG.tyreR.radius,
    wDisc: wDiscR,
    halfThick: PKG.brakeR.thick * 0.5,
    rDiscOut: PKG.brakeR.outerR,
    susp: SUSP_PTS.rear,
    isRear: true,
    calTheta0: rCalT0,
    calTheta1: rCalT1,
    partRight: PKG.PART.UPRIGHT_RR,
    partLeft: PKG.PART.UPRIGHT_RL,
  });

  bodyMesh.curPart = prevPart;
}

export { buildFrontWheel, buildRearWheel, addWheelhouseAndBrakes };
