// Procedural hero wheels, Michelin competition slicks, ventilated carbon-carbon brakes,
// 6-piston monoblock calipers, wheel uprights, and spun carbon wheelhouse liners for Red Bull RB17.
// Authoring Car Frame: [s, w, h] in metres (s = aft, w = right, h = up) -> MODEL [x = w, y = h, z = s].
import { ZONE } from '../../carslot.js';
import { makeCarParams } from '../../../sim/params.js';
import { TAU, clamp, lerp, sstep, sstep5, vAdd, vSub, vScale, vDot, vCross, vLen, vNorm, vLerp, analyticSurface, emitThickSurface, linspace, CarMesh } from './cad.js';
import { PKG, SUSP_PTS, frontArchRadius } from './package.js';
import { forebodyDeckHeight, frontLinerInnerWidth } from './forebody.js';
import { rearLinerCeiling, rearLinerInnerWidth } from './sidepod.js';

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
function buildTyreProfile(spec) {
  const R = spec.radius;
  const tw = spec.treadHalfW;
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
  const rShoulderStart = R - 0.029;
  const nLower = 5;
  for (let i = 1; i <= nLower; i++) {
    const u = i / nLower; // 0 -> 1 from rSide0 to rPeak
    const r = lerp(rSide0, rPeak, u);
    const bulge = Math.sin(u * Math.PI * 0.5);
    const a = lerp(rimHW + 0.0050, sw, Math.pow(bulge, 0.82));
    half.push({ a: i === nLower ? sw : a, r, ao: lerp(0.88, 1.0, u) });
  }

  // 4. Upper sidewall curving smoothly from peak bulge (a = sw) into tread shoulder
  const nUpper = 5;
  for (let i = 1; i <= nUpper; i++) {
    const u = i / nUpper;
    const r = lerp(rPeak, rShoulderStart, u);
    const drop = 1 - Math.cos(u * Math.PI * 0.5);
    const a = lerp(sw, tw + 0.006, Math.pow(drop, 1.35));
    half.push({ a, r, ao: lerp(1.0, 0.98, u) });
  }

  // 5. Crisp radiused motorsport slick tread shoulder (rShoulderStart -> tread crown edge)
  const aCrownEdge = tw * 0.86;
  const rCrownEdge = R - 0.0018;
  const nSh = 5;
  for (let i = 1; i <= nSh; i++) {
    const u = i / nSh;
    const ang = u * Math.PI * 0.5;
    // Quarter-superellipse shoulder (crisp yet smoothly rounded motorsport slick edge)
    const ca = Math.cos(ang), sa = Math.sin(ang);
    const a = aCrownEdge + (tw + 0.006 - aCrownEdge) * Math.pow(ca, 0.88);
    const r = rShoulderStart + (rCrownEdge - rShoulderStart) * Math.pow(sa, 0.78);
    half.push({ a, r, ao: lerp(0.98, 0.95, u) });
  }

  // 6. Flat-crowned competition slick tread contact belt (gentle 1.8 mm crown camber -> exact r = R at a = 0)
  const nCrown = 4;
  for (let i = 1; i < nCrown; i++) {
    const u = i / nCrown;
    const a = lerp(aCrownEdge, 0, u);
    const frac = a / aCrownEdge;
    const r = R - 0.0018 * frac * frac;
    half.push({ a, r, ao: 0.94 });
  }

  // Combine outer half + center crown point + mirrored inner half (slightly darker inboard AO)
  const prof = [];
  for (let i = 0; i < half.length; i++) {
    prof.push({ r: half[i].r, a: half[i].a, zone: ZONE.TYRE, ao: half[i].ao });
  }
  prof.push({ r: R, a: 0, zone: ZONE.TYRE, ao: 0.94 });
  for (let i = half.length - 1; i >= 0; i--) {
    prof.push({ r: half[i].r, a: -half[i].a, zone: ZONE.TYRE, ao: half[i].ao * 0.86 });
  }
  return prof;
}

// Build stepped laminated carbon rim barrel & chamfered flanges.
// Walks CCW in (a, r) so outer flange faces +a, stepped outer lip & deep inner barrel bore face INWARD (-r)
// toward the wheel cavity/spokes/calipers, and inner flange faces -a (100% solid & outward-facing from all angles!).
function buildRimBarrelProfile(spec, isRear) {
  const rFl = spec.rimFlangeR;
  const rBead = spec.rimBeadR;
  const rimHW = spec.rimHalfW;
  const aSpokeRim = isRear ? 0.148 : 0.136;
  const rBore = 0.214; // 11+ mm radial clearance outside 0.203 m front / 0.191 m rear brake caliper!

  return [
    // Tucked inside inner tyre bead -> inner carbon flange (-a face)
    { r: rBead, a: -rimHW + 0.011, zone: ZONE.CARBON, ao: 0.35, sharp: true },
    { r: rFl, a: -rimHW + 0.004, zone: ZONE.CARBON, ao: 0.48 },
    { r: rFl, a: -rimHW, zone: ZONE.CARBON, ao: 0.55, sharp: true },
    { r: rFl - 0.006, a: -rimHW, zone: ZONE.CARBON, ao: 0.58, sharp: true },
    // Inner barrel bore walking from -a toward +a (da > 0 -> nr = -1, facing INWARD into wheel cavity!)
    { r: 0.226, a: -rimHW + 0.010, zone: ZONE.CARBON, ao: 0.52, sharp: true },
    { r: 0.221, a: -rimHW + 0.030, zone: ZONE.CARBON, ao: 0.44 },
    { r: rBore, a: -0.095, zone: ZONE.CARBON, ao: 0.38 },
    { r: rBore, a: -0.005, zone: ZONE.CARBON, ao: 0.40 },
    { r: 0.211, a: 0.042, zone: ZONE.CARBON, ao: 0.46 },
    { r: 0.215, a: aSpokeRim - 0.036, zone: ZONE.CARBON, ao: 0.56 },
    // Deep recessed outer barrel well & continuous spoke-seat ring (ZONE.ALLOY seamlessly blends with spokes!)
    { r: 0.221, a: aSpokeRim - 0.018, zone: ZONE.CARBON, ao: 0.68, sharp: true },
    { r: 0.224, a: aSpokeRim - 0.004, zone: ZONE.ALLOY, ao: 0.80 },
    { r: 0.229, a: aSpokeRim + 0.003, zone: ZONE.ALLOY, ao: 0.88 },
    { r: 0.234, a: aSpokeRim + 0.008, zone: ZONE.ALLOY, ao: 0.90, sharp: true },
    // Stepped outer rim lip climbing out to crisp chamfered carbon flange (matches bright rim ring in wheel_front.png)
    { r: rFl - 0.013, a: rimHW - 0.009, zone: ZONE.ALLOY, ao: 0.84 },
    { r: rFl - 0.008, a: rimHW - 0.0025, zone: ZONE.ALLOY, ao: 0.90 },
    { r: rFl - 0.005, a: rimHW + 0.0005, zone: ZONE.ALLOY, ao: 0.94, sharp: true },
    { r: rFl, a: rimHW + 0.0005, zone: ZONE.CARBON, ao: 0.92, sharp: true },
    { r: rFl, a: rimHW - 0.002, zone: ZONE.CARBON, ao: 0.85, sharp: true },
    { r: rFl - 0.002, a: rimHW - 0.006, zone: ZONE.CARBON, ao: 0.72 },
    { r: rBead, a: rimHW - 0.011, zone: ZONE.CARBON, ao: 0.45 },
  ];
}

// Concave axial dish centerline for the 10-spoke spider front face (deep dish, even deeper on rear).
function spokeFrontA(r, isRear) {
  const u = clamp((r - 0.082) / (0.230 - 0.082), 0, 1);
  const aHub = isRear ? 0.078 : 0.086;
  const aRim = isRear ? 0.149 : 0.137;
  return lerp(aHub, aRim, Math.pow(u, 0.76));
}

// Build all 10 muscular sculpted radial tapered concave laminated-carbon spokes with broad organic U-fillets.
// Spokes sit at phi_k = -PI/2 + (k + 0.5) * TAU/10 so 6 o'clock (-PI/2) is centered cleanly in a window for the valve stem!
function emitTenSpokes(mesh, isRear) {
  const nSpokes = 10;
  const nR = 16;      // radial stations (15 spans, cosine-clustered near root & rim fillets)
  const nProf = 16;   // smooth closed cross-section points around each spoke
  const rStart = 0.082;
  const rEnd = 0.232; // blends seamlessly into the continuous ZONE.ALLOY outer spoke-seat deck (r = 0.224..0.234)

  // Cosine-clustered radial parameter t in [0, 1] for silky-smooth hub & outer-rim U-fillets
  const ts = new Float64Array(nR);
  for (let i = 0; i < nR; i++) {
    const u = i / (nR - 1);
    ts[i] = 0.5 * (1 - Math.cos(u * Math.PI));
  }

  // Normalized closed cross-section template in (y_norm in [-1, 1], z_norm in [-1, 1]):
  // Sculpted motorsport laminated-carbon blade: gently crowned front face (+z), crisp rounded shoulder bevels,
  // deep slightly flared side cheeks, smoothly arched back face (-z).
  const sectY = new Float64Array(nProf);
  const sectZ = new Float64Array(nProf);
  const sectAo = new Float64Array(nProf);
  for (let k = 0; k < nProf; k++) {
    const th = (k / nProf) * TAU; // 0 = +y cheek, PI/2 = +a front crown, PI = -y cheek, 3PI/2 = -a back
    const ct = Math.cos(th), st = Math.sin(th);
    const sgnC = ct < 0 ? -1 : 1, sgnS = st < 0 ? -1 : 1;
    const p = 2.8;
    let yn = sgnC * Math.pow(Math.abs(ct), 2 / p);
    let zn = sgnS * Math.pow(Math.abs(st), 2 / p);
    // Slightly narrower proud front face (0.76) rolling smoothly down into wider deep side cheeks (1.04)
    const cheekScale = st > 0 ? lerp(1.04, 0.76, st * st) : lerp(1.04, 0.86, st * st);
    yn *= cheekScale;
    // Gentle convex crown across the front face (+z)
    if (st > 0) zn = zn * 0.93 + 0.07 * st * st;
    sectY[k] = yn;
    sectZ[k] = zn;
    sectAo[k] = st >= 0 ? lerp(0.74, 0.98, Math.pow(st, 0.62)) : lerp(0.74, 0.44, -st);
  }

  for (let sp = 0; sp < nSpokes; sp++) {
    const phi = -Math.PI * 0.5 + (sp + 0.5) * (TAU / nSpokes);

    const grid = new Array(nR);
    const aoGrid = new Array(nR);
    for (let i = 0; i < nR; i++) {
      const t = ts[i];
      const r = lerp(rStart, rEnd, t);
      const aFront = spokeFrontA(r, isRear);
      // Bold structural axial depth tapering gracefully from hub root into rim seat
      const depth = lerp(isRear ? 0.036 : 0.033, 0.025, sstep(0.05, 0.92, t));
      // Tuck outer rim tip softly into outer barrel deck for seamless monolithic blend
      const rimTuck = 0.004 * Math.pow(Math.max(0, (t - 0.82) / 0.18), 2);
      const aMid = aFront - rimTuck - depth * 0.5;
      const ha = depth * 0.5;

      // Muscular RB17 carbon spoke width profile (calibrated directly against wheel_front.png & wheel_rear.png):
      // Substantial blade tapering smoothly from ~33 mm near hub to ~27 mm before outer rim, with broad organic U-fillets!
      const hwBase = lerp(0.0168, 0.0136, sstep(0.06, 0.84, t));
      const hubFlare = 0.0155 * Math.pow(Math.max(0, 1 - t / 0.34), 2.15);
      const rimFlare = 0.0265 * Math.pow(Math.max(0, (t - 0.66) / 0.34), 2.05);
      const maxPitchHW = r * Math.sin(Math.PI / nSpokes) * 0.996;
      const hw = Math.min(hwBase + hubFlare + rimFlare, maxPitchHW);

      const rootBlend = sstep(0.0, 0.18, t) * sstep(1.0, 0.84, t);
      const radAo = lerp(0.84, 1.0, rootBlend);

      const ring = new Array(nProf);
      const ringAo = new Array(nProf);
      for (let k = 0; k < nProf; k++) {
        const yOff = sectY[k] * hw;
        const aOff = sectZ[k] * ha;
        const dPhi = yOff / r;
        const pAng = phi + dPhi;
        ring[k] = [r * Math.cos(pAng), aMid + aOff, r * Math.sin(pAng)];
        ringAo[k] = clamp(sectAo[k] * radAo, 0.36, 1.0);
      }
      grid[i] = ring;
      aoGrid[i] = ringAo;
    }

    const base = mesh.vertexCount;
    for (let i = 0; i < nR; i++) {
      const i0 = Math.max(0, i - 1), i1 = Math.min(nR - 1, i + 1);
      for (let k = 0; k < nProf; k++) {
        const kPrev = (k - 1 + nProf) % nProf, kNext = (k + 1) % nProf;
        const tRad = vSub(grid[i1][k], grid[i0][k]);
        const tProf = vSub(grid[i][kNext], grid[i][kPrev]);
        const nrm = vNorm(vCross(tRad, tProf));
        mesh.v(grid[i][k], nrm, ZONE.ALLOY, aoGrid[i][k], ts[i], k / nProf, mesh.curPart);
      }
    }
    for (let i = 0; i < nR - 1; i++) {
      for (let k = 0; k < nProf; k++) {
        const k2 = (k + 1) % nProf;
        mesh.quad(base + i * nProf + k, base + (i + 1) * nProf + k, base + (i + 1) * nProf + k2, base + i * nProf + k2);
      }
    }
  }
}

// Build hero centre-lock hub assembly (matched closely to wheel_front.png & wheel_rear.png):
//  - Stepped spoke-root hub bowl collar (r = 0.068..0.098)
//  - Recessed scalloped drive-pin collar with 16 TRUE 3D circular machined pockets (r = 0.047..0.069)
//  - Central stepped anodized locking nut & machined highlight ring (r = 0.000..0.047)
//  - Inboard hub spindle sleeve bridging back to the brake bell
function emitCentreLockHub(mesh, isRear, aDiscCenter) {
  const aHub = spokeFrontA(0.082, isRear);
  const aDeck = aHub - 0.012; // deep recessed floor of the 16-pocket drive collar

  // 1. Continuous sculpted spoke-root hub bowl collar blending seamlessly into spoke roots (r = 0.068..0.098)
  //    Walks CCW in (a, r): inner recessed trough wall (da > 0 -> nr = -1, facing INWARD into center cup!),
  //    outer hub face rising (dr > 0 -> na = +1, OUTBOARD), outer rear step (da < 0 -> nr = +1), back face (dr < 0 -> na = -1).
  const collarProf = [
    { r: 0.0685, a: aDeck, zone: ZONE.METAL, ao: 0.56, sharp: true },
    { r: 0.0705, a: aHub - 0.002, zone: ZONE.METAL, ao: 0.76, sharp: true },
    { r: 0.0745, a: aHub + 0.002, zone: ZONE.ALLOY, ao: 0.94 },
    { r: 0.0840, a: aHub + 0.003, zone: ZONE.ALLOY, ao: 0.96 },
    { r: 0.0960, a: spokeFrontA(0.096, isRear) - 0.001, zone: ZONE.ALLOY, ao: 0.88, sharp: true },
    { r: 0.0950, a: spokeFrontA(0.096, isRear) - 0.030, zone: ZONE.ALLOY, ao: 0.44, sharp: true },
    { r: 0.0720, a: aHub - 0.034, zone: ZONE.METAL, ao: 0.34 },
  ];
  revolveW(mesh, [0, 0, 0], collarProf, 64, { closedProfile: false });

  // 2. 16 TRUE 3D Circular Lightening / Drive-Pin Pockets on the recessed collar (r in [0.0465, 0.069])
  const nPockets = 16;
  const rIn = 0.0465;
  const rOut = 0.0690;
  const rCtr = 0.5 * (rIn + rOut); // 0.05775 m
  const rHole = 0.0044;
  const rCham = 0.0053;
  const pocketDepth = 0.0075;
  const M = 10;
  const dHalf = Math.PI / nPockets;

  const outerRectPolar = (alpha) => {
    const ct = Math.cos(alpha), st = Math.sin(alpha);
    const halfR = 0.5 * (rOut - rIn);
    const halfT = rCtr * dHalf;
    const tx = Math.abs(ct) > 1e-6 ? halfT / Math.abs(ct) : 1e9;
    const ty = Math.abs(st) > 1e-6 ? halfR / Math.abs(st) : 1e9;
    const tHit = Math.min(tx, ty);
    const r = clamp(rCtr + st * tHit, rIn, rOut);
    const dPhi = clamp((ct * tHit) / rCtr, -dHalf, dHalf);
    return [r, dPhi];
  };

  for (let k = 0; k < nPockets; k++) {
    const phiC = (k + 0.5) * (TAU / nPockets);
    const cC = Math.cos(phiC), sC = Math.sin(phiC);
    const Rvec = [cC, 0, sC];
    const Tvec = [-sC, 0, cC];
    const pCenter = [rCtr * cC, aDeck, rCtr * sC];

    const outV = new Int32Array(M);
    const chamOuterV = new Int32Array(M);
    const chamTopV = new Int32Array(M);
    const chamBotV = new Int32Array(M);
    const wallTopV = new Int32Array(M);
    const wallBotV = new Int32Array(M);
    const floorRimV = new Int32Array(M);

    const floorCtrV = mesh.v(
      [pCenter[0], aDeck - pocketDepth, pCenter[2]],
      [0, 1, 0], ZONE.CARBON, 0.16, 0.5, 0.5, mesh.curPart,
    );

    for (let j = 0; j < M; j++) {
      const alpha = (j / M) * TAU;
      const ca = Math.cos(alpha), sa = Math.sin(alpha);

      const [ro, dpo] = outerRectPolar(alpha);
      const poAng = phiC + dpo;
      const pOut = [ro * Math.cos(poAng), aDeck, ro * Math.sin(poAng)];
      outV[j] = mesh.v(pOut, [0, 1, 0], ZONE.METAL, 0.72, 0, 0, mesh.curPart);

      const radDir = [Tvec[0] * ca + Rvec[0] * sa, 0, Tvec[2] * ca + Rvec[2] * sa];
      const pChamOut = [pCenter[0] + radDir[0] * rCham, aDeck, pCenter[2] + radDir[2] * rCham];
      const pChamIn = [pCenter[0] + radDir[0] * rHole, aDeck - 0.0010, pCenter[2] + radDir[2] * rHole];
      const pHoleBot = [pCenter[0] + radDir[0] * rHole, aDeck - pocketDepth, pCenter[2] + radDir[2] * rHole];

      chamOuterV[j] = mesh.v(pChamOut, [0, 1, 0], ZONE.METAL, 0.78, 0, 0, mesh.curPart);

      const nCham = vNorm([-radDir[0] * 0.707, 0.707, -radDir[2] * 0.707]);
      chamTopV[j] = mesh.v(pChamOut, nCham, ZONE.ALLOY, 0.94, 0, 0, mesh.curPart);
      chamBotV[j] = mesh.v(pChamIn, nCham, ZONE.ALLOY, 0.76, 0, 0, mesh.curPart);

      const nWall = [-radDir[0], 0, -radDir[2]];
      wallTopV[j] = mesh.v(pChamIn, nWall, ZONE.METAL, 0.58, 0, 0, mesh.curPart);
      wallBotV[j] = mesh.v(pHoleBot, nWall, ZONE.METAL, 0.24, 0, 0, mesh.curPart);

      floorRimV[j] = mesh.v(pHoleBot, [0, 1, 0], ZONE.CARBON, 0.18, 0, 0, mesh.curPart);
    }

    for (let j = 0; j < M; j++) {
      const j2 = (j + 1) % M;
      mesh.quad(chamOuterV[j], outV[j], outV[j2], chamOuterV[j2]);
      mesh.quad(chamBotV[j], chamTopV[j], chamTopV[j2], chamBotV[j2]);
      mesh.quad(wallBotV[j], wallTopV[j], wallTopV[j2], wallBotV[j2]);
      mesh.tri(floorCtrV, floorRimV[j], floorRimV[j2]);
    }
  }

  // 3. Central stepped centre-lock nut & machined retaining collar (r = 0.006 -> 0.047)
  //    Walks from inner center (r = 0.006) OUTWARD to r = 0.047 (dr > 0 -> na = +1 OUTBOARD,
  //    then da < 0 dropping into pocket deck -> nr = +1 RADIAL OUTWARD!).
  const nutProf = [
    { r: 0.0060, a: aHub - 0.0002, zone: ZONE.METAL, ao: 0.92 },
    { r: 0.0220, a: aHub - 0.0010, zone: ZONE.METAL, ao: 0.90 },
    { r: 0.0345, a: aHub - 0.0025, zone: ZONE.METAL, ao: 0.86, sharp: true },
    { r: 0.0365, a: aHub - 0.0055, zone: ZONE.METAL, ao: 0.62, sharp: true },
    { r: 0.0395, a: aHub - 0.0055, zone: ZONE.METAL, ao: 0.64, sharp: true },
    { r: 0.0415, a: aHub - 0.0010, zone: ZONE.ALLOY, ao: 0.94, sharp: true },
    { r: 0.0450, a: aHub - 0.0010, zone: ZONE.ALLOY, ao: 0.92, sharp: true },
    { r: 0.0468, a: aHub - 0.0038, zone: ZONE.METAL, ao: 0.78, sharp: true },
    { r: 0.0472, a: aDeck, zone: ZONE.METAL, ao: 0.56 },
  ];
  revolveW(mesh, [0, 0, 0], nutProf, 56, { closedProfile: false });
  revolveCapW(mesh, [0, 0, 0], aHub, 0.0060, aHub - 0.0002, 56, 1, ZONE.METAL, 0.92, 0.92);

  // 4. Inboard hub spindle sleeve closing cleanly behind the hub into the brake bell
  const spindleProf = [
    { r: 0.072, a: aHub - 0.034, zone: ZONE.METAL, ao: 0.36, sharp: true },
    { r: 0.066, a: aDiscCenter + 0.030, zone: ZONE.METAL, ao: 0.38 },
    { r: 0.056, a: aDiscCenter - 0.024, zone: ZONE.METAL, ao: 0.34, sharp: true },
    { r: 0.010, a: aDiscCenter - 0.024, zone: ZONE.METAL, ao: 0.30 },
  ];
  revolveW(mesh, [0, 0, 0], spindleProf, 36, { closedProfile: false });
  revolveCapW(mesh, [0, 0, 0], aDiscCenter - 0.024, 0.010, aDiscCenter - 0.024, 36, -1, ZONE.METAL, 0.30, 0.30);
}

// Machined valve stem at 6 o'clock (phi = -PI/2) sitting cleanly on the outer barrel well.
function emitValveStem(mesh, isRear) {
  const aStem = (isRear ? 0.148 : 0.136) - 0.010;
  // Points radially inward (+h) from the bottom barrel well at h = -0.221 up to h = -0.197
  const spine = [
    [0, aStem, -0.222],
    [0, aStem, -0.217],
    [0, aStem, -0.215],
    [0, aStem, -0.205],
    [0, aStem, -0.204],
    [0, aStem, -0.197],
  ];
  const radii = [0.0056, 0.0052, 0.0034, 0.0032, 0.0040, 0.0036];
  // Base sleeve (ZONE.METAL)
  emitSolidSweep(mesh, spine.slice(0, 4), (t, th) => {
    const idx = clamp(t * 3, 0, 3);
    const i0 = Math.floor(idx), i1 = Math.min(3, i0 + 1);
    const r = lerp(radii[i0], radii[i1], idx - i0);
    return [r * Math.cos(th), r * Math.sin(th)];
  }, { nSect: 10, zone: ZONE.METAL, ao: 0.78, capStart: false, capEnd: false, refUp: [1, 0, 0] });
  // Machined metallic cap tip (ZONE.ALLOY catches the crisp 6 o'clock glint seen in wheel_front.png!)
  emitSolidSweep(mesh, spine.slice(3), (t, th) => {
    const r = t < 0.2 ? lerp(0.0034, 0.0042, t / 0.2) : lerp(0.0042, 0.0034, (t - 0.2) / 0.8);
    return [r * Math.cos(th), r * Math.sin(th)];
  }, { nSect: 10, zone: ZONE.ALLOY, ao: 0.96, capStart: true, capEnd: true, refUp: [1, 0, 0] });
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
  revolveW(mesh, [0, 0, 0], discProf, 64, { closedProfile: true });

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
  revolveW(mesh, [0, 0, 0], bellProf, 48, { closedProfile: true });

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
  revolveW(mesh, [0, 0, 0], buildTyreProfile(spec), 96, { closedProfile: false });

  // 2. Stepped laminated carbon rim barrel & chamfered bead flanges
  revolveW(mesh, [0, 0, 0], buildRimBarrelProfile(spec, isRear), 96, { closedProfile: false });

  // 3. 10 sculpted concave tapered spokes with blended hub & rim fillets
  emitTenSpokes(mesh, isRear);

  // 4. Deep centre-lock hub & 16 true-3D circular pocket collar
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
    roof: forebodyDeckHeight,
    mouthWidth: frontLinerInnerWidth,
    thickness: 0.0012,
    bulkheadTheta0: 2.45,         // forward of suspension bay only (~140..205 deg)
    bulkheadWIn: 0.54,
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
    thetaStart: 0.34,             // ~19.5 deg aft-mid -> leaves lower-aft tyre & diffuser exit open!
    thetaEnd: 3.76,               // ~215 deg forward-low -> seals sidepod trailing edge
    nTheta: 72,
    nW: 49,
    roof: rearLinerCeiling,
    mouthWidth: rearLinerInnerWidth,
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
