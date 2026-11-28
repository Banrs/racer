// Procedural carbon-fibre double-wishbone pushrod suspension, aero wishbone webs, driveshafts & rockers.
// Authors right side (w > 0) and left side (w < 0) separately so each corner gets its own Alpenglow rig part ID!
import { ZONE } from '../../carslot.js';
import { vAdd, vSub, vScale, vLerp, vNorm, vCross, linspace, emitSweep, emitRevolve, emitSurface, analyticSurface } from './cad.js';
import { PKG, SUSP_PTS } from './package.js';

// Emit an aerodynamic teardrop/elliptic carbon link between p0 and p1 on side (+1 right, -1 left)
function addAeroLink(mesh, p0, p1, chord, thick, side, part, zone = ZONE.CARBON, nSpine = 12, nSect = 18) {
  const a = [p0[0], p0[1] * side, p0[2]];
  const b = [p1[0], p1[1] * side, p1[2]];
  const spine = linspace(0, 1, nSpine).map((t) => vLerp(a, b, t));
  // Subtle bulge near outboard/inboard rod ends
  emitSweep(mesh, spine, (t, phi) => {
    const endFlare = 1 + 0.14 * Math.exp(-Math.pow(t / 0.15, 2)) + 0.18 * Math.exp(-Math.pow((1 - t) / 0.18, 2));
    // Airfoil-like flattened ellipse: wider along horizontal airflow (B), thinner vertically (N)
    const c = Math.cos(phi), s = Math.sin(phi);
    // Slight teardrop taper toward trailing edge
    const teFactor = 1 - 0.18 * Math.max(0, s);
    return [0.5 * thick * endFlare * c * teFactor, 0.5 * chord * endFlare * s];
  }, { nSect, zone, ao: 0.72, part, mirror: false, refUp: [0, 0, 1] });
}

// Sculpted carbon Y-gusset web where the fore & aft legs of a wishbone converge outboard (visible in Top Gear 012 & 013!)
function addWishboneWeb(mesh, pForeIn, pAftIn, pOut, thick, side, part) {
  const f = [pForeIn[0], pForeIn[1] * side, pForeIn[2]];
  const a = [pAftIn[0], pAftIn[1] * side, pAftIn[2]];
  const o = [pOut[0], pOut[1] * side, pOut[2]];
  // Span from t = 0.62 (bridge between legs) to t = 0.96 (outboard apex)
  const surf = analyticSurface((u, v) => {
    const t = 0.58 + 0.38 * u;
    const pF = vLerp(f, o, t);
    const pA = vLerp(a, o, t);
    // Smooth arch across the web
    const mid = vLerp(pF, pA, v);
    const bulge = Math.sin(Math.PI * v) * (1 - u) * 0.012;
    return [mid[0], mid[1], mid[2] + bulge];
  });
  const us = linspace(0, 1, 8), vs = linspace(0, 1, 10);
  // Top and bottom skins of the carbon gusset web
  const topSurf = analyticSurface((u, v) => {
    const fr = surf.frame(u, v);
    const sgn = fr.n[2] >= 0 ? 1 : -1;
    const taper = 0.5 * thick * (0.4 + 0.6 * Math.sin(Math.PI * v));
    return vAdd(fr.p, vScale(fr.n, sgn * taper));
  });
  const botSurf = analyticSurface((u, v) => {
    const fr = surf.frame(u, v);
    const sgn = fr.n[2] >= 0 ? -1 : 1;
    const taper = 0.5 * thick * (0.4 + 0.6 * Math.sin(Math.PI * v));
    return vAdd(fr.p, vScale(fr.n, sgn * taper));
  });
  const flipTop = topSurf.frame(0.5, 0.5).n[2] < 0;
  const flipBot = botSurf.frame(0.5, 0.5).n[2] > 0;
  emitSurface(mesh, topSurf, us, vs, { zone: ZONE.CARBON, ao: 0.78, part, mirror: false, flip: flipTop });
  emitSurface(mesh, botSurf, us, vs, { zone: ZONE.CARBON, ao: 0.58, part, mirror: false, flip: flipBot });
}

// Cylindrical machined metal rod/damper/clevis between p0 and p1
function addCylinderLink(mesh, p0, p1, radius, side, part, zone = ZONE.METAL, nSect = 14) {
  const a = [p0[0], p0[1] * side, p0[2]];
  const b = [p1[0], p1[1] * side, p1[2]];
  const spine = linspace(0, 1, 6).map((t) => vLerp(a, b, t));
  emitSweep(mesh, spine, (_, phi) => [radius * Math.cos(phi), radius * Math.sin(phi)], {
    nSect, zone, ao: 0.80, part, mirror: false,
  });
}

// Inboard rocker bellcrank & damper canister tucked inside the suspension bay bulkhead
function addInboardRocker(mesh, center, side, part) {
  const c = [center[0], center[1] * side, center[2]];
  // Rocker pivot boss (vertical axis 'h')
  emitRevolve(mesh, c, 'h', [
    { r: 0.001, a: -0.022, sharp: true },
    { r: 0.026, a: -0.022, sharp: true },
    { r: 0.026, a: 0.022, sharp: true },
    { r: 0.001, a: 0.022, sharp: true },
  ], 18, { zone: ZONE.METAL, ao: 0.70, part, mirror: false });
  // Compact hydraulic damper cylinder angled inboard
  const d0 = [center[0] - 0.02, center[1] + 0.01, center[2] - 0.01];
  const d1 = [center[0] - 0.14, center[1] - 0.04, center[2] + 0.02];
  addCylinderLink(mesh, d0, d1, 0.022, side, part, ZONE.METAL, 16);
  // Machined collar ring
  const dMid0 = vLerp(d0, d1, 0.35), dMid1 = vLerp(d0, d1, 0.55);
  addCylinderLink(mesh, dMid0, dMid1, 0.026, side, part, ZONE.ALLOY, 16);
}

// Build complete front & rear visible suspension (with exact Alpenglow per-corner part tagging)
function addSuspension(mesh) {
  const P = PKG.PART;
  for (const side of [1, -1]) {
    // ---- FRONT SUSPENSION ----
    const pf = SUSP_PTS.front;
    const partF = side > 0 ? P.SUSP_FR : P.SUSP_FL;
    // Upper wishbone (two sleek carbon aero legs + sculpted outboard Y-web)
    addAeroLink(mesh, pf.upperForeIn, pf.upperOut, 0.056, 0.018, side, partF);
    addAeroLink(mesh, pf.upperAftIn,  pf.upperOut, 0.056, 0.018, side, partF);
    addWishboneWeb(mesh, pf.upperForeIn, pf.upperAftIn, pf.upperOut, 0.018, side, partF);
    // Lower wishbone (heavier aero section)
    addAeroLink(mesh, pf.lowerForeIn, pf.lowerOut, 0.064, 0.021, side, partF);
    addAeroLink(mesh, pf.lowerAftIn,  pf.lowerOut, 0.060, 0.020, side, partF);
    addWishboneWeb(mesh, pf.lowerForeIn, pf.lowerAftIn, pf.lowerOut, 0.020, side, partF);
    // Diagonal pushrod & steering track rod
    addAeroLink(mesh, pf.pushIn, pf.pushOut, 0.028, 0.014, side, partF, ZONE.CARBON, 10, 14);
    addAeroLink(mesh, pf.trackRodIn, pf.trackRodOut, 0.032, 0.014, side, partF, ZONE.CARBON, 10, 14);
    // Titanium outboard ball-joint clevises (small bright mechanical accents visible in bay)
    addCylinderLink(mesh, vLerp(pf.upperForeIn, pf.upperOut, 0.92), pf.upperOut, 0.013, side, partF, ZONE.METAL, 12);
    addCylinderLink(mesh, vLerp(pf.lowerForeIn, pf.lowerOut, 0.92), pf.lowerOut, 0.014, side, partF, ZONE.METAL, 12);
    // Inboard rocker & active damper
    addInboardRocker(mesh, [pf.pushIn[0], pf.pushIn[1] - 0.01, pf.pushIn[2]], side, P.BODY);

    // ---- REAR SUSPENSION ----
    const pr = SUSP_PTS.rear;
    const partR = side > 0 ? P.SUSP_RR : P.SUSP_RL;
    // Upper wishbone + sculpted carbon Y-web (very prominent in Top Gear 013 & 008!)
    addAeroLink(mesh, pr.upperForeIn, pr.upperOut, 0.062, 0.020, side, partR);
    addAeroLink(mesh, pr.upperAftIn,  pr.upperOut, 0.062, 0.020, side, partR);
    addWishboneWeb(mesh, pr.upperForeIn, pr.upperAftIn, pr.upperOut, 0.020, side, partR);
    // Lower wishbone + aero shroud
    addAeroLink(mesh, pr.lowerForeIn, pr.lowerOut, 0.068, 0.022, side, partR);
    addAeroLink(mesh, pr.lowerAftIn,  pr.lowerOut, 0.066, 0.021, side, partR);
    addWishboneWeb(mesh, pr.lowerForeIn, pr.lowerAftIn, pr.lowerOut, 0.021, side, partR);
    // Pushrod & rear toe link
    addAeroLink(mesh, pr.pushIn, pr.pushOut, 0.030, 0.015, side, partR, ZONE.CARBON, 10, 14);
    addAeroLink(mesh, pr.toeLinkIn, pr.toeLinkOut, 0.034, 0.015, side, partR, ZONE.CARBON, 10, 14);
    // Carbon rear driveshaft & CV boots (visible inside rear bay & direct rear view 009!)
    const dsIn = [PKG.sRear, 0.21, 0.360], dsOut = [PKG.sRear, 0.74, 0.362];
    addCylinderLink(mesh, dsIn, dsOut, 0.020, side, partR, ZONE.CARBON, 16);
    addCylinderLink(mesh, dsIn, vLerp(dsIn, dsOut, 0.14), 0.034, side, partR, ZONE.TRIM, 16);
    addCylinderLink(mesh, vLerp(dsIn, dsOut, 0.86), dsOut, 0.034, side, partR, ZONE.TRIM, 16);
    // Rear inboard rocker & active damper
    addInboardRocker(mesh, [pr.pushIn[0], pr.pushIn[1] - 0.01, pr.pushIn[2]], side, P.BODY);
  }
}

export { addSuspension };
