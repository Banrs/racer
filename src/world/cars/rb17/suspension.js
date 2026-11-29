// Procedural carbon-fibre double-wishbone pushrod suspension, aero wishbone webs, driveshafts & rockers.
// Authors right side (w > 0) and left side (w < 0) separately so each corner gets its own Alpenglow rig part ID!
import { ZONE } from '../../carslot.js';
import { clamp, pchipPts, sstep5, sdfPolygon, lerp, vAdd, vSub, vScale, vLerp, vNorm, vCross, linspace, emitSweep, emitRevolve, emitSurface, analyticSurface } from './cad.js';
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

// Rolled gusset at the fork. The bowed inboard edge follows the two legs
// into their junction as seen through the opening in the overhead image.
function addWishboneWeb(mesh, pForeIn, pAftIn, pOut, thick, side, part) {
  const f = [pForeIn[0], pForeIn[1] * side, pForeIn[2]];
  const a = [pAftIn[0], pAftIn[1] * side, pAftIn[2]];
  const o = [pOut[0], pOut[1] * side, pOut[2]];
  const surf = analyticSurface((u, v) => {
    const start = 0.54 + 0.15 * Math.sin(Math.PI * Math.max(0, Math.min(1, v)));
    const t = start + (0.96 - start) * u;
    const pF = vLerp(f, o, t);
    const pA = vLerp(a, o, t);
    // Smooth arch across the web
    const mid = vLerp(pF, pA, v);
    const bulge = Math.sin(Math.PI * v) * (1 - u) * 0.002;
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
  // Form the exposed edge of the gusset at the actual local laminate gauge.
  for (const [along, uv] of [[us, t => [t, 0]], [vs, t => [1, t]],
    [us, t => [1 - t, 1]], [vs, t => [0, 1 - t]]]) {
    const edge = analyticSurface((t, k) => {
      const [u, v] = uv(t);
      return vLerp(botSurf.frame(u, v).p, topSurf.frame(u, v).p, k);
    });
    emitSurface(mesh, edge, along, [0, 1], { zone: ZONE.CARBON, ao: .68, part, mirror: false, flip: flipTop });
  }
}

// Sections of the rear upper fork. Its leading and trailing rails have
// different rake. 005 resolves their plan and 008 measures the heights;
// 013 shows the continuous rolled crotch and the separate link behind it.
// Rows give breadth, front and rear limits in station, and their heights.
const forkRows = [
  [.18,  1.090,1.655, .563,.549], [.25, 1.113,1.627, .569,.553],
  [.33,  1.177,1.604, .564,.548], [.40, 1.245,1.587, .557,.542],
  [.46,  1.304,1.575, .552,.538], [.52, 1.360,1.571, .545,.536],
  [.60,  1.422,1.569, .537,.535], [.65, 1.457,1.571, .532,.532],
  [.702, 1.515,1.577, .528,.530], [.724,1.540,1.573, .526,.528],
];
const forkRails = [1,2,3,4].map(c => pchipPts(forkRows.map(row => [row[0],row[c]])));
const forkForwardHem = pchipPts([[.18,1.197],[.25,1.231],[.323,1.286],[.36,1.331],
  [.404,1.371],[.437,1.408],[.456,1.432]]);
const forkRearHem = pchipPts([[.18,1.534],[.292,1.520],[.332,1.511],[.377,1.501],
  [.432,1.488],[.452,1.480]]);
const forkWidths = linspace(.18,.724,72);
const forkOutline = [
  ...forkWidths.map(w => [forkRails[0].eval(w),w]),
  ...forkWidths.slice().reverse().map(w => [forkRails[1].eval(w),w]),
  ...linspace(.18,.452,34).map(w => [forkRearHem.eval(w),w]),
  [1.476,.459],[1.470,.464],[1.463,.466],[1.451,.466],[1.442,.463],
  ...linspace(.456,.18,34).map(w => [forkForwardHem.eval(w),w]),
];

function addRearUpperFork(mesh, side, part) {
  const surface = lower => analyticSurface((s, w) => {
    const lo = forkRails[0].eval(w), hi = forkRails[1].eval(w);
    const h0 = forkRails[2].eval(w), h1 = forkRails[3].eval(w);
    const t = clamp((s - lo) / (hi - lo),0,1);
    const innerFront = forkForwardHem.eval(clamp(w,.18,.456));
    const innerRear = forkRearHem.eval(clamp(w,.18,.452));
    const f = clamp((s - lo) / Math.max(.040, innerFront - lo),0,1);
    const r = clamp((s - innerRear) / Math.max(.040, hi - innerRear),0,1);
    const front = h0 - .022 * f + .004 * Math.sin(Math.PI * f);
    const rear = h1 + .019 * (1 - r) + .003 * Math.sin(Math.PI * r);
    const joint = sstep5(.445,.594,w);
    const section = lerp(lerp(front, rear, sstep5(innerFront - .011, innerRear + .011, s)),
      lerp(h0, h1, t) + .0055 * Math.sin(Math.PI * t), joint);
    return [s, w * side, section - (lower ? .012 : 0)];
  }, .00015, .00015);
  const top = surface(false), bottom = surface(true);
  const stations = linspace(1.076,1.667,99), widths = linspace(.168,.735,86);
  const radius = .0035;
  const trim = (s,w) => -sdfPolygon(s,w,forkOutline) - radius;
  const res = emitSurface(mesh, top, stations, widths, {
    trim, zone: ZONE.CARBON, flip: side < 0, part, mirror: false,
  });
  emitSurface(mesh, bottom, stations, widths, {
    trim, zone: ZONE.CARBON, flip: side > 0, part, mirror: false,
  });
  for (const loop of res.loops) {
    if (!loop.closed) continue;
    // Form the free edge from resolved perimeter sections. Its rounded
    // cross section stays the same when the perimeter crosses a mesh row.
    const sections = loop.pts.map(({u:s,v:w}) => {
      const e = .00015, frame = top.frame(s,w);
      const outward = vNorm([sdfPolygon(s+e,w,forkOutline)-sdfPolygon(s-e,w,forkOutline),
        side*(sdfPolygon(s,w+e,forkOutline)-sdfPolygon(s,w-e,forkOutline)), 0]);
      const normal = vScale(frame.n,side);
      return linspace(0, Math.PI, 9).map(a => {
        const sn = Math.sin(a), cs = Math.cos(a);
        const p = vAdd(frame.p,vScale(outward,radius*sn));
        p[2] += .006*(cs-1);
        const n = vNorm(vAdd(vScale(normal,radius*cs),vScale(outward,.006*sn)));
        return mesh.v(p,n,ZONE.CARBON,.78,0,0,part);
      });
    });
    for (let i=0; i<sections.length; i++) {
      const row=sections[i], next=sections[(i+1)%sections.length];
      for (let k=1; k<row.length; k++) mesh.quad(row[k-1],next[k-1],next[k],row[k]);
    }
  }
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
function addInboardRocker(mesh, center, side, part, damperRise = 0.020) {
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
  const d1 = [center[0] - 0.14, center[1] - 0.04, center[2] + damperRise];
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
    addAeroLink(mesh, pf.upperForeIn, pf.upperOut, 0.074, 0.0138, side, partF);
    addAeroLink(mesh, pf.upperAftIn,  pf.upperOut, 0.071, 0.0135, side, partF);
    addWishboneWeb(mesh, pf.upperForeIn, pf.upperAftIn, pf.upperOut, 0.011, side, partF);
    // Lower wishbone (heavier aero section)
    addAeroLink(mesh, pf.lowerForeIn, pf.lowerOut, 0.064, 0.021, side, partF);
    addAeroLink(mesh, pf.lowerAftIn,  pf.lowerOut, 0.060, 0.020, side, partF);
    addWishboneWeb(mesh, pf.lowerForeIn, pf.lowerAftIn, pf.lowerOut, 0.020, side, partF);
    // Diagonal pushrod & steering track rod
    addAeroLink(mesh, pf.pushIn, pf.pushOut, 0.028, 0.014, side, partF, ZONE.CARBON, 10, 14);
    addAeroLink(mesh, pf.trackRodIn, pf.trackRodOut, 0.061, 0.019, side, partF, ZONE.CARBON, 14, 24);
    // Titanium outboard ball-joint clevises (small bright mechanical accents visible in bay)
    addCylinderLink(mesh, vLerp(pf.upperForeIn, pf.upperOut, 0.92), pf.upperOut, 0.013, side, partF, ZONE.METAL, 12);
    addCylinderLink(mesh, vLerp(pf.lowerForeIn, pf.lowerOut, 0.92), pf.lowerOut, 0.014, side, partF, ZONE.METAL, 12);
    // Inboard rocker & active damper
    addInboardRocker(mesh, [pf.pushIn[0], pf.pushIn[1] - 0.01, pf.pushIn[2]], side, P.BODY, -0.028);

    // ---- REAR SUSPENSION ----
    const pr = SUSP_PTS.rear;
    const partR = side > 0 ? P.SUSP_RR : P.SUSP_RL;
    // The upper rear arm is one formed aero Y, not two crossing rods with a triangular web.
    addRearUpperFork(mesh, side, partR);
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
