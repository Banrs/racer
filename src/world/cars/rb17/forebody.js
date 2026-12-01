// Forebody assembly for the Red Bull RB17: nose keel, front wing, headlamps, nose badge, and monocoque tub/liners.
// Outer painted skins live in body.js (panelData.js).
// Authoring Car Frame: [s, w, h] in metres (s = aft from axle midpoint, w = right, h = up).
import { ZONE } from '../../carslot.js';
import { clamp, lerp, sstep, sstep5, vAdd, vSub, vScale, vCross, vNorm, linspace, pchipPts, analyticSurface, emitSurface, emitThickSurface } from './cad.js';
import { FOREBODY_AFT_S } from './package.js';
import { addNoseKeel, addFrontWing } from './frontWing.js';
import { addHeadlamps } from './lamps.js';
import { panelHeight } from './body.js';

// ---- Front monocoque, suspension bay floor and dark tub side ---------------------------------------
function addStructureAndLiners(mesh) {
  const sStructAft = FOREBODY_AFT_S - 0.002;

  // In 001 the central carbon keel opens into the nose tub, with both
  // suspension links emerging from rounded flanks. 003 sees those flanks
  // through the main inlet. A transverse plate would face that camera.
  const tubW = pchipPts([[-2.215,0],[-2.18,.026],[-2.11,.073],[-2.035,.122],[-1.94,.164],[-1.85,.190],
    [-1.75,.210],[-1.67,.228],[-1.59,.252],[-1.51,.284],[-1.43,.310],[-1.35,.334],[-1.20,.352],[-1.03,.370],[-.88,.415]]);
  const tubHTop = pchipPts([[-2.215,.344],[-2.14,.387],[-2.06,.465],[-1.85,.535],
    [-1.58,.552],[-1.26,.570],[-1.14,.585],[-.88,.605]]);
  // 001: the lit nose ends in a flat underside at .285. The footwell behind it hangs lower, in the dark.
  const tubHBot = pchipPts([[-2.215,.272],[-2.10,.262],[-2.035,.212],[-1.95,.206],[-1.85,.186],[-1.75,.165],[-1.67,.138],[-1.58,.120],[-.88,.115]]);
  const tubRise = (s, theta) => {
    const high = tubHTop.eval(s), low = tubHBot.eval(s), sn = Math.sin(theta);
    return lerp(low,high,.5 + .5 * Math.sign(sn) * Math.abs(sn) ** .72);
  };
  const tubPoint = (s, theta) => {
    const w = tubW.eval(s) * Math.max(0,Math.cos(theta)) ** .64, h = tubRise(s, theta);
    // The foremost cross section nests in the back of the nose keel.
    const reach = .035 * sstep5(-2.10,-2.215,s) * (h - .18) / .164;
    return [s+reach,w,h];
  };
  // At the nose these sections close onto a vertical line. Run both
  // quarter-sections from the axis toward the flank so the first diagonals
  // enter the side of the tub at both ends of that line.
  const tubBreak = (s) => {
    let lo = -Math.PI / 2, hi = 0;
    for (let i = 0; i < 24; i++) { const m = (lo + hi) / 2; if (tubRise(s, m) < .283) lo = m; else hi = m; }
    return lo;
  };
  const tubSkin = (from, to, s0, s1, ns, nt, zone, flip) => emitSurface(mesh,
    analyticSurface((s, v) => tubPoint(s, lerp(from(s), to(s), v)), .00025, .00025),
    linspace(s0, s1, ns), linspace(0, 1, nt), { flip, zone, ao: zone === ZONE.TRIM ? .2 : .53 });
  const axis = () => Math.PI / 2, side = () => 0;
  for (const [s0, s1, ns, zone] of [[-2.215, -1.80, 50, ZONE.CARBON], [-1.80, sStructAft, 37, ZONE.TRIM]]) {
    tubSkin(axis, side, s0, s1, ns, 22, zone, false);
    tubSkin(tubBreak, side, s0, s1, ns, 13, zone, true);
    tubSkin(() => -Math.PI / 2, tubBreak, s0, s1, ns, 9, ZONE.TRIM, true);
  }

  // 6C. Suspension bay floor / forward undertray
  const bayFloorSurf = analyticSurface((u, v) => {
    const uc = clamp(u, 0, 1), vc = clamp(v, 0, 1);
    const s = lerp(-2.05, sStructAft, uc);
    const wMax = lerp(0.54, 0.61, sstep(-2.05, -1.60, s));
    const w = vc * wMax;
    const h = 0.112 + 0.044 * Math.pow(1 - sstep(-2.05, -1.86, s), 2) + 0.010 * vc * vc;
    return [s, w, h];
  }, 5e-4, 5e-4);
  emitThickSurface(mesh, bayFloorSurf, linspace(0, 1, 16), linspace(0, 1, 8), 0.008, {
    flip: false, zone: ZONE.TRIM, ao: 0.26, mirror: true, capV0: false, capU1: false,
  });

  // 6D. Dark tub side behind the suspension, running out to the sidepod's inner wall
  const sideW = pchipPts([[-1.18, .335], [-1.00, .380], [-.90, .425], [-.80, .472], [-.70, .515], [-.55, .570], [-.40, .625]]);
  const sideTop = pchipPts([[-1.18, .565], [-1.00, .612], [-.90, .640], [-.80, .652], [-.40, .650]]);
  const sideBot = pchipPts([[-1.18, .120], [-1.00, .150], [-.90, .168], [-.80, .176], [-.70, .178], [-.40, .172]]);
  const tubSide = analyticSurface((s, v) => [s, sideW.eval(s) - 0.02 * (2 * clamp(v, 0, 1) - 1) ** 2, lerp(sideBot.eval(s), sideTop.eval(s), clamp(v, 0, 1))], 5e-4, 5e-4);
  emitSurface(mesh, tubSide, linspace(-1.18, -0.40, 25), linspace(0, 1, 9), { zone: ZONE.TRIM, ao: 0.2, flip: tubSide.frame(-0.8, 0.5).n[1] < 0, mirror: true });
}

// The oval badge on the tip of the nose (001 and 002): its outline only.
function addNoseBadge(mesh) {
  const n = 72, pts = linspace(0, 1, n + 1).slice(0, -1).map(t => {
    const c = Math.cos(2 * Math.PI * t); // the skin steepens towards the edge, so the oval bunches up in s
    return [-2.5756 - .01605 * c + .00355 * c * c, .0223 * Math.sin(2 * Math.PI * t)];
  });
  const z = (s, w) => Math.min(panelHeight('bonnet', s, Math.abs(w)) ?? Infinity, panelHeight('fenderF', s, Math.abs(w)) ?? Infinity);
  const at = (s, w) => [s, w, z(s, w)], e = .002;
  const rows = pts.map((q, i) => {
    const N = vNorm([-(z(q[0] + e, q[1]) - z(q[0] - e, q[1])) / (2 * e), -(z(q[0], q[1] + e) - z(q[0], q[1] - e)) / (2 * e), 1]);
    const side = vNorm(vCross(N, vSub(at(...pts[(i + 1) % n]), at(...pts[(i + n - 1) % n])))), base = vAdd(at(...q), vScale(N, .0003));
    return [-.00045, .00045].map(k => mesh.v(vAdd(base, vScale(side, k)), N, ZONE.CARBON, .9));
  });
  for (let i = 0; i < n; i++) { const a = rows[i], c = rows[(i + 1) % n]; mesh.quad(a[0], c[0], c[1], a[1]); }
}

// ---- Master Public Builder -------------------------------------------------------------------------
function addForebody(mesh) {
  addNoseKeel(mesh);
  addFrontWing(mesh);
  addHeadlamps(mesh);
  addNoseBadge(mesh);
  addStructureAndLiners(mesh);
}

export { addForebody };
