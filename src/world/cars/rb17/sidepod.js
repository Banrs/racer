// The clamshell splits in two behind the door. The upper branch rises over
// the rear wheel; the vented lower blade continues down into the floor.
import { ZONE } from '../../carslot.js';
import { CubicSpline1D, NurbsCurve, UniformField, analyticSurface, clamp, cubicPts, emitSurface, emitSweep, emitThickSurface, emitTrimFlange, lerp, linspace, pchipPts, sstep5, vAdd, vLerp, vScale } from './cad.js';
import { FOREBODY_AFT_S, PKG, greenhouseEdge } from './package.js';
import { forebodyDeckHeight, forebodyJoin } from './forebody.js';
import { floorCrest } from './floor.js';
import { CLAM_SECTIONS, CLAM_KNOTS, VAULT, VAULT_KNOTS } from './bodySections.js';
import { REAR_BAY, REAR_DIE } from './rearBayFit.js';
import { emitCutDeck } from './deckMesh.js';

const JOIN = forebodyJoin(), END = 2.19;
// Continue the end of the actual front mould, including its shoulder roll.
const jointT = linspace(0, 1, 90), joinPrevious = FOREBODY_AFT_S - .002;
function frontCourse(s, width) {
  const sill = greenhouseEdge(s).w;
  return jointT.map(t => forebodyDeckHeight(s, lerp(sill, width, t)));
}
const joinNow = frontCourse(FOREBODY_AFT_S, JOIN[1]);
const joinBefore = frontCourse(joinPrevious, forebodyJoin(0, joinPrevious)[1]);
const jointH = new CubicSpline1D(jointT, joinNow);
const jointDs = new CubicSpline1D(jointT, joinNow.map((h, i) => (h - joinBefore[i]) / .002));
const stations = CLAM_SECTIONS.map(row => row[0]);
const rails = CLAM_SECTIONS[0].slice(1).map((_, j) =>
  new CubicSpline1D(stations, CLAM_SECTIONS.map(row => row[j + 1])));
const endWidth = rails[16];
const widthDelta = JOIN[1] - endWidth.eval(FOREBODY_AFT_S);
const tailWidth = 0.953;
const deckWidth = s => endWidth.eval(s) + widthDelta * (1 - sstep5(FOREBODY_AFT_S, -0.67, s))
  + (tailWidth - endWidth.eval(END)) * sstep5(1.87, END, s);
// Upper edge of the rear wheel exit in 009 at its trailing station. The
// shallow centre and the outside turn are also visible below the wing in 007.
const exitCrown = pchipPts([[0.141, 0.580], [0.158, 0.600], [0.184, 0.612],
  [0.243, 0.623], [0.330, 0.627], [0.438, 0.630], [0.526, 0.631], [0.651, 0.629],
  [0.756, 0.625], [0.840, 0.622], [0.900, 0.616], [0.931, 0.605],
  [0.946, 0.589], [tailWidth, 0.570]]);

// The nine section controls are the r57 prior. Seat the inner edge on the
// native canopy. The crown correction follows the upper silhouette in 004.
const crown = cubicPts([[0.55, 0], [0.90, 0.009], [1.18, 0.021], [1.54, 0.018],
  [1.78, 0.011], [2.04, 0.003], [2.19, 0]]);
const sectionCache = new Map();
function deckSection(s) {
  if (sectionCache.has(s)) return sectionCache.get(s);
  const controls = [];
  for (let j = 0; j < rails.length; j += 2) controls.push([0, rails[j].eval(s), rails[j + 1].eval(s)]);
  const cross = new NurbsCurve(controls, 3, CLAM_KNOTS), root = greenhouseEdge(s);
  const w = [], h = [], inner = controls[0], outer = controls.at(-1);
  for (let k = 0; k <= 28; k++) {
    const p = cross.eval(k / 28), t = (p[1] - inner[1]) / (outer[1] - inner[1]);
    w.push(lerp(root.w, deckWidth(s), t));
    h.push(p[2] + (root.h - inner[2]) * (1 - t) ** 2 +
      crown.eval(clamp(s, 0.55, END)) * sstep5(0.50, 0.83, w[k]));
  }
  const section = new CubicSpline1D(w, h);
  if (sectionCache.size > 96) sectionCache.clear();
  sectionCache.set(s, section);
  return section;
}
function frontSectionHeight(s, w, h, k) {
  const sill = greenhouseEdge(s), t = clamp((w - sill.w) / (deckWidth(s) - sill.w), -.025, 1.025);
  const advance = .026 * (1 - Math.exp(-(s - FOREBODY_AFT_S) / .026));
  const front = jointH.eval(t) + advance * jointDs.eval(t);
  const sillRise = sill.h - jointH.eval(0) - advance * jointDs.eval(0);
  return lerp(front + sillRise * (1 - t) ** 2, h, k);
}
const waistCrownAt = new Map();
function baseDeckHeight(s, w) {
  const k = sstep5(FOREBODY_AFT_S, -0.67, s);
  let h = deckSection(s).eval(w);
  if (s > 1.86) {
    const fade = sstep5(1.86, END, s) * sstep5(0, 0.027, w - greenhouseEdge(s).w);
    h += fade * (exitCrown.eval(clamp(w, 0.141, tailWidth)) - deckSection(END).eval(w));
  }
  if (k < 1) h = frontSectionHeight(s, w, h, k);
  if (s <= FOREBODY_AFT_S || s >= -.43) return h;
  // No trough separates the two silver panels below the mirror in 005/011.
  // Carry the transverse crossfall across the construction edge until the
  // outer blade starts its descent into the waist.
  const seam = deckWidth(s), band = sstep5(seam - .13, seam - .012, w);
  if (!band) return h;
  let lift = waistCrownAt.get(s);
  if (lift === undefined) {
    const prior = deckSection(s).eval(seam), rim = k < 1 ? frontSectionHeight(s, seam, prior, k) : prior;
    lift = (bladeHeight.eval(s) + .14 * (bladeWidth.eval(s) - seam) - rim)
      * sstep5(FOREBODY_AFT_S, -.825, s) * (1 - sstep5(-.65, -.43, s));
    if (waistCrownAt.size > 256) waistCrownAt.clear();
    waistCrownAt.set(s, lift);
  }
  return h + band * lift;
}
const rearDie = new UniformField(REAR_DIE);
function clamPressHeight(s, w) {
  const mask = sstep5(0.78, 1.00, s) * (1 - sstep5(1.93, 2.16, s))
    * sstep5(0.002, 0.052, w - greenhouseEdge(s).w) * (1 - sstep5(0.68, 0.82, w));
  return baseDeckHeight(s, w) + mask * rearDie.eval(s, w);
}
// The five extraction mouths are cut into the steep wheel-side wall.
// 005 establishes their stations; 008 exposes the upper edge hidden in
// plan. Each pair is the 3D inboard toe and outboard shoulder of a mouth.
const extractorGuides = [
  [[1.335, .6099, .6101], [1.370, .6229, .6571]],
  [[1.410, .6130, .6119], [1.456, .6228, .6569]],
  [[1.552, .6147, .6276], [1.589, .6287, .6631]],
  [[1.697, .6205, .6363], [1.731, .6465, .6681]],
  [[1.830, .6321, .6393], [1.852, .6638, .6616]],
];
const shoulderRails = [0, 1].map(end => [1, 2].map(axis =>
  pchipPts(extractorGuides.map(pair => [pair[end][0], pair[end][axis]]))));
// The rear wheelhouse feeds the five extractor mouths. The carbon lip runs
// outboard of their turned edges, leaving the passages open to the wheel.
function rearLinerInnerWidth(s, nominal) {
  const first = extractorGuides[0][0][0], last = extractorGuides.at(-1)[1][0];
  const across = shoulderRails[1][0].eval(clamp(s, extractorGuides[0][1][0], last));
  const fade = sstep5(first - .08, first, s) * (1 - sstep5(last, last + .07, s));
  return lerp(nominal, Math.max(nominal, across + .019), fade);
}
const extractorHoles = extractorGuides.map(([toe, shoulder], i) => {
  const sides = [1, -1].map(sign => linspace(0, 1, 31).map(t => {
    const bell = Math.sin(Math.PI * t);
    const s = lerp(toe[0], shoulder[0], t) - .006 * bell;
    const w = lerp(toe[1], shoulder[1], t);
    return [s + sign * [.0038, .0046, .0058, .0075, .0115][i] * bell ** .68, w];
  }));
  return [...sides[0], ...sides[1].reverse().slice(1, -1)];
});
// The foreground fender in 001 hides the lower half of the rear haunch.
// The exposed upper silhouette gives the breadth and turn of the section;
// 004 constrains its crown, and 013 shows the steep return over the tyre.
const browInboard = pchipPts([[1.33,0],[1.55,0],[1.61,-.003],[1.68,-.0115],
  [1.74,-.0155],[1.80,-.0095],[1.90,0]]);
const browRise = pchipPts([[1.33,0],[1.56,0],[1.64,.008],[1.72,.014],
  [1.79,.009],[1.90,0]]);
const extractorSections = new Map();
function extractorHeight(s, w) {
  // In 005 the wheel shoulder starts its rise ahead of the first cut and
  // rolls out well past the last. Carry that mould along the entire haunch.
  const domain = sstep5(.80, 1.33, s) * (1 - sstep5(1.85, 2.17, s));
  if (domain <= 0 || w < .565 || w > .945) return clamPressHeight(s, w);
  let section = extractorSections.get(s);
  if (!section) {
    let rim = .55;
    for (let i = 0; i < REAR_BAY.length; i++) {
      const a = REAR_BAY[i], b = REAR_BAY[(i + 1) % REAR_BAY.length];
      if ((a[0] > s) !== (b[0] > s)) rim = Math.max(rim, lerp(a[1], b[1], (s - a[0]) / (b[0] - a[0])));
    }
    const sw = shoulderRails.map(([width, height], i) => {
      const at = clamp(s, extractorGuides[0][i][0], extractorGuides.at(-1)[i][0]);
      return [width.eval(at), height.eval(at)];
    });
    const at = clamp(s,1.33,1.90);
    sw[1][0] += browInboard.eval(at);
    sw[1][1] += browRise.eval(at);
    const start = Math.min(rim, sw[0][0] - .0035), end = .945;
    const crown = clamPressHeight(s, .899) - .008;
    // The bank turns up immediately outside the openings and then folds
    // over the tyre. Its near-vertical face is visible along the full arch
    // in the 013 close-up. A straight diagonal here passes through the tyre.
    const shoulder = [[.019,.16], [.055,.395], [.105,.565], [.175,.675],
      [.29,.789], [.48,.89], [.70,.965], [1,1]]
      .map(([u, v]) => [lerp(sw[1][0], .899, u), lerp(sw[1][1], crown, v)]);
    shoulder.push([end, clamPressHeight(s,end)]);
    section = { start, spline: pchipPts([[start, clamPressHeight(s, start)], ...sw, ...shoulder]) };
    if (extractorSections.size > 150) extractorSections.clear();
    extractorSections.set(s, section);
  }
  const h = clamPressHeight(s, w);
  const join = sstep5(section.start, section.start + .003, w) * (1 - sstep5(.905, .945, w));
  return lerp(h, section.spline.eval(w), domain * join);
}
function deckHeight(s, w) {
  return extractorHeight(s, w);
}
const deck = analyticSurface((s, w) => [s, w, deckHeight(s, w)], 0.0006, 0.0005);

function exitSideWidth(w, t) {
  return w - 0.0055 * t * t + 0.0060 * Math.sin(Math.PI * t);
}
function tailExitSide(t) {
  return [END, exitSideWidth(tailWidth, t), lerp(deckHeight(END, tailWidth), 0.432, t)];
}

function emitPocketFloor(mesh, surface, loop, depth) {
  const pts = loop.pts;
  if (pts.length < 4) return;
  const centre = pts.reduce((sum, p) => [sum[0] + p.u, sum[1] + p.v], [0, 0]);
  centre[0] /= pts.length; centre[1] /= pts.length;
  const start = mesh.vertexCount, firstTri = mesh.i.length;
  const rim = pts.map(p => {
    const fr = surface.frame(p.u, p.v);
    return mesh.v(vAdd(fr.p, vScale(fr.n, -depth)), fr.n, ZONE.CARBON, 0.35, p.u, p.v);
  });
  const fr = surface.frame(centre[0], centre[1]);
  const middle = mesh.v(vAdd(fr.p, vScale(fr.n, -depth - 0.006)), fr.n, ZONE.CARBON, 0.28, centre[0], centre[1]);
  for (let i = 0; i < rim.length; i++) mesh.tri(rim[i], rim[(i + 1) % rim.length], middle);
  mesh.mirrorRange(start, firstTri);
}

// Transverse section of the outboard blade: maximum breadth/height at the
// roll, then breadth/height at its return under the car. Plan widths in the
// exposed waist also follow the outer silhouette in silver image 005.
const bladeSections = [
  [-0.880, 0.955, 0.629, 0.950, 0.604], [-0.780, 0.888, 0.625, 0.858, 0.610],
  [-0.680, 0.827, 0.635, 0.751, 0.585], [-0.580, 0.792, 0.638, 0.674, 0.531],
  [-0.450, 0.804, 0.623, 0.644, 0.438], [-0.320, 0.829, 0.598, 0.670, 0.384],
  [-0.150, 0.858, 0.549, 0.727, 0.350], [0.035, 0.884, 0.491, 0.780, 0.313],
  [0.200, 0.893, 0.436, 0.806, 0.278], [0.380, 0.885, 0.370, 0.811, 0.239],
  [0.500, 0.872, 0.323, 0.799, 0.213], [0.600, 0.848, 0.286, 0.775, 0.192],
  [0.740, 0.816, 0.248, 0.766, 0.180], [0.838, 0.798, 0.252, 0.765, 0.197],
  [0.905, 0.779, 0.262, 0.731, 0.230], [0.950, 0.748, 0.278, 0.692, 0.254],
  [1.005, 0.686, 0.280, 0.640, 0.256], [1.061, 0.609, 0.264, 0.581, 0.241],
];
// [station, sweep, inner breadth, outer breadth, half chord, throat depth].
// Four openings are exposed in 005. 004 and 003 reveal the other two
// under the rear shoulder, on the same descending silver blade.
const LOUVRES = [
  [-0.128, 0.152, 0.700, 0.864, 0.0145, 0.020],
  [ 0.028, 0.152, 0.704, 0.864, 0.0145, 0.020],
  [ 0.186, 0.148, 0.710, 0.860, 0.0140, 0.019],
  [ 0.354, 0.137, 0.710, 0.866, 0.0135, 0.019],
  [ 0.509, 0.139, 0.705, 0.826, 0.0134, 0.019],
  [ 0.646, 0.134, 0.679, 0.790, 0.0125, 0.017],
];
function louvreRise(s, w) {
  let rise = 0;
  for (const [start, sweep, innerW, outerW, half] of LOUVRES) {
    if (s < start - 0.05 || s > start + sweep + 0.05) continue;
    if (w < innerW || w > outerW) continue;
    const q = clamp((w - innerW) / Math.max(0.01, outerW - innerW), 0, 1);
    const end = Math.sin(Math.PI * q) ** 0.72;
    const centre = start + sweep * (q + 0.17 * Math.sin(Math.PI * q));
    const fore = centre - half * end - 0.003;
    const aft = centre + half * end + 0.004;
    rise += 0.009 * end * Math.exp(-(((s - fore) / 0.021) ** 2));
    rise += 0.014 * end * Math.exp(-(((s - aft) / 0.028) ** 2));
  }
  return rise;
}
function louvrePolygon([start, sweep, innerW, outerW, half]) {
  const path = sign => linspace(0, 1, 30).map(t => {
    const s = start + sweep * (t + 0.17 * Math.sin(Math.PI * t));
    return [s + sign * half * Math.sin(Math.PI * t) ** 0.75, lerp(innerW, outerW, t)];
  });
  return [...path(1), ...path(-1).reverse().slice(1, -1)];
}
const columns = (rows, fn = cubicPts) => rows[0].slice(1).map((_, j) => fn(rows.map(r => [r[0], r[j + 1]])));
const [bladeWidth, bladeHeight, hemWidth, hemHeight] = columns(bladeSections);
const vaultRails = [0, 1, 2, 3].map(i => new NurbsCurve(VAULT.map(row => row[i]), 3, VAULT_KNOTS));
const vaultS = linspace(VAULT_KNOTS[0], VAULT_KNOTS.at(-1), 101);
const vaultMouth = columns(vaultS.map(s => vaultRails[0].eval(s)), pchipPts);
const [branchW, branchH] = columns(vaultS.map(s => vaultRails[3].eval(s)), pchipPts);
// Rear wheel cap edge in plan and its lift above the shoulder, in metres.
const capSections = [[0.972, 0.928, 0.002], [1.078, 0.941, 0.002], [1.18, 0.950, 0.004],
  [1.35, 0.959, 0.009], [1.46, 0.959, 0.011], [1.495, 0.954, 0.011], [1.535, 0.920, 0.011],
  [1.576, 0.865, 0.011], [1.62, 0.831, 0.010], [1.68, 0.820, 0.008], [1.82, 0.827, 0.006],
  [1.96, 0.850, 0.005], [2.034, 0.870, 0.005]];
const [capW, capStep] = columns(capSections, pchipPts);
const capStart = capSections[0][0], capEnd = capSections.at(-1)[0];
const capOpen = s => sstep5(capStart, capStart + 0.065, s) * (1 - sstep5(capEnd - 0.055, capEnd, s));
// The forebody exit is a lateral aperture beneath the uninterrupted waist.
// Only at the rear-wheel tunnel does the vented shell leave the upper deck.
const bladeSectionsAt = new Map();
function bladeSection(s) {
  if (bladeSectionsAt.has(s)) return bladeSectionsAt.get(s);
  const at = clamp(s, vaultS[0], vaultS.at(-1)), fork = sstep5(vaultS[0], .245, s);
  const seam = deckWidth(s), seamH = deckHeight(s, seam);
  const wi = lerp(seam, branchW.eval(at), fork), hi = lerp(seamH, branchH.eval(at), fork);
  const wo = bladeWidth.eval(s), ho = bladeHeight.eval(s), wh = hemWidth.eval(s), hh = hemHeight.eval(s);
  const fall = (ho - hi) / Math.max(.010, wo - wi);
  const outerSlope = lerp(-.20, 1.28 * fall, sstep5(-.65, -.24, s));
  const a = Math.atan(outerSlope), r = .006 + .009 * sstep5(-.68, -.20, s);
  const wt = wo - r * (1 + Math.sin(a));
  const innerSlope = lerp((seamH - deckHeight(s, seam - .001)) / .001, .50 * fall, fork);
  const innerW = Math.min(wh - .025, wi - .012, .635 + .025 * sstep5(-.30, .35, s));
  const section = { wi, hi, wo, ho, wh, hh, a, r, wt, innerSlope, outerSlope, innerW };
  if (bladeSectionsAt.size > 256) bladeSectionsAt.clear();
  bladeSectionsAt.set(s, section);
  return section;
}
function bladeZ(s, w) {
  const { wi, hi, wt, ho, innerSlope, outerSlope } = bladeSection(s);
  const span = Math.max(.002, wt - wi), t = (w - wi) / span, b = 1 - t;
  const h = b * b * (1 + 2 * t) * hi + t * t * (3 - 2 * t) * ho
    + span * t * b * (b * innerSlope - t * outerSlope);
  return h + louvreRise(s, w);
}
const blade = analyticSurface((s, w) => [s, w, bladeZ(s, w)], 0.0006, 0.0005);

function addLowerBlade(mesh) {
  const holes = LOUVRES.map(louvrePolygon);
  const sGrid = linspace(FOREBODY_AFT_S, 1.061, 260);
  const loops = emitCutDeck(mesh, blade, sGrid, linspace(0.50, 1.0, 82),
    s => { const p = bladeSection(s); return [p.wi, p.wt]; }, holes, ZONE.PAINT);
  for (let i = 0; i < loops.length; i++) {
    const depth = LOUVRES[i][5];
    emitTrimFlange(mesh, blade, loops[i], {
      rollR: 0.005, depth, zone: ZONE.PAINT, innerZone: ZONE.CARBON, rollSegs: 6, depthSegs: 3,
    });
    emitPocketFloor(mesh, blade, loops[i], depth + .006);
  }

  const shoulder = analyticSurface((s, u) => {
    const { wo, ho, r, a } = bladeSection(s), angle = lerp(a, -Math.PI / 2, u);
    return [s, wo - r * (1 + Math.sin(angle)), ho + r * (Math.cos(angle) - Math.cos(a))];
  });
  emitSurface(mesh, shoulder, sGrid, linspace(0, 1, 12), { zone: ZONE.PAINT });
  const flank = analyticSurface((s, u) => {
    const { wo, ho, wh, hh, r, a } = bladeSection(s), t = u * Math.PI / 2;
    const crest = ho - r * Math.cos(a);
    return [s, wh + (wo - wh) * Math.cos(t), crest + (hh - crest) * Math.sin(t)];
  });
  emitSurface(mesh, flank, sGrid, linspace(0, 1, 26), { zone: ZONE.PAINT });
  const under = analyticSurface((s, u) => {
    const t = clamp(u, 0, 1), { wh, hh, hi, innerW } = bladeSection(s);
    return [s, lerp(wh, innerW, t), lerp(hh, hi - .021, t * t * (2 - t))];
  });
  emitSurface(mesh, under, sGrid, linspace(0, 1, 19), { zone: ZONE.CARBON, ao: 0.68 });
  // Inside the exposed blade, the side-tunnel wall meets the crest of the
  // venturi roof. The clear passage below that crest is visible in 009.
  const tunnelWall = analyticSurface((s, u) => {
    const t = clamp(u, 0, 1), foot = floorCrest(s), { hi, innerW } = bladeSection(s);
    return [s, lerp(foot[1], innerW, Math.sin(t * Math.PI / 2)),
      lerp(foot[2] - .001, hi - .021, t * t * (2 - t))];
  });
  emitSurface(mesh, tunnelWall, sGrid, linspace(0, 1, 23), { zone: ZONE.CARBON, flip: true, ao: .53 });
}

function addUpperClam(mesh) {
  // Keep rear bay/extractor topology separate from the forward waist louvres.
  const holes = [REAR_BAY, ...extractorHoles];
  const longs = [...linspace(FOREBODY_AFT_S, END, 190), capStart, capEnd].sort((a, b) => a - b);
  const widths = linspace(0.13, 1.04, 79);
  const bank = [...widths.filter(w => w < .571 || w > .698), ...linspace(.571, .698, 57)];
  const loops = emitCutDeck(mesh, deck, longs, s => s > 1.17 && s < 1.97 ? bank : widths,
    (s, mid) => [greenhouseEdge(s).w, mid > capStart && mid < capEnd ? capW.eval(s) : deckWidth(s)], holes, ZONE.PAINT);
  for (let i = 0; i < loops.length; i++) {
    const bay = i === 0;
    emitTrimFlange(mesh, deck, loops[i], {
      rollR: bay ? 0.0024 : 0.0018,
      depth: bay ? 0.019 : 0.013,
      zone: ZONE.PAINT, innerZone: ZONE.CARBON, rollSegs: bay ? 6 : 5, depthSegs: 2,
    });
  }
  const shoulder = analyticSurface((s, t) => {
    const open = capOpen(s), lip = capW.eval(s), w = lerp(lip - open * 0.015, deckWidth(s), t);
    const recess = capStep.eval(s) * open * (1 - sstep5(lip + 0.005, deckWidth(s), w));
    return [s, w, deckHeight(s, w) - recess];
  });
  const edgeS = linspace(capStart, capEnd, 164);
  emitSurface(mesh, shoulder, edgeS, linspace(0, 1, 20), { zone: ZONE.PAINT });
  const hem = analyticSurface((s, v) => {
    const t = clamp(v, 0, 1), w = capW.eval(s), open = capOpen(s);
    const gauge = Math.min(0.0045, capStep.eval(s) * 0.58) * open;
    return [s, w + 0.001 * open * Math.sin(Math.PI * t) - 0.006 * open * sstep5(0.67, 1, t),
      deckHeight(s, w) - gauge * Math.sin(t * Math.PI / 2)];
  });
  emitSurface(mesh, hem, edgeS.slice(1, -1), linspace(0, 1, 9), { zone: ZONE.PAINT });
  const bottom = pchipPts([[1.04, 0.276], [1.10, 0.235], [1.18, 0.125], [1.47, 0.115], [1.83, 0.175],
    [1.96, 0.396], [2.08, 0.419], [END, 0.432]]);
  const wall = analyticSurface((s, u) => {
    const topW = deckWidth(s), topH = deckHeight(s, topW), t = clamp(u, 0, 1);
    const rise = sstep5(0.14, 0.34, s), arch = sstep5(1.04, 1.17, s);
    const at = clamp(s, vaultS[0], vaultS.at(-1));
    const hem = lerp(topH, lerp(vaultMouth[1].eval(at), bottom.eval(Math.max(s, 1.04)), arch), rise);
    const hemW = lerp(topW, lerp(vaultMouth[0].eval(at), topW - 0.008, arch), rise);
    const w = lerp(topW, hemW, t * t) + rise * 0.008 * Math.sin(Math.PI * Math.min(1, t * 2));
    return [s, lerp(w, exitSideWidth(topW, t), sstep5(2.00, END, s)), lerp(topH, hem, t)];
  });
  const A = PKG.archR;
  const cut = (_s, _t, p) => Math.hypot(p[0] - A.s, p[2] - A.h) -
    (A.r + 0.010 * Math.exp(-(((Math.atan2(p[2] - A.h, p[0] - A.s) - 2.35) / 0.55) ** 2)));
  // The painted sidewall springs from a point where the waist first parts.
  // Use only as many transverse stations as this short shoulder can carry.
  const wallS = linspace(.14, END, 175), wallT = linspace(0, 1, 45);
  const join = wallS.findIndex(s => s >= .25);
  emitCutDeck(mesh, wall, wallS.slice(0, join + 1), s => {
    if (s === wallS[join]) return wallT;
    const a = wall.frame(s, 0).p, b = wall.frame(s, 1).p;
    const span = Math.hypot(b[1] - a[1], b[2] - a[2]);
    return linspace(0, 1, Math.min(wallT.length, 2 + Math.floor(span / .0025)));
  }, s => [0, s === wallS[0] ? 0 : 1], [], ZONE.PAINT);
  const result = emitSurface(mesh, wall, wallS.slice(join), wallT, { trim: cut, zone: ZONE.PAINT });
  for (const loop of result.loops) emitTrimFlange(mesh, wall, loop, {
    rollR: 0.004, depth: 0.021, rollSegs: 5, depthSegs: 2, zone: ZONE.PAINT, innerZone: ZONE.CARBON,
  });
  const returnSkin = analyticSurface((s, u) => {
    const fr = wall.frame(s, 1), t = clamp(u, 0, 1);
    const w = fr.p[1] - 0.072 * t;
    return [s, w, Math.min(fr.p[2] + 0.013 * t, deckHeight(s, w) - 0.010 * t)];
  });
  emitSurface(mesh, returnSkin, linspace(vaultS.at(-1), END, 126), linspace(0, 1, 6), { trim: cut, zone: ZONE.CARBON, ao: 0.67 });
  const roof = analyticSurface((s, t) => {
    const mouth = vaultRails[0].eval(s), held = wall.frame(mouth[0], 1).p;
    const inner = vaultRails[1].eval(s), p = vLerp(held, inner, t);
    p[2] = Math.min(p[2] - 0.006 * Math.sin(Math.PI * t), deckHeight(p[0], p[1]) - 0.007 * t);
    return p;
  });
  emitSurface(mesh, roof, vaultS, linspace(0, 1, 13), { zone: ZONE.PAINT });
  const duct = analyticSurface((s, t) => {
    const a = roof.frame(s, 1).p, b = vaultRails[2].eval(s), c = vaultRails[3].eval(s);
    return vLerp(vLerp(a, b, t), vLerp(b, c, t), t);
  });
  emitSurface(mesh, duct, vaultS, linspace(0, 1, 20), { zone: ZONE.CARBON, ao: 0.54 });
}

function addFloorFences(mesh) {
  const rearTop = cubicPts([[.698, .058], [.735, .067], [.785, .100], [.847, .165],
    [.910, .233], [.968, .297], [1.010, .332], [1.055, .350], [1.102, .356], [1.192, .360]]);
  const relief = pchipPts([[.698, .056], [.883, .056], [.899, .080], [.932, .119],
    [.962, .137], [1.010, .143], [1.141, .144], [1.168, .139], [1.181, .105], [1.192, .058]]);
  const rear = analyticSurface((s, u) => {
    const t = clamp(u, 0, 1);
    return [s + .045 * (1 - t) * sstep5(1.04, 1.192, s),
      1.002 - .012 * t * t + .003 * Math.sin(t * Math.PI), lerp(relief.eval(s), rearTop.eval(s), t)];
  });
  emitThickSurface(mesh, rear, linspace(.698, 1.192, 84), linspace(0, 1, 14), .004,
    { zone: ZONE.CARBON, flip: true, ao: .83 });
  const reveal = analyticSurface((s, t) => {
    const p = rear.frame(s, 0).p;
    return [p[0] - .008 * t, p[1] - .045 * t, p[2] + .002 * Math.sin(Math.PI * t) - .009 * t * t];
  });
  emitSurface(mesh, reveal, linspace(.883, 1.192, 54), linspace(0, 1, 7), { zone: ZONE.CARBON, ao: .55 });

  // At a given height the fence runs from inside the wheelhouse to its
  // trailing edge. The latter can be followed independently in 004/003/007.
  // Its low end flares onto the floor and its head disappears under the roof.
  const [edgeS, edgeW] = columns([[.073, -.304, .964], [.087, -.289, .974], [.106, -.284, .978],
    [.140, -.284, .977], [.172, -.286, .971], [.220, -.303, .952], [.279, -.347, .923],
    [.355, -.423, .893], [.442, -.525, .855], [.530, -.626, .823], [.590, -.695, .807],
    [.605, -.707, .805], [.617, -.709, .804]]);
  const [leadS, leadW] = columns([[.073, -1.300, .965], [.14, -1.253, .962], [.23, -1.195, .950],
    [.307, -1.170, .888], [.353, -1.163, .845], [.440, -1.135, .775],
    [.550, -1.085, .710], [.633, -1.015, .680]]);
  const front = analyticSurface((u, y) => {
    const s = lerp(leadS.eval(y), edgeS.eval(y), u);
    const camber = .019 + .056 * sstep5(.15, .32, y);
    return [s, lerp(leadW.eval(y), edgeW.eval(y), u) - camber * Math.sin(Math.PI * u), y];
  });
  emitThickSurface(mesh, front, linspace(0, 1, 71), linspace(.073, .617, 61), .0037,
    { zone: ZONE.CARBON, flip: true, ao: .76 });

  // In 011 the bright heel turns aft and inboard, then becomes the thin
  // carbon sill across the exit all the way to the folded fence.
  const [sillS, sillW, sillH] = columns([[0, -1.002, .945, .353], [.07, -1.002, .945, .340],
    [.14, -.998, .943, .327], [.23, -.988, .939, .317], [.32, -.973, .930, .312],
    [.43, -.951, .921, .3105], [.58, -.898, .901, .3125], [.75, -.828, .872, .317],
    [.91, -.758, .842, .322], [1, -.707, .821, .326]]);
  const sill = analyticSurface((q, v) => {
    const s = sillS.eval(q), w = sillW.eval(q), h = sillH.eval(q);
    return [lerp(-1.155, s, v), w - (1 - v) * (.040 + .035 * q),
      h - (1 - v) * (.010 + .009 * q) + .005 * Math.sin(v * Math.PI)];
  });
  emitThickSurface(mesh, sill, linspace(0, 1, 74), linspace(0, 1, 19), .0038,
    { zone: (q, v) => q < .46 && v > .94 ? ZONE.PAINT : ZONE.CARBON, ao: .73 });
  const stay = linspace(0, 1, 10).map(t => vLerp([0.48, 0.990, 0.080], [0.32, 0.881, 0.300], t));
  emitSweep(mesh, stay, (_, phi) => [0.0016 * Math.cos(phi), 0.0016 * Math.sin(phi)],
    { zone: ZONE.METAL, nSect: 10 });
}

function addSidepods(mesh) {
  addUpperClam(mesh);
  addLowerBlade(mesh);
  addFloorFences(mesh);
}

export { addSidepods, deckWidth, deckHeight, baseDeckHeight, tailExitSide, rearLinerInnerWidth };
