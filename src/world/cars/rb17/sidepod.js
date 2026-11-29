// The clamshell splits in two behind the door. The upper branch rises over
// the rear wheel; the vented lower blade continues down into the floor.
import { ZONE } from '../../carslot.js';
import { CubicSpline1D, NurbsCurve, UniformField, analyticSurface, clamp, cubicPts, emitSurface, emitSweep, emitThickSurface, emitTrimFlange, lerp, linspace, pchipPts, sstep5, vAdd, vLerp, vScale } from './cad.js';
import { FOREBODY_AFT_S, PKG, greenhouseEdge } from './package.js';
import { forebodyDeckHeight, forebodyJoin } from './forebody.js';
import { floorCrest } from './floor.js';
import { CLAM_SECTIONS, CLAM_KNOTS, INBOARD_CLAM, VAULT, VAULT_KNOTS } from './bodySections.js';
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
const stockDeckWidth = s => endWidth.eval(s) + widthDelta * (1 - sstep5(FOREBODY_AFT_S, -0.67, s))
  + (tailWidth - endWidth.eval(END)) * sstep5(1.87, END, s);
// In 005 the front of the rear haunch crosses the gilled blade at about
// s = .60 m. The outer paint overhangs the narrower vault revealed in 003.
const leadingHaunch = cubicPts([[.30,0], [.37,.007], [.41,.019], [.45,.033], [.49,.044],
  [.55,.054], [.64,.057], [.72,.053], [.81,.044], [.90,.035], [.98,.022],
  [1.06,.008], [1.13,.0015], [1.18,0]], 0, 0);
const deckWidth = s => stockDeckWidth(s) + leadingHaunch.eval(clamp(s, .30, 1.18));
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
    w.push(lerp(root.w, stockDeckWidth(s), t) + leadingHaunch.eval(clamp(s, .30, 1.18)) * sstep5(.47, 1, t));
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
const inboardClam = new UniformField(INBOARD_CLAM);
function clamPressHeight(s, w) {
  const root = greenhouseEdge(s);
  const mask = sstep5(0.78, 1.00, s) * (1 - sstep5(1.93, 2.16, s))
    * sstep5(0.002, 0.052, w - root.w) * (1 - sstep5(0.68, 0.82, w));
  const stock = baseDeckHeight(s, w) + mask * rearDie.eval(s, w);
  const fair = sstep5(.26, .58, s) * (1 - sstep5(1.67, 1.94, s)) * (1 - sstep5(.505, .625, w));
  if (fair === 0) return stock;
  const t = (w - root.w) / (.638 - root.w);
  return lerp(stock, root.h + inboardClam.eval(s, t) - inboardClam.eval(s, 0), fair);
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
// The strip of rear paint visible above the front fender in 001 is the
// crown of the rear wheel cover. These transverse heights follow that strip
// at its high station. 005 locates the slit across the crown, while 006/008
// show the upper skin continuing over the recessed outboard wheel shoulder.
const crownAcross = cubicPts([[.540,.609], [.567,.609], [.589,.6095], [.602,.612],
  [.611,.620], [.620,.635], [.628,.654], [.636,.676], [.642,.696], [.648,.712], [.661,.728], [.684,.744],
  [.705,.753], [.731,.761], [.756,.768], [.784,.7735], [.816,.7785],
  [.848,.782], [.879,.7845], [.911,.786], [.951,.7867], [.972,.787],
  [.991,.785], [1.008,.778], [1.025,.762]]);
const crownAlong = cubicPts([[.72,-.169], [.83,-.156], [.93,-.140], [1.02,-.117],
  [1.10,-.089], [1.18,-.055], [1.28,-.025],
  [1.40,-.009], [1.52,-.002], [1.59,0], [1.67,-.0045], [1.77,-.016],
  [1.87,-.030], [1.97,-.057], [2.07,-.100], [2.15,-.144]]);
// Follow the bank as it leans outboard aft of the extractors. The transverse
// crown is the same continuous shoulder that appears in 001 and 013.
const bankBend = cubicPts([[.74,-.057], [.94,-.035], [1.10,-.020], [1.29,-.011],
  [1.52,-.009], [1.65,-.009], [1.74,-.004], [1.84,.013], [1.95,.020], [2.13,.026]]);
const bankFoot = cubicPts([[.74,.575], [.88,.573], [1.04,.554], [1.12,.563],
  [1.20,.574], [1.31,.595], [1.43,.610], [1.53,.622], [1.62,.636],
  [1.73,.649], [1.79,.650], [1.86,.642], [1.91,.633], [2.04,.635], [2.14,.630]]);
function deckHeight(s, w) {
  const stock = clamPressHeight(s, w);
  const run = sstep5(.73, 1.00, s) * (1 - sstep5(1.94, 2.15, s));
  if (!run) return stock;
  const fair = run * sstep5(.468, .573, w);
  if (!fair) return stock;
  const shift = bankBend.eval(clamp(s, .74, 2.13)) * sstep5(.574, .635, w) * (1 - sstep5(.68, .80, w));
  const foot = bankFoot.eval(clamp(s, .74, 2.14)), peak = .786 + crownAlong.eval(s);
  const section = (crownAcross.eval(w - shift) - .609) / (.786 - .609);
  const upper = crownAcross.eval(w) + crownAlong.eval(s);
  const mould = lerp(lerp(foot, peak, section), upper, sstep5(.724, .810, w));
  return lerp(stock, mould, fair);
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
// Inner and outer stations and breadths, forward bow, plan gap and press
// depth. 005/011 give the rounded forward lips. From 004/015 the next leaf
// drops behind that lip and rises gradually into the following one.
const LOUVRES = [
  [-.116, .025, .674, .868, .055, .019, .033],
  [ .048, .160, .686, .853, .059, .020, .035],
  [ .221, .316, .706, .852, .063, .022, .037],
  [ .383, .463, .715, .840, .064, .021, .036],
  [ .533, .595, .705, .809, .053, .019, .032],
  [ .664, .734, .680, .782, .053, .016, .028],
];
function louvreLip(louvre, q) {
  return lerp(louvre[0], louvre[1], q) - louvre[4] * Math.sqrt(4 * q * (1 - q));
}
function louvreFall(s, w) {
  let drop = 0;
  for (const louvre of LOUVRES) {
    const [start, end, inner, outer, bow, gap, depth] = louvre;
    if (s < start - bow || s > end + .16 || w <= inner || w >= outer) continue;
    const q = (w - inner) / (outer - inner), envelope = 4 * q * (1 - q);
    const fore = louvreLip(louvre, q), aft = fore + gap * Math.sqrt(envelope);
    if (s <= fore || s >= aft + .138) continue;
    const amplitude = depth * sstep5(0, .16, q) * (1 - sstep5(.82, 1, q));
    const recovery = 1 - Math.max(0, s - aft) / .138;
    drop += amplitude * sstep5(fore, aft, s) * recovery ** 3;
  }
  return drop;
}
function louvrePolygon(louvre) {
  const path = aft => linspace(0, Math.PI, 39).map(angle => {
    const q = (1 - Math.cos(angle)) / 2;
    return [louvreLip(louvre, q) + aft * louvre[5] * Math.sin(angle), lerp(louvre[2], louvre[3], q)];
  });
  return [...path(1), ...path(0).reverse().slice(1, -1)];
}
const columns = (rows, fn = cubicPts) => rows[0].slice(1).map((_, j) => fn(rows.map(r => [r[0], r[j + 1]])));
const [bladeWidth, bladeHeight, hemWidth, hemHeight] = columns(bladeSections);
const vaultRails = [0, 1, 2, 3].map(i => new NurbsCurve(VAULT.map(row => row[i]), 3, VAULT_KNOTS));
const vaultS = linspace(VAULT_KNOTS[0], VAULT_KNOTS.at(-1), 101);
const vaultMouth = columns(vaultS.map(s => vaultRails[0].eval(s)), pchipPts);
const vaultInside = columns(vaultS.map(s => vaultRails[1].eval(s)), pchipPts);
const [branchW, branchH] = columns(vaultS.map(s => vaultRails[3].eval(s)), pchipPts);
// Rear wheel cap edge in plan and its lift above the shoulder, in metres.
const capSections = [[.938,.936,.000], [1.014,.946,.002], [1.10,.954,.004],
  [1.18,.958,.006], [1.28,.962,.009], [1.39,.964,.012], [1.46,.965,.017],
  [1.480,.964,.021], [1.499,.960,.024], [1.516,.951,.027], [1.537,.928,.030],
  [1.563,.896,.033], [1.589,.868,.035], [1.614,.848,.036], [1.641,.836,.037],
  [1.676,.829,.039], [1.714,.827,.040], [1.83,.835,.034], [1.96,.854,.018],
  [2.034,.871,.006], [2.10,.885,0]];
const [capW, capStep] = columns(capSections);
const capStart = capSections[0][0], capEnd = capSections.at(-1)[0];
const capOpen = s => sstep5(capStart, capStart + 0.065, s) * (1 - sstep5(capEnd - 0.055, capEnd, s));
const capLap = .042;
// The side elevation sees the near guard outside the vent. From 001 that
// breadth sits behind the mirror. Carry the measured 004 crown on this
// outboard roll while the inboard cap retains its head-on cross section.
const sideCrown = cubicPts([[.96,.632], [1.10,.720], [1.214,.757], [1.30,.7794],
  [1.388,.7991], [1.477,.8102], [1.538,.8129], [1.581,.8137], [1.614,.8127],
  [1.666,.8078], [1.722,.7982], [1.77,.7876], [1.83,.7703], [1.889,.7541],
  [1.948,.7330], [2.04,.685], [2.11,.639]]);
// Outside the open slit the wheel guard has its own, lower crown. The side
// and low rear views show a continuous arc above the wheel opening.
const guardRail = cubicPts([[1.05,.639], [1.13,.681], [1.20,.717], [1.27,.741],
  [1.34,.755], [1.41,.763], [1.48,.767], [1.55,.769], [1.62,.765],
  [1.68,.755], [1.74,.741], [1.80,.730], [1.88,.718], [1.96,.701], [2.08,.648]]);
function wheelShoulderHeight(s, w) {
  const h = deckHeight(s, w), open = capOpen(s);
  if (!open) return h;
  const lip = capW.eval(s), outside = deckWidth(s);
  const cross = sstep5(lip, outside, w);
  const sideRelief = lerp(.25, .69, sstep5(1.48, 1.70, s));
  const depth = capStep.eval(s) * open;
  const shoulder = h - depth * lerp(1, sideRelief, cross);
  const fair = sstep5(1.08, 1.25, s) * (1 - sstep5(1.94, 2.085, s));
  const width = outside - lip, t = Math.max(0, (w - lip) / width), b = 1 - t;
  const lap = Math.max(0, lip - w);
  const inner = deckHeight(s, lip) - depth - .12 * lap + .003 * sstep5(.016, capLap, lap);
  const outer = guardRail.eval(s);
  const guard = lerp(shoulder, b * b * (1 + 2 * t) * inner + t * t * (3 - 2 * t) * outer
    + width * t * b * (.12 * b + .55 * t), fair);
  if (w <= .951 || s <= 1.00 || s >= 2.09) return guard;
  const crest = outside - .017;
  const side = sstep5(1.00, 1.10, s) * (1 - sstep5(1.98, 2.09, s)) * sstep5(.951, crest, w);
  const roll = .009 * (Math.max(0, w - crest) / .017) ** 2;
  return lerp(guard, sideCrown.eval(s) - roll, side);
}
// The fixed liner sits beneath the receiving panel, including its inboard
// overlap below the wheel cover. Its rolled edge stays visible in 006/008.
function rearLinerCeiling(s, w) {
  const open = capOpen(s);
  if (!open) return deckHeight(s, w);
  const lip = capW.eval(s), start = lip - capLap * open;
  return lerp(deckHeight(s, w), wheelShoulderHeight(s, w) - .002 * open,
    sstep5(start - .022, start, w));
}
// The forebody exit is a lateral aperture beneath the uninterrupted waist.
// Only at the rear-wheel tunnel does the vented shell leave the upper deck.
const bladeSectionsAt = new Map();
function bladeSection(s) {
  if (bladeSectionsAt.has(s)) return bladeSectionsAt.get(s);
  const at = clamp(s, vaultS[0], vaultS.at(-1)), fork = sstep5(.30, .51, s);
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
  return h - louvreFall(s, w);
}
const blade = analyticSurface((s, w) => [s, w, bladeZ(s, w)], 0.0006, 0.0005);

function addLowerBlade(mesh) {
  const holes = LOUVRES.map(louvrePolygon);
  const sGrid = linspace(FOREBODY_AFT_S, 1.061, 260);
  const loops = emitCutDeck(mesh, blade, sGrid, linspace(0.50, 1.0, 82),
    s => { const p = bladeSection(s); return [p.wi, p.wt]; }, holes, ZONE.PAINT);
  for (let i = 0; i < loops.length; i++) {
    const depth = LOUVRES[i][6];
    emitTrimFlange(mesh, blade, loops[i], {
      rollR: 0.0021, depth, zone: ZONE.PAINT, innerZone: ZONE.CARBON, rollSegs: 6, depthSegs: 3,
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
    const w = lerp(capW.eval(s) - capOpen(s) * capLap, deckWidth(s), t);
    return [s, w, wheelShoulderHeight(s, w)];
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
    const topW = deckWidth(s), topH = wheelShoulderHeight(s, topW), t = clamp(u, 0, 1);
    const rise = sstep5(0.14, 0.34, s), arch = sstep5(1.04, 1.17, s);
    const at = clamp(s, vaultS[0], vaultS.at(-1));
    const hem = lerp(topH, lerp(vaultMouth[1].eval(at), bottom.eval(Math.max(s, 1.04)), arch), rise);
    const hemW = lerp(topW, lerp(vaultMouth[0].eval(at), topW - 0.008, arch), rise);
    const sideRoll = .012 * (1 - Math.exp(-7 * t)) * (1 - t) ** 2 * rise;
    const shoulderSlope = (topH - wheelShoulderHeight(s, topW - .001)) / .001;
    const w = lerp(topW, hemW, t * t) + sideRoll;
    const fade = sstep5(2.00, END, s);
    const side = [s, lerp(w, exitSideWidth(topW, t), fade),
      lerp(lerp(topH, hem, t * t * (2 - t)) + sideRoll * shoulderSlope, lerp(topH, hem, t), fade)];
    const wrap = rise * (1 - sstep5(.96, 1.13, s));
    if (!wrap) return side;
    // In 003 the roof curls into the mouth and down its rear jamb. Follow
    // the roof tangent over the edge, then turn inboard into the vault.
    const drop = Math.max(0, topH - hem);
    const out = Math.min(.019, drop * .40), back = Math.min(.055, drop * .42);
    const slope = (topH - deckHeight(s, topW - .001)) / .001;
    const inner = vaultInside.map(rail => rail.eval(at));
    const underSlope = clamp((inner[1] - hem) / Math.min(-.003, inner[0] - hemW), -1, 1);
    const a = 1 - t, b = 3 * a * t;
    const sw = a ** 3 * topW + b * (a * (topW + out) + t * (hemW + back)) + t ** 3 * hemW;
    const sh = a ** 3 * topH + b * (a * (topH + out * slope) + t * (hem + back * underSlope)) + t ** 3 * hem;
    return [s, lerp(side[1], sw, wrap), lerp(side[2], sh, wrap)];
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
  emitSurface(mesh, duct, vaultS, linspace(0, 1, 20), { zone: (_s, t) => t < .65 ? ZONE.PAINT : ZONE.CARBON, ao: .65 });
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

export { addSidepods, deckWidth, deckHeight, baseDeckHeight, tailExitSide, rearLinerCeiling, rearLinerInnerWidth };
