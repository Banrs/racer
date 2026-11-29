// The clamshell splits in two behind the door. The upper branch rises over
// the rear wheel; the vented lower blade continues down into the floor.
import { ZONE } from '../../carslot.js';
import { CubicSpline1D, NurbsCurve, UniformField, analyticSurface, clamp, cubicPts, emitSurface, emitSweep, emitThickSurface, emitTrimFlange, lerp, linspace, pchipPts, sstep5, vAdd, vLerp, vScale } from './cad.js';
import { FOREBODY_AFT_S, PKG, greenhouseEdge } from './package.js';
import { forebodyDeckHeight, forebodyExitProfile, forebodyJoin } from './forebody.js';
import { exitRoofHeight, exitRoofWeight } from './frontFender.js';
import { floorCrest } from './floor.js';
import { CLAM_SECTIONS, CLAM_KNOTS, INBOARD_CLAM, VAULT, VAULT_KNOTS } from './bodySections.js';
import { REAR_BAY, REAR_DIE } from './rearBayFit.js';
import { emitCutDeck } from './deckMesh.js';
import { skinHeight } from './skin.js';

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
const tailWidth = .971;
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
  const ds = s - FOREBODY_AFT_S;
  const advance = lerp(.026 * (1 - Math.exp(-ds / .026)), ds, sstep5(.64, .80, w));
  const front = jointH.eval(t) + advance * jointDs.eval(t);
  const sillRise = sill.h - jointH.eval(0) - advance * jointDs.eval(0);
  return lerp(front + sillRise * (1 - t) ** 2, h, k);
}
function baseDeckHeight(s, w) {
  const k = sstep5(FOREBODY_AFT_S, -0.67, s);
  let h = deckSection(s).eval(w);
  if (s > 1.86) {
    const fade = sstep5(1.86, END, s) * sstep5(0, 0.027, w - greenhouseEdge(s).w);
    h += fade * (exitCrown.eval(clamp(w, 0.141, tailWidth)) - deckSection(END).eval(w));
  }
  const belt = exitRoofWeight(s, w);
  if (belt) h = lerp(h, exitRoofHeight(s, w), belt);
  return k < 1 ? frontSectionHeight(s, w, h, k) : h;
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
    return [s + sign * [.010, .009, .010, .011, .013][i] * bell ** .48, w];
  }));
  return [...sides[0], ...sides[1].reverse().slice(1, -1)];
});
// The strip of rear paint visible above the front fender in 001 is the
// crown of the rear wheel cover. These transverse heights follow that strip
// at its high station. 005 locates the slit across the crown, while 006/008
// show the upper skin continuing over the recessed outboard wheel shoulder.
// 006 sees the raised cover over the guard; 008 and 013 see the same sheet
// turning into the extractor bank. There is one crest, inside the slit,
// rather than a second raised bead running around the outside of the tyre.
const haunchStations = [
  // Station, then toe breadth/height, lip breadth/height and crest height.
  [.50,.571,.575,.622,.577,.578], [.76,.568,.578,.617,.585,.600],
  [.98,.578,.558,.609,.598,.651], [1.18,.598,.572,.619,.636,.727],
  [1.35,.610,.607,.623,.657,.774], [1.46,.614,.615,.624,.660,.793],
  [1.58,.616,.630,.630,.678,.799], [1.72,.622,.637,.646,.679,.792],
  [1.85,.632,.639,.664,.663,.769], [2.01,.648,.637,.685,.651,.705],
  [2.16,.661,.628,.710,.634,.643],
];
const haunchRails = haunchStations[0].slice(1).map((_,j) => cubicPts(haunchStations.map(row => [row[0],row[j+1]])));
const innerSlick = pchipPts([[.625,.314], [.635,.317], [.640,.329], [.645,.3365], [.650,.354], [.660,.361], [.680,.364], [.760,.365]]);
const haunchCache = new Map();
function crownHeight(s, w) {
  let section = haunchCache.get(s);
  if (!section) {
    const [toe, foot, lip, edge, peak] = haunchRails.map(rail => rail.eval(s));
    const shoulder = lip + .023;
    const radius = innerSlick.eval(clamp(shoulder, .625, .760));
    const rubber = PKG.tyreR.radius + Math.sqrt(Math.max(0, radius*radius - (s-PKG.sRear)**2)) + .023;
    const rise = Math.max(.002, peak-edge);
    // Send a single course over the tyre shoulder. Keeping the foot and
    // lip on their photographic stations preserves the inclination of the
    // bank as it turns away across the five mouths in 007, 008 and 013.
    const points = [[toe-.092, foot-.009], [toe-.026, foot-.007], [toe,foot],
      [lip,edge], [shoulder,Math.max(edge+.45*rise,rubber)], [lip+.134,peak-.11*rise],
      [.890,peak], [.972,peak-.065*rise], [1.030,peak-.22*rise]];
    section = pchipPts(points);
    if (haunchCache.size >= 128) haunchCache.clear();
    haunchCache.set(s, section);
  }
  return section.eval(w);
}
// Foot of the shoulder bank on the right-hand side, in metres [s, w, h]. Forward of the junction near s = .43 it
// is the shut line between the bank and the gilled waist; aft of it the level split line that runs back to the
// front corner of the suspension opening. Each point is where the vertical through the line in plan 005 meets the
// same line in 008; the side elevation 004 gives the same heights within 8 mm between s = -.27 and .25. The
// oblique 007 camera disagrees by several centimetres here and was not used.
const BANK_FOOT = [[-.62,.602,.672], [-.45,.603,.671], [-.27,.602,.666], [-.14,.607,.656], [0,.609,.647],
  [.10,.610,.635], [.20,.614,.617], [.28,.622,.599], [.34,.631,.586], [.40,.640,.577], [.47,.645,.570],
  [.55,.640,.566], [.62,.628,.564], [.70,.607,.562], [.85,.570,.557], [1.01,.531,.550], [1.10,.509,.546]];
// The shut line itself turns sharply outboard around the end of the gilled panel near s = .43; the skin under it
// does not, so between s = .28 and .62 the rail cuts that corner and takes the bank's own height there.
const footW = cubicPts(BANK_FOOT.map(p => [p[0], p[1]])), footH = cubicPts(BANK_FOOT.map(p => [p[0], p[2]]));
const BANK_S0 = -.62, BANK_S1 = 1.35;
// The last run crosses the front of the suspension opening, where little of the skin is left to carry the change.
const bankWeight = s => sstep5(BANK_S0, -.30, s) * (1 - sstep5(.95, BANK_S1, s));
// One section from the canopy sill to the foot: full at the sill, steepest at mid height, arriving on the tangent
// of whatever lies outboard. In the photographs the bank carries a single broad highlight from the door to the
// suspension opening, and the horizon of the silver in 004 is the sill itself, so nothing rises above it.
function bankHeight(s, w) {
  const root = greenhouseEdge(s), wf = footW.eval(s), hf = footH.eval(s);
  const chord = (bladeHeight.eval(s) - hf) / Math.max(.05, bladeWidth.eval(s) - wf);
  const valley = sstep5(.26, .42, s), footSlope = lerp(chord, 0, valley);
  if (w <= wf) {
    const span = Math.max(.01, wf - root.w), t = clamp((w - root.w) / span, 0, 1), b = 1 - t;
    const sillSlope = .30 * (hf - root.h) / span;
    return b * b * (1 + 2 * t) * root.h + t * t * (3 - 2 * t) * hf + span * t * b * (b * sillSlope - t * footSlope);
  }
  // Ahead of the junction the gilled waist continues the foot tangent to its outer roll.
  const straight = hf + footSlope * (w - wf);
  if (!valley) return straight;
  // Behind it the floor of the valley rises into the leading face of the rear haunch.
  const reach = .16, x = (w - wf) / reach;
  const old = formerDeckHeight(s, w);
  if (x >= 1) return lerp(straight, old, valley);
  const at = formerDeckHeight(s, wf), slope = (formerDeckHeight(s, wf + .002) - at) / .002;
  const settled = old + (hf - at) * (1 - sstep5(0, 1, x)) + (footSlope - slope) * reach * x * (1 - x) ** 3;
  return lerp(straight, settled, valley);
}
function priorDeckHeight(s, w) {
  const k = bankWeight(s);
  if (!k) return formerDeckHeight(s, w);
  return k === 1 ? bankHeight(s, w) : lerp(formerDeckHeight(s, w), bankHeight(s, w), k);
}
// The deck is the car's top skin (skin.js), pressed in behind each extractor mouth. The skin was solved through
// the canopy's sill; what is left between them, a fraction of a millimetre, is taken up beside the sill.
function deckHeight(s, w) {
  const root = greenhouseEdge(s);
  const seat = (root.h - skinHeight(s, root.w)) * (1 - sstep5(0, .06, w - root.w));
  return skinHeight(s, w) + seat - extractorPress(s, w);
}
function formerDeckHeight(s, w) {
  const stock = clamPressHeight(s, w);
  const run = sstep5(.50, .94, s) * (1 - sstep5(1.96, END, s));
  if (!run) return stock;
  const fair = run * sstep5(.468, .573, w);
  if (!fair) return stock;
  return lerp(stock, crownHeight(s, w), fair);
}
// Each extractor mouth is pressed 10 mm into the bank behind its turned lip.
function extractorPress(s, w) {
  let press = 0;
  for (const [toe, shoulder] of extractorGuides) {
    if (s < toe[0]-.02 || s > shoulder[0]+.09 || w <= toe[1] || w >= shoulder[1]) continue;
    const q = (w-toe[1]) / (shoulder[1]-toe[1]), flare = Math.sin(Math.PI*q);
    const d = s - (lerp(toe[0],shoulder[0],q)-.006*flare);
    press += .010 * flare * sstep5(-.006,.010,d) * (1-sstep5(.010,.086,d));
  }
  return press;
}
// 003 and 006 see past the outer wheel exit to the wing stay. Carry that
// setback around the entire corner; the centre of the tail stays in place.
const tailStation = (s, w) => s - .099 * sstep5(1.76, END, s) * sstep5(.66, .96, w);
const deck = analyticSurface((s, w) => [tailStation(s, w), w, deckHeight(s, w)], .0006, .0005);

function exitSideWidth(w, t) {
  return w - 0.0055 * t * t + 0.0060 * Math.sin(Math.PI * t);
}
function tailExitSide(t) {
  // In 003/006 the bottom of the painted exit is forward of the wing.
  // In 009 its rearward projection nearly coincides with the forward blade.
  return [tailStation(END, tailWidth) - .014 * t * t, exitSideWidth(tailWidth, t),
    lerp(deckHeight(END, tailWidth), .432, t)];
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
  [-.116, .025, .674, .868, .055, .025, .042],
  [ .048, .160, .686, .853, .059, .032, .046],
  [ .221, .316, .706, .852, .063, .039, .051],
  [ .383, .463, .715, .840, .064, .041, .050],
  [ .533, .595, .705, .809, .053, .032, .041],
  [ .664, .734, .680, .782, .053, .027, .036],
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
    // The cut exposes the return, but the surrounding silver blade in 004
    // carries one long highlight. Ease the recess into that sheet at both tips.
    const amplitude = depth * envelope ** 1.4;
    const recovery = 1 - Math.max(0, s - aft) / .138;
    drop += amplitude * sstep5(fore, aft, s) * recovery ** 2;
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
// The fixed guard follows the same press, recessed beneath the free lip.
// Spreading the reveal across the guard keeps its transverse roll continuous.
function wheelShoulderHeight(s, w) {
  const h = deckHeight(s, w), open = capOpen(s);
  if (!open) return h;
  const d = w - capW.eval(s);
  const across = .5 * (d + Math.hypot(d,.006));
  return h - .80 * capStep.eval(s) * open * (.12 + .88*Math.exp(-across/.044));
}
// In 003 the wheel guard turns down towards the arch well before its
// maximum breadth. 006 sees this roll underneath the raised inboard cover.
const guardForm = s => sstep5(.53, 1.18, s) * (1 - sstep5(1.91, END, s));
const guardInset = s => .048 * guardForm(s);
const guardStartW = s => deckWidth(s) - guardInset(s);
const guardDrop = s => .071 * guardForm(s);
function guardArcHeight(s, fraction) {
  const start = guardStartW(s), h = wheelShoulderHeight(s, start);
  const slope = (h - wheelShoulderHeight(s, start - .001)) / .001;
  const x = clamp(fraction, 0, 1);
  return h + slope * guardInset(s) * x - guardDrop(s) * (1 - Math.sqrt(1 - x * x));
}
// The fixed liner sits beneath the receiving panel, including its inboard
// overlap below the wheel cover. Its rolled edge stays visible in 006/008.
function rearLinerCeiling(s, w) {
  const open = capOpen(s), inset = guardInset(s);
  if (inset && w > guardStartW(s)) return guardArcHeight(s, (w - guardStartW(s)) / inset) - .002 * open;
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
  const wo = bladeWidth.eval(s), wh = hemWidth.eval(s), hh = hemHeight.eval(s);
  const ho = lerp(bladeHeight.eval(s), exitRoofHeight(s, wo), exitRoofWeight(s, wo));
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
function bladeShoulder(s, u) {
  const { wo, ho, r, a } = bladeSection(s), angle = lerp(a, -Math.PI / 2, u);
  return [s, wo - r * (1 + Math.sin(angle)), ho + r * (Math.cos(angle) - Math.cos(a))];
}
function bladeFlank(s, u) {
  const { wo, ho, wh, hh, r, a } = bladeSection(s), angle = u * Math.PI / 2;
  const crest = ho - r * Math.cos(a);
  return [s, wh + (wo - wh) * Math.cos(angle), crest + (hh - crest) * Math.sin(angle)];
}
// Carry the cutoff's entire cross section along the exit belt. Transport
// just the difference in section; extrapolating the height of a moving
// point of maximum width made a visible dip even with the two edges joined.
const waistOffsets = (() => {
  const s = FOREBODY_AFT_S, section = bladeSection(s), edge = forebodyExitProfile(s);
  const index = edge.map((_, i) => i);
  const w = new CubicSpline1D(index, edge.map(p => p[1])), h = new CubicSpline1D(index, edge.map(p => p[2]));
  const crest = edge.reduce((best, p, i) => p[1] > edge[best][1] ? i : best, 0);
  const i = edge.findIndex(p => p[1] >= section.wt);
  const top = i - 1 + (section.wt - edge[i-1][1]) / (edge[i][1] - edge[i-1][1]);
  const bounds = [0, top, crest, edge.length - 1], samples = linspace(0, 1, 37);
  const roof = (s, q) => {
    const width = lerp(section.wi, section.wt, q);
    return [s, width, bladeZ(s, width)];
  };
  return [roof, bladeShoulder, bladeFlank].map((point, band) => {
    const offsets = samples.map(q => {
      const at = lerp(bounds[band], bounds[band+1], q), [, width, height] = point(s, q);
      return [w.eval(at) - width, h.eval(at) - height];
    });
    return [0, 1].map(k => new CubicSpline1D(samples, offsets.map(row => row[k])));
  });
})();
function continueExit(p, band, u) {
  const fade = 1 - sstep5(FOREBODY_AFT_S, FOREBODY_AFT_S + .16, p[0]);
  if (!fade) return p;
  const [dw, dh] = waistOffsets[band], q = clamp(u, 0, 1);
  return [p[0], p[1] + fade * dw.eval(q), p[2] + fade * dh.eval(q)];
}
const blade = analyticSurface((s, w) => {
  const p = [s, w, bladeZ(s, w)];
  if (s >= FOREBODY_AFT_S + .16) return p;
  const { wi, wt } = bladeSection(s);
  return continueExit(p, 0, (w - wi) / (wt - wi));
}, .0006, .0005);

function addLowerBlade(mesh) {
  const holes = LOUVRES.map(louvrePolygon);
  const sGrid = linspace(FOREBODY_AFT_S, 1.061, 260);
  const loops = emitCutDeck(mesh, blade, sGrid, linspace(0.50, 1.0, 82),
    s => { const p = bladeSection(s); return [p.wi, p.wt]; }, holes, ZONE.PAINT);
  for (let i = 0; i < loops.length; i++) {
    const depth = LOUVRES[i][6];
    emitTrimFlange(mesh, blade, loops[i], {
      rollR: .0024, depth: .012, zone: ZONE.PAINT, rollSegs: 6, depthSegs: 3,
    });
    emitPocketFloor(mesh, blade, loops[i], depth + .006);
  }

  const shoulder = analyticSurface((s, u) => continueExit(bladeShoulder(s, u), 1, u));
  emitSurface(mesh, shoulder, sGrid, linspace(0, 1, 12), { zone: ZONE.PAINT });
  const flank = analyticSurface((s, u) => continueExit(bladeFlank(s, u), 2, u));
  emitSurface(mesh, flank, sGrid, linspace(0, 1, 26), { zone: ZONE.PAINT });
  const under = analyticSurface((s, u) => {
    const t = clamp(u, 0, 1), { wh, hh, hi, innerW } = bladeSection(s);
    const root = continueExit([s, wh, hh], 2, 1);
    return [s, lerp(root[1], innerW, t), lerp(root[2], hi - .021, t * t * (2 - t))];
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
  // A narrow opening separates the overhanging wheel cover from the
  // extractor insert. In 013 it runs outside the five individual mouths.
  const slit = sign => linspace(0, Math.PI, 75).map(a => {
    const s = lerp(1.347,1.919,(1-Math.cos(a))/2);
    const edge = haunchRails[2].eval(s) + .007;
    return [s, edge + sign * .0023 * Math.sin(a)];
  });
  const reveal = [...slit(1), ...slit(-1).reverse().slice(1,-1)];
  const holes = [REAR_BAY, ...extractorHoles, reveal];
  const longs = [...linspace(FOREBODY_AFT_S, END, 190), capStart, capEnd].sort((a, b) => a - b);
  const widths = linspace(0.13, 1.04, 79);
  const bank = [...widths.filter(w => w < .571 || w > .698), ...linspace(.571, .698, 57)];
  const loops = emitCutDeck(mesh, deck, longs, s => s > 1.17 && s < 1.97 ? bank : widths,
    (s, mid) => [greenhouseEdge(s).w, mid > capStart && mid < capEnd ? capW.eval(s) : guardStartW(s)], holes, ZONE.PAINT);
  for (let i = 0; i < loops.length; i++) {
    const bay = i === 0;
    emitTrimFlange(mesh, deck, loops[i], {
      rollR: bay ? .0024 : i === holes.length-1 ? .0007 : .0018,
      depth: bay ? 0.019 : 0.013,
      zone: ZONE.PAINT, innerZone: ZONE.CARBON, rollSegs: bay ? 6 : 5, depthSegs: 2,
    });
  }
  const shoulder = analyticSurface((s, t) => {
    const w = lerp(capW.eval(s) - capOpen(s) * capLap, guardStartW(s), t);
    return [tailStation(s, w), w, wheelShoulderHeight(s, w)];
  });
  const edgeS = linspace(capStart, capEnd, 164);
  emitSurface(mesh, shoulder, edgeS, linspace(0, 1, 20), { zone: ZONE.PAINT });
  const hem = analyticSurface((s, v) => {
    const t = clamp(v, 0, 1), w = capW.eval(s), open = capOpen(s);
    const gauge = Math.min(0.0045, capStep.eval(s) * 0.58) * open;
    return [tailStation(s,w), w + 0.001 * open * Math.sin(Math.PI * t) - 0.006 * open * sstep5(0.67, 1, t),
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
    const open = guardForm(s);
    let rounded = null;
    if (open) {
      const start = guardStartW(s);
      if (t <= .5) {
        const across = Math.sin(Math.PI * t);
        rounded = [s, lerp(start, topW, across), guardArcHeight(s, across)];
      } else {
        const down = 2 * t - 1;
        rounded = [s, lerp(topW, hemW, down * down), lerp(guardArcHeight(s, 1), hem, down)];
      }
    }
    const sideRoll = .012 * (1 - Math.exp(-7 * t)) * (1 - t) ** 2 * rise;
    const shoulderSlope = (topH - wheelShoulderHeight(s, topW - .001)) / .001;
    const w = lerp(topW, hemW, t * t) + sideRoll;
    const fade = sstep5(2.00, END, s);
    let side = [s, lerp(w, exitSideWidth(topW, t), fade),
      lerp(lerp(topH, hem, t * t * (2 - t)) + sideRoll * shoulderSlope, lerp(topH, hem, t), fade)];
    const wrap = rise * (1 - sstep5(.96, 1.13, s));
    // In 003 the roof curls into the mouth and down its rear jamb. Follow
    // the roof tangent over the edge, then turn inboard into the vault.
    if (wrap) {
      const drop = Math.max(0, topH - hem);
      const out = Math.min(.019, drop * .40), back = Math.min(.055, drop * .42);
      const slope = (topH - deckHeight(s, topW - .001)) / .001;
      const inner = vaultInside.map(rail => rail.eval(at));
      const underSlope = clamp((inner[1] - hem) / Math.min(-.003, inner[0] - hemW), -1, 1);
      const a = 1 - t, b = 3 * a * t;
      const sw = a ** 3 * topW + b * (a * (topW + out) + t * (hemW + back)) + t ** 3 * hemW;
      const sh = a ** 3 * topH + b * (a * (topH + out * slope) + t * (hem + back * underSlope)) + t ** 3 * hem;
      side = [s, lerp(side[1], sw, wrap), lerp(side[2], sh, wrap)];
    }
    if (rounded) {
      side[1] -= guardInset(s) * (1 - t);
      side[2] += (wheelShoulderHeight(s, guardStartW(s)) - topH) * (1 - t);
      side = vLerp(side, rounded, open);
    }
    side[0] = tailStation(s, topW) - .014 * t * t * sstep5(1.84, END, s);
    return side;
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
    return [fr.p[0], w, Math.min(fr.p[2] + 0.013 * t, deckHeight(fr.p[0], w) - 0.010 * t)];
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

export { addSidepods, deckWidth, deckHeight, tailExitSide, tailStation, rearLinerCeiling, rearLinerInnerWidth };
