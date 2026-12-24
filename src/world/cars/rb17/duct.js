// The duct along the engine cover, its louvres and the fin on its crown (003, 004, 005, 008, 012).
import { ZONE } from '../../carslot.js';
import { analyticSurface, clamp, columns, emitLattice, emitTrimFlange, lerp, linspace, pchipPts, sstep5, vAdd, vScale } from './cad.js';
import { EDGES, edge, mirrored, weave } from './canopy.js';
import { DUCT_END, JOINT, WIDE, creaseEdge, crown, duct, onDuct } from './ductShape.js';
import { SCREW, addTurned } from './fittings.js';
import { EDGE, GAP } from './intake.js';
import { back, loop, panel, thin, through } from './outline.js';

const FRONT = JOINT + GAP / 2 + EDGE, COVER_EDGE = edge(.0010, .0028);

// Edge of the cover above the fixed pipe, in plan from 005 and met by 013 within 2 mm, and on along the hollow deck.
const roundPipe = through([
  [1581, 0], [1581.1, 20], [1582.2, 36], [1585, 51], [1590, 65.5], [1597, 76], [1606, 84.2], [1616, 90.6], [1628, 95.6], [1641, 99.4], [1655, 102.5],
  [1672, 105.1], [1690, 106.7], ...[1710, 1730, 1750].map(s => [s, 1000 * creaseEdge(s / 1000)]),
], { even: true });
const COLLAR = [...roundPipe, ...linspace(1.753, DUCT_END, 100).map(s => [s, creaseEdge(s)])].map(([s, w]) => onDuct(s, w, WIDE));
// Stations of the vertices that the duct shares with the deck beside it.
const FOOT = thin(duct, linspace(FRONT, DUCT_END, 900).map(s => [s, WIDE])).map(([s]) => s);

// ---- Louvres ----------------------------------------------------------------------------------------------------------
// A pocket on each side of the fin with three lips across it. Every blade starts deep under the lip ahead and rises to its own.
// Read off in 005 and met by 007, 008 and 012 within 2 mm: station and distance from the centre, mm, from the fin outwards.
const RIM = [
  [199, 11.2], [191, 11.8], [185, 14.2], [181.3, 19.2], [179.8, 28], [181.6, 42], [186.9, 64.4], [194.5, 83.7], [202.6, 95.5], [213.2, 104],
  [229.5, 110], [251.6, 114], [276, 116.6], [297, 118],
];
const outboard = pchipPts([[276, 116.6], [297, 118], [340, 119.9], [380, 121], [430, 121.6], [474, 121.8]]);
// The lips stop 8 mm short of the outer side and run out there into a channel that rises to the duct (005, 006). Stations from their
// foremost points.
const LIPS = [{ s: 239, spread: .985 }, { s: 298, spread: 1 }, { s: 358, spread: 1.018 }];
const LIP_SHAPE = [[21, 10.5], [8, 14.8], [2.8, 17.6], [.5, 22], [0, 29], [1.9, 42], [8, 65], [14.5, 83.5], [21.5, 95], [31, 103.6], [43, 108.2], [57, 109.8]];
function lipLine({ s, spread }) {
  const lip = LIP_SHAPE.map(([aft, w]) => [s + aft, w * lerp(1, spread, sstep5(30, 100, w))]), side = s + 75;
  return [...lip, [s + 68, (lip.at(-1)[1] + outboard.eval(side)) / 2 + .8], [side, outboard.eval(side) + .5]];
}
// The last blade ends here, flush with the duct.
const END = [
  [436, 11.2], [436, 13], [436, 16], [436, 21], [436, 29], [436.5, 43], [438, 66], [441, 85], [444.5, 97],
  [449, 106.5], [455, 112], [462, 115.4], [468, 118.6], [474, 121.8],
];
// Every line has fourteen points: x counts them from the fin outwards, and a blade runs from one line to the next at the same x.
const lines = [RIM, ...LIPS.map(lipLine), END].map(line => columns(line.map(([s, w], k) => [k, s / 1000, w / 1000])));
const lineAt = (i, x) => onDuct(...lines[i].map(c => c.eval(x)));

// How far each blade's rear edge and its bed under the lip ahead lie below the arch (007, 008, 012), and the floor of the channel.
const BLADES = [{ sink: .0090, bed: .016 }, { sink: .0065, bed: .021 }, { sink: .0035, bed: .019 }, { sink: 0, bed: .016 }], LAST = BLADES.length - 1;
const channel = pchipPts([[.200, .0095], [.250, .0094], [.300, .0084], [.340, .0064], [.380, .0038], [.410, .0018], [.440, .0005], [.474, 0]]);
const LIP_ENDS = 11.2, lipRunsOut = x => sstep5(9.2, LIP_ENDS, x), bedRises = x => sstep5(8, LIP_ENDS, x);
const ACROSS = [0, .6, 1.2, 1.8, 2.4, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10, 10.4, 10.8, LIP_ENDS, 12, 13];

// The opening in the duct: round the front, along the outer side, back along the end of the last blade and forward beside the fin.
const POCKET = (() => {
  const dense = (from, to, w) => linspace(from, to, 60).map(s => onDuct(s / 1000, w(s) / 1000));
  const front = linspace(0, RIM.length - 1, 260).map(x => lineAt(0, x)), end = ACROSS.map(x => lineAt(LAST + 1, x));
  const inner = dense(RIM[0][0], END[0][0], () => RIM[0][1]), outer = dense(RIM.at(-1)[0], END.at(-1)[0], s => outboard.eval(s));
  return [...loop(duct, [back(front), 'rim'], [inner, 'rim']), ...end.slice(0, -1).map(p => [...p, 'end']), ...loop(duct, [back(outer), 'rim'])];
})();
// The rim is fuller beside the fin; the lips thin out where they end.
const deepEdge = { ...edge(0, 0, 3), aoStart: .96, aoEnd: .05 };
const RIM_EDGE = { ...deepEdge, depth: .0210, rollR: ([, w]) => lerp(.0036, .0024, sstep5(.014, .030, w)) };
const LIP_EDGE = { ...deepEdge, depth: .0160, rollR: ([, w]) => lerp(.0017, .0002, sstep5(.103, .110, w)), mirror: false };

// Blade i as a surface: u from under the lip ahead (0) to its own rear edge (1), x across.
const TUCK = .007;                           // how far it reaches in under that lip
function bladeSurface(i) {
  const { sink, bed } = BLADES[i], rises = i === LAST ? 2 : 1.45;
  return analyticSurface((u, x) => {
    const a = lineAt(i, x), b = lineAt(i + 1, x), s = lerp(a[0] - TUCK * (1 - lipRunsOut(x)), b[0], u), { p, n } = duct.frame(s, lerp(a[1], b[1], u));
    const atLip = lerp(sink, channel.eval(s), lipRunsOut(x)), atBed = lerp(bed, channel.eval(s), bedRises(x));
    return vAdd(p, vScale(n, -lerp(atLip, atBed, Math.max(0, 1 - u) ** rises)));
  }, 2e-3, 2e-2);
}
function addBlade(mesh, i) {
  const blade = bladeSurface(i), rows = linspace(0, 1, i === LAST ? 10 : 7);
  const shade = (_, k, j) => lerp(lerp(.12, .96, sstep5(0, .7, rows[k])), .8, bedRises(ACROSS[j]));
  emitLattice(mesh, rows.map(u => ACROSS.map(x => blade.frame(u, x))), { zone: ZONE.CARBON, ao: shade, mirror: false });
  if (i === LAST) return;
  const lip = ACROSS.filter(x => x <= LIP_ENDS).map(x => ({ u: 1, v: x }));
  emitTrimFlange(mesh, blade, { closed: false, pts: lip }, LIP_EDGE);
}

// ---- The duct ---------------------------------------------------------------------------------------------------------
const FLUSH_SCREW = onDuct(.148, .0985).map(x => 1000 * x);   // either side of the fin, just aft of the joint (004, 005, 012)
function addDuct(mesh) {
  const middle = linspace(FRONT, COLLAR[0][0], 700).map(s => [s, 0]), front = linspace(WIDE, 0, 400).map(v => [FRONT, v]);
  const outer = loop(duct, [middle, 'middle'], [COLLAR, 'collar'], [front, 'seam']);
  outer.splice(outer.findIndex(([, , tag]) => tag === 'seam'), 0, ...back(FOOT).slice(0, -1).map(s => [s, WIDE, 'foot']));
  mirrored(mesh, () => {
    panel(mesh, duct, { outer, holes: [POCKET] }, { ...weave, edges: { seam: EDGES.seam, collar: COVER_EDGE, rim: RIM_EDGE } });
    BLADES.forEach((_, i) => addBlade(mesh, i));
    addTurned(mesh, FLUSH_SCREW, SCREW, 12, duct);
  });
}

// ---- Fin --------------------------------------------------------------------------------------------------------------
// Station and height of its upper edge.
const finTop = pchipPts([
  [.146, 1.0738], [.170, 1.0782], [.250, 1.0830], [.350, 1.0893], [.450, 1.0936], [.550, 1.0970], [.650, 1.0995], [.750, 1.1014], [.850, 1.1030], [.940, 1.1041],
  [1.00, 1.1044], [1.067, 1.1038], [1.12, 1.1026], [1.155, 1.1005], [1.187, 1.0965], [1.217, 1.0900], [1.261, 1.0708], [1.305, 1.0407], [1.3495, .9999],
  [1.420, .9324], [1.491, .8638], [1.5525, .8040], [1.565, .7965],
]);
const [FIN_START, FIN_END] = [.146, 1.565];
// The fin stands in a hollow foot that is 19 to 20 mm across in 005, 008 and 012.
const HALF = .0024, ROOT = .0074;

// Stations and heights of the fin's sections. Between the stations where its top bends, the top is straight and the foot follows the
// crown, which bends more over the louvres.
const FIN_STATIONS = [
  ...[0, .002, .006, .014, .028, .046].map(d => FIN_START + d), ...linspace(.21, .95, 8),
  1.02, 1.08, 1.12, 1.15, 1.175, 1.2, 1.225, 1.25, 1.28, 1.31, 1.35, 1.40, 1.45, 1.50, 1.535,
  ...[.012, .006, .002, 0].map(d => FIN_END - d),
];
function finRows() {
  return FIN_STATIONS.flatMap((s, i) => {
    const from = FIN_STATIONS[i - 1] ?? s, pieces = Math.max(1, Math.ceil((s - from) / (from < .55 ? .04 : .11)));
    return linspace(0, 1, pieces + 1).slice(1).map(t => ({ s: lerp(from, s, t), peak: lerp(finTop.eval(from), finTop.eval(s), t) }));
  });
}
// Half of a section, from the edge of its foot on the crown up to the rounded top. At both ends the fin shrinks away on an arc.
function finSection({ s, peak }) {
  const arc = (d, length) => Math.sqrt(1 - clamp(1 - d / length, 0, 1) ** 2), k = Math.max(.06, arc(s - FIN_START, .028) * arc(FIN_END - s, .012));
  const base = crown.eval(s) - .0003, height = Math.max(.0004, peak - base) * k, half = HALF * k;
  const root = Math.min(ROOT, .65 * height), cap = Math.min(.0022 * k, .25 * height);
  const foot = [0, .22, .52, .86, 1.21, Math.PI / 2].map((a, i) => {
    const w = half + root * k * (1 - Math.sin(a)), { p, n } = duct.frame(...onDuct(s, w)), h = p[2] - .0001;
    return i ? [s, w, h + root * (1 - Math.cos(a))] : { p: [s, w, h], n };
  });
  const top = [0, .8, Math.PI / 2].map(a => [s, half * Math.cos(a), base + height - cap + cap * Math.sin(a)]);
  return [...foot, ...top];
}
function addFin(mesh) {
  const ao = (_, i, j) => lerp(.82, .98, sstep5(0, 4, j));
  mirrored(mesh, () => emitLattice(mesh, finRows().map(finSection), { flip: true, zone: ZONE.CARBON, ao, mirror: false }));
}

export { COLLAR, COVER_EDGE, FOOT, addDuct, addFin };
