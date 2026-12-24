// The painted skins of the Arête: front clip, bonnet, doors, rear quarters and canopy, cut from the sheets of form.js.
// Every cut line is drawn in one view: from above [s, w], from the side [s, h] or from the front [w, h], all in metres.
import { ZONE } from '../../carslot.js';
import { BicubicSurface, chordLengths, linspace, lerp, clamp, sstep } from '../rb17/cad.js';
import { CANOPY, DOORS, FASCIA, NOSE, TAIL } from './form.js';
import { bend } from './aero.js';
import { curve, drawn, drawPanels, panel, place, rounded, straight } from './cuts.js';

const { PAINT, ACCENT, GLASS, TRIM, CARBON } = ZONE;

// ---- Where the canopy meets the body ----------------------------------------------------------------------------------------

const sheetAt = s => (s < -.9 ? NOSE : s < .5 ? DOORS : TAIL);
const bodyFrame = (s, w) => { const sheet = sheetAt(s); return sheet.frame(...place(sheet, 'plan', s, Math.abs(w))); };
const bodyHeight = (s, w) => bodyFrame(s, w).p[2];

// The line on the canopy at which it lies `above` the body, from the middle of the visor to the ends of the buttresses.
function meeting(above) {
  const gap = (u, v) => { const { p } = CANOPY.frame(u, v); return p[2] - bodyHeight(p[0], p[1]) - above; };
  const zero = (f, a, b) => { for (let k = 0; k < 40; k++) { const m = (a + b) / 2; if (f(m) > 0) b = m; else a = m; } return (a + b) / 2; };
  // Along the foot of the visor the line runs across the car, and is found column by column; from the pillars on, station by station.
  const line = linspace(0, .50, 26).map(v => [zero(u => gap(u, v), -1.22, -.80), v]), start = line.at(-1)[0];
  for (const u of [...linspace(start, start + .10, 6).slice(1), ...linspace(start + .13, 1.9, 58)]) {
    // the first crossing on the way down from the crest of this station
    let high = 0;
    for (const v of linspace(0, .55, 12)) if (gap(u, v) > gap(u, high)) high = v;
    if (gap(u, high) <= 0) break;
    line.push([u, zero(v => gap(u, v), 1, high)]);
  }
  return line;
}
const BASE = meeting(0).map(([u, v]) => ({ u, v, ...CANOPY.frame(u, v) }));
const SKIRT = meeting(-.014);                                   // the canopy goes on this far under the body
// The body's edge inside the canopy, in plan.
const INNER_EDGE = BASE.map(({ p }, i) => {
  const a = BASE[Math.max(i - 1, 0)].p, b = BASE[Math.min(i + 1, BASE.length - 1)].p, l = Math.hypot(b[0] - a[0], b[1] - a[1]);
  return i ? [p[0] + (b[1] - a[1]) / l * .024, p[1] - (b[0] - a[0]) / l * .024] : [p[0] + .024, 0];
});
// The stretch of a plan line between two values of s.
function stretch(line, from, to) {
  const at = s => { const i = Math.max(1, line.findIndex(q => q[0] >= s)), a = line[i - 1], b = line[i]; return [s, lerp(a[1], b[1], (s - a[0]) / (b[0] - a[0]))]; };
  const [low, high] = from < to ? [from, to] : [to, from], part = [at(low), ...line.filter(q => q[0] > low + .004 && q[0] < high - .004), at(high)];
  return from < to ? part : part.reverse();
}
const inside = (from, to) => drawn('', 'plan', stretch(INNER_EDGE, from, to));

// ---- Cut lines ----------------------------------------------------------------------------------------------------------------

// Arches: upright below the hub, round above it.
const RF = .366, HF = .350;
const roundWheel = a => [-1.35 + RF * Math.cos(a), HF + RF * Math.sin(a)], ARCH_F = [...linspace(2.70, 0, 13).map(roundWheel), [-.983, .25], [-.984, .152]], ARCH_R = [[.968, .166], [.967, .265], ...linspace(Math.PI, .36, 15).map(a => [1.35 + .382 * Math.cos(a), .365 + .382 * Math.sin(a)])];
// Behind the rear wheel the skin is cut away up to the tail.
const TAIL_END = 2.10, tailEdge = h => { let a = 0, b = 1; for (let k = 0; k < 40; k++) { const m = (a + b) / 2; if (TAIL.frame(TAIL_END, m).p[2] > h) a = m; else b = m; } return TAIL.frame(TAIL_END, a).p; };      // the tail's edge, and its place at a height
const CORNER = [ARCH_R.at(-1), [1.7125, .4885], [1.7225, .4800], [1.7400, .4775], [1.80, .4815], [1.88, .4890], [1.94, .4965], (([s]) => [s, .504])(tailEdge(.504))];
// Below that edge the body is drawn in to the diffuser, so that the tyre stands free: its foot, and its width at a height.
const UNDER = .3495, underFoot = s => lerp(.700, .786, clamp((s - 1.70) / .26, 0, 1)), cutAt = s => { const i = Math.max(1, CORNER.findIndex(q => q[0] >= s)), [a, b] = [CORNER[i - 1], CORNER[i]]; return s > CORNER.at(-1)[0] ? CORNER.at(-1)[1] : lerp(a[1], b[1], (s - a[0]) / (b[0] - a[0])); };
const undercut = (s, h) => { const top = cutAt(s); return lerp(underFoot(s), TAIL.frame(...place(TAIL, 'side', s, top)).p[1], clamp((h - UNDER) / (top - UNDER), 0, 1)); };
const ARCH_NOSE = [[-1.718, .112], [-1.7165, .20], [-1.717, .30], [-1.7155, .36], [-1.7025, .43], [-1.687, .487]];                    // on the fascia
const onEdge = s => [s, stretch(INNER_EDGE, s, s + .001)[0][1]];              // the point of the inner edge at s
const EDGE_F = -.905, EDGE_Q = .43;                             // where fender and quarter start and end on the shoulder
const FENDER_A = -.800, LID_B = -.905;                        // where the shut lines of door sheet and bonnet reach the canopy
const FENDER_TOP = [onEdge(FENDER_A), [-.822, .72], [-.858, .82], [EDGE_F, .911]];
const FENDER_END = [[EDGE_F, .911], [-.908, .945], [-.911, .975]];
const FENDER_SIDE = [[-.911, .6784], [-.912, .60], [-.914, .50], [-.918, .40], [-.924, .28], [-.930, .152]];
const LID = [[-2.030, 0], [-2.028, .14], [-2.020, .28], [-2.004, .385], [-1.975, .438], [-1.925, .466], [-1.84, .486], [-1.60, .518], [-1.35, .545], [-1.15, .562], [-1.0, .566], onEdge(LID_B)];
// The radiator's outlet: a recess that widens aft, its rear wall rolling up into the bonnet (shell.js addRecess).
const OUTLET = curve(bend([[-1.745, 0], [-1.722, .292, .045], [-1.292, .412, .045], [-1.262, 0]]).flatMap((p, i, all) => (i ? curve([all[i - 1], p], .02).slice(1) : [p])), .012);
const LAMP = [[-2.140, .560, .006], [-2.092, .720, .30], [-2.018, .862, .020], [-1.800, .884, .006], [-1.955, .806, .20], [-2.062, .690, .20]];
// Over the front wheel the skin swells into scales, each over a slot through which the wheel house breathes out. A scale runs from `from`
// for `long`, the next `step` behind it, between the half widths `inner` and `outer`; its lip is an arc that trails outward.
const SCALES = { count: 4, from: -1.575, step: .114, long: .120, inner: .630, outer: .935, lift: .026 };
const scaleLip = (k, x) => SCALES.from + k * SCALES.step + SCALES.long - .034 * (2 * x - 1) ** 2 + .020 * (x - .5), scaleAcross = x => lerp(SCALES.inner, SCALES.outer, x);
const SLOTS = [...Array(SCALES.count).keys()].map(k => [[.24, -.050], [.78, -.050], [.78, -.010], [.24, -.010]].map(([x, d]) => [scaleLip(k, x) + d, scaleAcross(x), .008]));
const VENTS = [[-1.545, .690, .010], [-1.535, .880, .010], [-1.090, .882, .010], [-1.100, .692, .010]];          // the walls round the slots, below the skin
// The cabin breathes through a flush inlet in the roof, of the outline NACA found for them: [share of the length, half width].
const INLET = { from: -.125, long: .300, half: .060 }, NACA = [[0, .083], [.05, .12], [.10, .16], [.20, .205], [.30, .255], [.40, .325], [.50, .42], [.60, .51], [.70, .62], [.80, .75], [.90, .895], [1, 1]];
const INTAKE = bend([[0, .372], [.640, .366, .030], [.768, .318, .022], [.660, .204, .034], [0, .198]]);

const DOOR_A = -.715, DOOR_B = .355;
const DOOR_LINE = [[DOOR_A, .690], [-.738, .64], [-.752, .56], [-.764, .44], [-.772, .33], [-.768, .255], [-.740, .212], [-.68, .198], [-.42, .194], [-.02, .194], [.10, .197], [.165, .210], [.200, .245], [.232, .32], [.270, .43], [.305, .54], [.336, .65]];
const DOOR_FRONT = [onEdge(DOOR_A), [-.722, .82], [-.731, .885], [-.740, .940]];
const LIP_TOP = [onEdge(EDGE_Q), [.436, .79], [.440, .86], [.441, .906]];
const LIP = [[.4425, .766], [.4455, .748], [.452, .726], [.472, .690], [.520, .630], [.572, .565], [.604, .510], [.610, .455], [.590, .395], [.548, .315], [.500, .235], [.462, .175], [.446, .152]];

// ---- Panels ---------------------------------------------------------------------------------------------------------------------

const join = (...parts) => surface => { const all = parts.map(p => p(surface)); return [all[0][0], all.flatMap(([, q], i) => (i ? q.slice(1) : q))]; };
const BROW = -2.30;
// Where the front arch runs into the brow, as a share of the way across.
const ARCH_START = (() => { let best = 1, least = 9; for (const v of linspace(.8, 1, 400)) { const { p } = NOSE.frame(BROW, v), d = Math.abs(Math.hypot(p[0] + 1.35, p[2] - HF) - RF); if (d < least) { least = d; best = v; } } return best; })();

const clip = [[
  straight('brow', [BROW, 0], [BROW, ARCH_START], 40),
  // (close steps near the brow, where the skin's lines run together)
  surface => ['arch', [[BROW, ARCH_START], ...drawn('arch', 'side', linspace(2.70, 2.25, 13).map(roundWheel), .0025)(surface)[1].slice(1, -1), ...drawn('arch', 'side', ARCH_F.slice(2))(surface)[1]]],
  surface => straight('', [place(surface, 'side', ...ARCH_F.at(-1))[0], 1], [place(surface, 'side', ...FENDER_SIDE.at(-1))[0], 1], 3)(surface),
  join(drawn('trail', 'side', FENDER_SIDE.toReversed()), drawn('trail', 'plan', FENDER_END.toReversed())),
  drawn('shut', 'plan', FENDER_TOP.toReversed()),
  inside(FENDER_A, LID_B),
  drawn('shut', 'plan', LID.toReversed()),
  surface => straight('', [place(surface, 'plan', ...LID[0])[0], 0], [BROW, 0], 10)(surface),
], rounded('lamp', 'plan', LAMP), ...SLOTS.map(slot => rounded('slot', 'plan', slot))];

const bonnet = [[
  drawn('shut', 'plan', LID, .012),
  inside(LID_B, INNER_EDGE[0][0] + 1e-4),
  surface => straight('', [place(surface, 'plan', INNER_EDGE[0][0], 0)[0], 0], [place(surface, 'plan', ...OUTLET.at(-1))[0], 0], 8)(surface),
  drawn('', 'plan', OUTLET.toReversed(), .012),
  surface => straight('', [place(surface, 'plan', ...OUTLET[0])[0], 0], [place(surface, 'plan', ...LID[0])[0], 0], 6)(surface),
]];

const fascia = [[
  straight('', [0, 0], [place(FASCIA, 'side', ...ARCH_NOSE.at(-1))[0], 0], 40),
  drawn('arch', 'side', ARCH_NOSE.toReversed()),
  surface => straight('', [place(surface, 'side', ...ARCH_NOSE[0])[0], 1], [0, 1], 40)(surface),
  surface => straight('', [0, 1], [0, place(surface, 'front', ...INTAKE.at(-1))[1]], 3)(surface),
  drawn('intake', 'front', INTAKE.toReversed(), .010),
  surface => straight('', [0, place(surface, 'front', ...INTAKE[0])[1]], [0, 0], 4)(surface),
]];

const INWARD = .84, DEEP = .60;                                               // the line (v) just below the ridge, from which the door's sheet runs on under its neighbours
const doorLoop = [
  join(drawn('shut', 'plan', DOOR_FRONT), drawn('shut', 'side', DOOR_LINE.slice(1), .012)),
  surface => { const [u, v] = place(surface, 'side', ...DOOR_LINE.at(-1)), [u1, v1] = place(surface, 'plan', ...onEdge(DOOR_B)); return straight('shut', [u, v], [u1, v1], 14)(surface); },
  inside(DOOR_B, DOOR_A),
];
// A rounded corner from the end of a shut line at the ridge to the tucked line, towards the front (-1) or the back (1).
const tuck = (surface, end, way, long = .03) => { const [u, v] = place(surface, 'plan', ...end); return linspace(0, Math.PI / 2, 8).map(a => [u + way * long * (1 - Math.cos(a)), v + (DEEP - v) * Math.sin(a)]); };
// Its front end follows the wheel house round, inside the fender.
const TUB = .3925, frontOf = v => { let a = -1.19, b = -.94; const out = u => { const { p } = DOORS.frame(u, v); return Math.hypot(p[0] + 1.35, p[2] - .352) > TUB; }; for (let k = 0; k < 30; k++) { const m = (a + b) / 2; if (out(m)) b = m; else a = m; } return [(a + b) / 2, v]; };
const flank = [[
  inside(FENDER_A, DOOR_A),
  doorLoop[0], doorLoop[1],
  inside(DOOR_B, EDGE_Q),
  drawn('shut', 'plan', LIP_TOP),
  surface => { const bend = tuck(surface, LIP_TOP.at(-1), 1, .008); return ['', [...bend, ...linspace(bend.at(-1)[0], INWARD, 12).slice(1).map(u => [u, DEEP])]]; },
  straight('', [INWARD, DEEP], [INWARD, 1], 40),
  surface => straight('', [INWARD, 1], frontOf(1), 40)(surface),
  () => ['', linspace(1, DEEP, 40).map(frontOf)],
  surface => { const bend = tuck(surface, FENDER_TOP.at(-1), -1); return ['', [...linspace(frontOf(DEEP)[0], bend.at(-1)[0], 6).slice(0, -1).map(u => [u, DEEP]), ...bend.toReversed()]]; },
  drawn('shut', 'plan', FENDER_TOP.toReversed()),
]];

const DECK_END = 1.735;                       // the engine cover's rear shut line on the centre line
const COVER_LINE = [onEdge(1.56), [1.64, .425], [1.695, .36], [1.722, .25], [1.732, .12], [DECK_END, 0]];
const quarter = [[
  inside(EDGE_Q, 1.56),
  drawn('shut', 'plan', COVER_LINE),
  surface => straight('', [place(surface, 'plan', DECK_END, 0)[0], 0], [TAIL_END, 0], 12)(surface),
  surface => straight('tail', [TAIL_END, 0], [TAIL_END, place(surface, 'side', ...CORNER.at(-1))[1]], 40)(surface),
  drawn('corner', 'side', CORNER.toReversed()),
  drawn('arch', 'side', ARCH_R.toReversed()),
  surface => straight('foot', [place(surface, 'side', ...ARCH_R[0])[0], 1], [place(surface, 'side', ...LIP.at(-1))[0], 1], 14)(surface),
  drawn('lip', 'side', LIP.toReversed(), .012),
  surface => { const a = place(surface, 'side', ...LIP[0]), b = place(surface, 'plan', ...LIP_TOP.at(-1)); return straight('lip', a, b, 5)(surface); },
  drawn('shut', 'plan', LIP_TOP.toReversed()),
]];

// The canopy. Points beside the pillars are given from the side, those on the roof from above.
const HEADER = [[-.205, 0], [-.202, .16], [-.188, .30], [-.160, .41], [-.122, .478]];
const PILLAR = [[-.122, .478], [-.20, .502], [-.32, .531], [-.46, .558], [-.62, .580], [-.76, .597], [-.850, .606]];
const skirt = (from, to) => surface => { const [low, high] = from < to ? [from, to] : [to, from], at = u => { const i = Math.max(1, SKIRT.findIndex(q => q[0] >= u)), a = SKIRT[i - 1], b = SKIRT[i] ?? a; return [u, lerp(a[1], b[1], (u - a[0]) / (b[0] - a[0] || 1))]; }; const line = [at(low), ...SKIRT.filter(q => q[0] > low + .01 && q[0] < high - .01), at(high)]; return ['', from < to ? line : line.reverse()]; };
// The station at which a line drawn on the canopy runs into its skirt.
function foot(view, a, b) { let [u, v] = place(CANOPY, view, a, b), best = SKIRT[0]; for (const q of SKIRT) if (Math.hypot(q[0] - u, (q[1] - v) * .5) < Math.hypot(best[0] - u, (best[1] - v) * .5)) best = q; return best[0]; }
const toSkirt = (name, view, points) => surface => { const [, uv] = drawn(name, view, points)(surface), u = foot(view, ...points.at(-1)); return [name, [...uv.slice(0, -1), skirt(u, u + .02)(surface)[1][0]]]; };
const fromSkirt = (name, view, points) => surface => { const [n, uv] = toSkirt(name, view, points.toReversed())(surface); return [n, uv.toReversed()]; };

const FRAME_FRONT = [[-.150, 1.008], [-.28, .958], [-.42, .889], [-.56, .812], [-.68, .738], [-.745, .690]];       // side view: front of the door's frame, from the roof down
const FRAME_TOP = [[-.150, 1.008], [-.02, 1.042], [.12, 1.057], [.26, 1.055], [.338, 1.044]];
const FRAME_REAR = [[.338, 1.044], [.352, .98], [.366, .88], [.378, .79], [.386, .720]];
const WINDOW = [[-.640, .734, .006], [-.46, .838, .60], [-.300, .925, .60], [-.120, .992, .40], [.06, 1.022, .60], [.322, 1.020, .012], [.352, .765, .012], [.10, .728, .80], [-.25, .716, .80]];
// The dark panel behind the door carries the window's wedge on to a point over the haunch.
const WEDGE = [[.392, 1.012, .008], [.52, .994, .50], [.905, .884, .008], [.70, .840, .60], [.418, .778, .012]];
const visor = [[
  drawn('glass', 'plan', HEADER), toSkirt('glass', 'plan', PILLAR),
  surface => skirt(foot('plan', ...PILLAR.at(-1)), SKIRT[0][0])(surface),
  surface => straight('', [SKIRT[0][0], 0], [place(surface, 'plan', ...HEADER[0])[0], 0], 14)(surface),
]];
const pillarTop = surface => [place(surface, 'plan', ...HEADER.at(-1)), place(surface, 'side', ...FRAME_FRONT[0])];
const pillar = [[
  fromSkirt('glass', 'plan', PILLAR.toReversed()),
  surface => straight('hair', ...pillarTop(surface), 8)(surface),
  toSkirt('shut', 'side', FRAME_FRONT),
  surface => skirt(foot('side', ...FRAME_FRONT.at(-1)), foot('plan', ...PILLAR.at(-1)))(surface),
]];
const frame = [[
  fromSkirt('shut', 'side', FRAME_FRONT.toReversed()), drawn('shut', 'side', FRAME_TOP), toSkirt('shut', 'side', FRAME_REAR),
  surface => skirt(foot('side', ...FRAME_REAR.at(-1)), foot('side', ...FRAME_FRONT.at(-1)))(surface),
], rounded('glass', 'side', WINDOW)];
const window = [rounded('glass', 'side', WINDOW)];
const wedge = [rounded('glass', 'side', WEDGE)];
const ROOF_END = .640;
const inletEdge = () => { const { from, long, half } = INLET, side = curve(NACA.map(([x, y]) => [from + long * x, half * y]), .008); return [...linspace(0, 1, 4).slice(0, -1).map(t => [from, side[0][1] * t]), ...side, ...linspace(1, 0, 8).slice(1).map(t => [from + long, half * t])]; };
// The roof ends in an arrow between the buttresses; behind it the engine cover starts all but flush and sinks away.
const ROOF_REAR = [[ROOF_END, 0], [.652, .115], [.690, .220], [.752, .303], [.840, .360], [.950, .392], [1.10, .402], [1.25, .400], [1.4, .393], [1.6, .380], [1.72, .372], [1.795, .366]];
const roof = [[
  surface => straight('hair', ...pillarTop(surface).toReversed(), 8)(surface),
  drawn('glass', 'plan', HEADER.toReversed()),
  surface => straight('', [place(surface, 'plan', ...HEADER[0])[0], 0], [place(surface, 'plan', INLET.from, 0)[0], 0], 8)(surface),
  drawn('inlet', 'plan', inletEdge(), .008),
  surface => straight('', [place(surface, 'plan', INLET.from + INLET.long, 0)[0], 0], [place(surface, 'plan', ROOF_END, 0)[0], 0], 12)(surface),
  toSkirt('spine', 'plan', ROOF_REAR),
  surface => skirt(foot('plan', ...ROOF_REAR.at(-1)), foot('side', ...FRAME_REAR.at(-1)))(surface),
  fromSkirt('shut', 'side', FRAME_REAR.toReversed()),
  drawn('shut', 'side', FRAME_TOP.toReversed()),
], rounded('glass', 'side', WEDGE)];

// How each named edge is rolled (rb17/edges.js explains the fields). Lengths in metres, angles in radians.
const STYLES = {
  shut: { seam: true, r: .0013, turn: 1.28, depth: .010, inner: TRIM },
  hair: { seam: true, r: .0006, depth: .005, inner: TRIM },
  glass: { seam: true, r: .0008, turn: 1.3, depth: .004, inner: TRIM },
  arch: { rim: true, r: .0045, depth: .022, inner: CARBON, ao: .5 },
  trail: { rim: true, r: .0035, turn: Math.PI / 2, depth: .030, inner: CARBON, ao: .6 },
  lip: { rim: true, r: .0085, turn: 2.6, depth: .040, inner: PAINT, ao: .5 },
  brow: { r: .0060, turn: 1.9, depth: .012, inner: PAINT, ao: .5 }, intake: { r: .005, depth: .030, inner: CARBON, ao: .5 },
  lamp: { r: .0016, depth: .012, inner: TRIM, ao: .5 }, slot: { r: .003, depth: .010, inner: CARBON, ao: .4 }, inlet: { r: .0016, depth: .003, inner: PAINT, ao: .7 },
  tail: { rim: true, r: .0065, turn: 2.9, depth: .050, inner: PAINT, ao: .7 }, corner: { rim: true, r: .0050, depth: .020, inner: CARBON, ao: .6 }, foot: { r: .003, depth: .012, inner: CARBON, ao: .5 },
  spine: { r: .010, depth: .150, inner: PAINT, ao: .6 },
};

// How far out the skin stands at the place (s, h) in side view.
function skinWidth(s, h) {
  if (s > 1.72 && h < cutAt(s)) return undercut(s, h);
  const surface = s < -1.6 && h < .502 ? FASCIA : s < 0 ? NOSE : TAIL, { p } = surface.frame(...place(surface, 'side', s, h));
  return Math.hypot(p[0] - s, p[2] - h) < .03 ? p[1] : .985;
}

function bodyPanels() {
  const on = (surface, faces, zone, extra) => Object.assign(panel(surface, faces), { zone, ...extra });
  return {
    clip: on(NOSE, [clip], PAINT), fascia: on(FASCIA, [fascia], PAINT), bonnet: on(NOSE, [bonnet], PAINT), flank: on(DOORS, [flank], PAINT), door: on(DOORS, [[doorLoop]], PAINT), quarter: on(TAIL, [quarter], PAINT),
    visor: on(CANOPY, [visor], GLASS), pillar: on(CANOPY, [pillar], ACCENT), frame: on(CANOPY, [frame], ACCENT), window: on(CANOPY, [window], GLASS), wedge: on(CANOPY, [wedge], ACCENT), roof: on(CANOPY, [roof], PAINT),
  };
}

const addBody = (mesh, only) => drawPanels(mesh, Object.fromEntries(Object.entries(bodyPanels()).filter(([name]) => !only || only.includes(name))), STYLES);

export { addBody, bodyPanels, bodyFrame, bodyHeight, BASE, CORNER, STYLES, LAMP, INTAKE, OUTLET, VENTS, SCALES, scaleLip, scaleAcross, INLET, inletEdge, ROOF_REAR, DECK_END, COVER_LINE, INNER_EDGE, ROOF_END, TAIL_END, UNDER, skinWidth, stretch, tailEdge, undercut, underFoot };
