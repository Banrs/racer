// The Arête's aerodynamic parts: splitter, floor, diffuser, dive planes, skirts and rear wing. Their measures in AERO were set in the wind
// tunnel (tools/arete/tunnel; docs/ARETE.md has the runs). Metres, [s, w, h].
import { ZONE } from '../../carslot.js';
import { clamp, lerp, linspace, pchipPts, sstep, vAdd, vCross, vNorm, vScale, vSub } from '../rb17/cad.js';
import { loft, plate } from '../rb17/cabinForms.js';
import { DOORS, FASCIA, TAIL } from './form.js';
import { along, curve, drawPanels, panel, straight } from './cuts.js';

const { CARBON, PAINT, METAL } = ZONE;
const AERO = {
  splitter: { front: -2.375, h: .060, thick: .015, ramp: .080, rampFrom: -2.02, tip: .045 },
  floor: { front: .078, rear: .084 },
  diffuser: { from: 1.00, angle: 12.5, end: 2.105, strakes: [.205, .425] },
  wing: { s: 2.085, h: 1.270, chord: .330, tip: .310, half: .925, angle: 5, gurney: .010, camber: .085, thick: .125 },
};
const rad = Math.PI / 180, mm = p => vScale(p, 1000);

// A surface given by its height over the plan. `way` -1 turns it to face the road.
function field(height, [s0, s1, w0, w1], way = 1) {
  const e = 2e-4;
  return {
    domain: way > 0 ? [s0, s1, w0, w1] : [s0, s1, -w1, -w0],
    frame(u, v) {
      const w = way * v, h = height(u, w), hs = (height(u + e, w) - height(u - e, w)) / (2 * e), hw = (height(u, w + e) - height(u, w - e)) / (2 * e);
      const su = [1, 0, hs], sv = [0, way, way * hw];
      return { p: [u, w, h], su, sv, n: vNorm(vCross(su, sv)) };
    },
  };
}
const onPlan = (name, points, way = 1, step = .02) => along(name, curve(points, step).map(([s, w]) => [s, way * w]));
// Straight runs between corners, for outlines that must not swing out.
const lines = (name, points, way = 1) => along(name, points.slice(1).flatMap((q, i) => curve([points[i], q], .025).slice(i ? 1 : 0)).map(([s, w]) => [s, way * w]));

// Straight runs whose inner corners are rounded, each by its third number.
const bent = (name, points, way = 1) => lines(name, bend(points), way);
function bend(points) {
  return points.flatMap((p, i) => {
    if (i === 0 || i === points.length - 1 || !p[2]) return [[p[0], p[1]]];
    const [a, b] = [points[i - 1], points[i + 1]], u = [a[0] - p[0], a[1] - p[1]], v = [b[0] - p[0], b[1] - p[1]], lu = Math.hypot(...u), lv = Math.hypot(...v), leg = Math.min(p[2], .48 * lu, .48 * lv);
    return linspace(0, 1, 7).map(t => [0, 1].map(k => p[k] + (1 - t) ** 2 * u[k] / lu * leg + t * t * v[k] / lv * leg));
  });
}

// ---- The floor, from the splitter to the diffuser ------------------------------------------------------------------------------

// The foot of the front skin: where it stands along s, by half width.
const footLine = pchipPts(linspace(0, 1.25, 60).map(t => FASCIA.frame(t, 1).p).reduce((rows, [s, w]) => (rows.length && w <= rows.at(-1)[0] + 1e-4 ? rows : [...rows, [w, s]]), []));
const WIDEST = 1.02;
const upturn = (s, w) => AERO.splitter.tip * sstep(.88, 1.0, Math.abs(w)) * sstep(-2.26, -1.86, s);      // the splitter's ends turn up
const splitterTop = (s, w) => { const { h, thick } = AERO.splitter; return h + thick + .036 * sstep(-.105, .004, s - footLine.eval(Math.min(Math.abs(w), WIDEST))) * sstep(1.0, .90, Math.abs(w)) + upturn(s, w); };
function underside(s, w) {
  const { splitter, floor, diffuser } = AERO, a = Math.abs(w), slope = Math.tan(diffuser.angle * rad);
  if (s < -1.3) return splitter.h + splitter.ramp * sstep(splitter.rampFrom, -1.56, s) * sstep(.33, .42, a) + upturn(s, w);
  const plank = lerp(splitter.h, floor.front, sstep(-1.3, -1.0, s)), flat = s < -1 ? plank : lerp(floor.front, floor.rear, clamp((s + 1) / 2, 0, 1)), x = s - diffuser.from, soft = .10;
  return flat + slope * (x < -soft ? 0 : x > soft ? x : (x + soft) ** 2 / (4 * soft));
}

// The diffuser's mouth: the roof runs out to `flat`, turns down by the radius `r` and ends as a wall at `wide`, `foot` above the road.
// Behind the tyre it opens to both sides.
const MOUTH = pchipPts([[.90, .664], [1.30, .664], [1.68, .667], [1.80, .690], [1.94, .748], [2.05, .782], [2.15, .800]]);
function mouth(s) {
  const wide = MOUTH.eval(s), roof = underside(s, wide), foot = Math.min(.078 + .054 * (s - 1.0) / 1.12, roof - .003), r = Math.min(.050, .55 * (roof - foot));
  return { wide, roof, foot, r, flat: wide - r };
}
const lipEnd = w => AERO.diffuser.end - .095 * Math.abs(w / .95) ** 2.4;            // its lip is bowed as the bumper above it is
// A place on it: x from 0 on the centre line to 1 at the start of the round, 2 at its end and 3 at the foot; `out` lies outside it.
function onMouth(s, x, out = 0) {
  const { wide, roof, foot, r, flat } = mouth(s), a = clamp(x - 1, 0, 1) * Math.PI / 2;
  if (x <= 1) return [s, flat * x, underside(s, flat * x) + out];
  return [s, flat + (r + out) * Math.sin(a), x <= 2 ? roof - r + (r + out) * Math.cos(a) : lerp(roof - r, foot, x - 2)];
}

const KEEL = .335, WHEEL_IN = .672;
const SPLITTER_EDGE = () => { const f = AERO.splitter.front; return [[f, 0], [f + .003, .25], [f + .022, .52], [f + .072, .76], [f + .150, .905], [f + .260, .982], [f + .40, 1.005], [-1.765, 1.004]]; };
const SPLITTER_REAR = [[-1.765, 1.004], [-1.738, 1.004, .03], [-1.732, .700, .04], [-1.640, .655, .05], [-1.575, .640, .012], [-1.570, .345, .012], [-1.50, KEEL]];
const FLOOR_FRONT = [[-1.50, KEEL], [-1.02, KEEL, .06], [-.970, .640, .10], [-.952, .925, .03], [-.90, .930]];
const FLOOR_SIDE = [[-.90, .930], [-.75, .940, .1], [-.25, .948, .3], [.22, .944, .2], [.44, .990, .1], [.62, 1.004, .1], [.92, 1.004]];
const FLOOR_REAR = [[.92, 1.004], [.964, 1.004, .02], [.966, .690, .04], [1.05, mouth(1.05).flat]];

const EDGE = {
  lipTop: { rim: true, r: .0050, depth: .0035, inner: CARBON }, lipUnder: { rim: true, r: .0050, depth: .0035, inner: CARBON },
  side: { rim: true, r: .0060, depth: .012, inner: CARBON }, kick: { rim: true, r: .010, turn: Math.PI / 2, depth: .020, inner: CARBON },
};

// The air under the splitter leaves through tunnels beside the keel, runs outward behind the front wheels and out of the cut in the fender.
const tunnelRoof = s => lerp(underside(Math.min(s, -1.565), .5) + .004, .186, sstep(-1.58, -1.12, s));
function addFrontTunnels(mesh) {
  const ss = linspace(-1.61, -.93, 18), ws = [KEEL - .012, ...linspace(KEEL + .004, .43, 8), .52, .606];
  mesh.mirrored(() => {
    const roof = ss.map(s => ws.map(w => mesh.v([s, w, tunnelRoof(s)], [0, 0, -1], CARBON, .35))), wall = ss.map(s => [underside(s, .2) - .004, Math.max(underside(s, .5), tunnelRoof(s)) + .003].map(h => mesh.v([s, KEEL - .010, h], [0, 1, 0], CARBON, .4)));
    for (let i = 1; i < ss.length; i++) { for (let j = 1; j < ws.length; j++) mesh.quad(roof[i - 1][j - 1], roof[i - 1][j], roof[i][j], roof[i][j - 1]); mesh.quad(wall[i - 1][0], wall[i - 1][1], wall[i][1], wall[i][0]); }
    const lip = [-1.742, -1.70, -1.65, ...ss].map(s => [(s < -1.575 ? underside(s, .604) : tunnelRoof(s)) - .003, s > -1.05 ? .27 : .192].map(h => mesh.v([s, .604, h], [0, 1, 0], CARBON, .3))); for (let i = 1; i < lip.length; i++) mesh.quad(lip[i - 1][0], lip[i - 1][1], lip[i][1], lip[i][0]);
    const front = [.604, .70, .80, .90, 1.012].map(w => [[-1.740, underside(-1.742, w) - .003], [-1.713, .197], [-1.700, .235]].map(([s, h]) => mesh.v([s, w, h], [1, 0, 0], CARBON, .3))); for (let i = 1; i < front.length; i++) for (const k of [1, 2]) mesh.quad(front[i - 1][k - 1], front[i - 1][k], front[i][k], front[i][k - 1]);
    // the end wall, ahead of the cabin, turns the air outward
    const end = [[-1.004, KEEL - .012], [-.988, .45], [-.973, .60], [-.968, .80], [-.964, .895], [-.962, .936], [-.948, .930], [-.905, .931], [-.900, .890]].map(([s, w]) => [.074, s < -.9605 ? .345 : .165].map(h => mesh.v([s, w, h], [-1, .15, 0], CARBON, .4)));
    mesh.quad(...[[-.964, .936], [-.964, .895], [-.898, .895], [-.898, .933]].map(([s, w]) => mesh.v([s, w, .160], [0, 0, 1], CARBON, .5)));
    const step = [KEEL - .012, ...linspace(KEEL - .004, .43, 14), .53, .645].map(w => [underside(-1.574, w) - .005, tunnelRoof(-1.574) + .006].map(h => mesh.v([-1.574, w, h], [1, 0, 0], CARBON, .3))); for (let i = 1; i < step.length; i++) mesh.quad(step[i - 1][0], step[i - 1][1], step[i][1], step[i][0]); for (let i = 1; i < end.length; i++) mesh.quad(end[i - 1][0], end[i - 1][1], end[i][1], end[i][0]);
  });
}

// The sill: from the foot of the doors and quarters out to the edge of the floor, with a small upright edge that keeps the air under the car.
function addSills(mesh) {
  const edge = pchipPts(FLOOR_SIDE.map(([s, w]) => [s, w])), foot = s => (s < .44 ? DOORS : TAIL).frame(s, 1).p;
  mesh.mirrored(() => {
    const rows = [...linspace(-.915, .43, 34), ...linspace(.45, .95, 14)].map(s => { const [, w, h] = foot(s), out = edge.eval(clamp(s, -.90, .92)), base = lerp(AERO.floor.front, AERO.floor.rear, clamp((s + 1) / 2, 0, 1)); return [[s, w + .0012, h + .008], [s, w - .0012, h - .008], [s, lerp(w, out, .55), lerp(h, base, .62)], [s, out - .007, base + .022], [s, out - .005, base + .030], [s, out + .001, base + .030], [s, out + .004, base + .006], [s, out + .002, base - .0035], [s, out - .004, base - .0045], [s, out - .022, base - .0040], [s, out - .024, base + .004]]; });
    const ids = rows.map((row, i) => row.map((p, j) => { const a = rows[Math.max(0, i - 1)][j], b = rows[Math.min(rows.length - 1, i + 1)][j], c = row[Math.max(0, j - 1)], d = row[Math.min(row.length - 1, j + 1)], n = vCross(vSub(b, a), vSub(d, c)); return mesh.v(p, n[1] + .3 * n[2] < 0 ? vScale(n, -1) : n, CARBON, .75); }));
    for (let i = 1; i < ids.length; i++) for (let j = 1; j < ids[i].length; j++) mesh.quad(ids[i - 1][j - 1], ids[i - 1][j], ids[i][j], ids[i][j - 1]);
    // the foot of the inner wall of the side intake
    const wall = linspace(.41, .87, 8).map(s => { const [, w, h] = DOORS.frame(s, 1).p; return [h + .008, lerp(AERO.floor.front, AERO.floor.rear, (s + 1) / 2) - .001].map(z => mesh.v([s, w - .001, z], [0, 1, 0], CARBON, .3)); });
    for (let i = 1; i < wall.length; i++) mesh.quad(wall[i - 1][0], wall[i - 1][1], wall[i][1], wall[i][0]);
    const plug = [[.88, .078], [.983, .078], [.983, .112], [.94, .150], [.88, .160]].map(([w, h]) => mesh.v([.42, w, h], [1, 0, 0], CARBON, .3)); for (let i = 2; i < plug.length; i++) mesh.tri(plug[0], plug[i - 1], plug[i]);
    // and the floor of that intake
    const shelf = [.425, .45, .55, .65, .75, .87].map((s, i) => { const [, w, h] = DOORS.frame(s, 1).p, out = i ? TAIL.frame(s, 1).p[1] + .003 : w + .012; return linspace(0, 1, 4).map(x => mesh.v([s, lerp(w - .006, out, x), h + .004], [0, 0, 1], CARBON, .5)); });
    for (let i = 1; i < shelf.length; i++) for (let j = 1; j < 4; j++) mesh.quad(shelf[i - 1][j - 1], shelf[i - 1][j], shelf[i][j], shelf[i][j - 1]);
  });
}

function addFloor(mesh, { part = 0 } = {}) {
  const before = mesh.curPart; mesh.curPart = part; addFrontTunnels(mesh); addSills(mesh); mesh.curPart = before;
  const end = AERO.diffuser.end, front = AERO.splitter.front, bottom = field(underside, [front - .02, end + .02, 0, 1.05], -1), top = field(splitterTop, [front - .02, -1.50, 0, 1.05]);
  const corner = lipEnd(MOUTH.eval(end));
  const under = panel(bottom, [[[
    onPlan('lipUnder', SPLITTER_EDGE(), -1), bent('side', SPLITTER_REAR, -1), bent('kick', FLOOR_FRONT, -1), bent('side', FLOOR_SIDE, -1), bent('side', FLOOR_REAR, -1),
    lines('', linspace(1.05, corner, 40).map(s => [s, mouth(s).flat]), -1), lines('', linspace(mouth(corner).flat, 0, 20).map(w => [lipEnd(w), w]), -1), straight('', [end, 0], [front, 0], 60),
  ]]]);
  // The top of the splitter ends just under the front skin.
  const inner = linspace(1.25, 0, 40).map(t => FASCIA.frame(t, 1).p).map(([s, w]) => [s + .020, Math.max(0, w - .012 * clamp(w / .3, 0, 1))]).filter(([s]) => s < -1.79);
  const over = panel(top, [[[
    onPlan('lipTop', SPLITTER_EDGE()), lines('lipTop', [[-1.765, 1.004], [-1.750, .972]]), lines('', [[-1.750, .972], [-1.752, inner[0][1]], inner[0]]), onPlan('', inner), straight('', [inner.at(-1)[0], 0], [front, 0], 12),
  ]]]);
  drawPanels(mesh, { under: Object.assign(under, { zone: CARBON, part }), over: Object.assign(over, { zone: CARBON, part }) }, EDGE);
}

// A thin upright plate at w, between two lines [s, h].

function addDiffuser(mesh) {
  const { from, strakes } = AERO.diffuser, corner = lipEnd(MOUTH.eval(AERO.diffuser.end)), around = [1, ...linspace(1, 2, 8).slice(1), 2.33, 2.67, 3];
  mesh.mirrored(() => {
    // The roof's round and the wall in one: 6 mm of carbon.
    loft(mesh, linspace(from + .03, corner, 44).map(s => [onMouth(s, .955, .0015), ...around.map(x => onMouth(s, x)), ...around.toReversed().map(x => onMouth(s, x, .006)), onMouth(s, .955, .006)].map(mm)), CARBON, .8);
    // The lip runs across under the bumper and down both walls: one line round the mouth.
    const trail = [[-.135, -.0004], [-.010, -.0004], [-.0015, .0008], [0, .0035], [-.0025, .0070], [-.012, .0095], [-.060, .0165], [-.135, .0230]];
    loft(mesh, [...linspace(0, 1, 22), ...linspace(1, 2, 12).slice(1), ...linspace(2, 3, 6).slice(1)].map(x => {
      const e = x <= 1 ? lipEnd(x * mouth(corner).flat) : corner, slim = 1 - .88 * sstep(1, 2.3, x);
      return trail.map(([s, d]) => mm(onMouth(e + s, x, d > .0035 ? .0035 + (d - .0035) * slim : d)));
    }), CARBON, .9, 'end');
    // Straight strakes that open with the walls, their trailing edge raked.
    for (const w of strakes) {
      const at = s => w * mouth(s).flat / mouth(1.2).flat, s0 = 1.24, end = lipEnd(w) - .030;
      loft(mesh, linspace(0, 1, 22).map(t => {
        const s = lerp(s0, end, t), q = lerp(s0, end - .045, t), top = underside(s, at(s)) + .002, foot = Math.min(underside(q, at(q)) - .001, lerp(underside(q, at(q)) - .001, mouth(q).foot + .010, sstep(0, .22, t)));
        return [[s, at(s) - .0024, top], [s, at(s) + .0024, top], [q, at(q) + .0024, foot + .0015], [q, at(q) + .0009, foot], [q, at(q) - .0009, foot], [q, at(q) - .0024, foot + .0015]].map(mm);
      }), CARBON, .8);
    }
  });
}

// Winglets on the front corners: a strip along the skin that stands out and turns up at its edge.
function addDivePlanes(mesh) {
  const strips = [{ t0: .915, t1: 1.198, h0: .200, h1: .272, out: .088 }, { t0: .940, t1: 1.198, h0: .318, h1: .384, out: .070 }];
  for (const { t0, t1, h0, h1, out } of strips) {
    const from = FASCIA.frame(t0, levelOn(t0, h0)).p[1];                      // its edge runs out to the car's full width in one curve
    const rings = linspace(0, 1, 21).map(x => {
      const t = lerp(t0, t1, x), h = lerp(h0, h1, x ** 1.2), v = levelOn(t, h), { p, n } = FASCIA.frame(t, v), o = vNorm([n[0], n[1], 0]), rim = lerp(from, WIDEST + .006, 1 - (1 - x) ** 3.2), reach = .010 + Math.max(0, rim - p[1]) / o[1];
      const at = (d, up) => mm(vAdd(p, vAdd(vScale(o, d), [0, 0, up])));
      const curl = d => .18 * d + .38 * d * d / out;
      const edge = linspace(-Math.PI / 2, Math.PI / 2, 7).map(a => at(reach + .0032 * Math.cos(a), curl(reach) + .0032 * Math.sin(a)));
      return [at(-.012, -.0045), ...[.45, .8].map(k => at(k * reach, curl(k * reach) - .0036)), ...edge, ...[.8, .45].map(k => at(k * reach, curl(k * reach) + .0036)), at(-.012, .0045)];
    });
    mesh.mirrored(() => loft(mesh, rings, CARBON, .95));
  }
}
function levelOn(t, h) { let a = 0, b = 1; for (let k = 0; k < 30; k++) { const m = (a + b) / 2; if (FASCIA.frame(t, m).p[2] > h) a = m; else b = m; } return (a + b) / 2; }

// ---- The rear wing --------------------------------------------------------------------------------------------------------------

// The section, upside down: x along the chord, y up, for a chord of 1. From the trailing edge over the upper side to the nose and back below.
function section(camber, thick, n = 22) {
  const line = x => (x < .42 ? camber / .42 ** 2 * (.84 * x - x * x) : camber / .58 ** 2 * (.16 + .84 * x - x * x));
  const slope = x => (x < .42 ? 2 * camber / .42 ** 2 * (.42 - x) : 2 * camber / .58 ** 2 * (.42 - x));
  const half = x => 5 * thick * (.2969 * Math.sqrt(x) - .126 * x - .3516 * x * x + .2843 * x ** 3 - .1015 * x ** 4) + .0035 * x;
  const xs = linspace(0, Math.PI, n).map(a => (1 + Math.cos(a)) / 2);
  const at = (x, side) => { const a = Math.atan(slope(x)); return [x - side * half(x) * Math.sin(a), line(x) + side * half(x) * Math.cos(a)]; };
  return [...xs.map(x => at(x, -1)), ...xs.toReversed().slice(1).map(x => at(x, 1))].map(([x, y]) => [x, -y]);
}
// The wing's section at half width w, in place: nose at (s, h), turned nose down by the angle.
function wingFrame(w) {
  const { s, h, chord, tip, half, angle } = AERO.wing, x = clamp(Math.abs(w) / half, 0, 1), c = lerp(chord, tip, x ** 2.5), a = (angle - 2.0 * x ** 3) * rad;
  const nose = [s + .030 * x ** 2.2, h - .012 * x ** 2.5];
  return { c, at: ([u, v]) => [nose[0] + c * (u * Math.cos(a) - v * Math.sin(a)), w, nose[1] + c * (u * Math.sin(a) + v * Math.cos(a))] };
}
const WING_POST = .43;
function addWing(mesh, { part = 0 } = {}) {
  const { camber, thick, half, gurney } = AERO.wing, shape = section(camber, thick), before = mesh.curPart;
  mesh.curPart = part;
  const stations = [...linspace(-half, half, 31)], rings = stations.map(w => shape.map(p => mm(wingFrame(w).at(p))));
  loft(mesh, rings, CARBON, 1);
  // the strip on the trailing edge
  const strip = stations.filter(w => Math.abs(w) < half).map(w => { const f = wingFrame(w), g = gurney / f.c; return [[.990, .002], [1.001, .002], [1.001, g + .003], [.996, g + .003]].map(([x, y]) => mm(f.at([x, y + shape[0][1]]))); });
  loft(mesh, strip, CARBON, .95);
  // End plates: one outline in side view, leaning out a little at the foot.
  const { at } = wingFrame(half), a = at([0, 0]), z = at([1, 0]);
  const outline = [[a[0] - .044, a[2] - .012], [a[0] + .006, a[2] + .058], [z[0] + .036, z[2] + .058], [z[0] + .036, z[2] - .075], [z[0] - .010, a[2] - .178], [z[0] - .105, a[2] - .178]];
  const round = roundCorners(outline, [.026, .034, .012, .050, .016, .060]);
  mesh.mirrored(() => plate(mesh, (x, y, d) => [x, half * 1000 + d + .03 * (a[2] * 1000 - y) * (y < a[2] * 1000 ? 1 : 0), y], PAINT, round.map(p => p.map(v => v * 1000)), 0, 9, 2.4, .95, true));
  // Swan necks: they hold the wing from above, so that the side which works stays clean.
  const f = wingFrame(WING_POST);
  const over = u => { const upper = shape.slice(0, Math.ceil(shape.length / 2)).toReversed(), i = Math.max(1, upper.findIndex(q => q[0] >= u)), [p, q] = [upper[i - 1], upper[i]]; return f.at([u, lerp(p[1], q[1], (u - p[0]) / (q[0] - p[0]))]); };
  const seat = linspace(.86, .05, 12).map(u => { const p = over(u); return [p[0], p[2] - .002]; }), front = seat.at(-1);
  const neck = [
    ...seat, [front[0] - .030, front[1] - .0615], [2.046, 1.212], [1.972, 1.140], [1.905, 1.020], [1.862, .925], [1.845, .860],
    [1.715, .845], [1.735, .915], [1.790, 1.020], [1.872, 1.140], [1.950, 1.215], [2.020, 1.249], [2.095, 1.262], [2.180, 1.262], [2.265, 1.250], [2.350, 1.236],
  ].map(([s, h], i) => (i < seat.length ? [s, h] : [s + AERO.wing.s - 2.085, h + (h > 1.1 ? AERO.wing.h - 1.205 : 0)]));
  const smooth = [...seat, ...curve(neck.slice(seat.length - 1, seat.length + 6), .012).slice(1), ...curve(neck.slice(seat.length + 6), .012)];
  mesh.mirrored(() => plate(mesh, (x, y, d) => [x, WING_POST * 1000 + d, y], METAL, smooth.map(p => p.map(v => v * 1000)), -8, 8, 3, .95, true));
  mesh.curPart = before;
}

// Straight sides with round corners.
function roundCorners(points, radii) {
  const n = points.length;
  return points.flatMap((p, i) => {
    const a = points.at(i - 1), b = points[(i + 1) % n], u = [a[0] - p[0], a[1] - p[1]], v = [b[0] - p[0], b[1] - p[1]], lu = Math.hypot(...u), lv = Math.hypot(...v), leg = Math.min(radii[i], .45 * lu, .45 * lv);
    const p0 = [p[0] + u[0] / lu * leg, p[1] + u[1] / lu * leg], p1 = [p[0] + v[0] / lv * leg, p[1] + v[1] / lv * leg];
    return linspace(0, 1, 6).map(t => [0, 1].map(k => (1 - t) ** 2 * p0[k] + 2 * t * (1 - t) * p[k] + t * t * p1[k]));
  });
}

// How far the body stands above the height it is drawn at, at the front and the rear axle: it runs nose down.
const STANCE = [-.012, .010];

export { AERO, STANCE, WING_POST, addDiffuser, addDivePlanes, addFloor, addWing, bend, field, lines, onPlan, mouth, onMouth, lipEnd, roundCorners, underside, wingFrame };
