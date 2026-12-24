// The carbon floor: the panels of the two tunnels with the slots between them, the shelf outside them, and the blades and
// webs that stand on them. Car frame [s aft, w right, h up].
import { ZONE } from '../../carslot.js';
import { bezier, bisector, clamp, emitLattice, lerp, linspace, pchipPts, sstep, sstep5, vAdd, vCross, vLen, vLerp, vNorm, vScale, vSub } from './cad.js';
import { FRONT, FRONT_SLOT, PANELS, REAR_SLOT, RIM, SLOT_END, TOE, edges, halfGauge, lift, rise, section } from './floorMould.js';
import { addMouthLip, addTray, onLip } from './floorMouth.js';
import { CREASE, bar, border, foil, loft, plate, screw, sheet, spaced } from './rearShapes.js';
import { vaneWidth } from './sideCarbon.js';
import { VANE_END, cheekFoot, sillFoot, sillStations } from './sidepod.js';

// ---- Tunnels ----------------------------------------------------------------------------------------------------------
// Point of a panel at column q and the fraction t of the way back. The columns are the rails of the mould, drawn together
// below rail 11 so that the last one lies on the panel's own lower edge.
function panelPoint({ from, to, toe }, q, t) {
  const rail = q > 11 ? lerp(11, toe(t), q - 11) : q, s = lerp(edges(from, rail)[1], edges(to, rail)[0], t);
  const { p, n } = section(s)(rail), [height, slope] = lift(from, rail, s);
  return { p: vAdd(p, vScale(n, height)), n: vNorm(vSub(n, [slope, 0, 0])) };
}

// The front panel's outer wall is bent at its front corner, up to CORNER_END. Behind that, up to DARK, the panel lies in the dark and may
// stray further from the mould between its rows.
const CORNER_END = -.420, DARK = 1.050;

// Columns from rail `first` on, close enough together for the shape of all the given panels. The two behind the front slot share
// theirs, since they meet behind the end of the rear one. The crash structure covers the keel there, and they start inside it.
const KEEL_RAIL = 1.7;
// The front one's follow the tunnel's mouth as well (`stations`).
const panelColumns = (panels, first, stations = []) => spaced(q => [
  ...stations.map(s => section(s)(q).p), ...panels.flatMap(panel => [0, .25, .5, .75, 1].map(t => panelPoint(panel, q, t).p)),
], first, TOE, .0003, .08);
const FRONT_COLUMNS = panelColumns(PANELS.slice(0, 1), 0, [-.77, -.65, 0, 1, 1.5, 1.8]);
const REAR_COLUMNS = [...panelColumns(PANELS.slice(1), KEEL_RAIL), ...SLOT_END].sort((a, b) => a - b);

// Rows of a panel, as fractions of the way back.
function panelRows(panel) {
  const curves = t => [0, 2, 4, 6, 7.5, 9, 10.5, 11.5, TOE].map(q => panelPoint(panel, q, t).p), rows = (a, b, sag) => spaced(curves, a, b, sag, .25);
  if (panel !== PANELS[0]) return rows(0, 1, .0003);
  const [from, to] = [edges(panel.from, TOE)[1], edges(panel.to, TOE)[0]], [corner, dark] = [CORNER_END, DARK].map(s => (s - from) / (to - from));
  return [...rows(0, corner, .0004), ...rows(corner, dark, .0012).slice(1), ...rows(dark, 1, .0008).slice(1)];
}

function addPanel(mesh, panel) {
  const front = panel === PANELS[0], columns = front ? FRONT_COLUMNS : REAR_COLUMNS, last = columns.length - 1;
  const net = panelRows(panel).map(t => columns.map(q => panelPoint(panel, q, t)));
  // Behind the end of the rear slot two panels meet without a gap, but below rail 11 their lower edges part.
  const apart = (cut, a, b) => !cut.gap || b > 11 || cut.gap.eval(a) + cut.gap.eval(b) > 0;
  sheet(mesh, net, {
    half: p => halfGauge(p[0]),
    open(i, j, k, l) {
      if (j === l) return j === last; // along the flow only the toe is free
      return apart(i ? panel.to : panel.from, columns[Math.min(j, l)], columns[Math.max(j, l)]);
    },
    // The diffuser's outer skin lies over the crown of both rear panels.
    hidden: (i, j, upper) => upper && !front && columns[j - 1] > 5.6 && columns[j] < 8.2,
  });
}

// Webs across the slots, along the flow, as [slot, rail, half thickness]. 009 shows them against the light.
const WEBS = [[FRONT_SLOT, 4.62, .0012], [FRONT_SLOT, 6, .0012], [FRONT_SLOT, 6.76, .0006], [FRONT_SLOT, 7.5, .0006], [FRONT_SLOT, 9.43, .0033],
  [FRONT_SLOT, 10.64, .0045], [FRONT_SLOT, 11.25, .0075], [REAR_SLOT, 5.06, .007]];

// It stands on the mould and ends inside the panel behind the slot.
function addWeb(mesh, slot, q, half) {
  const start = slot.at.eval(q), stations = [-.008, .004, .016].map(d => {
    const s = start + d, rail = straightOn(q, start, s), { p, n } = section(s)(rail);
    return { low: vAdd(p, vScale(n, .0006)), high: vAdd(p, vScale(n, lift(slot, rail, s)[0] - .0006)), side: vScale(vNorm(vCross(n, [1, 0, 0])), half) };
  });
  const outline = [...stations.map(({ low, side }) => [low, side]), ...stations.map(({ high, side }) => [high, side]).reverse()];
  loft(mesh, [vSub, vAdd].map(move => [...outline, outline[0]].map(([p, side]) => move(p, side))), { ao: .85, crease: CREASE });
}

// Rail at station s of the point that lies straight behind or ahead of rail q at station `from`.
function straightOn(q, from, s) {
  const [, w, h] = section(from)(q).p, at = section(s), away = x => Math.hypot(at(x).p[1] - w, at(x).p[2] - h);
  let low = Math.max(0, q - 1), high = Math.min(TOE, q + 1);
  for (let i = 0; i < 24; i++) {
    const [a, b] = [lerp(low, high, .4), lerp(low, high, .6)];
    if (away(a) < away(b)) high = b; else low = a;
  }
  return low;
}

function addTunnels(mesh) {
  for (const panel of PANELS) addPanel(mesh, panel);
  for (const web of WEBS) addWeb(mesh, ...web);
  // A domed screw on the lip of the front slot.
  const { p, n } = tunnelSkin(1.958, .314);
  bar(mesh, p, vAdd(p, n), [[0, .0092], [.0050, .0092], [.0076, .0070], [.0088, .0035]], 16, { zone: ZONE.METAL, ends: [false, true] });
}

// Rail of the mould at (s, w), between the keel's flank and the widest point, and the mould there.
function railAt(s, w) {
  const at = section(s);
  return border(q => at(q).p[1] < w, 4.5, 10);
}
const tunnelSkin = (s, w) => section(s)(railAt(s, w));

// ---- Shelf ------------------------------------------------------------------------------------------------------------
// The shelf runs from the tunnel's outer wall to the vane and the sill. It starts below the front edge of the side floor, where the
// return lands on it; ahead of that the studio's floor shows between the wall and the vane (006, 007, 011). Station of this edge by the
// width, in mm.
const START = -.393, CORNER = 1.228; // its front end and its rear one on the wall, ahead of the rear wheel
const shelfEdge = pchipPts([[660, -393], [680, -391.5], [705, -388], [735, -383], [757, -381], [804, -386.5], [849, -396], [901, -409.5], [928, -417], [958, -425]].map(row => row.map(x => x / 1000)));
// Outer edge of the shelf: just inside the vane, and behind the vane's rear edge the foot of the side pod's sill.
const SILL_END = sillStations.at(-1), GAUGE = halfGauge(FRONT);
const besideVane = pchipPts([[-.455, .1063], [-.340, .1135], [VANE_END, sillFoot(VANE_END)[2] - GAUGE]]);
function landing(s) {
  if (s > VANE_END) {
    const [, w, h] = sillFoot(Math.min(s, SILL_END));
    return [w, h - GAUGE];
  }
  const h = besideVane.eval(s);
  return [vaneWidth(s, h) - .0045, h];
}

// Where it leaves the wall: height by the station. 003 and 004 show the wall below it up to the vane and the sill.
const rootHeight = pchipPts([[START, .084], [-.250, .074], [-.100, .062], [0, .053], [.100, .045], [.250, .039], [CORNER, .037]]);
function shelfRoot(s) {
  const at = section(s), h = rootHeight.eval(s);
  return at(border(q => at(q).p[2] > h, 10, TOE)).p;
}

// Middle of the shelf at the fraction t of the way out from the wall at station u.
function shelf(u) {
  // Towards the rear the outer edge falls back and leaves a round corner beside the tunnel.
  const s = u - (CORNER - SILL_END) * sstep5(.92, CORNER, u), [w, h] = landing(s), root = shelfRoot(u), [, w0, h0] = root;
  return t => {
    const [y, z] = bezier([w0, h0], [lerp(w0, w, .3), h0], [lerp(w, w0, .4), h], [w, h], t);
    return t ? [lerp(s, u, 1 - Math.sqrt(1 - Math.max(0, 1 - t / .3) ** 2)), y, z] : root;
  };
}

// Row of the shelf from the wall out to its outer edge. The first rows follow the shelf's front edge.
function shelfRow(u) {
  const level = shelf(u), along = 1 - sstep(START, START + .12, u);
  return [0, .08, .18, .32, .50, .70, .88, 1].map(t => {
    if (!t || !along) return level(t);
    return shelf(u + (shelfEdge.eval(clamp(level(t)[1], .660, .958)) - START) * along)(t);
  });
}

function addShelf(mesh) {
  const stations = spaced(s => [shelfRoot(s), [s, ...landing(s)]], START, CORNER, .0004, .2);
  sheet(mesh, stations.map(shelfRow), { half: GAUGE, open: (i, j, k, l) => j !== l || j > 0 });
}

// The floor's upper side at (s, w), outward of the crown.
function onFloor(s, w) {
  if (w < section(s)(10).p[1]) return onLip(s, railAt(s, w));
  const out = shelf(s);
  return out(border(t => out(t)[1] < w, .001, 1));
}

// ---- Skids and centre strake ------------------------------------------------------------------------------------------
// Domed skids under the lower edge of each tunnel's outer wall, flush with its inner face (003, 004; 009 does not show them), three
// screws on its outer face (003), and four flat studs under the outer edge of the shelf (003, 004).
function addSkids(mesh) {
  for (const s of [-.316, .012, .345, .677]) {
    const { p: [, w, h] } = section(s)(TOE);
    bar(mesh, [s, w + .0087, h - .0025], [s, w + .0087, 0], [[0, .0120], [.0020, .0117], [.0046, .0089], [.0068, .0035]], 12, { zone: ZONE.TRIM, ends: [true, true] });
  }
  for (const s of [-.182, -.080, .026]) {
    const at = section(s), { p, n } = at(border(q => at(q).p[2] > .0385, 11, TOE));
    screw(mesh, vAdd(p, vScale(n, halfGauge(s))), n, .0038);
  }
  for (const s of [.341, .667, .835, 1.043]) {
    const [w, h] = landing(s), stud = [s, w - .006, h - GAUGE + .0005];
    bar(mesh, stud, [s, w - .006, 0], [[0, .0115], [.0018, .0112], [.0032, .0060]], 10, { zone: ZONE.TRIM, ends: [false, true] });
  }
}

// The strake on the centre line, a flat plate that ends ahead of the crash structure.
function addCentreStrake(mesh) {
  const low = [[1.565, .0920], [1.640, .0872], [1.700, .0860], [1.780, .0880], [1.887, .0925], [1.960, .0955], [1.981, .0968], [2.022, .2150]];
  const top = linspace(2.022, 1.565, 7).map(s => [s, section(s)(0).p[2] - .0005]);
  plate(mesh, [...low, ...top, low[0]], 0, .0025, { mirror: false });
}

// ---- Foils ------------------------------------------------------------------------------------------------------------
// The blade carried above the diffuser's edge. Inboard it turns up into a web that runs forward under the deck and ends there in
// a flat rear face, 4.5 mm across. Trailing edge solved from 006, 007, 008 and 009, nose and inner end from 006, 007 and 009.
const BLADE = [
  [2062, 203, 647, 2142, 202.5, 633, 1, 2.7], [2086, 197, 593, 2180, 196, 598, 1, 2.7], [2150, 187, 550, 2237, 184, 573, 1, 2.7],
  [2228, 175, 501, 2316, 172, 538, 1, 2.7], [2296, 166, 467, 2371.5, 164.5, 513, 1, 2.7],
  [2340, 160.5, 450.5, 2395, 162.5, 502.5], [2358, 163, 447.8, 2405, 165, 499.5], [2361.5, 184, 456.2, 2409, 188, 507], [2362, 240, 476.6, 2412.5, 246, 523.5],
  [2360, 330, 490, 2411.5, 341, 535], [2357, 424, 485, 2407, 446, 526], [2353, 511, 462, 2398, 537.5, 498.5], [2340, 590, 425, 2382, 621, 455.5],
  [2329, 641, 393, 2370, 669, 423],
];
const BLADE_SECTION = { chord: 72, r: .9, blunt: true, at: [0, .005, .02, .09, .25, .5, .8, 1], wing: { top: [12, 5, 6, 6, 6], bottom: [12, 5, 6, 6, 6] } };
const TIP = .008; // radius of the two corners of its tip

function addBlade(mesh) {
  const blade = foil(BLADE, BLADE_SECTION);
  const tip = [TIP, .004, .0014, 0].map(d => {
    const drawnIn = (TIP - Math.sqrt(TIP * TIP - (TIP - d) ** 2)) / .072, ring = blade.ring(blade.end - d), last = ring.length - 1;
    const middle = vLerp(ring[last / 2].p, ring[0].p, .5);
    return ring.map(({ p, n }, j) => ({ p: vLerp(p, middle, 2 * drawnIn), n: j % last ? null : n }));
  });
  loft(mesh, [...blade.stations(0, blade.end - TIP).slice(0, -1).map(blade.ring), ...tip]);
  addBladePlates(mesh, blade);
}

// Upright plates that carry the blade, as [w, from s, to s]. They stand on the diffuser's outer skin and reach back to the blade.
const PLATES = [[.1632, 2.318, 2.328], [.283, 2.329, 2.344], [.602, 2.298, 2.318]];
function addBladePlates(mesh, blade) {
  // Outward of its inner end the blade passes each width once.
  const inBlade = (t, x) => blade.at(t).place([x, 0]), widthAt = t => inBlade(t, .1)[1];
  const corner = linspace(0, blade.end, 200).reduce((a, b) => widthAt(b) < widthAt(a) ? b : a);
  for (const [w, ...ends] of PLATES) {
    const foot = ends.map(s => {
      const at = section(s), skin = q => vAdd(at(q).p, vScale(at(q).n, skinDepth(q, s) - .001));
      return skin(border(q => skin(q)[1] < w, 4.5, 10));
    });
    const top = [.32, .08].map(x => inBlade(border(t => inBlade(t, x)[1] < w, corner, blade.end), x));
    const knee = foot.map((p, k) => vAdd(p, [0, 0, .42 * (top[k][2] - p[2])]));
    sheet(mesh, [foot, knee, top], { half: .0011, ao: .5, open: (i, j, k, l) => j === l });
  }
}

// ---- Outer skin of the diffuser ---------------------------------------------------------------------------------------
// A second skin closes the diffuser on the outside, and the tail's tray runs into it. It leaves the rim and stands off the mould
// by DEPTH, which grows with the distance ahead of the rim, times SHARE of the rail. A wall closes it at the rail INNER;
// outboard it turns down at the width WALL and lands on the panels. NOSE is its rolled front edge. Solved from its outline in
// 006 and 007.
const INNER = 5.3;
const DEPTH = pchipPts([[0, .0006], [.012, .0045], [.045, .0125], [.100, .0225], [.160, .0272], [.220, .0290], [.420, .0300]]);
const SHARE = pchipPts([[INNER, .62], [7.2, 1.12], [8.1, 1], [8.8, 1.18], [10, 1.2]]);
const NOSE = pchipPts([[INNER, 1.950], [8.1, 1.952], [8.5, 2.005], [8.8, 2.022], [10, 2.030]]), NOSE_ROLL = .009;
const WALL = pchipPts([[1.950, .565], [2.020, .585], [2.125, .610], [2.200, .624], [2.250, .638], [2.340, .656]]);
const SKIN_HALF = .0008;
const skinDepth = (q, s) => Math.max(rise(q, s), DEPTH.eval(RIM.at.eval(q) - s) * SHARE.eval(q));

// Just inside the outer face of the panel at (q, s), square to the mould at that station.
function onPanel(q, s) {
  const { p, n: [, w, h] } = section(s)(q), depth = Math.min(skinDepth(q, s), rise(q, s) + halfGauge(s) - .0005);
  return vAdd(p, vScale([0, w, h], depth / (w * w + h * h)));
}

// The skin's middle between INNER and the round corner above the wall: rows of { p, n, depth } outwards, each from the rim forward.
function skinRows() {
  const along = [0, .025, .08, .16, .26, .38, .54, .76, 1], at = (q, t) => {
    const s = lerp(RIM.at.eval(q) - .001, NOSE.eval(q), t), { p, n } = section(s)(q), depth = skinDepth(q, s);
    return { p: vAdd(p, vScale(n, depth)), n, depth };
  };
  const corner = along.map(t => border(q => {
    const { p, depth } = at(q, t);
    return p[1] + .1 * depth < WALL.eval(p[0]);
  }, 8, 10));
  const row = u => along.map((t, j) => at(lerp(INNER, corner[j], u), t));
  return spaced(u => row(u).map(q => q.p), 0, 1, .0003, .05).map(row);
}

function addDiffuserSkin(mesh) {
  const rows = skinRows(), wall = [.35, .7, 1].map(x => rows.at(-1).map(({ p, n, depth }) => {
    const r = .25 * depth, start = Math.atan2(n[1], n[2]), a = lerp(start, Math.PI / 2, x);
    return vAdd(p, [0, r * (Math.sin(a) - Math.sin(start)), r * (Math.cos(a) - Math.cos(start))]);
  }));
  const net = [...rows.map(row => row.map(q => q.p)), ...wall].map(row => {
    const [before, end] = row.slice(-2), ahead = vNorm(vSub(end, before)), up = vNorm([-ahead[2] * ahead[0], -ahead[2] * ahead[1], 1 - ahead[2] * ahead[2]]);
    const roll = a => vAdd(vScale(ahead, NOSE_ROLL * Math.sin(a)), vScale(up, -NOSE_ROLL * (1 - Math.cos(a))));
    return [...row, ...[.7, 1.35].map(a => vAdd(end, roll(a)))];
  });
  net.push(net.at(-1).map(([s, w]) => onPanel(railAt(s, w), s)));
  const last = net[0].length - 1;
  // Behind the rear slot nothing looks into the space below it: the first half of each row has no underside.
  const hidden = (i, j, upper) => !upper && j <= 5;
  sheet(mesh, net, { half: SKIN_HALF, ao: 1, hidden, open: (i, j, k, l) => i + k === 0 || (j === last && l === last) });
  addSkinEnd(mesh, net[0]);
}

// The wall at INNER from the skin's edge down to the panels. It steps over the lips of both slots.
function addSkinEnd(mesh, edge) {
  const last = edge.length - 1, edgeAt = s => {
    const i = clamp(edge.findIndex(p => p[0] <= s), 1, last), [a, b] = [edge[i - 1], edge[i]];
    return vLerp(a, b, (a[0] - s) / (a[0] - b[0]));
  };
  const lips = [FRONT_SLOT, REAR_SLOT].flatMap(slot => [...edges(slot, INNER), ...[-1e-4, 1e-4].map(d => slot.at.eval(INNER) + d)]);
  const rungs = [...edge.map(([s]) => s), ...lips].sort((a, b) => b - a).map(s => {
    const top = edgeAt(s), foot = onPanel(INNER, s), n = vCross([1, 0, 0], vSub(foot, top));
    return [top, foot].map(p => ({ p, n }));
  });
  sheet(mesh, [0, 1].map(k => rungs.map(rung => rung[k])), { half: SKIN_HALF, open: (i, j, k, l) => j === rungs.length - 1 && l === j });
}

// ---- Return behind the side intake ------------------------------------------------------------------------------------
// The dark wall in the side intake: from the free edge of the forward carbon panel to the tunnel's outer skin, at the front to the crest
// of the lip over its mouth, and further out to the shelf. Beside the wall it rolls over the crown of the tunnel; under the floor the
// edge is crisp (011) and the return falls away below.
function addTunnelReturn(mesh) {
  const edge = cheekFoot.map(f => f.p), last = edge.length - 1;
  const rows = cheekFoot.map((start, i) => {
    const p = edge[i], around = vNorm(vCross(start.n, bisector(edge[Math.max(i - 1, 0)], p, edge[Math.min(i + 1, last)])));
    const out = sstep(.66, .76, p[1]), w = p[1] - lerp(.036, .012, out);
    const s = p[0] + .006 * out + .031 * (1 - sstep(-.800, -.600, p[0]));
    const end = onFloor(s, w), d = vLen(vSub(p, end));
    const from = vAdd(p, vScale(around, lerp(.47 * d, .006, out))), to = vAdd(end, vScale([0, lerp(.36, .012, out), .33], d));
    return [start, ...[.09, .22, .45, .72, 1].map(t => bezier(p, from, to, end, t))];
  });
  emitLattice(mesh, rows, { zone: ZONE.CARBON, ao: (_, i, k) => lerp(1, .64, k / 5) });
}

function addFloor(mesh) {
  addTunnels(mesh);
  addMouthLip(mesh);
  addShelf(mesh);
  addSkids(mesh);
  addCentreStrake(mesh);
  addTray(mesh);
  addBlade(mesh);
  addDiffuserSkin(mesh);
  addTunnelReturn(mesh);
}

export { addFloor };
