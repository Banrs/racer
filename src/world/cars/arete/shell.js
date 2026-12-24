// What lies behind the openings of the Arête's skin: ducts, meshes, radiators, louvres and the lamps.
import { ZONE } from '../../carslot.js';
import { clamp, lerp, linspace, sstep, vAdd, vCross, vDot, vNorm, vScale, vSub } from '../rb17/cad.js';
import { circle, loft, tube } from '../rb17/cabinForms.js';
import { CANOPY, DOORS, FASCIA, NOSE, TAIL } from './form.js';
import { INLET, INTAKE, LAMP, OUTLET, SCALES, VENTS, inletEdge, scaleAcross, scaleLip } from './body.js';
import { curve, place, rounded } from './cuts.js';

const { PAINT, TRIM, CARBON, METAL, LENS, DRL, HEADLIGHT, CHROME, MACHINED } = ZONE, mm = p => vScale(p, 1000);

// The frames { p, n } round a closed outline drawn on a sheet.
const ringOn = (surface, view, corners) => rounded('', view, corners).flatMap(edge => edge(surface)[1].slice(0, -1)).map(([u, v]) => surface.frame(u, v));
const middle = ring => vScale(ring.reduce((a, q) => vAdd(a, q.p), [0, 0, 0]), 1 / ring.length);

// A dark box behind an opening: its walls follow the outline inwards by the steps [depth, inset], and its end is closed.
function bowl(mesh, ring, steps, zone = TRIM, ao = .3, along = null) {
  const c = middle(ring), rings = steps.map(([deep, by]) => ring.map(({ p, n }) => { const to = vSub(c, p), l = Math.hypot(...to) || 1; return mm(vAdd(vAdd(p, vScale(along ?? n, along ? deep : -deep)), vScale(to, by / l))); }));
  loft(mesh, rings, zone, ao, 'end', { hollow: true });
}

// A mesh of six-sided holes in a plane, cut to an outline `inside(x, y)`. `at(x, y)` places its points; `out` is the way it faces.
function honeycomb(mesh, [x0, x1, y0, y1], inside, at, out, { pitch = .021, bar = .0024, deep = .004, zone = TRIM, ao = .8 } = {}) {
  const r = pitch / Math.sqrt(3), h = bar / 2, ways = [90, 210, 330].map(a => [Math.cos(a * Math.PI / 180), Math.sin(a * Math.PI / 180)]);
  // Every second corner of the comb sends a bar to each of its three neighbours.
  for (let j = Math.floor(y0 / (1.5 * r)); j <= y1 / (1.5 * r); j++) for (let i = Math.floor(x0 / pitch) - 1; i <= x1 / pitch + 1; i++) {
    const c = [(i + (j & 1) / 2) * pitch, j * 1.5 * r];
    for (const [dx, dy] of ways) {
      const e = [c[0] + dx * r, c[1] + dy * r]; if (!inside(...c) && !inside(...e)) continue;
      const n = [-dy * h, dx * h], quad = [[c[0] + n[0], c[1] + n[1]], [e[0] + n[0], e[1] + n[1]], [e[0] - n[0], e[1] - n[1]], [c[0] - n[0], c[1] - n[1]]].map(q => at(...q));
      mesh.quad(...quad.map(p => mesh.v(p, out, zone, ao)));
      for (const [a, b, s] of [[0, 1, 1], [2, 3, -1]]) { const side = vNorm(vScale(vSub(at(c[0] + n[0], c[1] + n[1]), at(c[0], c[1])), s)); mesh.quad(...[quad[a], quad[b], vSub(quad[b], vScale(out, deep)), vSub(quad[a], vScale(out, deep))].map(p => mesh.v(p, side, zone, .6 * ao))); }
    }
  }
}
const insideOf = polygon => (x, y) => { let odd = false; polygon.forEach(([ax, ay], i) => { const [bx, by] = polygon.at(i - 1); if ((ay > y) !== (by > y) && x < (bx - ax) * (y - ay) / (by - ay) + ax) odd = !odd; }); return odd; };

// Behind the shut line between nose and front skin.
function addBrowSeal(mesh) {
  const line = linspace(0, 1, 600).map(v => [v, NOSE.frame(-2.30, v).p]), brow = ([s, w]) => { const [v] = line.reduce((best, q) => (Math.hypot(q[1][0] - s, q[1][1] - w) < Math.hypot(best[1][0] - s, best[1][1] - w) ? q : best)); return [-2.30, -2.285].map(u => NOSE.frame(u, v).p); };      // the point of the brow over a point of the front face
  const rows = linspace(0, 1.232, 40).map(t => { const f = FASCIA.frame(t, 0), g = FASCIA.frame(t, .03), [top, behind] = brow(f.p), way = vNorm([f.n[0], f.n[1], 0]), back = (p, d) => { const q = vSub(p, vScale(way, d)); return [q[0], Math.max(0, q[1]), q[2]]; }; return [vSub(g.p, vScale(g.n, .0004)), back(f.p, .010), back([top[0], top[1], top[2] - .004], .012), [behind[0], behind[1], behind[2] - .0004]].map(p => (t ? p : [p[0], 0, p[2]])); });
  mesh.mirrored(() => { const ids = rows.map(row => row.map(p => mesh.v(p, [-1, 0, 0], TRIM, .15))); for (let i = 1; i < ids.length; i++) for (let j = 1; j < 4; j++) mesh.quad(ids[i - 1][j - 1], ids[i - 1][j], ids[i][j], ids[i][j - 1]); });
}

// ---- The nose ----------------------------------------------------------------------------------------------------------------------

// One duct from the intake through the radiator to the outlet in the bonnet. The wind tunnel asked for it: with an open nose the air stood
// still behind the intake, cost a third of the drag and spilt over the cabin.
const RADIATOR = (w, h) => [-1.80 - .35 * (h - .27) + .06 * (w / .78) ** 2, .93 * w, .27 + 1.08 * (h - .27)];      // it leans forward
const evenly = (line, n) => { const arc = [0]; for (let i = 1; i < line.length; i++) arc.push(arc[i - 1] + Math.hypot(...line[i].map((x, k) => x - line[i - 1][k]))); return linspace(0, arc.at(-1), n).map(x => { const i = Math.max(1, arc.findIndex(y => y >= x - 1e-9)); return line[i - 1].map((v, k) => lerp(v, line[i][k], (x - arc[i - 1]) / (arc[i] - arc[i - 1] || 1))); }); };
// Rows of points as a smooth skin whose normals leave it on the side of `out` at the first point of the first row.
function skinOver(mesh, rows, out, look) {
  const n = rows[0].length, normal = (j, i) => vCross(vSub(rows[j][Math.min(n - 1, i + 1)], rows[j][Math.max(0, i - 1)]), vSub(rows[Math.min(rows.length - 1, j + 1)][i], rows[Math.max(0, j - 1)][i]));
  const middle = n >> 1, sign = vDot(normal(0, middle), out) < 0 ? -1 : 1;
  let last; rows.forEach((row, j) => { const [zone, ao] = look(j), ids = row.map((p, i) => mesh.v(p, vScale(normal(j, i), sign), zone, ao)); if (last) for (let i = 1; i < n; i++) mesh.quad(last[i - 1], last[i], ids[i], ids[i - 1]); last = ids; });
}
const onAxis = row => { row[0] = [row[0][0], 0, row[0][2]]; row[row.length - 1] = [row.at(-1)[0], 0, row.at(-1)[2]]; return row; };
function addFrontDuct(mesh) {
  const n = 97, intake = evenly(curve(INTAKE, .01).map(([w, h]) => FASCIA.frame(...place(FASCIA, 'front', w, h)).p), n), core = intake.map(([, w, h]) => RADIATOR(w, h)), back = core.map(p => vAdd(p, [.055, 0, 0]));
  const ahead = [intake.map(([s, w, h]) => [s + .0015, w * 1.001, h + .001 * Math.sign(h - .27)]), intake.map((p, i) => vAdd(vScale(p, .5), vScale(core[i], .5))), core, back].map(onAxis);
  // Behind the core the duct bends up into the recess in the bonnet: its front edge a lip over the hole, its flanks steep, its rear wall a
  // ramp that rolls out level with the skin.
  const edge = evenly(OUTLET, n).map(([s, w]) => NOSE.frame(...place(NOSE, 'plan', s, w)));
  const lines = edge.map(({ p, n: up }, i) => {
    const t = vSub(edge[Math.min(n - 1, i + 1)].p, edge[Math.max(0, i - 1)].p); let e = vNorm(vCross(up, t)); if (e[0] * (-1.52 - p[0]) - e[1] * p[1] < 0) e = vScale(e, -1); if (i === 0 || i === n - 1) e = vNorm([e[0], 0, e[2]]);
    const aft = sstep(.05, 1.0, -e[0]), fore = sstep(.35, .95, e[0]), turn = lerp(lerp(1.30, .47, aft), 1.50, fore), r = lerp(.009, .070, aft), reach = lerp(.10, .24, aft);
    const roll = linspace(0, turn, 7).map(a => vAdd(vAdd(p, vScale(e, r * Math.sin(a))), vScale(up, -r * (1 - Math.cos(a)) - .0002)));
    const z = roll.at(-1), a = back[i], b = vAdd(z, vAdd(vScale(e, reach * Math.cos(turn)), vScale(up, -reach * Math.sin(turn)))), c = vAdd(a, [.15, 0, .02]);
    return [...roll, ...[.06, .13, .21, .30, .40, .52, .66, .82, 1].map(x => { const q = 1 - x; return z.map((v, k) => q ** 3 * v + 3 * q * q * x * b[k] + 3 * q * x * x * c[k] + x ** 3 * a[k]); })];
  });
  const rows = lines[0].map((_, j) => onAxis(lines.map(line => line[j])));
  mesh.mirrored(() => {
    skinOver(mesh, ahead, [0, 0, -1], j => [TRIM, [.5, .3, .2, .15][j]]);
    skinOver(mesh, rows, [0, 0, 1], j => [j < 9 ? PAINT : TRIM, j < 7 ? .95 : [.85, .70, .5, .4, .3, .25, .2, .15, .12][j - 7]]);
  });
  return rows[11];
}

function addFrontIntake(mesh) {
  const outline = curve(INTAKE, .02), ring = outline.map(([w, h]) => FASCIA.frame(...place(FASCIA, 'front', w, h))), back = RADIATOR;
  // A mesh lies across the duct below the recess.
  const across = addFrontDuct(mesh), [fore, aft] = [across[0], across.at(-1)], inside = insideOf([[-.01, fore[0]], ...across.map(([s, w]) => [w, s]), [-.01, aft[0]]]);
  mesh.mirrored(() => honeycomb(mesh, [0, .42, fore[0] - .02, aft[0] + .02], inside, (w, s) => [s, w, lerp(fore[2], aft[2], (s - fore[0]) / (aft[0] - fore[0])) + .004], vNorm([-.35, 0, 1]), { pitch: .016, bar: .0020, ao: .55 }));
  mesh.mirrored(() => {
    // the core, with its rows of fins
    for (const [x, way] of [[-.002, -1], [.053, 1]]) { const core = ring.map(({ p }) => mesh.v(vAdd(back(p[1], p[2]), [x, 0, 0]), [way, 0, -.3 * way], METAL, .30)), hub = mesh.v(vAdd(back(0, .27), [x, 0, 0]), [way, 0, -.3 * way], METAL, .30); for (let i = 1; i < core.length; i++) mesh.tri(hub, core[i - 1], core[i]); }
    for (const h of linspace(.206, .364, 11)) { const reach = .93 * Math.max(...outline.map(([w, y], i) => { const [v, z] = outline[Math.max(0, i - 1)]; return (y > h) === (z > h) ? 0 : lerp(w, v, (h - y) / (z - y)); })); const q = [[0, h - .0012], [reach, h - .0012], [reach, h + .0012], [0, h + .0012]].map(([w, y]) => vAdd(back(w, y), [-.004, 0, 0])); mesh.quad(...q.map(p => mesh.v(p, [-1, 0, .3], MACHINED, .4))); }
  });
  const face = (w, h) => { const f = FASCIA.frame(...place(FASCIA, 'front', clamp(w, .0005, .80), clamp(h, .14, .39))); return vAdd(f.p, [.034, 0, 0]); };
  mesh.mirrored(() => honeycomb(mesh, [0, .80, .13, .40], insideOf([[-.01, .372], ...outline, [-.01, .198]]), (w, h) => { const p = face(w, h); return [p[0], w, h]; }, vNorm([-1, 0, .12]), { pitch: .024, bar: .0026 }));
  // a blade across the opening
  const h = .290; mesh.mirrored(() => loft(mesh, linspace(0, .741, 12).map(w => { const p = face(w, h); return [[-.004, .0006], [.004, .0032], [.030, .0022], [.030, -.0012], [.004, -.0022]].map(([s, y]) => mm([p[0] - .010 + s, w, h + y])); }), CARBON, .9));
}

// Louvres over the front wheels let the pressure out of the wheel house.
function addVentWalls(mesh) {
  const ring = ringOn(NOSE, 'plan', VENTS), tub = s => .352 + Math.sqrt(Math.max(.05, .392 ** 2 - (s + 1.35) ** 2)), c = middle(ring);
  mesh.mirrored(() => loft(mesh, [0, 1].map(k => ring.map(({ p }) => { const to = vSub(c, p), l = Math.hypot(...to); return mm([p[0] + to[0] / l * .001, p[1] + to[1] / l * .001, k ? Math.min(p[2] - .030, tub(p[0]) - .030) : p[2] - .002]); })), TRIM, .2, false, { hollow: true }));
}
// The scales over the slots. Each grows out of the fender, swells to its lip and is lost in the skin again at both ends.
function addScales(mesh) {
  const { count, long, lift } = SCALES, swell = u => sstep(0, .86, u) * (1 - .12 * sstep(.84, 1, u)), wide = x => sstep(0, .36, x) * sstep(1, .64, x);
  mesh.mirrored(() => {
    for (let k = 0; k < count; k++) loft(mesh, linspace(.02, .98, 33).map(x => {
      const lip = scaleLip(k, x), w = scaleAcross(x), up = u => -.0022 + (lift + .0022) * wide(x) * swell(u);
      const section = [...linspace(0, .97, 15).map(u => [u, up(u)]), [.992, up(1) - .0004], [1, up(1) - .0016], [.992, up(1) - .0029], ...linspace(.95, 0, 14).map(u => [u, up(u) - .0034])];
      return section.map(([u, y]) => { const { p, n } = NOSE.frame(...place(NOSE, 'plan', lip - long * (1 - u), w)); return mm(vAdd(p, vScale(n, y))); });
    }), PAINT, .95);
  });
}
function addFenderVents(mesh) { addVentWalls(mesh); addScales(mesh); }

// The inlet in the roof: its floor slopes down between upright walls and goes on below the skin.
function addInlet(mesh) {
  const { from, long } = INLET, side = inletEdge().filter(([s, w], i, all) => w > .001 && (i === 0 || s > all[i - 1][0] + 1e-5)), end = side.at(-1), way = [...side, [from + long + .015, end[1]], [from + long + .040, end[1]]];
  mesh.mirrored(() => {
    const rows = way.map(([s, w]) => {
      const { p, n } = CANOPY.frame(...place(CANOPY, 'plan', s, w)), deep = .0045 + .034 * clamp((s - from) / long, 0, 1.1) ** 1.35, round = Math.min(.008, .4 * w, .7 * deep), floor = CANOPY.frame(...place(CANOPY, 'plan', s, .0005));
      const wall = [vAdd(p, vScale(n, -.0022)), ...linspace(0, Math.PI / 2, 5).map(a => [p[0], w - round * (1 - Math.cos(a)), p[2] - deep + round * (1 - Math.sin(a))]), ...[.5, 0].map(x => [p[0], (w - round) * x, lerp(floor.p[2], p[2], x) - deep])];
      return wall;
    });
    skinOver(mesh, rows, [0, -1, 0], j => (j < rows.length - 3 ? [PAINT, lerp(.95, .55, j / rows.length)] : [TRIM, .12]));
    const [hub, ...last] = [[rows.at(-1)[0][0], 0, rows.at(-1)[0][2]], ...rows.at(-1)].map(p => mesh.v(p, [-1, 0, 0], TRIM, .1)); for (let i = 1; i < last.length; i++) mesh.tri(hub, last[i - 1], last[i]);
  });
}

// ---- The lamps --------------------------------------------------------------------------------------------------------------------------

// Three blades of light stacked under a clear cover: the running light is their front edges, the beams come from between them.
const HEADLAMP = [-2.02, .775, .505];
function addLamps(mesh, lenses) {
  const ring = ringOn(NOSE, 'plan', LAMP), under = (s, w, deep) => { const { p, n } = NOSE.frame(...place(NOSE, 'plan', s, w)); return vSub(p, vScale(n, deep)); };
  const long = curve([[-2.118, .612], [-2.080, .725], [-2.012, .838], [-1.945, .866], [-1.865, .876]], .016);
  mesh.mirrored(() => {
    bowl(mesh, ring, [[.012, -.001], [.050, .004], [.075, .016]], TRIM, .35);
    [[0, .010, 1], [.020, .021, .90], [.040, .032, .74]].forEach(([back, deep, share], k) => {
      const path = long.slice(0, Math.round(long.length * share)).map(([s, w], i, all) => { const [a, b] = [all[Math.max(0, i - 1)], all[Math.min(all.length - 1, i + 1)]], d = [b[0] - a[0], b[1] - a[1]], l = Math.hypot(...d); return under(s + d[1] / l * back, w - d[0] / l * back, deep); });
      blade(mesh, path, k);
    });
    for (const [s, w, r] of [[-2.046, .742, 15], [-2.000, .800, 15], [-1.944, .836, 13]]) projector(mesh, under(s, w, .030), r);
  });
  // The cover lies flush in the opening.
  const c = middle(ring), flat = ring.map(({ p, n }) => vSub(vAdd(p, vScale(vSub(c, p), .012)), vScale(n, .0016)));
  lenses.mirrored(() => cover(lenses, flat, ring.map(q => q.n), (s, w) => NOSE.frame(...place(NOSE, 'plan', s, w))));
}
// A thin shelf whose front edge glows.
function blade(mesh, path, k) {
  const tangents = path.map((p, i) => vNorm(vSub(path[Math.min(path.length - 1, i + 1)], path[Math.max(0, i - 1)])));
  const place3 = (i, out, up) => { const t = tangents[i], o = vNorm(vCross(t, [0, 0, 1])), f = o[0] < 0 || (Math.abs(o[0]) < .3 && o[1] > 0) ? o : vScale(o, -1); return mm(vAdd(vAdd(path[i], vScale(f, out)), [0, 0, up])); };
  loft(mesh, path.map((_, i) => [[.0045, .0024], [.0060, 0], [.0045, -.0024], [.0005, -.0024], [.0005, .0024]].map(q => place3(i, ...q))), DRL, 1);
  loft(mesh, path.map((_, i) => [[.0010, .0030], [.0010, -.0030], [-.022, -.0030 - .002 * k], [-.022, .0030]].map(q => place3(i, ...q))), CHROME, .55);
}
function projector(mesh, at, r) {
  const frame = (x, y, z) => vAdd(mm(at), [-z, x, y]), lathe = (rows, zone, ao) => loft(mesh, rows.map(([z, q]) => circle(0, 0, q, 20).map(([x, y]) => frame(x, y, z))), zone, ao, 'end');
  lathe([[-30, r + 4], [2, r + 4], [4, r + 2.5], [3, r + .5]], CHROME, .6); lathe([[2, r], [5, .8 * r], [7, .42 * r]], HEADLIGHT, 1);
}
// A skin across an outline that follows the sheet: triangles from a line down its middle.
function cover(mesh, points, normals) {
  loft(mesh, [points.map((p, i) => mm(vSub(p, vScale(normals[i], .003)))), points.map(mm)], LENS, 1, 'end');
}

// ---- The side intakes and the wheel houses' neighbours -----------------------------------------------------------------------------

// The roof of the side intake, from the door's skin, which runs on inside, up to the underside of the quarter; and the same under the end of the fender.
function addIntakeRoof(mesh) {
  for (const [cover, from, to] of [[TAIL, .456, .865], [NOSE, -1.345, -.903]]) {
  const rows = linspace(from, to, 18).map(s => { const a = s < -1.155 ? [s, .927, .352 + Math.sqrt(.392 ** 2 - (s + 1.35) ** 2) - .002] : DOORS.frame(Math.min(s, .84), .612).p, q = cover.frame(s, cover === NOSE ? .550 : .575), b = vSub(q.p, vScale(q.n, .0004)); return linspace(0, 1, 5).map(x => [s, lerp(a[1], b[1], x), lerp(a[2], b[2], x)]); });
  mesh.mirrored(() => { const ids = rows.map(row => row.map(p => mesh.v(p, [0, 0, -1], TRIM, .3))); for (let i = 1; i < ids.length; i++) for (let j = 1; j < 5; j++) mesh.quad(ids[i - 1][j - 1], ids[i - 1][j], ids[i][j], ids[i][j - 1]); });
  }
}

function addSideIntake(mesh) {
  addIntakeRoof(mesh);
  const depth = .80, rows = linspace(.60, 1, 22).map(v => DOORS.frame(depth, v).p).filter(p => p[2] < .80).map(p => { const out = TAIL.frame(...place(TAIL, 'side', depth, clamp(p[2], .16, .80))).p; return linspace(0, 1, 7).map(x => [depth + .03 * Math.sin(Math.PI * x), lerp(p[1] - .01, out[1] - .004, x), p[2]]); });
  mesh.mirrored(() => {
    const ids = rows.map(row => row.map(p => mesh.v(p, [-1, 0, 0], METAL, .22)));
    for (let i = 1; i < ids.length; i++) for (let j = 1; j < ids[i].length; j++) mesh.quad(ids[i - 1][j - 1], ids[i - 1][j], ids[i][j], ids[i][j - 1]);
  });
  // The mesh fits between the door's skin and the quarter's where it stands.
  const MESH = .735, inner = linspace(.60, 1, 22).map(v => DOORS.frame(MESH, v).p), outer = inner.map(p => TAIL.frame(...place(TAIL, 'side', MESH, clamp(p[2], .16, .80))).p);
  const polygon = [...inner.map(p => [p[1] - .004, p[2]]), ...outer.toReversed().map(p => [p[1] - .013, p[2]])];
  mesh.mirrored(() => honeycomb(mesh, [.70, 1.04, .15, .80], insideOf(polygon), (w, h) => [MESH, w, h], [-1, 0, 0], { pitch: .022, bar: .0024, ao: .5 }));
}

const addShell = (mesh, lenses) => { addBrowSeal(mesh); addFrontIntake(mesh); addFenderVents(mesh); addInlet(mesh); addLamps(mesh, lenses); addSideIntake(mesh); };
void [vDot, tube, sstep];

export { HEADLAMP, addBrowSeal, addFrontDuct, addInlet, addIntakeRoof, addLamps, addScales, addShell, addVentWalls, bowl, honeycomb, insideOf, middle, ringOn, skinOver };
