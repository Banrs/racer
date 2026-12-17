// Carbon beside the sill: the vane behind the front wheel with its shelf, the fence ahead of the rear wheel, the floor
// stay and the fixings of the undercut. Edges triangulated from photographs 003, 004, 006 and 007 (see HANDOFF.md).
import { ZONE } from '../../carslot.js';
import { analyticSurface, clamp, cubicPts, emitSweep, lerp, linspace, pchipPts, sstep5, vAdd, vDot, vLen, vLerp, vScale, vSub, vNorm, vCross, bisector } from './cad.js';

import { panelEdge, panelSurface } from './body.js';

// A thin moulded part, described on the neutral surface. Offset along the
// local normal, then turn the two faces into each other round the perimeter.
// Rounding is continuous at the four corners as well as along the free edges.
function carbonPlate(mesh, rows, { half = .002, radius = 1, gauge = null, opening = null, zone = ZONE.CARBON, ao = .85, mirror = true } = {}) {
  const v0 = mesh.vertexCount, i0 = mesh.i.length;
  const n = rows.length, m = rows[0].length;
  const at = (i, j) => rows[clamp(i, 0, n - 1)][clamp(j, 0, m - 1)];
  const net = rows.map((row, i) => row.map((p, j) => {
    const u = bisector(at(i - 1, j), p, at(i + 1, j)), v = bisector(at(i, j - 1), p, at(i, j + 1));
    const normal = vNorm(vCross(u, v));
    const t = typeof half === 'number' ? half : half(p, i, j);
    const d = gauge ? gauge(p, normal, i, j) : vScale(normal, t);
    return { p, normal, t, d, upper: vAdd(p, d), lower: vSub(p, d) };
  }));
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) {
    const q = net[i][j];
    const normal = side => {
      if (!gauge) return q.normal;
      const p = (x, y) => net[clamp(x, 0, n - 1)][clamp(y, 0, m - 1)][side];
      return vNorm(vCross(bisector(p(i - 1, j), q[side], p(i + 1, j)), bisector(p(i, j - 1), q[side], p(i, j + 1))));
    };
    q.a = mesh.v(q.upper, normal('upper'), zone, ao);
    const behind = vScale(normal('lower'), -1);
    if (!opening || !opening(i, j, q.lower, behind)) q.b = mesh.v(q.lower, behind, zone, ao);
  }
  for (let i = 1; i < n; i++) for (let j = 1; j < m; j++) {
    const p = net[i - 1][j - 1], q = net[i][j - 1], r = net[i][j], s = net[i - 1][j];
    mesh.quad(p.a, q.a, r.a, s.a);
    if (s.b != null && r.b != null && q.b != null && p.b != null) mesh.quad(s.b, r.b, q.b, p.b);
  }
  const rim = [
    ...net.slice(0, -1).map(row => row[0]), ...net[n - 1].slice(0, -1),
    ...net.slice(1).reverse().map(row => row[m - 1]), ...net[0].slice(1).reverse(),
  ];
  const hems = rim.map(({ p, normal, t, d, a, b }, i) => {
    const e = bisector(rim.at(i - 1).p, p, rim[(i + 1) % rim.length].p);
    const out = vNorm(vCross(e, normal)), ids = [a];
    const steps = gauge ? 8 : 6;
    const flat = gauge ? sstep5(t, 2 * t, vLen(d)) : 0;
    for (let k = 1; k < steps; k++) {
      const angle = k * Math.PI / steps, c = Math.cos(angle), s = Math.sin(angle);
      let q = vAdd(p, vAdd(vScale(d, c), vScale(out, t * radius * s)));
      let n = vAdd(vScale(normal, radius * c), vScale(out, s));
      if (flat) {
        // The wide shoe turns underneath at both sides onto a flat seat.
        const along = vNorm(d), down = vNorm(vCross(e, along));
        const a = Math.min(3, k, steps - k) * Math.PI / 3, sign = Math.sign(4 - k);
        const tip = vAdd(vScale(d, sign), vScale(along, sign * .5 * t * Math.sin(a)));
        const heel = vAdd(tip, vScale(down, .5 * t * (1 - Math.cos(a))));
        q = vLerp(q, vAdd(p, heel), flat);
        n = vLerp(n, vAdd(vScale(along, sign * Math.sin(a)), vScale(down, -Math.cos(a))), flat);
      }
      ids.push(mesh.v(q, n, zone, ao));
    }
    ids.push(b);
    return ids;
  });
  for (let i = 0; i < hems.length; i++) {
    const a = hems.at(i - 1), b = hems[i];
    for (let k = 1; k < a.length; k++) mesh.quad(a[k - 1], a[k], b[k], b[k - 1]);
  }
  if (mirror) mesh.mirrorRange(v0, i0);
}

const column = (rows, k) => pchipPts(rows.map((r) => [r[0], r[k]]));

// ---- vane --------------------------------------------------------------------------------------------------------
// Trailing edge, from the floor up to the lip of the mouth: h, s, w.
const VANE_EDGE = [[.0705, -.306, 1.006], [.074, -.2965, 1.014], [.082, -.2905, 1.020], [.095, -.2865, 1.0225], [.111, -.2850, 1.0215], [.149, -.2860, 1.0105],
  [.196, -.299, .9895], [.258, -.337, .9655], [.305, -.3775, .945], [.357, -.432, .9225], [.4025, -.485, .9025],
  [.449, -.539, .884], [.505, -.607, .8665], [.5414, -.6524, .8562], [.5583, -.6735, .8523], [.5727, -.6905, .8507], [.5803, -.6995, .8500],
  [.5865, -.7050, .8497], [.592, -.7078, .8496], [.598, -.7085, .8497], [.605, -.7078, .8502], [.612, -.7050, .8512], [.618, -.7015, .8530]];
const edgeS = column(VANE_EDGE, 1), edgeW = column(VANE_EDGE, 2);
const LEAD_S = -1.045, leadW = pchipPts([[.07, .640], [.124, .6335], [.198, .6268], [.31, .6244], [.42, .6262], [.494, .6317], [.568, .6427], [.588, .6465], [.617, .657]]);
// Fold one continuous edge from the base of the fender to the underside
// of the door. At the top the cross section is part of the flank itself.
// Carry it round the bend in the local frame of the opening.
function rimSections() {
  const edge = [...panelEdge('fenderF', 7), ...panelEdge('hook', 7).slice(1)];
  const section = panelEdge('flank', 7, 1);
  const base = edge.map(({ p, n }, i) => {
    // Average the direction over a physical chord. A trim can pass within
    // a few microns of a grid line on an otherwise broad curve.
    let a = i, b = i;
    while (a && vLen(vSub(edge[a].p, p)) < .005) a--;
    while (b + 1 < edge.length && vLen(vSub(edge[b].p, p)) < .005) b++;
    const along = vAdd(vNorm(vSub(p, edge[a].p)), vNorm(vSub(edge[b].p, p)));
    const out = vNorm(vCross(n, along)), dir = vCross(out, n);
    return { p, n, dir, out };
  });
  const end = base.at(-1);
  const toLocal = v => [vDot(v, end.dir), vDot(v, end.n), vDot(v, end.out)];
  // Keep the exact trim at the door. Follow the turn densely only where
  // its normal rotates quickly. The two flat runs need very few spans.
  const mould = panelSurface('flank');
  const profile = [0, .083, .165, .24, .30, .35, .392, .434, .48, .534, .614, .70, .84, 1].map(t => {
    const v = lerp(section[0].v, section.at(-1).v, t);
    const { p, n } = mould.frame(section[0].u, v);
    return {
      position: toLocal(vSub(p, end.p)), normal: toLocal(n), t,
    };
  });
  return base.map(({ p, n, dir, out }, i) => {
    if (i === base.length - 1) return section.map(f => ({
      ...f, t: (f.v - section[0].v) / (section.at(-1).v - section[0].v),
    }));
    const global = ([s, a, b]) => vAdd(vScale(dir, s), vAdd(vScale(n, a), vScale(out, b)));
    const f = sstep5(-.908, -.782, p[0]), g = sstep5(.301, .414, p[2]);
    const r = lerp(.00220, .00315, g);
    const depth = lerp(.003, .011, g);
    return profile.map(({ position, normal, t }, j) => {
      if (!j) return { p, n, t };
      const theta = Math.PI * Math.min(1, t / .65);
      const c = Math.cos(theta), s = Math.sin(theta);
      const back = Math.max(0, (t - .65) / .35) * depth;
      const v = [0, r * (c - 1), r * s - back];
      return { t, p: vAdd(p, global(vLerp(v, position, f))),
        n: vNorm(global(vLerp([0, c, s], normal, f))) };
    });
  });
}
const rim = rimSections();
const roofEdge = [
  ...rim.filter(row => row[0].p[2] > .563).map(row => row.at(-1)),
  ...panelEdge('flank', 0, 1, [25, 28]).slice(1),
];

function addMouthLip(mesh) {
  const v0 = mesh.vertexCount, i0 = mesh.i.length;
  let last;
  for (const section of rim) {
    const row = section.map(({ p, n, t }) => ({ t, id: mesh.v(p, n, ZONE.PAINT) }));
    if (last) {
      let i = 0, j = 0;
      while (i < last.length - 1 || j < row.length - 1) {
        const a = last[i], b = row[j];
        if (j === row.length - 1 || (i < last.length - 1 && last[i + 1].t + a.t < row[j + 1].t + b.t)) {
          mesh.tri(a.id, b.id, last[++i].id);
        } else mesh.tri(a.id, b.id, row[++j].id);
      }
    }
    last = row;
  }
  mesh.mirrorRange(v0, i0);
}

// The edge sweeps out across the air coming off the wheel, then turns
// parallel to the floor. Its bow is largest near the shelf. The top follows
// the carbon liner and the foot rises clear of the tunnel entrance.
const bow = pchipPts([[.07, -.009], [.145, -.010], [.225, .014], [.303, .041],
  [.39, .032], [.480, .011], [.555, .002], [.618, -.002]]);
function vanePoint(u, h) {
  const height = clamp(h, .0705, .618), se = edgeS.eval(height), we = edgeW.eval(height);
  return [lerp(LEAD_S, se, u), lerp(leadW.eval(height), we, u) + bow.eval(height) * Math.sin(Math.PI * u), h];
}
// The fore part of the vane runs inboard to the wheel tub. Use the
// same waterlines to locate the flange on the edge of the floor.
function apronReach(h) {
  return .163 + .079 * sstep5(.225, .0355, h) - .100 * sstep5(.292, .565, h);
}
function vaneWidth(s, h) {
  if (s < LEAD_S) {
    const reach = apronReach(h), r = clamp((LEAD_S - s) / reach, 0, 1), u = 1 - r;
    const w = vanePoint(0, h)[1], slope = (vaneWidth(LEAD_S + .0001, h) - w) / .0001;
    const width = .614 + .007 * sstep5(.292, .565, h);
    // Let the tight return into the upper duct start near the shelf.
    const atFoot = sstep5(.236, .105, h);
    const curve = r * r * (width * (1 + 2 * u) + .009 * u) + u * u * (3 * r * (w - reach * slope / 3) + u * w);
    return lerp(curve, width + (w - width) * u ** (slope * reach / (w - width)), atFoot);
  }
  return vanePoint((s - LEAD_S) / (edgeS.eval(h) - LEAD_S), h)[1];
}

// Surface rows can start or end on a prescribed tangent plane. Compute
// the other normals from chords on the actual loft, even around the fillet.
function loftGrid(mesh, grid, reverse, zone = ZONE.CARBON) {
  const last = grid.length - 1, width = grid[0].length - 1;
  const rows = grid.map((row, i) => row.map(({ p, n }, j) => {
    if (!n) {
      const x = bisector(grid[Math.max(0, i - 1)][j].p, p, grid[Math.min(i + 1, last)][j].p);
      const y = bisector(row[Math.max(0, j - 1)].p, p, row[Math.min(width, j + 1)].p);
      n = reverse ? vCross(y, x) : vCross(x, y);
    }
    return mesh.v(p, n, zone, .85);
  }));
  for (let i = 1; i < rows.length; i++) {
    const a = rows[i - 1], b = rows[i];
    for (let j = 1; j <= width; j++) {
      if (reverse) mesh.quad(a[j - 1], a[j], b[j], b[j - 1]);
      else mesh.quad(a[j - 1], b[j - 1], b[j], a[j]);
    }
  }
}

function addVane(mesh) {
  // The shelf joins the outside of the vane in a flared socket, round
  // at the trailing end. Place the rows of both skins on its boundary.
  // The top turns up to the jamb as it clears the shelf. Leave a
  // running clearance to the wheelhouse liner all the way across.
  const crownLine = cubicPts([[0, .5896], [.14, .5910], [.34, .5952], [.57, .6007],
    [.732, .6030], [.845, .60335], [.911, .6039], [1, .6071]]);
  const n = 17, start = 6, end = start + n, u0 = .1485, u1 = .5455;
  const foot = rim[0], m = foot.length - 1;
  const cols = [...linspace(0, u0, start + 1), ...linspace(u0, u1, n + 1).slice(1), ...linspace(u1, 1, 15).slice(1)];
  const rows = linspace(0, Math.PI, m + 1);
  const first = 18, final = first + m;
  const vane = cols.map(u => {
    const f = clamp((u - u0) / (u1 - u0), 0, 1);
    const blend = sstep5(.60, 1, f);
    const lo = .299 + .010 * f - lerp(.0092, .010, blend);
    const hi = .299 + .010 * f + lerp(.027, .010, blend);
    const bend = -.0038 * sstep5(u0 - .044, u0, u) * sstep5(u0 + .044, u0, u) + .0123 * sstep5(u1 - .069, u1, u) * sstep5(u1 + .080, u1, u);
    const heights = [
      .0705, .072, .074, .077, .081, .086, .092, ...linspace(.099, lo, first - 6).slice(0, -1),
      ...rows.map(t => lerp(lo, hi, .34 * t / Math.PI + .33 * (1 - Math.cos(t)))),
      ...linspace(hi, .535, 15).slice(1), ...linspace(.542, .577, 6), ...linspace(.581, .611, 9),
    ];
    return heights.map((h, j) => {
      const x = u + (j >= first && j <= final ? bend * Math.sin(rows[j - first]) : 0);
      const drop = .035 * sstep5(.283, .129, x) * sstep5(.154, .0705, h);
      const crown = (.611 - crownLine.eval(x)) * sstep5(.486, .611, h);
      const p = vanePoint(x, h - crown - drop);
      // Local stations remain perpendicular to the fillet across the foot.
      const local = sstep5(.173, lo, h) * sstep5(.405, hi, h) * sstep5(.883, .624, x);
      p[0] = lerp(p[0], lerp(LEAD_S, -.377, x), local);
      p[1] = vaneWidth(p[0], p[2]);
      return p;
    });
  });
  // Behind the tyre the same wall continues inboard of the wheelhouse
  // and curls below the shelf. The bottom stays level until the scallop
  // under the leading third of the vane (003, 004 and low rear 006).
  const apron = [0, .012, .032, .062, .11, .18, .27, .38, .50, .63, .76, .88].map(u =>
    vane[0].map(([s, , h]) => {
      const roll = .018 * (1 - Math.sqrt(Math.max(0, 1 - Math.max(0, 1 - u / .105) ** 2)));
      const z = h + roll * sstep5(.123, .0355, h);
      const x = s - (1 - u) * apronReach(z);
      return [x, vaneWidth(x, z), z];
    }));
  const socket = cols.map(() => []);
  const opening = (i, j, p, normal) => {
    i -= apron.length;
    if (i < start || i > end || j < first || j > final) return false;
    socket[i][j - first] = { p, n: normal };
    return i > start && i < end && j > first && j < final;
  };
  carbonPlate(mesh, [...apron, ...vane], {
    half: (_, i) => lerp(.00245, .00155, sstep5(.644, 1, cols[Math.max(0, i - apron.length)])), opening,
  });
  const v0 = mesh.vertexCount, i0 = mesh.i.length;
  attachShelf(mesh, socket.slice(start, end + 1), foot);
  mesh.mirrorRange(v0, i0);
}

function attachShelf(mesh, socket, foot) {
  // Follow the small paint return with the actual section at the foot
  // of the opening, easing the gauge toward the inboard end.
  const x0 = foot[0].p[0], x1 = -.693, m = foot.length - 1;
  const w = cubicPts([[x0, foot[0].p[1]], [-.920, .9500], [-.870, .9290], [-.806, .9000],
    [-.742, .8715], [-.710, .8608], [x1, .8545]], -.40, -.515);
  const z = cubicPts([[x0, foot[0].p[2]], [-.87, .2993], [-.78, .3029], [-.716, .3060], [x1, .30735]], .029, .020);
  const edge = socket.map((_, i) => {
    if (!i) return foot;
    const x = lerp(x0, x1, i / (socket.length - 1));
    const p = [x, w.eval(x), z.eval(x)], gauge = lerp(1, .73, sstep5(-.816, x1, x));
    const angle = Math.atan(w.deriv(x)) - Math.atan(-.40);
    const c = Math.cos(angle), s = Math.sin(angle);
    const orient = ([x, y, h]) => [x * c - s * y, x * s + c * y, h];
    return foot.map(a => ({
      p: vAdd(p, vScale(orient(vSub(a.p, foot[0].p)), gauge)), n: orient(a.n),
    }));
  });
  loftGrid(mesh, edge, true);
  const underside = panelEdge('fenderF', 26).reverse();
  const stations = [...underside.map(({ p }) => (underside[0].p[1] - p[1]) / .246), ...linspace(.16, 1, 9)];
  const project = (v, n) => vSub(v, vScale(n, vDot(v, n)));
  const fillet = (i, j) => {
    const a = edge[i][j], b = socket[i][j], low = j === 0, f = i / (socket.length - 1);
    const roll = sstep5(.66, 1, f);
    const radius = j === m ? lerp(.0248, .009, roll) : .008;
    const theta = Math.PI * j / m;
    const dir = vNorm(project([Math.sin(theta), 0, -Math.cos(theta)], b.n));
    const offset = vSub(b.p, a.p);
    const atLip = sstep5(.77, 1, f);
    const u = vNorm(project(vLerp(vNorm(offset), [.891, -.454, .017], atLip), a.n));
    const length = vDot(offset, u);
    const reach = lerp(Math.max(.002, length - radius), .0058, atLip);
    const mid = vAdd(a.p, vScale(u, reach));
    const w = lerp(Math.min(radius, vLen(vSub(b.p, mid)) * .82), .009, atLip);
    const guide = vAdd(mid, vScale(u, .552 * w));
    const back = vSub(b.p, vScale(dir, .552 * w));
    const line = stations.map((t, k) => {
      if (!k) return a;
      if (low && !i && k < underside.length) return underside[k];
      const lead = sstep5(0, .088, t) * sstep5(.275, .118, t);
      const p = vLerp(a.p, mid, t);
      p[0] += .00255 * lead * sstep5(.095, 0, f) * (low ? 0 : 1);
      return { p };
    });
    for (let k = 1; k < 7; k++) {
      const t = k / 7, h = 1 - t;
      line.push({ p: vAdd(vAdd(vScale(mid, h ** 3), vScale(guide, 3 * h * h * t)),
        vAdd(vScale(back, 3 * h * t * t), vScale(b.p, t ** 3))) });
    }
    line.push(b);
    return line;
  };
  const loft = [
    ...edge.slice(0, -1).map((_, i) => fillet(i, 0)),
    ...foot.map((_, j) => fillet(edge.length - 1, j)),
    ...edge.slice(0, -1).map((_, i) => fillet(i, m)).reverse(),
  ];
  loftGrid(mesh, loft, false);
  // Leading radius in the wheel well. The top and underside spread
  // into the same aperture on this side of the vane as on the other.
  const lower = loft[0], upper = loft.at(-1);
  const nose = lower.slice(underside.length - 1).map((a, k, arr) => {
    if (k === arr.length - 1) return socket[0];
    const b = upper[k + underside.length - 1];
    const reach = (.00066 + .00152 * sstep5(.933, .921, a.p[1])) * sstep5(.697, .743, a.p[1]);
    return foot.map((_, j) => {
      if (!j) return a;
      if (j === m) return b;
      const t = Math.PI * j / m;
      const p = vLerp(a.p, b.p, .34 * j / m + .33 * (1 - Math.cos(t)));
      p[0] -= reach * Math.sin(t);
      const flat = vLerp(socket[0][0].p, socket[0][m].p, .34 * j / m + .33 * (1 - Math.cos(t)));
      const follow = vScale(vSub(socket[0][j].p, flat), sstep5(.762, .7, a.p[1]));
      return { p: vAdd(p, follow) };
    });
  });
  loftGrid(mesh, nose, false);

}

// Fence ahead of the rear wheel.
const fenceTop = pchipPts([[.714, .043], [.739, .052], [.781, .086], [.825, .130],
  [.885, .194], [.945, .260], [.992, .309], [1.018, .330], [1.045, .341],
  [1.083, .346], [1.137, .350], [1.190, .352]]);
const opening = pchipPts([[.714, 0], [.916, 0], [.924, .0025], [.928, .011],
  [.939, .032], [.964, .069], [.983, .089], [1.006, .098], [1.041, .102],
  [1.114, .104], [1.150, .100], [1.165, .093], [1.174, .074], [1.180, .019],
  [1.183, .003], [1.186, 0], [1.190, 0]]);
const fenceWidth = pchipPts([[.714, 1.0160], [.763, 1.0190], [.920, 1.0220],
  [1.015, 1.0260], [1.119, 1.0315], [1.190, 1.0360]]);

function addFence(mesh, bladeHeight) {
  const ss = [...linspace(.714, .754, 7), ...linspace(.754, .907, 12).slice(1), ...linspace(.911, .942, 10), ...linspace(.945, 1.14, 17),
    ...linspace(1.143, 1.173, 9), ...linspace(1.174, 1.190, 14)];
  const flare = [];
  const rows = ss.map((x, i) => {
    const rear = sstep5(1.084, 1.190, x);
    const station = h => x + rear * .047 * clamp((.35 - h) / .310, 0, 1) ** 2;
    const wall = h => fenceWidth.eval(x) + .0031 * sstep5(.04, .31, h);
    const low = bladeHeight(station(.04), wall(.04)) + .0023 + opening.eval(x);
    const high = fenceTop.eval(x), r = .0086 * sstep5(.714, .754, x) * sstep5(.932, .915, x);
    const blend = Math.min((high - low) * .46, .014);
    const heights = [
      ...linspace(0, Math.PI / 2, 6).map(a => low + blend * (1 - Math.cos(a))),
      ...linspace(low + blend, high, 8).slice(1),
    ];
    flare[i] = heights.map((_, j) => r * (1 - Math.sin(Math.min(j, 5) * Math.PI / 10)));
    return heights.map(h => [station(h), wall(h), h]);
  });
  carbonPlate(mesh, rows, {
    half: .00185, ao: .84,
    // Flare into a bonded shoe on both sides. Its bottom surface follows
    // the local crossfall of the blade, even at the rolled ends.
    gauge: (p, n, i, j) => {
      const d = vScale(n, .00185);
      if (!flare[i][j]) return d;
      const sw = Math.sign(n[1]) * flare[i][j];
      const dh = bladeHeight(p[0], p[1] + sw) - bladeHeight(p[0], p[1]);
      return vAdd(d, [0, sw, dh]);
    },
  });
}

// Round heads on the service panel and the two short, recessed fixings on
// the inside of the vane. Anchor them on the mould, including its slope.
function addFixings(mesh, surface) {
  function insert(p, n, axis, rx, ry) {
    const a = vNorm(vCross(n, axis)), b = vCross(n, a);
    const edge = (x, y, z) => vAdd(p, vAdd(vScale(n, z), vAdd(vScale(a, x), vScale(b, y))));
    const ring = [[1, -.0010], [1, .0001], [.90, .00045], [.52, .00045], [.46, .0001]];
    const v0 = mesh.vertexCount, i0 = mesh.i.length;
    const lid = mesh.v(edge(0, 0, .0001), n, ZONE.TRIM);
    const back = mesh.v(edge(0, 0, -.001), vScale(n, -1), ZONE.TRIM);
    let last;
    for (const t of linspace(0, Math.PI * 2, 19)) {
      const c = Math.cos(t), d = Math.sin(t), side = vNorm(vAdd(vScale(a, c / rx), vScale(b, d / ry)));
      const normals = [vNorm(vSub(side, n)), side, n, n, vNorm(vSub(n, side))];
      const row = ring.map(([r, h], j) => mesh.v(edge(rx * r * c, ry * r * d, h), normals[j], j < 4 ? ZONE.METAL : ZONE.TRIM, .72));
      if (last) {
        for (let j = 1; j < row.length; j++) mesh.quad(last[j - 1], row[j - 1], row[j], last[j]);
        mesh.tri(lid, last.at(-1), row.at(-1));
        mesh.tri(back, row[0], last[0]);
      }
      last = row;
    }
    mesh.mirrorRange(v0, i0);
  }
  for (const [s, v] of [[-.044, .371], [.1334, .366], [.341, .364]]) {
    const { p, n } = surface.frame((s + .8) / 2, v);
    insert(p, n, [1, 0, 0], .00425, .00425);
  }
  const plate = analyticSurface((s, h) => [s, vaneWidth(s, h), h]);
  for (const [s, h] of [[-.8665, .300], [-.9805, .287]]) {
    const { p, n } = plate.frame(s, h);
    insert(vAdd(p, vScale(n, .0024)), n, [1, 0, 0], .005, .0026);
  }
}

// The blade is carried across the open slot by swept ribs. The second rib
// shares its outboard fastening with the clevis on the diagonal stay.
function addStay(mesh, bladeHeight) {
  const carbon = ZONE.CARBON, steel = ZONE.METAL;
  const pin = (p, q, r, zone = steel) => emitSweep(mesh, [p, q],
    (_, phi) => [r * Math.cos(phi), r * Math.sin(phi)], { zone, nSect: 14 });
  for (const [s, dx, width] of [[.159, .027, .994], [.531, .035, .995], [.772, .031, .992]]) {
    const ribs = linspace(0, 1, 8).map(t => {
      const w = lerp(.960, width, t), x = s + t * dx;
      const z = bladeHeight(x, w);
      const base = lerp(.057, z + .0008, sstep5(.04, .8, t));
      const top = lerp(.065, z + .004, sstep5(.02, 1, t));
      return linspace(0, 1, 3).map(a => [x - (1 - t) * .003 * a, w, lerp(base, top, a)]);
    });
    carbonPlate(mesh, ribs, { half: .0015 });
  }
  const head = [.4118, .9045, .2830], foot = [.5520, .9900, .0560];
  const at = t => vLerp(head, foot, t);
  pin(at(.058), at(.964), .0019);
  pin(at(.061), at(.109), .0037);
  pin(at(.933), at(1.007), .00385);
  // A tapered socket where the stay enters the body.
  const radii = [.0033, .0059, .0065, .0065, .0063, .0061, .0058, .0055, .0052];
  emitSweep(mesh, linspace(-.014, .071, radii.length).map(at),
    (t, a) => {
      const r = radii[Math.round(t * (radii.length - 1))];
      return [r * Math.cos(a), r * Math.sin(a)];
    }, { zone: carbon, nSect: 18 });
  pin(at(.071), at(.080), .0051);
  const shoe = linspace(-.016, .016, 5).map(ds => linspace(-.005, .013, 5).map(dw => {
    const x = foot[0] + ds, w = foot[1] + dw;
    return [x, w, bladeHeight(x, w) + .0019];
  }));
  carbonPlate(mesh, shoe, { half: .00115, zone: steel });
  for (const sign of [-1, 1]) {
    const lug = linspace(-.0085, .0085, 15).map(ds => {
      const s = foot[0] + ds, w = foot[1] + sign * .0047;
      const base = bladeHeight(s, w) + .0028;
      const top = foot[2] + .005 * Math.sqrt(1 - (ds / .0088) ** 2);
      return linspace(0, 1, 4).map(t => [s, w, lerp(base, top, t)]);
    });
    carbonPlate(mesh, lug, { half: .0012, zone: steel });
  }
  const eye = dw => vAdd(foot, [0, dw, 0]);
  pin(eye(-.0072), eye(.0072), .0030);
}

function addSideCarbon(mesh, bladeHeight, surface) {
  mesh.label('vane');
  addVane(mesh);
  mesh.label('mouthLip');
  addMouthLip(mesh);
  mesh.label('fence');
  addFence(mesh, bladeHeight);
  mesh.label('stay');
  addStay(mesh, bladeHeight);
  mesh.label('fixings');
  addFixings(mesh, surface);
}

export { loftGrid, addSideCarbon, carbonPlate, roofEdge, vaneWidth };
