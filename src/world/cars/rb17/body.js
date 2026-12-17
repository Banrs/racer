// The painted skins of the RB17: stiff bicubic nets fitted to the studio photographs, cut along the measured shut lines and openings. See panels.js.
import { ZONE } from '../../carslot.js';
import { vAdd, vDot, vLen, vLerp, clamp, emitThickSurface, vCross, vNorm, lerp, linspace, pchipPts, sstep5, vScale, vSub } from './cad.js';
import { boundaryFrames, decodePanel, emitSkin, rollEdges, prepareJoints } from './panels.js';
import { doorPair, hingeNotch } from './doors.js';
import { PANEL_DATA, PANEL_JOINTS } from './panelData.js';

// Radius and hidden overlap change gradually as the shut line opens
// into a working vent above the rear wheel.
const outletScale = s => .556 + .125 * sstep5(.716, .897, s) + .319 * sstep5(1.031, 1.153, s);
const outletDepth = ([s]) => .0065 + .0065 * sstep5(.94, 1.10, s);

// Cut back the inner walls of the openings over the pickup boots. The
// parting edge of each relief runs across the flange, independent of
// the outline on top of the cover. See 002, 007, 008, 012 and 013.
const frontRelief = pchipPts([
  [-1.816, .551], [-1.799, .554], [-1.792, .565], [-1.782, .5765], [-1.765, .5828],
  [-1.726, .5863], [-1.684, .585], [-1.665, .581], [-1.656, .569], [-1.643, .565],
]);
const rearRelief = pchipPts([
  [1.156, .566], [1.198, .570], [1.217, .5707], [1.23, .5865], [1.244, .5946],
  [1.26, .5964], [1.285, .5928], [1.316, .5841], [1.345, .576], [1.384, .580],
  [1.433, .585], [1.533, .594], [1.568, .5963], [1.582, .6057], [1.601, .6076],
  [1.642, .601], [1.686, .592], [1.749, .5904], [1.831, .589],
]);
const baySection = ([s, w]) => s < 0
  ? sstep5(-1.84, -1.795, s) * sstep5(-1.596, -1.647, s) * sstep5(.40, .33, w)
  : sstep5(1.088, 1.165, s) * sstep5(1.838, 1.744, s) * sstep5(.415, .360, w);
function bayTurn(p, n, e) {
  const along = Math.atan2(n[2], -e[2]);
  return lerp(Math.PI / 2, along + .105, baySection(p));
}
function bayDepth(root, dir, depth) {
  const b = baySection(root);
  if (!b) return depth;
  const z = root[0] < 0 ? frontRelief : rearRelief;
  let d = depth;
  for (let i = 0; i < 3; i++) d = Math.max(.0016, (z.eval(root[0] + dir[0] * d) - root[2]) / dir[2]);
  return lerp(depth, d, b);
}

// Positions and normals in the render buffers are ordered [w, h, s].
// The moulding is authored in the same [s, w, h] frame as the skins.
function meshPoint(array, id) {
  const offset = 3 * id;
  return [array[offset + 2], array[offset], array[offset + 1]];
}

const heelTurn = s => {
  const t = clamp((s + .941) / .0058, 0, 1);
  return Math.sqrt(t) * (1.5 - .5 * t);
};
// The slot closes on a round end before the shoulder runs into the mirror
// base. Continue the two trimmed skins around that end and onto one another.
// The first two sections span the depth of the slot. The rest sweep aft.
function outletHeel(mesh, lip) {
  const ledge = panelEdge('fenderF', 39).reverse();
  const finish = ledge.at(-1);
  const root = lip[0].row.ids.at(-1);
  const list = [{ id: root, floor: panelEdge('fenderF', 40).at(-1), x: lip[0].point.p[0] }];
  for (const [i, { point, row }] of lip.slice(0, -1).entries()) {
    list.push({ id: row.ids[row.segs], floor: ledge[i], x: point.p[0] });
  }
  const count = 7;
  const forward = vNorm([1, .26, -.26]);
  const sections = list.map(({ id, floor, x }, i) => {
    const a = meshPoint(mesh.p, id), b = floor.p, n = meshPoint(mesh.n, id), m = floor.n;
    const f = i < 2 ? 0 : heelTurn(x);
    // The bend is tangent to the outlet flow on the inside. By the time
    // it leaves the mouth it is tangent to the two moulded edges.
    const up = vNorm(vCross(vCross(n, forward), n));
    const down = vNorm(vCross(vCross(m, forward), m));
    const ta = vNorm(vLerp(up, vNorm(vCross(n, forward)), f));
    const tb = vNorm(vLerp(vScale(down, -1), vNorm(vCross(m, forward)), f));
    const width = vLen(vSub(a, b));
    const d = width * lerp(.65, .49, f);
    return linspace(0, 1, count + 1).map(t => {
      const p = vLerp(a, b, t * t * (3 - 2 * t));
      const slope = vLerp(vScale(ta, d), vScale(tb, -d), t);
      return { p: vAdd(p, vScale(slope, 3 * t * (1 - t))), n: t === 0 ? n : t === 1 ? m : null };
    });
  });
  let last;
  for (const [i, section] of sections.entries()) {
    const row = section.map(({ p, n }, j) => {
      if (!j) return list[i].id;
      if (!n) {
        const along = vSub(sections[i + 1]?.[j].p ?? finish.p, sections[Math.max(i - 1, 0)][j].p);
        const around = vSub(section[j + 1].p, section[j - 1].p);
        n = vNorm(vCross(along, around));
      }
      return mesh.v(p, n, ZONE.PAINT, i ? 1 : .56);
    });
    if (last) for (let j = 0; j < count; j++) mesh.quad(last[j], row[j], row[j + 1], last[j + 1]);
    last = row;
  }
  const tip = mesh.v(finish.p, finish.n, ZONE.PAINT);
  for (let j = 0; j < count; j++) mesh.tri(last[j], tip, last[j + 1]);
}

// At the lamp end the paint carries on into a crease for a short distance
// ahead of the opening. Sweep a reverse bend from the developing upper
// radius to the lower land. They meet at the point of the crease.
function outletStart(mesh, lip) {
  const ledge = panelEdge('fenderF', 42).reverse();
  const count = 6;
  let last;
  for (let i = 1; i < lip.length; i++) {
    const { row } = lip[i];
    const start = row.ids[row.segs];
    const p = meshPoint(mesh.p, start), n = meshPoint(mesh.n, start);
    const end = ledge[i];
    const along = vNorm(vSub((lip[i + 1] ?? lip[i]).point.p, lip[i - 1].point.p));
    const a = vNorm(vCross(n, along));
    const b = vNorm(vCross(end.n, along));
    const v = vSub(end.p, p);
    const down = vNorm(vCross(b, along));
    const theta = Math.atan2(vDot(a, down), vDot(a, b));
    const turn = theta < 0 ? theta + 2 * Math.PI : theta;
    // The depth left after the upper arc determines the radius of
    // the reverse bend. Carry its tangent into the lower skin.
    const r = vDot(v, down) / (1 - Math.cos(turn));
    const ids = [start];
    for (let k = 1; k < count; k++) {
      const angle = turn * (1 - k / (count - .55));
      const dir = vAdd(vScale(b, Math.sin(angle)), vScale(down, -Math.cos(angle)));
      const alongFloor = vDot(v, b) - r * (Math.sin(turn) - Math.sin(angle));
      const lift = r * (1 - Math.cos(angle));
      const pos = vSub(end.p, vAdd(vScale(b, alongFloor), vScale(down, lift)));
      ids.push(mesh.v(pos, dir, ZONE.PAINT));
    }
    ids.push(mesh.v(end.p, end.n, ZONE.PAINT));
    for (let k = 0; k < count; k++) {
      if (last) mesh.quad(last[k], ids[k], ids[k + 1], last[k + 1]);
      else mesh.tri(lip[0].point.id, ids[k], ids[k + 1]);
    }
    last = ids;
  }
}

const PANELS = Object.fromEntries(Object.entries(PANEL_DATA).map(([name, p]) => [name, decodePanel(p)]));
const panelSurface = (name) => PANELS[name].surface;
const panelFaces = (name) => PANELS[name].faces;

// Invert the panel in plan. Select the exposed sheet before searching,
// so the initial guess cannot jump across the return on a rolled lip.
function panelSampler(name, { nu = 64, nv = 28, tolerance = 1e-7, include = f => f.n[2] > .12 } = {}) {
  const surf = panelSurface(name), [u0, u1, v0, v1] = surf.domain;
  const grid = [], vs = linspace(v0, v1, nv);
  for (const u of linspace(u0, u1, nu)) for (const v of vs) {
    const f = surf.frame(u, v);
    if (include(f)) grid.push([u, v, f.p[0], f.p[1], grid.length]);
  }
  if (!grid.length) throw new Error('No exposed surface on ' + name);
  grid.sort((a, b) => a[2] - b[2]);
  return (s, w, uvOnly = false) => {
    // Find the closest point on the coarse plan grid. Even a folded surface can
    // be searched in s order, stopping when the longitudinal distance alone rules it out.
    let lo = 0, hi = grid.length, best = null, bd = Infinity;
    while (lo < hi) {
      const m = (lo + hi) >> 1;
      if (grid[m][2] < s) lo = m + 1; else hi = m;
    }
    for (let step = 1; step >= -1; step -= 2) {
      for (let j = step === 1 ? lo : lo - 1; j >= 0 && j < grid.length; j += step) {
        const g = grid[j], ds2 = (g[2] - s) ** 2;
        if (ds2 > bd) break;
        const d = ds2 + (g[3] - w) ** 2;
        if (d < bd || (d === bd && g[4] < best[4])) { bd = d; best = g; }
      }
    }
    let [u, v] = best, f = surf.frame(u, v);
    for (let k = 0; k < 14; k++) {
      const ds = s - f.p[0], dw = w - f.p[1];
      if (Math.abs(ds) + Math.abs(dw) < tolerance) break;
      const det = f.su[0] * f.sv[1] - f.su[1] * f.sv[0];
      if (Math.abs(det) < 1e-9) break;
      // The parameter spacing changes rapidly across a rolled shoulder.
      // Shorten a Newton step if it would overshoot onto the other face.
      const du = (ds * f.sv[1] - dw * f.sv[0]) / det, dv = (dw * f.su[0] - ds * f.su[1]) / det;
      let improved = false;
      for (let a = 1; a >= 1 / 64; a *= .5) {
        const x = clamp(u + du * a, u0, u1), y = clamp(v + dv * a, v0, v1);
        const next = surf.frame(x, y);
        if ((s - next.p[0]) ** 2 + (w - next.p[1]) ** 2 < ds * ds + dw * dw) {
          u = x; v = y; f = next;
          improved = true;
          break;
        }
      }
      if (!improved) break;
    }
    return uvOnly ? [u, v, 0] : f;
  };
}

function panelFrame(name, s, w, uvOnly = false) {
  const panel = PANELS[name];
  panel.sample ??= panelSampler(name);
  return panel.sample(s, w, uvOnly);
}

// Outboard limits of the two upper panels in plan, beyond which the fenders or the flank are the top skin.
const bonnetLimit = pchipPts([[-2.56, 0.20], [-2.50, 0.354], [-2.40, 0.585], [-2.30, 0.766], [-2.20, 0.870], [-2.10, 0.912],
  [-2.03, 0.918], [-1.925, 0.927], [-1.75, 0.958], [-1.60, 0.972], [-1.47, 0.971], [-1.40, 0.885], [-1.34, 0.840],
  [-1.25, 0.834], [-1.10, 0.853], [-0.97, 0.894], [-0.84, 0.928], [-0.745, 0.893], [-0.6475, 0.8305]]);
const clamLimit = pchipPts([[-0.78, 0.535], [-0.60, 0.573], [-0.40, 0.600], [-0.20, 0.614], [0.05, 0.620], [0.25, 0.627],
  [0.35, 0.638], [0.4585, 0.6885], [0.60, 0.794], [0.75, 0.893], [0.90, 0.934], [1.06, 0.953], [1.30, 0.973],
  [1.55, 0.977], [1.62, 0.905], [1.70, 0.845], [1.80, 0.842], [1.95, 0.858], [2.075, 0.876], [2.20, 0.896]]);
function topFrame(s, w) {
  const y = Math.abs(w);
  if (s < -0.80) return panelFrame(y <= bonnetLimit.eval(clamp(s, -2.56, -0.6475)) ? 'bonnet' : 'fenderF', s, y);
  if (y <= clamLimit.eval(clamp(s, -0.78, 2.20))) return panelFrame('clam', s, y);
  return panelFrame(s < 0.50 ? 'flank' : 'fenderR', s, y);
}

// Height of one panel over a plan position, or null where the panel does not reach.
function panelHeight(name, s, w) {
  const f = panelFrame(name, s, w);
  return Math.hypot(f.p[0] - s, f.p[1] - w) < 2e-4 ? f.p[2] : null;
}

// The thin carbon struts in the wheel outlets are moulded into both skins.
// Register the foot as a trim in the wheel shoulder. Carry that exact cut
// through the strut and cut the matching head into the underside of the hem.
function outletStrut(s, w, along, across, inclination, from, to, rear = false, dx = .001, dy = .00045) {
  const name = rear ? 'fenderR' : 'fenderF';
  const c = Math.cos(inclination), d = Math.sin(inclination);
  const loop = linspace(0, -2 * Math.PI, rear ? 17 : 25).slice(0, -1).map(a => {
    const x = .64 * along * Math.cos(a), y = .67 * across * Math.sin(a) * (1 - .14 * Math.cos(a));
    return panelFrame(name, s + dx + c * x - d * y, w + dy + d * x + c * y, true);
  });
  const panel = PANELS[name];
  panel.faces[0].holes.push(loop);
  const foot = () => boundaryFrames({ surface: panel.surface, faces: [{ outer: loop }] },
    planFor(name), 0, null, [0, loop.length]).slice(0, -1).map(f => f.p);
  return {
    from, to,
    rim: () => foot().map(([x, y]) => [s + .91 * (x - s - dx), w + .91 * (y - w - dy)]),
    attach(mesh, head) {
      const base = foot(), count = base.length;
      const sections = [[0, 1], [.042, .895], [.13, .806], [.315, .777], [.68, .776], [.886, .803], [.96, .857], [1, .91]];
      const rings = sections.map(([t, scale]) => base.map(([x, y, z], i) => [
        s + dx * (1 - t) + scale * (x - s - dx),
        w + dy * (1 - t) + scale * (y - w - dy),
        lerp(z, head[i][2], t),
      ]));
      const start = mesh.vertexCount;
      for (const [j, ring] of rings.entries()) for (const [i, p] of ring.entries()) {
        const rise = vSub(rings[Math.min(j + 1, rings.length - 1)][i], rings[Math.max(0, j - 1)][i]);
        const tangent = vSub(ring[(i + 1) % count], ring[(i + count - 1) % count]);
        const n = vNorm(vCross(rise, tangent));
        const a = start + j * count + i, b = start + j * count + (i + 1) % count;
        mesh.v(p, n, ZONE.CARBON, .79);
        if (j) mesh.quad(a - count, a, b, b - count);
      }
    },
  };
}
const outletStruts = [
  outletStrut(-1.454, .944, .00675, .00255, .735, -1.459, -1.440),
  outletStrut(-1.395, .864, .0092, .00297, .505, -1.399, -1.379),
  outletStrut(1.2418, .9622, .009, .0031, .03, 1.224, 1.257, true, .0006, .0008),
  outletStrut(1.5669, .9551, .0111, .0036, -.39, 1.561, 1.584, true, .00475, .0043),
  outletStrut(1.6406, .8689, .0118, .0038, -.32, 1.632, 1.656, true, .0047, .0059),
];

// Numeric keys are the following-edge tags in panelData.js. A null
// entry leaves the edge to the adjacent skin or a separate return.
const SERVICE_LINE = { r: .00052, depth: .0065, segs: 10 };
const STYLES = {
  0: null, // joint: another skin carries straight on
  1: { bead: true, r: .00068, depth: .006, segs: 8 }, // shut line
  2: { rim: true, r: 0.0060, wallTurn: bayTurn, relief: bayDepth, depth: ([s, w]) => .034 - .0235 * sstep5(1.137, 1.226, s) * sstep5(1.41, 1.319, s) * sstep5(.515, .587, w), ao: 0.22, segs: 7, inner: ZONE.TRIM }, // rim of the suspension openings
  // The crown above the wheel extraction slots folds under. It feathers down
  // to the lower ramp at the aft end of the deck, where the two surfaces meet.
  3: { sockets: outletStruts, rim: true, r: .0021, depth: p => p[0] > 0 ? outletDepth(p) : .013 - .006 * sstep5(-1.015, -.946, p[0]), turn: Math.PI, fade: .045, fadeJoint: true,
    scale: ([s]) => s < 0
      ? (.75 + .58 * sstep5(-1.535, -1.367, s) - .47 * sstep5(-1.24, -1.048, s) - .132 * sstep5(-1.065, -.943, s))
      : outletScale(s) * (1 - sstep5(1.987, 2.085, s)) },
  4: { r: 0.0012, depth: 0.012 }, // sill against the glass and the carbon spine
  5: { rim: true, r: 0.0018, depth: 0.0036, turn: Math.PI, segs: 10 }, // trailing hem above rear wing
  // The aft arch flange narrows as the cut turns inboard and meets the carbon tray.
  6: { r: .0027, inner: ZONE.CARBON, wheelLip: ([, , h]) => sstep5(.44, .55, h),
    depth: ([s, , h]) => .013 - .008 * sstep5(1.80, 1.94, s) * sstep5(.54, .424, h) },
  7: null, // the mouth rolls continuously across all three trims in sideCarbon.js
  8: { r: 0.0012, depth: 0.0035, inner: ZONE.TRIM }, // lamp aperture
  10: { r: 0.0020, depth: 0.012 }, // hem
  13: { r: .0051, depth: .008, turn: Math.PI / 2, rim: true, squareCut: true, ao: .6, segs: 10 }, // rolled rim of the tunnel behind the side pod
  14: { r: .00255, depth: .010, inner: ZONE.CARBON, wheelLip: ([, , h]) => sstep5(.39, .53, h) }, // front wheel arch
  15: { r: .0082, depth: .0082, fade: .045, segs: 8, scale: ([s]) => (1 - .47 * sstep5(1.78, 2.069, s)) * (1 - sstep5(2.015, 2.088, s)) }, // soft inner edge of the rear fender along the outlet slot
  16: { r: .00142, turn: 2.27, depth: .0029, segs: 6, inner: ZONE.TRIM }, // step down into the louvre field beside the suspension bay
  18: { r: .0017, depth: .0015 }, // short flange under the rear tray
  19: null, // seat of the central keel in the nose underside
  20: null, // material break on the sidepod
  // Opposing rolls on each vent taper into the same surface at both ends.
  22: { paired: true, r: .00236, turn: 2.64, depth: .0034, fade: .111, toPoint: true, segs: 8, inner: ZONE.TRIM, ao: .34 },
  23: { paired: true, r: .00158, turn: 2.28, depth: .0035, fade: .109, toPoint: true, segs: 8, inner: ZONE.TRIM, ao: .32 },
  24: { r: .00068, depth: .00085, segs: 8, inner: ZONE.TRIM }, // service seam around the rolled intake
  25: { r: .0022, turn: Math.PI, depth: .00155, segs: 8, inner: ZONE.CARBON }, // toe under the front arch
  26: null, // lower edge laps into the fender socket in sideCarbon.js
  // Swept side outlets. The mouth and the recessed vane taper into
  // a common tangent where each cut ends.
  27: { r: .00472, turn: 2.51, depth: .0015, fade: .105, toPoint: true, segs: 6, inner: ZONE.CARBON, ao: .53 },
  28: { r: .00182, turn: 2.28, depth: .00173, fade: .118, toPoint: true, segs: 5, inner: ZONE.CARBON, ao: .41 },
  30: { r: .0017, depth: .0045, segs: 8, inner: ZONE.CARBON }, // edge of the rear arch over the floor
  31: SERVICE_LINE, // carbon service line
  32: { r: .00118, depth: .0135, turn: 1.67, ao: .41, inner: ZONE.CARBON }, // arch inlet
  // The thin leading edge continues into the rolled extractor lip.
  33: { r: .0021, depth: outletDepth, turn: Math.PI, inner: ZONE.CARBON,
    scale: ([s]) => outletScale(s) },
  34: { r: .00064, depth: .0025, turn: 1.9, inner: ZONE.CARBON, scale: ([s]) => sstep5(1.088,1.062,s),
    seat: ([s]) => {
      const f = sstep5(.823, .897, s) * sstep5(1.078, 1.061, s);
      if (f < .006) return [];
      const width = f * (.00328 + .00088 * sstep5(.967, 1.049, s));
      const drop = f * ((.00102 - .00041 * sstep5(.905, 1.035, s)) * (.5 + f * .5));
      const turn = a => Math.atan(a * drop / width);
      return [[width * .089, drop * .070, turn(1.61)], [width * .241, drop * .482, turn(3.01)],
        [width * .392, drop * .93, turn(1.61)], [width * .485, drop, 0], [width, drop, 0]];
    } },
  35: { r: .00068, depth: .006, bead: true, segs: 4, inner: ZONE.TRIM }, // seam across the arch
  38: { r: .0021, paired: true, depth: .007, opposite: 39, returnSkin: outletHeel,
    scale: ([s]) => .728 * sstep5(-.908, -.935, s),
    wallTurn: ([s]) => Math.PI - 1.63 * heelTurn(s) - .91 * sstep5(-.937, -.908, s) },
  39: { paired: true },
  40: { paired: true },
  41: { paired: true, r: .0021, depth: .013, opposite: 42, returnSkin: outletStart,
    scale: ([s]) => .75 * sstep5(-1.975, -1.945, s),
    wallTurn: ([s]) => {
      const t = clamp((s + 1.975) / .0585, 0, 1);
      return Math.PI * t * (.92 - .29 * t + .37 * t ** 3);
    } },
  42: { paired: true },
  43: { r: .0004, depth: .0026, inner: ZONE.TRIM, ao: .45 }, // small bore on the underside of the arch
  44: { r: .00055, depth: .012, inner: ZONE.TRIM, segs: 4 }, // shoulder hinge recess
  45: { r: .00036, depth: .003, inner: ZONE.TRIM, segs: 3 }, // moving lip
};

// Inner laminate of the front wheel cover. The two sides finish short of
// the hem returns, around the suspension vents and the long outboard slot.
// Near the crown the liner and the bonnet run very close together, so the
// sandwich tapers down to solid laminate there.
function addFrontRoof(mesh) {
  // The inner skin continues down the nose inside the lamp bowl. It can
  // be seen through the leading return of the wheel arch outlet.
  const inner = pchipPts([[-2.31, .546], [-2.20, .515], [-2.045, .517], [-1.94, .554], [-1.884, .594],
    [-1.84, .608], [-1.743, .610], [-1.68, .632], [-1.606, .640],
    [-1.518, .650], [-1.44, .660], [-1.324, .683], [-1.205, .707], [-1.101, .729], [-1.006, .730]]);
  const outer = pchipPts([[-2.31, .653], [-2.245, .741], [-2.163, .808], [-2.071, .842], [-2.01, .862],
    [-1.948, .892], [-1.84, .914], [-1.68, .942], [-1.523, .943], [-1.465, .927],
    [-1.432, .893], [-1.391, .844], [-1.332, .813], [-1.26, .810], [-1.11, .827], [-1.006, .848]]);
  const skin = {
    frame(s, t) {
      const w = lerp(inner.eval(s), outer.eval(s), t);
      const { p, n } = panelFrame('bonnet', s, w);
      const run = ((s + 1.675) / .134) ** 2 + ((w - .779) / .082) ** 2;
      const lift = .00082 + .00267 * sstep5(.08, .94, run);
      return { p: vSub(p, vScale(n, lift)), n };
    },
  };
  const stations = [...linspace(-2.31, -1.84, 21).slice(0, -1), ...linspace(-1.84, -1.006, 48)];
  emitThickSurface(mesh, skin, stations, linspace(0, 1, 16), .00086, { zone: ZONE.CARBON, ao: .72 });
}

// Carbon inside the removable rear bodywork. The outer edge follows the
// return of the extractor lip, leaving the slot open above the wheel tub.
// Break the inner skin too at the transverse shut line.
function addExtractorRoof(mesh) {
  const inner = pchipPts([[.765, .639], [.9, .632], [1.17, .644], [1.302, .667],
    [1.39, .686], [1.54, .694], [1.669, .704], [1.81, .717]]);
  const outer = pchipPts([[.765, .844], [.853, .897], [.963, .918], [1.091, .934],
    [1.197, .946], [1.35, .953], [1.52, .952], [1.56, .931], [1.64, .838], [1.71, .813], [1.81, .803]]);
  const skin = {
    frame(s, t) {
      const w = lerp(inner.eval(s), outer.eval(s), t);
      const { p, n } = panelFrame('clam', s, w);
      return { p: vSub(p, vScale(n, .00335)), n };
    },
  };
  for (const stations of [linspace(.773, 1.297, 25), linspace(1.313, 1.810, 29)]) {
    emitThickSurface(mesh, skin, stations, [0, .045, .103, .17, .26, .35, .45, .57, .71, .85, 1], .0018, { zone: ZONE.CARBON, ao: .71 });
  }
}

let meshPlans;
function planFor(name) {
  meshPlans ??= prepareJoints(PANELS, PANEL_JOINTS, STYLES);
  return meshPlans[name];
}
function panelEdge(name, style, faceIndex = 0, span = null) {
  return boundaryFrames(PANELS[name], planFor(name), faceIndex, style, span);
}
function addSkins(mesh) {
  for (const [name, { surface, flip }] of Object.entries(PANELS)) {
    if (name === 'c_under') continue; // Shares the floor seam in sidepod.js.
    const { faces, frames } = planFor(name);
    const zone = name === 'c_tail' ? ZONE.CARBON : ZONE.PAINT;
    const start = mesh.vertexCount, first = mesh.i.length;
    mesh.label(name);
    let heel;
    for (const [i, face] of faces.entries()) {
      // Paint ends on the same rolled surface under the nose.
      const finish = name === 'fenderF' && i === 1 ? ZONE.CARBON : zone;
      const cut = name === 'bonnet' || name === 'clam' ? hingeNotch(face, name, surface, panelFrame) : face;
      if (cut.heel) heel = cut.heel;
      const chains = emitSkin(mesh, surface, cut, { zone: finish, flip, frames });
      rollEdges(mesh, chains, STYLES, { zone: finish, innerZone: zone });
    }
    mesh.mirrorRange(start, first);
    if (heel) {
      const v = mesh.vertexCount, t = mesh.i.length;
      const chains = emitSkin(mesh, surface, heel, { zone, flip, frames });
      rollEdges(mesh, chains, STYLES, { zone });
      mesh.mirrorRange(v, t);
      doorPair(mesh, v);
    }
  }
  mesh.label('frontRoof');
  addFrontRoof(mesh);
  mesh.label('extractorRoof');
  addExtractorRoof(mesh);
}

export { SERVICE_LINE, addSkins, planFor, panelEdge, panelSurface, panelFaces, panelSampler, panelFrame, panelHeight, topFrame };
