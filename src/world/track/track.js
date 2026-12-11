// Circuit geometry, lateral zones and spatial queries, built from a circuit definition (src/world/circuits/).
// Pure JS with no DOM/GPU use, so the simulation and its tests can run under Node.
//
// Authoring space is a map: x = east, y = north, angles CCW from east, positive turn = LEFT.
// World space is right-handed Y-up with X = east and Z = south (so worldZ = -mapY).
// Along-track coordinate `s` is plan-view arc length from the start/finish line; lateral offset `d`
// is positive to the LEFT of the direction of travel. The circuit runs clockwise.
import { clamp, lerp, mod, DEG, boxSmooth } from '../../core/math.js';
import { circuitById, DEFAULT_CIRCUIT } from '../circuits/index.js';
import { surveyedRoad } from './surveyedroad.js';

// Distances (m) from every cell centre of a (rows x cols) grid of labels to the nearest outline between labels, exact
// up to maxD (larger ones are maxD; rows wrap: the grid runs round the lap). An outline across a row, between cells
// x - 1 and x, lies at x + off[x] / 100 cells (off: the exact boundary the data carry, sub-cell; 0 on the cell edge,
// the integer-cell format); one between rows (a band that starts or ends along the track) midway between them at the
// cell's centre. The distance along each row first, then the nearest over the rows (and half-rows) within maxD.
// dx, dy: cell spacing across and along the track. row, half: scratch; out: result.
function outlineDistance(cls, off, rows, cols, dx, dy, maxD, row, half, out) {
  const far = maxD + dx;
  for (let r = 0, base = 0; r < rows; r++, base += cols) {
    const nb = ((r + 1) % rows) * cols;
    let last = -1e9;
    for (let x = 0; x < cols; x++) {
      if (x > 0 && cls[base + x] !== cls[base + x - 1]) last = x + off[base + x] / 100;
      row[base + x] = Math.min(far, (x + 0.5 - last) * dx);
    }
    let next = 1e9;
    for (let x = cols - 1; x >= 0; x--) {
      const d = (next - x - 0.5) * dx;
      if (d < row[base + x]) row[base + x] = d;
      if (x > 0 && cls[base + x] !== cls[base + x - 1]) next = x + off[base + x] / 100;
    }
    // between this row and the next
    let lastV = -1e9;
    for (let x = 0; x < cols; x++) { if (cls[base + x] !== cls[nb + x]) lastV = x; half[base + x] = Math.min(far, (x - lastV) * dx); }
    let nextV = 1e9;
    for (let x = cols - 1; x >= 0; x--) {
      if (cls[base + x] !== cls[nb + x]) nextV = x;
      const d = (nextV - x) * dx;
      if (d < half[base + x]) half[base + x] = d;
    }
  }
  const reach = Math.ceil(maxD / dy) + 1;
  for (let r = 0; r < rows; r++) {
    const base = r * cols;
    for (let x = 0; x < cols; x++) {
      let best = row[base + x] * row[base + x];
      for (let k = 1; k <= reach; k++) {
        const dh = (k - 0.5) * dy;
        if (dh * dh >= best) break;
        // half-rows r + k - 1/2 and r - k + 1/2, then rows r + k and r - k
        let a = half[((r + k - 1) % rows) * cols + x], b = half[((r - k + rows) % rows) * cols + x];
        let m = a < b ? a : b;
        if (dh * dh + m * m < best) best = dh * dh + m * m;
        const dd = (k * dy) * (k * dy);
        if (dd >= best) continue;
        a = row[((r + k) % rows) * cols + x]; b = row[((r - k + rows) % rows) * cols + x];
        m = a < b ? a : b;
        if (dd + m * m < best) best = dd + m * m;
      }
      out[base + x] = Math.min(maxD, Math.sqrt(best));
    }
  }
  return out;
}

// [1 2 1] smoothing along the rows' direction (wrapping), twice: rounds the stair steps an oblique boundary makes
// on the grid without moving a straight one.
function smoothAlong(f, rows, cols, tmp) {
  for (let pass = 0; pass < 2; pass++) {
    for (let r = 0; r < rows; r++) {
      const a = ((r + rows - 1) % rows) * cols, b = r * cols, c = ((r + 1) % rows) * cols;
      for (let x = 0; x < cols; x++) tmp[b + x] = 0.25 * (f[a + x] + 2 * f[b + x] + f[c + x]);
    }
    f.set(tmp);
  }
  return f;
}

// One side's cells of a (2*row + side)*span + cell grid, as a contiguous (rows x span) grid.
function sideGrid(grid, span, side) {
  const rows = grid.length / (2 * span), out = new grid.constructor(rows * span);
  for (let r = 0; r < rows; r++) out.set(grid.subarray((2 * r + side) * span, (2 * r + side + 1) * span), r * span);
  return out;
}

// Signed distance (m, positive inside) to the gravel and paved boundaries of each side's surveyed (station x cell)
// grid, in both directions: zone ends along the track follow the measured outline rather than being cut square
// between stations, and an outline across a row sits where the data put it, to a hundredth of a cell (offs:
// outlineDistance), so a boundary that drifts slowly across the cells is a straight line, not a staircase. Stored as
// 128 + 32/m, within +-4 m. Both the wheels and the shader interpolate the same values. labels, offs:
// (2*row + side)*span + cell; rowStep: metres between rows.
function runoffDistances(labels, offs, span, step, gravel, paved, rowStep = 1) {
  const rows = labels.length / (2 * span), size = rows * span, distances = new Uint8Array(labels.length * 2), MAX = 127 / 32;
  const inside = new Uint8Array(size), row = new Float32Array(size), half = new Float32Array(size);
  const d = new Float32Array(size), sd = new Float32Array(size), tmp = new Float32Array(size);
  for (let side = 0; side < 2; side++) {
    const lab = sideGrid(labels, span, side), off = sideGrid(offs, span, side);
    for (const [channel, material] of [[0, gravel], [1, paved]]) {
      for (let k = 0; k < size; k++) inside[k] = lab[k] === material ? 1 : 0;
      outlineDistance(inside, off, rows, span, step, rowStep, MAX, row, half, d);
      for (let k = 0; k < size; k++) sd[k] = inside[k] ? d[k] : -d[k];
      smoothAlong(sd, rows, span, tmp);
      for (let r = 0; r < rows; r++) {
        const p = (2 * r + side) * span;
        for (let x = 0; x < span; x++) distances[2 * (p + x) + channel] = 128 + Math.round(clamp(sd[r * span + x], -MAX, MAX) * 32);
      }
    }
  }
  return distances;
}

// Paint labels as (label, distance in 1/32 m to the outline of its patch, within 2 m) pairs, for the shader's
// bilinear rebuild of each colour's outline (roadmesh.js): paint edges are as smooth as the surface's, and sit where
// the data put them (offs, as runoffDistances).
function paintDistances(paint, offs, span, step, rowStep = 1) {
  const rows = paint.length / (2 * span), size = rows * span, out = new Uint8Array(paint.length * 2), MAX = 2;
  const row = new Float32Array(size), half = new Float32Array(size), d = new Float32Array(size);
  for (let side = 0; side < 2; side++) {
    const lab = sideGrid(paint, span, side);
    outlineDistance(lab, sideGrid(offs, span, side), rows, span, step, rowStep, MAX, row, half, d);
    for (let r = 0; r < rows; r++) {
      const p = (2 * r + side) * span;
      for (let x = 0; x < span; x++) {
        const k = r * span + x;
        out[2 * (p + x)] = lab[k];
        out[2 * (p + x) + 1] = Math.round(Math.min(d[k], MAX) * 32);
      }
    }
  }
  return out;
}

// The run-off map of the surveyed cross-sections (rows [left width, right width, left bands, right bands, left paint,
// right paint]): beyond each white line each side stores consecutive surface bands as [end, SURF code] pairs, and
// optionally the paint on paved run-off the same way (PAINT codes: 0 none, 1 white, 2 red, 3 yellow, 4 green,
// 5 blue, 6 light blue). An end is in cells of `step` m from the white line: an integer (a cell edge), or a fraction
// (to 0.01 cell) where the boundary lies between two cell centres; a cell takes the band its centre lies in, so an
// end x covers the cells below ceil(x - 1/2) (an integer end, the older format, the cells below it).
function runoffMap(rows, step, rowStep) {
  const span = Math.ceil(Math.max(...rows.map(r => Math.max(r[0], r[1]))) / step);
  const cellEnd = (x) => Number.isInteger(x) ? x : Math.ceil(x - 0.5);
  const decode = (col, fill) => {
    const lab = new Uint8Array(rows.length * 2 * span).fill(fill), off = new Int8Array(rows.length * 2 * span);
    for (let j = 0; j < rows.length; j++) {
      for (let side = 0; side < 2; side++) {
        const runs = rows[j][col + side], base = (2 * j + side) * span;
        let start = 0;
        for (let k = 0; k < runs.length; k += 2) {
          const end = Math.min(cellEnd(runs[k]), span);
          lab.fill(runs[k + 1], base + start, base + end);
          if (end > 0 && end < span) off[base + end] = Math.round((runs[k] - end) * 100);
          start = end;
        }
      }
    }
    return [lab, off];
  };
  const [data, offs] = decode(2, SURF.GRASS);
  const map = { span, step, count: rows.length, distances: runoffDistances(data, offs, span, step, SURF.GRAVEL, SURF.RUNOFF, rowStep), paint: null };
  if (rows[0].length >= 6) map.paint = paintDistances(...decode(4, 0), span, step, rowStep);
  return map;
}

function runoffMaterial(map, station, side, e, grass, gravel, paved) {
  const { distances, span, step, count } = map;
  const x = clamp(e / step - 0.5, 0, span - 1);
  const cell = Math.floor(x), next = Math.min(cell + 1, span - 1), u = x - cell;
  const row = Math.floor(station), v = station - row;
  const r0 = mod(row, count), r1 = (r0 + 1) % count;
  const a = (r0 * 2 + side) * span * 2, b = (r1 * 2 + side) * span * 2;
  const level = (c) => lerp(
    lerp(distances[a + 2 * cell + c], distances[a + 2 * next + c], u),
    lerp(distances[b + 2 * cell + c], distances[b + 2 * next + c], u), v);
  const g = level(0), p = level(1);
  return Math.max(g, p) < 128 ? grass : g > p ? gravel : paved;
}

const SURF = { ASPHALT: 0, KERB: 1, GRASS: 2, GRAVEL: 3, RUNOFF: 4 };
// NONE: no barrier (open ground, an opening in the barrier): nothing is drawn there and the cars pass (vehicle.js
// collideWalls); its wall value is only the run-off extent.
const BARRIER = { ARMCO: 0, WALL: 1, WALL_FENCE: 2, TIRES: 3, PITWALL: 4, NONE: 5 };
const KERB_W = 1.5;          // kerb width (m)
const GRAVEL_INSET = 2.2;    // grass strip between track edge and a gravel bed (m)
const GRAVEL_OUTSET = 1.4;   // grass strip between a gravel bed and its barrier (m)
const SHELF = 3.0;           // the road's cross slope continues this far past the track edge (m)
// A barrier standing in the corridor of a part of the lap more than FOLD_FAR stations on is in no fold (barFolded).
const FOLD_FAR = 40;
// Drawn barrier links are filed by cells of BAR_CELL (m), under every cell within BAR_REACH (m) of them (barriersNear).
const BAR_CELL = 8, BAR_REACH = 4;
const kerbProfile = (e) => 0.03 * Math.min(1, e / 0.5) * (1 - Math.max(0, (e - (KERB_W - 0.3)) / 0.3));
// The kerb's saw-teeth (m) at lap station s: 12 mm peaks at every multiple of 0.6 m (physics and the kerb mesh).
const kerbTooth = (s) => 0.012 * Math.abs(((s / 0.6) % 1) - 0.5) * 2;
// The stations of a kerb run's mesh rows from s0 to s1 (s1 may pass the lap length L): its ends and every point
// between whose lap station is a multiple of 0.3 m, so the rows meet kerbTooth's peaks and troughs.
function kerbStations(s0, s1, L) {
  const out = [s0];
  for (let base = 0; base < s1; base += L) {
    for (let k = Math.max(0, Math.ceil((s0 - base) / 0.3)); base + k * 0.3 < Math.min(s1, base + L); k++) {
      const s = base + k * 0.3;
      if (s > out[out.length - 1] + 0.05 && s < s1 - 0.05) out.push(s);
    }
  }
  out.push(s1);
  return out;
}

const RUNOFF_CODE = { grass: SURF.GRASS, gravel: SURF.GRAVEL, asphalt: SURF.RUNOFF };
// Kerb paint: red blocks alternating with white or with yellow.
const KERB_SCHEME = { redWhite: 0, redYellow: 1, yellowBlue: 2 };   // yellowBlue: Le Mans (ACO) kerbs
const BARRIER_CODE = { armco: BARRIER.ARMCO, wall: BARRIER.WALL, wallFence: BARRIER.WALL_FENCE, tires: BARRIER.TIRES, pitwall: BARRIER.PITWALL, none: BARRIER.NONE };

// ------------------------------------------------------------------------------------------------

// A layout of curvature pieces (straights and arcs with linear-curvature easements), walked from the control line
// and closed by solving two straight lengths. Returns the centreline samples and the segments as lap intervals.
function segmentLayout(lay) {
  const CLOSE_WITH = lay.closeWith, START_HEADING = lay.startHeadingDeg * DEG;
  // ---- curvature pieces
  const segs = lay.segments.map((s) => ({ ...s }));
  const idIndex = new Map(segs.map((s, i) => [s.id, i]));
  const totalTurn = segs.reduce((t, s) => t + (s.a || 0), 0);
  if (Math.abs(totalTurn + 360) > 1e-9) throw new Error(`track turn angles sum to ${totalTurn}, expected -360`);

  const integrate = () => {
    const pieces = [];
    let s0 = 0;
    for (let i = 0; i < segs.length; i++) {
      const g = segs[i];
      g.s0 = s0;
      if (g.s !== undefined) { pieces.push({ s0, len: g.s, k0: 0, k1: 0 }); s0 += g.s; } else {
        const A = Math.abs(g.a) * DEG, k = Math.sign(g.a) / g.r, Le = g.ease, hold = A * g.r - Le;
        if (hold < 0) throw new Error(`segment ${g.id}: ease too long`);
        pieces.push({ s0, len: Le, k0: 0, k1: k }); s0 += Le;
        pieces.push({ s0, len: hold, k0: k, k1: k }); s0 += hold;
        pieces.push({ s0, len: Le, k0: k, k1: 0 }); s0 += Le;
      }
      g.s1 = s0;
    }
    return { pieces, length: s0 };
  };
  const walk = (pieces, length, n, sub) => {
    const h = length / (n * sub);
    const xs = new Float64Array(n + 1), ys = new Float64Array(n + 1), th = new Float64Array(n + 1), kk = new Float64Array(n + 1);
    let x = 0, y = 0, heading = START_HEADING, stepHeading = START_HEADING, pi = 0;
    // Integrate the linear curvature from the start of its piece. Many short
    // easements on a long survey otherwise accumulate a spurious heading error.
    const pieceAt = (s) => {
      while (pi < pieces.length - 1 && s >= pieces[pi].s0 + pieces[pi].len) {
        const p = pieces[pi++];
        heading += (p.k0 + p.k1) * 0.5 * p.len;
      }
      return pieces[pi];
    };
    const curvature = (p, s) => p.len ? lerp(p.k0, p.k1, clamp((s - p.s0) / p.len, 0, 1)) : p.k1;
    for (let i = 0; i <= n; i++) {
      const s = i * sub * h, p = pieceAt(s);
      xs[i] = x; ys[i] = y; kk[i] = curvature(p, s);
      th[i] = lay.exactHeading ? heading + 0.5 * (p.k0 + kk[i]) * (s - p.s0) : stepHeading;
      if (i === n) break;
      for (let j = 0; j < sub; j++) {
        const sm = (i * sub + j + 0.5) * h, pm = pieceAt(sm);
        const km = curvature(pm, sm);
        const tm = lay.exactHeading ? heading + (pm.k0 + km) * 0.5 * (sm - pm.s0) : stepHeading + km * h * 0.5;
        x += Math.cos(tm) * h; y += Math.sin(tm) * h;
        stepHeading += km * h;
      }
    }
    return { xs, ys, th, kk };
  };

  // ---- close the loop by solving two straight lengths (on the same walk as the one kept)
  const SUB = 16;
  for (let iter = 0; iter < (lay.closeIterations ?? 4); iter++) {
    const { pieces, length } = integrate();
    const n = Math.round(length);
    const w = walk(pieces, length, n, SUB);
    const ex = w.xs[n] - w.xs[0], ey = w.ys[n] - w.ys[0];
    if (Math.hypot(ex, ey) < 1e-7) break;
    const dirOf = (id) => { const g = segs[idIndex.get(id)]; const i = Math.min(n, Math.round(((g.s0 + g.s1) * 0.5 / length) * n)); return [Math.cos(w.th[i]), Math.sin(w.th[i])]; };
    const [ax, ay] = dirOf(CLOSE_WITH[0]), [bx, by] = dirOf(CLOSE_WITH[1]);
    const det = ax * by - ay * bx;
    const da = (-ex * by + ey * bx) / det, db = (-ax * ey + ay * ex) / det;
    segs[idIndex.get(CLOSE_WITH[0])].s += da;
    segs[idIndex.get(CLOSE_WITH[1])].s += db;
  }
  const { pieces, length } = integrate();
  const n = Math.round(length);
  const ds = length / n;
  const w = walk(pieces, length, n, SUB);
  for (const g of segs) if (g.s !== undefined && g.s < 5) throw new Error(`segment ${g.id} collapsed to ${g.s} m`);
  return { segs, idIndex, length, n, ds, w };
}

// A surveyed layout: the centreline as uniformly spaced map points (x east, y north, metres; station 0 = control
// line, travel in index order), with corners named as lap intervals { id, name, s0, s1, a (turn, degrees, + left),
// r (tightest radius), minor }. Positions are measured, not integrated, so the lap closes exactly.
function denseLayout(lay) {
  const P = lay.centerline, n = P.length / 2;
  if (!Number.isInteger(n) || n < 100) throw new Error('surveyed centreline needs x, y pairs');
  let length = 0;
  for (let i = 0; i < n; i++) { const j = (i + 1) % n; length += Math.hypot(P[2 * j] - P[2 * i], P[2 * j + 1] - P[2 * i + 1]); }
  const ds = length / n;
  const xs = new Float64Array(n + 1), ys = new Float64Array(n + 1), th = new Float64Array(n + 1), kk = new Float64Array(n + 1);
  for (let i = 0; i <= n; i++) {
    const a = (i + n - 1) % n, b = i % n, c = (i + 1) % n;
    xs[i] = P[2 * b]; ys[i] = P[2 * b + 1];
    const dx = (P[2 * c] - P[2 * a]) / 2, dy = (P[2 * c + 1] - P[2 * a + 1]) / 2;
    const ddx = P[2 * c] - 2 * P[2 * b] + P[2 * a], ddy = P[2 * c + 1] - 2 * P[2 * b + 1] + P[2 * a + 1];
    th[i] = Math.atan2(dy, dx);
    kk[i] = (dx * ddy - dy * ddx) / Math.pow(dx * dx + dy * dy, 1.5);
  }
  const segs = (lay.corners || []).map((g) => ({ ...g }));
  const idIndex = new Map(segs.map((s, i) => [s.id, i]));
  return { segs, idIndex, length, n, ds, w: { xs, ys, th, kk } };
}

// A small-integer key for grid cell (cx, cz). Cells 4096 apart alias, which only adds candidates: every candidate is
// still scored by its true distance, so lookups stay exact.
const cellKey = (cx, cz) => cx * 4096 + (cz & 4095);

class Track {
  // def: a circuit definition
  constructor(def) {
    this.def = def;
    this.id = def.id;
    this.name = def.name;
    this._build();
  }

  _build() {
    const def = this.def, lay = def.layout;
    const { segs, idIndex, length, n, ds, w } = lay.centerline ? denseLayout(lay) : segmentLayout(lay);

    this.length = length;
    this.n = n;
    this.ds = ds;
    this.segs = segs;
    this._idIndex = idIndex;

    // ---- world-space centreline frames
    const px = new Float32Array(n), pz = new Float32Array(n), tx = new Float32Array(n), tz = new Float32Array(n);
    const lx = new Float32Array(n), lz = new Float32Array(n), curv = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      px[i] = w.xs[i]; pz[i] = -w.ys[i];
      const c = Math.cos(w.th[i]), s = Math.sin(w.th[i]);
      tx[i] = c; tz[i] = -s;            // forward
      lx[i] = -s; lz[i] = -c;           // left = up x forward
      curv[i] = w.kk[i];
    }
    this.px = px; this.pz = pz; this.tx = tx; this.tz = tz; this.lx = lx; this.lz = lz; this.curv = curv;

    // ---- elevation, grade
    // control points are metres above the circuit's datum (the lake surface, or a survey height); 'smooth' eases
    // between them, 'linear' follows a surveyed profile
    const datum = this.datum = lay.datum || 0, linear = lay.elevInterp === 'linear';
    const profile = (points, linear, offset) => {
      const pts = points.map(([id, f, y]) => {
        const g = segs[idIndex.get(id)];
        return [g.s0 + (g.s1 - g.s0) * f, y - offset];
      }).sort((a, b) => a[0] - b[0]);
      const raw = new Float64Array(n);
      let j = 0;
      for (let i = 0; i < n; i++) {
        const s = i * ds;
        while (j < pts.length && pts[j][0] <= s) j++;
        const a = pts[(j - 1 + pts.length) % pts.length], b = pts[j % pts.length];
        const sa = j === 0 ? a[0] - length : a[0], sb = j === pts.length ? b[0] + length : b[0];
        const t = sb > sa ? (s - sa) / (sb - sa) : 0;
        const u = linear ? t : t * t * (3 - 2 * t);
        raw[i] = lerp(a[1], b[1], u);
      }
      return raw;
    };
    this.py = new Float32Array(n);
    this.grade = new Float32Array(n);
    this.slope = new Float32Array(n);
    if (def.surveyProfile) {
      this.surveyRoad = surveyedRoad(def.surveyProfile, this);
      const point = {};
      for (let i=0; i<n; i++) {
        this.surveyRoad.road(px[i],pz[i],point,i*this.surveyRoad.columns+(this.surveyRoad.columns>>1));
        this.py[i] = point.y;
        this.grade[i] = point.dx*tx[i] + point.dz*tz[i];
        this.slope[i] = point.dx*lx[i] + point.dz*lz[i];
      }
    } else {
      const elev = boxSmooth(profile(lay.elev, linear, datum), Math.round((lay.elevSmooth ?? 26) / ds), lay.elevPasses ?? 3);
      this.py.set(elev);
      for (let i = 0; i < n; i++) this.grade[i] = (elev[(i + 1) % n] - elev[(i + n - 1) % n]) / (2 * ds);
      this.slope.set(lay.bank ? profile(lay.bank, true, 0)
        : boxSmooth(curv, Math.round(14 / ds), 2).map(k => -clamp(k * 5, -0.06, 0.06)));
    }

    // ---- half width & lateral zones per side (index 0 = left, 1 = right)
    const mk = (C, v) => [new C(n).fill(v), new C(n).fill(v)];
    const zd = def.zoneDefault;
    this.runType = mk(Uint8Array, RUNOFF_CODE[zd.runoff]);
    this.barType = mk(Uint8Array, BARRIER_CODE[zd.barrier]);
    // 1 where the barrier steps (a zone with `step`): the run before ends at the station before, a new one starts here
    this.barStep = mk(Uint8Array, 0);
    const hasSections = !!def.crossSections;
    const hwRaw = hasSections ? null : new Float64Array(n).fill(def.halfWidth);
    const runWRaw = hasSections ? null : mk(Float64Array, zd.width);
    if (!hasSections) for (const [from, to, hw] of def.widths) this._eachIndex(from, to, (i) => { hwRaw[i] = hw; });
    for (const z of def.zones) {
      const side = z.side === 'L' ? 0 : 1;
      this._eachIndex(z.from, z.to, (i) => {
        if (runWRaw) runWRaw[side][i] = z.width;
        this.runType[side][i] = RUNOFF_CODE[z.runoff];
        this.barType[side][i] = BARRIER_CODE[z.barrier];
      });
      if (z.step) this.barStep[side][mod(Math.ceil(this.sOf(z.from) / ds), n)] = 1;
    }
    // a deck's barrier is its parapet (surveyedroad.js holdDecks): a wall
    if (this.surveyRoad) {
      for (let i = 0; i < n; i++) for (let side = 0; side < 2; side++) if (this.surveyRoad.deck[2 * i + side] && this.barType[side][i] !== BARRIER.NONE) this.barType[side][i] = BARRIER.WALL;
    }
    // 1 where a barrier stands from station k to k + 1: not where either end has none (BARRIER.NONE: open ground, an
    // opening such as a marshals' gate) nor across a step, where one run ends and the next starts further in or out
    // and nothing cuts across the run-off between the two. What is drawn and what the cars collide with both read it.
    this.barLink = this.barType.map((T, side) => Uint8Array.from(T, (t, k) => {
      const next = (k + 1) % n;
      return t !== BARRIER.NONE && T[next] !== BARRIER.NONE && !this.barStep[side][next] ? 1 : 0;
    }));
    if (hasSections) {
      this.hw = new Float32Array(n);
      this.runW = mk(Float32Array, 0);
      this._applyCrossSections(def.crossSections);
    } else {
      this.hw = Float32Array.from(boxSmooth(hwRaw, Math.round(18 / ds), 2));
      this.runW = runWRaw.map((a) => Float32Array.from(boxSmooth(a, Math.round(11 / ds), 2)));
    }
    // A gravel bed needs room; where a tapering bed gets too narrow it reverts to grass.
    for (let side = 0; side < 2; side++) {
      for (let i = 0; i < n; i++) {
        if (this.runType[side][i] === SURF.GRAVEL && this.runW[side][i] < GRAVEL_INSET + GRAVEL_OUTSET + 2.5) this.runType[side][i] = SURF.GRASS;
      }
    }
    this.edgeShift = new Float32Array(n);
    if (this.surveyRoad) {
      if (this.surveyRoad.edges.length !== 2*n) throw new Error('Road-edge survey and lap station counts differ');
      for (let i=0; i<n; i++) {
        const left = this.surveyRoad.edges[2*i], right = this.surveyRoad.edges[2*i+1];
        this.edgeShift[i] = (left-right)/2;
        this.hw[i] = (left+right)/2;
      }
    }
    // Barrier line as lateral distance from the centreline, per side, and its along-track derivative.
    this.wall = [new Float32Array(n), new Float32Array(n)];
    this.wallSlope = [new Float32Array(n), new Float32Array(n)];
    for (let side = 0; side < 2; side++) {
      for (let i = 0; i < n; i++) this.wall[side][i] = this.hw[i] + (side ? -1 : 1)*this.edgeShift[i] + this.runW[side][i];
      for (let i = 0; i < n; i++) this.wallSlope[side][i] = (this.wall[side][(i + 1) % n] - this.wall[side][(i + n - 1) % n]) / (2 * ds);
    }

    // ---- corners and kerbs
    this.corners = [];
    this.kerb = [new Uint8Array(n), new Uint8Array(n)];
    let cornerNo = 0, lastName = '';
    for (const g of segs) {
      if (g.r === undefined) continue;
      const dir = Math.sign(g.a);           // +1 left, -1 right
      const inside = dir > 0 ? 0 : 1, outside = 1 - inside;
      const len = g.s1 - g.s0;
      if (g.name) lastName = g.name;
      const corner = { id: g.id, no: ++cornerNo, name: lastName, s0: g.s0, s1: g.s1, apex: (g.s0 + g.s1) / 2, dir, radius: g.r, angle: g.a };
      if (g.minor) corner.minor = true;                                       // no minimap label
      this.corners.push(corner);
      if (hasSections) continue;
      const mark = (side, a, b) => { for (let i = Math.floor(a / ds); i <= Math.ceil(b / ds); i++) this.kerb[side][((i % n) + n) % n] = 1; };
      if (g.r >= 350) { mark(inside, g.s0 + len * 0.2, g.s1 - len * 0.2); continue; }
      mark(inside, g.s0 + len * 0.08, g.s1 - len * 0.04);                      // apex kerb
      mark(outside, g.s1 - len * 0.3, g.s1 + Math.min(40, 14 + g.r * 0.22));   // exit kerb
      mark(outside, g.s0 - Math.min(26, 8 + g.r * 0.15), g.s0 + len * 0.1);    // turn-in kerb
    }
    if (hasSections) {
      // (cross sections come with the surveyed road)
      for (let i = 0; i < n; i++) {
        this.kerb[0][i] = Number(this.surveyRoad.kerbReach[2 * i] > 0);
        this.kerb[1][i] = Number(this.surveyRoad.kerbReach[2 * i + 1] > 0);
      }
    } else {
      // Extra kerb runs from the definition (e.g. continuous kerbs through a chicane): { side: 'L' | 'R', from, to }.
      for (const k of def.kerbs || []) this._eachIndex(k.from, k.to, (i) => { this.kerb[k.side === 'L' ? 0 : 1][i] = 1; });
    }
    // No kerbs where a wall hugs the road (on surveyed circuits, physical kerbs come directly from SurveyRoad).
    if (!this.surveyRoad) {
      for (let side = 0; side < 2; side++) for (let i = 0; i < n; i++) if (this.runW[side][i] < KERB_W + 1.2) this.kerb[side][i] = 0;
    }
    // Kerb paint per side and station (KERB_SCHEME): the circuit's default, then measured runs { side, from, to,
    // scheme }. Stations between runs take the scheme of the run before, so the shader's interpolated value only ever
    // changes inside a gap.
    this.kerbScheme = mk(Uint8Array, KERB_SCHEME[def.kerbScheme ?? (this.surveyRoad ? 'redYellow' : 'redWhite')]);
    for (const k of def.kerbSchemes || []) {
      const side = k.side === 'L' ? 0 : 1, code = KERB_SCHEME[k.scheme];
      this._eachIndex(k.from, k.to, (i) => { this.kerbScheme[side][i] = code; });
      for (let m = 1; m < n; m++) {
        const i = (Math.floor(this.wrapS(k.to) / ds) + m) % n;
        if (this.kerb[side][i]) break;
        this.kerbScheme[side][i] = code;
      }
    }

    // ---- sectors and reference points
    this.sectors = [this.sOf(def.sectors[0]), this.sOf(def.sectors[1]), length];
    this.formationDistance = def.formationDistance;

    // ---- coarse grid for global nearest-point lookups
    this._cell = 40;
    this._grid = new Map();                            // cellKey(cx, cz) -> sample indices
    for (let i = 0; i < n; i += 2) {
      const key = cellKey(Math.floor(px[i] / this._cell), Math.floor(pz[i] / this._cell));
      let a = this._grid.get(key);
      if (!a) this._grid.set(key, a = []);
      a.push(i);
    }
    let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
    for (let i = 0; i < n; i++) { minX = Math.min(minX, px[i]); maxX = Math.max(maxX, px[i]); minZ = Math.min(minZ, pz[i]); maxZ = Math.max(maxZ, pz[i]); }
    this.bounds = { minX, maxX, minZ, maxZ };
  }

  // Position reference [segment id, offset, 'start' | 'end'] -> s (may be outside [0, length)).
  sOf(ref) {
    if (typeof ref === 'number') return ref;
    const g = this.segs[this._idIndex.get(ref[0])];
    if (!g) throw new Error('unknown segment ' + ref[0]);
    return (ref[2] === 'end' ? g.s1 : g.s0) + (ref[1] || 0);
  }
  // Uniformly spaced survey stations, rows [left width, right width, left bands, right bands, left paint, right paint]
  // (runoffMap).
  _applyCrossSections(rows) {
    this.runoffMap = runoffMap(rows, this.def.bandStep || 1, this.length / rows.length);
    for (let i = 0; i < this.n; i++) {
      const t = i * rows.length / this.n, j = Math.floor(t), a = rows[j], b = rows[(j + 1) % rows.length];
      for (let side = 0; side < 2; side++) this.runW[side][i] = lerp(a[side], b[side], t - j);
    }
  }
  _eachIndex(from, to, fn) {
    const a = this.sOf(from);
    let b = this.sOf(to);
    while (b < a) b += this.length;
    const n = this.n, ds = this.ds;
    for (let i = Math.ceil(a / ds); i <= Math.floor(b / ds); i++) fn(((i % n) + n) % n);
  }
  wrapS(s) { return mod(s, this.length); }
  // Index of the sample nearest lap position s.
  nearestIndex(s) { return Math.round(this.wrapS(s) / this.ds) % this.n; }
  // Zone starts are inclusive and ends exclusive. One interval can span the control line.
  straightModeAt(s, lowGrip = false) {
    const station = this.wrapS(s);
    return this.def.straightModeZones?.find(zone => {
      const start = lowGrip ? zone.lowGripStart ?? zone.start : zone.start;
      return start <= zone.end ? station >= start && station < zone.end : station >= start || station < zone.end;
    }) ?? null;
  }
  // Signed shortest along-track distance from s0 to s1 (positive = s1 is ahead).
  deltaS(s0, s1) { const L = this.length; let d = (s1 - s0) % L; if (d > L / 2) d -= L; else if (d < -L / 2) d += L; return d; }

  // Interpolated centreline frame at s. Writes into `o`:
  // x y z (position), tx tz (unit forward), lx lz (unit left), grade (dy/ds), slope (dy/dd), hw, k (curvature, + = left).
  frame(s, o = {}) {
    const n = this.n, f = this.wrapS(s) / this.ds;
    const i = Math.floor(f) % n, j = (i + 1) % n, u = f - Math.floor(f);
    o.x = lerp(this.px[i], this.px[j], u);
    o.z = lerp(this.pz[i], this.pz[j], u);
    o.y = lerp(this.py[i], this.py[j], u);
    let tx = lerp(this.tx[i], this.tx[j], u), tz = lerp(this.tz[i], this.tz[j], u);
    const l = Math.hypot(tx, tz) || 1; tx /= l; tz /= l;
    o.tx = tx; o.tz = tz; o.lx = tz; o.lz = -tx;
    o.grade = lerp(this.grade[i], this.grade[j], u);
    o.slope = lerp(this.slope[i], this.slope[j], u);
    o.hw = lerp(this.hw[i], this.hw[j], u);
    o.edgeShift = lerp(this.edgeShift[i], this.edgeShift[j], u);
    o.k = lerp(this.curv[i], this.curv[j], u);
    o.i = i; o.u = u;
    return o;
  }

  // World position of track coordinates (s, d), on the road/run-off surface. Returns [x, y, z].
  toWorld(s, d, out = [0, 0, 0]) {
    const f = this.frame(s, this._tmpFrame || (this._tmpFrame = {}));
    const lim = f.hw + SHELF;
    out[0] = f.x + f.lx * d; out[1] = f.y + f.slope * clamp(d, -lim, lim); out[2] = f.z + f.lz * d;
    if (this.surveyRoad) {
      const side = d >= 0 ? 0 : 1, j = (f.i + 1) % this.n;
      const wall = lerp(this.wall[side][f.i], this.wall[side][j], f.u);
      out[1] = this.surveyedGround(out[0], out[2], wall - Math.abs(d)).y;
    }
    return out;
  }

  surveyedGround(x, z, wallDist) {
    const ground = this._tmpGround || (this._tmpGround = {});
    if (wallDist < -2) this.surveyRoad.land(x, z, ground);
    else this.surveyRoad.sample(x, z, ground);
    return ground;
  }

  _globalNearest(x, z) {
    const c = this._cell, cx = Math.floor(x / c), cz = Math.floor(z / c), n = this.n;
    let best = -1, bd = Infinity;
    const check = (i) => { const dx = this.px[i] - x, dz = this.pz[i] - z, d = dx * dx + dz * dz; if (d < bd) { bd = d; best = i; } };
    // Expand cell rings until no cell outside `ring` can possibly beat `bd` (min dist to ring+1 is ring*c).
    for (let ring = 0; ring <= 4; ring++) {
      for (let a = -ring; a <= ring; a++) for (let b = -ring; b <= ring; b++) {
        if (ring > 0 && Math.abs(a) < ring && Math.abs(b) < ring) continue;
        const list = this._grid.get(cellKey(cx + a, cz + b));
        if (list) for (const i of list) check(i);
      }
      if (best >= 0 && bd <= (ring * c) * (ring * c)) break;
    }
    if (best < 0 || bd > (4 * c) * (4 * c)) for (let i = 0; i < n; i += 4) check(i);
    // Local step refinement covers skipped odd/4-strided samples.
    for (let k = -2; k <= 2; k++) if (k) check((best + k + n) % n);
    return best;
  }

  // How far a point stands inside the barrier line the cars meet there (the nearest projection, as surface()), m.
  // `from`: the barrier the point belongs to (side * n + station). Where that barrier's own line runs regularly (it
  // is nearer the road than the bend's centre) and the point is in the corridor of a part of the lap more than
  // FOLD_FAR stations on, on a side that is open there (the run width of an opening is nominal: it may reach across a
  // barrier and the road beyond), the point is inside no barrier: -Infinity.
  insideBarrier(x, z, o = {}, from = -1) {
    this.locate(x, z, -1, o);
    const n = this.n, side = o.d >= 0 ? 0 : 1, w = this.wall[side], b = (o.i + 1) % n;
    if (from >= 0 && !this.barLink[side][o.i]) {
      const own = from >= n ? 1 : 0, k = from - own * n, gap = Math.abs(o.i - k);
      let regular = Math.min(gap, n - gap) > FOLD_FAR;
      for (let m = -6; m <= 6 && regular; m++) {
        const j = (k + m + n) % n;
        regular = 1 - (own ? -1 : 1) * this.curv[j] * this.wall[own][j] > 0.25;
      }
      if (regular) return -Infinity;
    }
    return w[o.i] + (w[b] - w[o.i]) * o.u - Math.abs(o.d);
  }

  // Whether a barrier (`from`, as above) at point (x, z), facing the track along (lx, lz), would stand in the run-off:
  // its face or its back (1 m behind; posts and tyres reach 0.92) more than 0.3 m inside the barrier the cars meet.
  inRunoff(x, z, lx, lz, o, from) {
    return this.insideBarrier(x, z, o, from) > 0.3 || this.insideBarrier(x - lx, z - lz, o, from) > 0.3;
  }

  // Where the barrier is wider than the corner is tight, the line `wall` metres off each station folds back on itself
  // (a swallowtail) and its points there stand in the run-off, inside the barrier the cars meet: 1 at those stations.
  // No barrier is drawn there (trackside.js), and none of another part of the lap is met there (barriersNear).
  barFolded(side) {
    const folds = this._barFolds || (this._barFolds = []);
    if (!folds[side]) {
      const o = {}, sg = side === 0 ? 1 : -1, W = this.wall[side];
      // the point and 0.3 m either side along the track: at the fold's edge the nearest projection flips within centimetres
      folds[side] = Uint8Array.from({ length: this.n }, (_, k) => {
        const x = this.px[k] + this.lx[k] * sg * W[k], z = this.pz[k] + this.lz[k] * sg * W[k];
        return [-0.3, 0, 0.3].some((a) => this.inRunoff(x + this.tx[k] * a, z + this.tz[k] * a, -sg * this.lx[k], -sg * this.lz[k], o, side * this.n + k));
      });
    }
    return folds[side];
  }

  // The drawn barrier links that pass within BAR_REACH of the cell of (x, z): codes side * n + first station (the
  // link runs from that station's barrier point to the next's), or undefined where there are none. A car meets the
  // barriers of its own stations by their offsets (vehicle.js collideWalls); these are for the barriers of any other
  // part of the lap that stand within its reach.
  barriersNear(x, z) {
    let grid = this._barGrid;
    if (!grid) {
      grid = this._barGrid = new Map();
      const n = this.n;
      for (let side = 0; side < 2; side++) {
        const sg = side === 0 ? 1 : -1, W = this.wall[side], fold = this.barFolded(side);
        for (let i = 0; i < n; i++) {
          const j = i + 1 === n ? 0 : i + 1;
          if (!this.barLink[side][i] || fold[i] || fold[j]) continue;
          const ax = this.px[i] + this.lx[i] * sg * W[i], az = this.pz[i] + this.lz[i] * sg * W[i];
          const bx = this.px[j] + this.lx[j] * sg * W[j], bz = this.pz[j] + this.lz[j] * sg * W[j];
          const x0 = Math.floor((Math.min(ax, bx) - BAR_REACH) / BAR_CELL), x1 = Math.floor((Math.max(ax, bx) + BAR_REACH) / BAR_CELL);
          const z0 = Math.floor((Math.min(az, bz) - BAR_REACH) / BAR_CELL), z1 = Math.floor((Math.max(az, bz) + BAR_REACH) / BAR_CELL);
          for (let cz = z0; cz <= z1; cz++) for (let cx = x0; cx <= x1; cx++) {
            const key = cz * 65536 + cx, list = grid.get(key);
            if (list) list.push(side * n + i); else grid.set(key, [side * n + i]);
          }
        }
      }
    }
    return grid.get(Math.floor(z / BAR_CELL) * 65536 + Math.floor(x / BAR_CELL));
  }

  // Projects a world point onto the centreline. `hint` is a previous sample index for this object
  // (pass -1 for a global search). Writes o.s, o.d (left +), o.i (sample index, reuse as the next hint), o.u.
  locate(x, z, hint, o) {
    const n = this.n, px = this.px, pz = this.pz;
    let i = hint;
    if (hint == null || !(i >= 0)) i = this._globalNearest(x, z);
    else {
      i %= n;
      let dx = px[i] - x, dz = pz[i] - z, best = dx * dx + dz * dz;
      let it = 0;
      for (; it < 400; it++) {
        const a = i + 1 === n ? 0 : i + 1, b = i === 0 ? n - 1 : i - 1;
        dx = px[a] - x; dz = pz[a] - z; const da = dx * dx + dz * dz;
        dx = px[b] - x; dz = pz[b] - z; const db = dx * dx + dz * dz;
        if (da < best && da <= db) { i = a; best = da; } else if (db < best) { i = b; best = db; } else break;
      }
      if (it === 400 || best > 90 * 90) i = this._globalNearest(x, z);
    }
    // refine on the segment before or after sample i
    const rx = x - px[i], rz = z - pz[i];
    const along = rx * this.tx[i] + rz * this.tz[i];
    let a = i, b = i + 1 === n ? 0 : i + 1;
    if (along < 0) { b = i; a = i === 0 ? n - 1 : i - 1; }
    const ex = px[b] - px[a], ez = pz[b] - pz[a];
    const u = clamp(((x - px[a]) * ex + (z - pz[a]) * ez) / (ex * ex + ez * ez), 0, 1);
    const cx = px[a] + ex * u, cz = pz[a] + ez * u;
    let lx = this.lx[a] + (this.lx[b] - this.lx[a]) * u, lz = this.lz[a] + (this.lz[b] - this.lz[a]) * u;
    const ll = Math.hypot(lx, lz) || 1;
    o.s = (a + u) * this.ds;
    o.d = ((x - cx) * lx + (z - cz) * lz) / ll;
    o.i = a; o.u = u;
    return o;
  }

  // Surface classification at lateral distance `e` (>= 0) beyond the track edge on a side (0 left, 1 right).
  zoneAt(i, side, e, u = 0, allowKerb = true) {
    // (a surveyed kerb is as wide as measured)
    if (allowKerb && this.kerb[side][i] && e < (this.surveyRoad ? this.surveyRoad.kerbReach[2 * i + side] : KERB_W)) return SURF.KERB;
    if (this.runoffMap) {
      const map = this.runoffMap;
      const width = lerp(this.runW[side][i],this.runW[side][(i+1)%this.n],u);
      if (e >= width) return SURF.GRASS;
      return runoffMaterial(map,(i+u)*map.count/this.n,side,e,SURF.GRASS,SURF.GRAVEL,SURF.RUNOFF);
    }
    const rt = this.runType[side][i];
    if (rt === SURF.GRAVEL) {
      const w = this.runW[side][i];
      return (e < GRAVEL_INSET || e > w - GRAVEL_OUTSET) ? SURF.GRASS : SURF.GRAVEL;
    }
    return rt;
  }

  // Ground under a world point, for wheels and cameras. `hint` as in locate(). Writes into o:
  // y (height), nx ny nz (unit normal), type (SURF.*), s, d, i (next hint), edge (distance beyond the track edge, < 0 on track),
  // wallDist (distance left before the barrier on that side, m).
  surface(x, z, hint, o) {
    this.locate(x, z, hint, o);
    const n = this.n, a = o.i, b = a + 1 === n ? 0 : a + 1, u = o.u, d = o.d;
    const yc = lerp(this.py[a], this.py[b], u);
    const slope = lerp(this.slope[a], this.slope[b], u);
    const grade = lerp(this.grade[a], this.grade[b], u);
    const hw = lerp(this.hw[a], this.hw[b], u);
    const side = d >= 0 ? 0 : 1, ad = Math.abs(d);
    const edgeShift = lerp(this.edgeShift[a], this.edgeShift[b], u);
    const e = ad - hw - (side ? -edgeShift : edgeShift);
    // the cross slope carries SHELF metres past the edge; run-off beyond that is level sideways
    const lim = hw + SHELF, flat = ad > lim;
    let y = yc + slope * (flat ? (d > 0 ? lim : -lim) : d), type = SURF.ASPHALT;
    if (this.surveyRoad) {
      o.wallDist = lerp(this.wall[side][a], this.wall[side][b], u) - ad;
      // the ground drawn there: the surveyed road mesh (road, run-off, the shelf behind a barrier) where it reaches,
      // else the terrain (a car can be out through an opening in the barrier)
      const ground = this.surveyedGround(x, z, 0);
      const inv = 1 / Math.hypot(ground.dx, 1, ground.dz);
      o.y = ground.y; o.nx = -ground.dx * inv; o.ny = inv; o.nz = -ground.dz * inv;
      o.type = ground.material === SURF.KERB ? SURF.KERB
        : e > 0 ? this.zoneAt(a, side, e, u, ground.material < 0) : SURF.ASPHALT;
      o.edge = e; o.side = side;
      return o;
    }
    if (e > 0) {
      type = this.zoneAt(a, side, e, u);
      if (type === SURF.KERB) {
        // low serrated kerb: rises 3 cm across its width, 12 mm saw-teeth every 0.6 m
        y += kerbProfile(e) + (e < KERB_W - 0.2 ? kerbTooth(o.s) : 0);
      } else if (type === SURF.GRAVEL) {
        y -= 0.05;
      } else if (type === SURF.GRASS) {
        y += 0.025 * Math.sin(x * 1.7 + z * 0.6) * Math.sin(z * 1.3 - x * 0.4) - 0.01;
      }
    }
    // normal = up - slope * left - grade * forward (then normalised)
    const txi = lerp(this.tx[a], this.tx[b], u), tzi = lerp(this.tz[a], this.tz[b], u);
    const lxi = tzi, lzi = -txi;
    const ls = flat ? 0 : slope;
    const nx = -ls * lxi - grade * txi, nz = -ls * lzi - grade * tzi;
    const nl = 1 / Math.hypot(nx, 1, nz);
    o.y = y; o.nx = nx * nl; o.ny = nl; o.nz = nz * nl;
    o.type = type; o.edge = e; o.side = side;
    const wall = this.wall[side];
    o.wallDist = lerp(wall[a], wall[b], u) - ad;
    return o;
  }
}

// One shared Track per circuit id (default: the original circuit, so headless tools keep working unchanged).
const shared = new Map();
function getTrack(id = DEFAULT_CIRCUIT) {
  let t = shared.get(id);
  if (!t) shared.set(id, t = new Track(circuitById(id)));
  return t;
}

export { SURF, BARRIER, KERB_W, GRAVEL_INSET, GRAVEL_OUTSET, SHELF, kerbProfile, kerbTooth, kerbStations, getTrack, runoffMap };
