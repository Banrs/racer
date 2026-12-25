// Circuit geometry, lateral zones and spatial queries, built from a circuit definition (src/world/circuits/).
// Pure JS with no DOM/GPU use, so the simulation and its tests can run under Node.
//
// Authoring space is a map: x = east, y = north, angles CCW from east, positive turn = LEFT.
// World space is right-handed Y-up with X = east and Z = south (so worldZ = -mapY).
// Along-track coordinate `s` is plan-view arc length from the start/finish line; lateral offset `d`
// is positive to the LEFT of the direction of travel. The circuit runs clockwise.
import { clamp, lerp, mod, DEG, boxSmooth } from '../../core/math.js';
import { circuitById, DEFAULT_CIRCUIT } from '../circuits/index.js';
import { SurveyRoad } from './surveyedroad.js';
import { Drainage } from './drainage.js';

const SURF = { ASPHALT: 0, KERB: 1, GRASS: 2, GRAVEL: 3, RUNOFF: 4 };
// NONE: no barrier (open ground, an opening in the barrier): nothing is drawn there and the cars pass (vehicle.js
// collideWalls); its wall value is only the run-off extent.
const BARRIER = { ARMCO: 0, WALL: 1, WALL_FENCE: 2, TIRES: 3, PITWALL: 4, NONE: 5 };
const KERB_W = 1.5;          // kerb width (m)
const GRAVEL_INSET = 2.2;    // grass strip between track edge and a gravel bed (m)
const GRAVEL_OUTSET = 1.4;   // grass strip between a gravel bed and its barrier (m)
const SHELF = 3.0;           // the road's cross slope continues this far past the track edge (m)
const kerbProfile = (e) => 0.03 * Math.min(1, e / 0.5) * (1 - Math.max(0, (e - (KERB_W - 0.3)) / 0.3));
// Its cross slope (rise per metre outwards) at e, as a tyre feels it: over 0.1 m to either side, so it has no steps.
const kerbLean = (e) => (kerbProfile(Math.min(e + 0.1, KERB_W)) - kerbProfile(Math.max(e - 0.1, 0))) / 0.2;
// The kerb's saw-teeth (m) at lap station s: 12 mm peaks at every multiple of 0.6 m (physics and the kerb mesh).
const kerbTooth = (s) => 0.012 * Math.abs(((s / 0.6) % 1) - 0.5) * 2;
// The teeth's share at `e` across the kerb: none on either edge, as the mesh's columns draw them.
const toothReach = (e) => Math.min(1, e / 0.25, (KERB_W - e) / 0.3);
// A kerb run rises from the road over its mesh's first three rows, and sinks over the last three.
// x: distance (m) from that end of the run, first: from the end to the next row (kerbStations), the others 0.3 m apart.
const kerbRamp = (x, first) => Math.min(1, (x < first ? x / first : 1 + (x - first) / 0.3) / 3);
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
    let x = 0, y = 0, heading = START_HEADING, pi = 0;
    const pieceAt = (s) => { while (pi < pieces.length - 1 && s >= pieces[pi].s0 + pieces[pi].len) pi++; return pieces[pi]; };
    const curvature = (p, s) => p.len ? lerp(p.k0, p.k1, clamp((s - p.s0) / p.len, 0, 1)) : p.k1;
    for (let i = 0; i <= n; i++) {
      const s = i * sub * h, p = pieceAt(s);
      xs[i] = x; ys[i] = y; kk[i] = curvature(p, s);
      th[i] = heading;
      if (i === n) break;
      for (let j = 0; j < sub; j++) {
        const sm = (i * sub + j + 0.5) * h, pm = pieceAt(sm);
        const km = curvature(pm, sm);
        const tm = heading + km * h * 0.5;
        x += Math.cos(tm) * h; y += Math.sin(tm) * h;
        heading += km * h;
      }
    }
    return { xs, ys, th, kk };
  };

  // ---- close the loop by solving two straight lengths (on the same walk as the one kept)
  const SUB = 16;
  for (let iter = 0; iter < 4; iter++) {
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

// A small-integer key for grid cell (cx, cz). Cells 4096 apart alias, which only adds candidates: every candidate is
// still scored by its true distance, so lookups stay exact.
const cellKey = (cx, cz) => cx * 4096 + (cz & 4095);

class Track {
  // def: a circuit definition
  constructor(def) {
    this._tmpFrame = {}; this._tmpGround = {}; this._lane = {};
    this.def = def;
    this.id = def.id;
    this.name = def.name;
    this.planned = false;
    this._build();
  }

  // The buildings the real circuit plans but does not have yet (`planned` in its venue): on or off. Before its world is
  // built; what was laid out for the other state is dropped. Returns whether this circuit has any.
  showPlanned(on) {
    const V = this.def.venue, any = !!(V.planned || V.grandstands?.planned);
    if (this.planned !== on) { this.planned = on; this._stands = this._lodge = this._gsPlan = undefined; }
    return any;
  }

  _survey(def, data) {
    const n = this.n = data.axis.length / 2;
    this.length = data.length;
    this.datum = data.datum;
    this.ds = this.length / n;
    this.segs = data.corners;
    this._idIndex = new Map(this.segs.map((c, i) => [c.id, i]));
    this.corners = [];
    let name = '';
    for (const g of this.segs) if (g.r !== undefined) {
      if (g.name) name = g.name;
      this.corners.push({ id:g.id, no:this.corners.length+1, name, s0:g.s0, s1:g.s1, apex:g.apex,
        dir:Math.sign(g.a), radius:g.r, angle:g.a, minor:g.minor });
    }
    const pair = (Type, v = 0) => [new Type(n).fill(v), new Type(n).fill(v)];
    for (const key of ['px','py','pz','lx','lz','tx','tz','grade','slope','hw','edgeShift']) this[key] = new Float32Array(n);
    this.curv = data.turn;
    this.kerbScheme = pair(Uint8Array, KERB_SCHEME[def.kerbScheme]);
    this.runW = pair(Float32Array);
    this.wall = pair(Float32Array);
    this.wallSlope = pair(Float32Array);
    this.barType = pair(Uint8Array);
    this.barLink = pair(Uint8Array);
    this.barStep = pair(Uint8Array);
    for (let i=0; i<n; i++) {
      const k=2*i;
      this.px[i]=data.axis[k]; this.pz[i]=data.axis[k+1];
      this.lx[i]=this.tz[i]=data.left[k];
      this.lz[i]=data.left[k+1]; this.tx[i]=-this.lz[i];
      this.hw[i]=(data.width[k]+data.width[k+1])*.5;
      this.edgeShift[i]=(data.width[k]-data.width[k+1])*.5;
      for (let side=0;side<2;side++) {
        this.runW[side][i]=data.reach[k+side];
        this.wall[side][i]=data.width[k+side]+data.reach[k+side];
      }
    }
    const road = this.surveyRoad = new SurveyRoad(this,data), o={};
    const runs=pair(Int32Array,-1);
    for (let i=0; i<n; i++) {
      road.sample(this.px[i],this.pz[i],o);
      this.py[i]=o.y;
      this.slope[i]=o.dx*this.lx[i]+o.dz*this.lz[i];
      const a=(i+n-1)%n, b=(i+1)%n;
      for (let side=0;side<2;side++) {
        const wall=this.wall[side], d=wall[i]*(side ? -1 : 1);
        this.wallSlope[side][i]=(wall[b]-wall[a])/(2*this.ds);
        // Scenery uses the nearest face at the end of a ray. Actual
        // barrier drawing and contact use the independent polylines.
        const x=this.px[i]+this.lx[i]*d, z=this.pz[i]+this.lz[i]*d;
        let best=.12;
        const list=road.nearWalls(x,z);
        this.barType[side][i]=BARRIER.NONE;
        if (list) for (const s of list) {
          const u=clamp(((x-s.x)*s.dx+(z-s.z)*s.dz)/(s.dx*s.dx+s.dz*s.dz),0,1);
          const gap=(x-s.x-u*s.dx)**2+(z-s.z-u*s.dz)**2;
          if (gap<best) { best=gap; this.barType[side][i]=s.kind; runs[side][i]=s.run; }
        }
      }
    }
    for (let i=0;i<n;i++) {
      const j=(i+1)%n;
      this.grade[i]=(this.py[j]-this.py[(i+n-1)%n])/(2*this.ds);
      for (let side=0;side<2;side++) {
        const a=runs[side][i], b=runs[side][j];
        if (a<0 || b<0) continue;
        if (a!==b && Math.abs(this.wall[side][i]-this.wall[side][j])>1.5) this.barStep[side][j]=1;
        else this.barLink[side][i]=1;
      }
    }
    this._finish();
    road.prepareTiming(this);
  }

  _build() {
    const def = this.def, lay = def.layout;
    if (def.course) return this._survey(def,def.course);
    if (def.env.heightfield) throw new Error('Call prepareCircuit before constructing '+def.name);
    const { segs, idIndex, length, n, ds, w } = segmentLayout(lay);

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
    // control points are metres above the circuit's datum (the lake surface), eased between
    this.datum = 0;
    const pts = lay.elev.map(([id, f, y]) => { const g = segs[idIndex.get(id)]; return [g.s0 + (g.s1 - g.s0) * f, y]; }).sort((a, b) => a[0] - b[0]);
    const raw = new Float64Array(n);
    for (let i = 0, j = 0; i < n; i++) {
      const s = i * ds;
      while (j < pts.length && pts[j][0] <= s) j++;
      const a = pts[(j - 1 + pts.length) % pts.length], b = pts[j % pts.length];
      const sa = j === 0 ? a[0] - length : a[0], sb = j === pts.length ? b[0] + length : b[0];
      const t = sb > sa ? (s - sa) / (sb - sa) : 0;
      raw[i] = lerp(a[1], b[1], t * t * (3 - 2 * t));
    }
    this.py = new Float32Array(n);
    this.grade = new Float32Array(n);
    this.slope = new Float32Array(n);
    const elev = boxSmooth(raw, Math.round((lay.elevSmooth ?? 26) / ds), 3);
    this.py.set(elev);
    for (let i = 0; i < n; i++) this.grade[i] = (elev[(i + 1) % n] - elev[(i + n - 1) % n]) / (2 * ds);
    this.slope.set(boxSmooth(curv, Math.round(14 / ds), 2).map(k => -clamp(k * 5, -0.06, 0.06)));

    // ---- half width & lateral zones per side (index 0 = left, 1 = right)
    const mk = (C, v) => [new C(n).fill(v), new C(n).fill(v)];
    const zd = def.zoneDefault;
    this.runType = mk(Uint8Array, RUNOFF_CODE[zd.runoff]);
    this.barType = mk(Uint8Array, BARRIER_CODE[zd.barrier]);
    this.barStep = mk(Uint8Array, 0);
    const hwRaw = new Float64Array(n).fill(def.halfWidth);
    const runWRaw = mk(Float64Array, zd.width);
    for (const [from, to, hw] of def.widths) this._eachIndex(from, to, (i) => { hwRaw[i] = hw; });
    for (const z of def.zones) {
      const side = z.side === 'L' ? 0 : 1;
      this._eachIndex(z.from, z.to, (i) => {
        runWRaw[side][i] = z.width;
        this.runType[side][i] = RUNOFF_CODE[z.runoff];
        this.barType[side][i] = BARRIER_CODE[z.barrier];
      });
    }
    // 1 where a barrier stands from station k to k + 1: not where either end has none (BARRIER.NONE: open ground, an
    // opening such as a marshals' gate) nor across a step, where one run ends and the next starts further in or out
    // and nothing cuts across the run-off between the two. What is drawn and the track limits both read it.
    this.barLink = this.barType.map((T, side) => Uint8Array.from(T, (t, k) => {
      const next = (k + 1) % n;
      return t !== BARRIER.NONE && T[next] !== BARRIER.NONE && !this.barStep[side][next] ? 1 : 0;
    }));
    this.hw = Float32Array.from(boxSmooth(hwRaw, Math.round(18 / ds), 2));
    this.runW = runWRaw.map((a) => Float32Array.from(boxSmooth(a, Math.round(11 / ds), 2)));
    // A gravel bed needs room; where a tapering bed gets too narrow it reverts to grass.
    for (let side = 0; side < 2; side++) {
      for (let i = 0; i < n; i++) {
        if (this.runType[side][i] === SURF.GRAVEL && this.runW[side][i] < GRAVEL_INSET + GRAVEL_OUTSET + 2.5) this.runType[side][i] = SURF.GRASS;
      }
    }
    this.edgeShift = new Float32Array(n);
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
      this.corners.push(corner);
      const mark = (side, a, b) => { for (let i = Math.floor(a / ds); i <= Math.ceil(b / ds); i++) this.kerb[side][((i % n) + n) % n] = 1; };
      if (g.r >= 350) { mark(inside, g.s0 + len * 0.2, g.s1 - len * 0.2); continue; }
      mark(inside, g.s0 + len * 0.08, g.s1 - len * 0.04);                      // apex kerb
      mark(outside, g.s1 - len * 0.3, g.s1 + Math.min(40, 14 + g.r * 0.22));   // exit kerb
      mark(outside, g.s0 - Math.min(26, 8 + g.r * 0.15), g.s0 + len * 0.1);    // turn-in kerb
    }
    // No kerbs where a wall hugs the road.
    for (let side = 0; side < 2; side++) for (let i = 0; i < n; i++) if (this.runW[side][i] < KERB_W + 1.2) this.kerb[side][i] = 0;
    this.kerbScheme = mk(Uint8Array, KERB_SCHEME[def.kerbScheme ?? 'redWhite']);

    this._finish();
  }
  _finish() {
    const { def, length, n, px, pz } = this;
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
  deltaS(s0, s1) { const L = this.length; let d = s1 - s0; if (d >= L || d <= -L) d %= L; if (d > L / 2) d -= L; else if (d < -L / 2) d += L; return d; }

  // Interpolated centreline frame at s. Writes into `o`:
  // x y z (position), tx tz (unit forward), lx lz (unit left), grade (dy/ds), slope (dy/dd), hw, k (curvature, + = left).
  // How the rain runs off the road (worked out when it is first wet).
  get drainage() { return this._drainage ??= new Drainage(this); }

  frame(s, o = {}) {
    const n = this.n, f = this.wrapS(s) / this.ds;
    const i = Math.floor(f) % n, j = (i + 1) % n, u = f - Math.floor(f);
    o.x = lerp(this.px[i], this.px[j], u);
    o.z = lerp(this.pz[i], this.pz[j], u);
    o.y = lerp(this.py[i], this.py[j], u);
    let tx = lerp(this.tx[i], this.tx[j], u), tz = lerp(this.tz[i], this.tz[j], u);
    const l = Math.sqrt(tx * tx + tz * tz) || 1; tx /= l; tz /= l;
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
    const f = this.frame(s, this._tmpFrame);
    const lim = f.hw + SHELF;
    out[0] = f.x + f.lx * d; out[1] = f.y + f.slope * clamp(d, -lim, lim); out[2] = f.z + f.lz * d;
    if (this.surveyRoad) out[1] = this.surveyedGround(out[0], out[2]).y;
    return out;
  }

  surveyedGround(x, z) {
    const ground = this._tmpGround;
    this.surveyRoad.sample(x, z, ground);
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
    // Invert frame(), whose normal turns continuously between stations.
    // Projecting onto the chord instead creates short pauses in lap
    // progress on the inside of every bend and offsets the paint tests.
    const ax=x-px[a], az=z-pz[a], tx=this.tx[a], tz=this.tz[a];
    const dx=this.tx[b]-tx, dz=this.tz[b]-tz;
    const q=ex*dx+ez*dz, r=ex*tx+ez*tz-ax*dx-az*dz, h=ax*tx+az*tz;
    const det=r*r+4*q*h;
    const u = clamp(det>0 && r>1e-6 ? 2*h/(r+Math.sqrt(det)) :
      (ax*ex+az*ez)/(ex*ex+ez*ez), 0, 1);
    const cx = px[a] + ex * u, cz = pz[a] + ez * u;
    let lx = this.lx[a] + (this.lx[b] - this.lx[a]) * u, lz = this.lz[a] + (this.lz[b] - this.lz[a]) * u;
    const ll = Math.sqrt(lx * lx + lz * lz) || 1;
    o.s = (a + u) * this.ds;
    o.d = ((x - cx) * lx + (z - cz) * lz) / ll;
    o.i = a; o.u = u;
    return o;
  }

  // The car's lap coordinate follows the chosen route. Keep contact
  // positions, triangle queries and the next physical hint independent.
  vehiclePosition(x,z,hint,o) {
    this.locate(x,z,hint,o);
    if (!this.surveyRoad || Math.abs(o.d-this.edgeShift[o.i])<=this.hw[o.i]) return o;
    const lane=this._lane;
    if (!this.surveyRoad.pitAt(x,z,lane)) return o;
    const {nearest,timing}=lane.route, {i,u}=lane, j=i+1;
    const near=nearest[u<.5 ? i : j];
    if (Math.abs(this.deltaS(near,o.s))>3) this.locate(x,z,this.nearestIndex(near),o);
    // Only substitute the fast lane's distance at an actual bypass.
    // Positions across the width of a timing stripe retain their
    // precise crossing and offsets on the approach and at the merge.
    if (timing[i]!==nearest[i] || timing[j]!==nearest[j]) {
      o.s=this.wrapS(timing[i]+u*this.deltaS(timing[i],timing[j]));
    }
    return o;
  }

  // Surface classification at lateral distance `e` (>= 0) beyond the track edge on a side (0 left, 1 right).
  zoneAt(i, side, e, u) {
    if (this.surveyRoad) {
      const j=(i+1)%this.n, road=this.surveyRoad, sign=side===1?-1:1;
      if (e<lerp(road.kerbReach[2*i+side],road.kerbReach[2*j+side],u)) return SURF.KERB;
      const d=sign*(e+lerp(road.edges[2*i+side],road.edges[2*j+side],u));
      const mat=road.cover(lerp(this.px[i],this.px[j],u)+d*lerp(this.lx[i],this.lx[j],u),
                           lerp(this.pz[i],this.pz[j],u)+d*lerp(this.lz[i],this.lz[j],u));
      return mat===0?SURF.GRASS:mat===1?SURF.GRAVEL:SURF.RUNOFF;
    }
    if (this.kerb[side][i] && e < KERB_W) return SURF.KERB;
    const rt = this.runType[side][i];
    if (rt === SURF.GRAVEL) {
      const w = this.runW[side][i];
      return (e < GRAVEL_INSET || e > w - GRAVEL_OUTSET) ? SURF.GRASS : SURF.GRAVEL;
    }
    return rt;
  }

  // Height share (0 to 1) of a kerb between its stations a and b, at u: below 1 only at the ends of its run.
  _kerbRise(side, a, b, u) {
    const flags = this.kerb[side], ds = this.ds;
    let rise = 1;
    if (!flags[a === 0 ? this.n - 1 : a - 1]) {
      const s0 = a * ds;
      rise = kerbRamp(u * ds, (Math.floor((s0 + 0.05) / 0.3) + 1) * 0.3 - s0);
    }
    if (!flags[b]) {
      const s1 = (a + 1) * ds;
      rise = Math.min(rise, kerbRamp((1 - u) * ds, s1 - (Math.ceil((s1 - 0.05) / 0.3) - 1) * 0.3));
    }
    return rise;
  }

  // Ground under a world point, for wheels and cameras. `hint` as in locate(). Writes into o:
  // y (height), nx ny nz (unit normal), type (SURF.*), s, d, i (next hint), edge (distance beyond the track edge, < 0 on track).
  surface(x, z, hint, o) {
    o.gravelFraction = -1;
    this.locate(x, z, hint, o);
    const n = this.n, a = o.i, b = a + 1 === n ? 0 : a + 1, u = o.u, d = o.d;
    const hw = lerp(this.hw[a], this.hw[b], u);
    const side = d >= 0 ? 0 : 1, ad = Math.abs(d);
    const edgeShift = lerp(this.edgeShift[a], this.edgeShift[b], u);
    const e = ad - hw - (side ? -edgeShift : edgeShift);
    if (this.surveyRoad) {
      // the ground drawn there: the surveyed road mesh (road, run-off, the shelf behind a barrier) where it reaches,
      // else the terrain (a car can be out through an opening in the barrier)
      const ground = this.surveyedGround(x, z);
      const inv = 1 / Math.sqrt(ground.dx * ground.dx + 1 + ground.dz * ground.dz);
      o.y = ground.y; o.nx = -ground.dx * inv; o.ny = inv; o.nz = -ground.dz * inv;
      o.gravelFraction = ground.gravelFraction;
      o.type = ground.material < 0 ? SURF.GRASS : ground.material;
      o.edge = e; o.side = side;
      return o;
    }
    const yc = lerp(this.py[a], this.py[b], u);
    const slope = lerp(this.slope[a], this.slope[b], u);
    const grade = lerp(this.grade[a], this.grade[b], u);
    // the cross slope carries SHELF metres past the edge; run-off beyond that is level sideways
    const lim = hw + SHELF, flat = ad > lim;
    let y = yc + slope * (flat ? (d > 0 ? lim : -lim) : d), type = SURF.ASPHALT;
    if (e > 0) {
      type = this.zoneAt(a, side, e, u);
      if (type === SURF.KERB) {
        // low serrated kerb: rises 3 cm across its width, 12 mm saw-teeth every 0.6 m
        y += (kerbProfile(e) + toothReach(e) * kerbTooth(o.s)) * this._kerbRise(side, a, b, u);
      } else {
        // a gravel bed lies 5 cm down, its rim sloping over 0.4 m and one station, as the verge mesh draws it
        const T = this.runType[side], bed = lerp(T[a] === SURF.GRAVEL ? 1 : 0, T[b] === SURF.GRAVEL ? 1 : 0, u);
        const w = lerp(this.runW[side][a], this.runW[side][b], u);
        if (bed > 0) y -= 0.05 * bed * clamp(Math.min(e - GRAVEL_INSET, w - GRAVEL_OUTSET - e) / 0.4, 0, 1);
        if (type === SURF.GRASS) {
          // uneven turf, flush where it meets the road, a kerb or a bed
          const kerbs = this.kerb[side];
          let gap = kerbs[a] ? e - KERB_W : e;
          if (!kerbs[a]) {
            // (past the end of a kerb run the kerb is that far away along the lap)
            if (kerbs[a === 0 ? n - 1 : a - 1]) gap = Math.min(gap, Math.max(e - KERB_W, u * this.ds));
            if (kerbs[b]) gap = Math.min(gap, Math.max(e - KERB_W, (1 - u) * this.ds));
          }
          if (T[a] === SURF.GRAVEL) gap = Math.min(gap, e < GRAVEL_INSET ? GRAVEL_INSET - e : e - this.runW[side][a] + GRAVEL_OUTSET);
          y += (0.025 * Math.sin(x * 1.7 + z * 0.6) * Math.sin(z * 1.3 - x * 0.4) - 0.01) * clamp(gap / 0.5, 0, 1);
        }
      }
    }
    // normal = up - slope * left - grade * forward (then normalised)
    const txi = lerp(this.tx[a], this.tx[b], u), tzi = lerp(this.tz[a], this.tz[b], u);
    const lxi = tzi, lzi = -txi;
    let ls = flat ? 0 : slope;
    // a kerb leans the ground as its mesh does, fading out with its height at the ends of the run
    if (e > -0.1 && e < KERB_W + 0.1 && this.kerb[side][a]) ls += (side ? -1 : 1) * kerbLean(e) * this._kerbRise(side, a, b, u);
    const nx = -ls * lxi - grade * txi, nz = -ls * lzi - grade * tzi;
    const nl = 1 / Math.sqrt(nx * nx + 1 + nz * nz);
    o.y = y; o.nx = nx * nl; o.ny = nl; o.nz = nz * nl;
    o.type = type; o.edge = e; o.side = side;
    return o;
  }

  // Its height and normal alone (y, nx, ny, nz).
  ground(x, z, hint, o) {
    const road = this.surveyRoad;
    if (!road) return this.surface(x, z, hint, o);
    if (!road.road(x, z, o)) road.land(x, z, o);
    const inv = 1 / Math.sqrt(o.dx * o.dx + 1 + o.dz * o.dz);
    o.nx = -o.dx * inv; o.ny = inv; o.nz = -o.dz * inv;
    return o;
  }

  // The distance (m) left before the barrier on a point's side of the road. o: what surface() wrote for the point.
  wallGap(x, z, { i, u, d }) {
    const wall = this.wall[d >= 0 ? 0 : 1], gap = lerp(wall[i], wall[(i + 1) % this.n], u) - Math.abs(d);
    return this.surveyRoad ? this.surveyRoad.wallDistance(x, z, gap) : gap;
  }
}

// One shared Track per circuit id (default: the original circuit, so headless tools keep working unchanged).
const shared = new Map();
function getTrack(id = DEFAULT_CIRCUIT) {
  let t = shared.get(id);
  if (!t) shared.set(id, t = new Track(circuitById(id)));
  return t;
}

// The next getTrack builds it anew: a circuit that is not raced on takes no memory.
function dropTrack(id) { shared.delete(id); }

export { dropTrack, SURF, BARRIER, KERB_W, GRAVEL_INSET, GRAVEL_OUTSET, SHELF, kerbProfile, kerbTooth, kerbStations, getTrack };
