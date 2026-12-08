// Trackside: barriers along the whole circuit and the built venue — main grandstand, pit complex, start gantry,
// bridges, corner stands, floodlight masts, marshal posts, chalets, sponsor and distance boards.
// Everything is generated into world-space static meshes (see src/render/static.js for the materials).
import { SM } from '../../render/static.js';
import { BARRIER } from '../track/track.js';
import { SIGNS } from './signs.js';
import { addKeepOut } from '../terrain/terraingen.js';
import { prepareFootprint, spansAt, trackCoords } from './footprints.js';
import { buildGrandstands, buildStand, straightStand, scaffoldKind, KINDS } from './grandstands.js';
import { UP, DOWN, hash, lin, pt, GeomBuilder } from '../geom.js';
import { TEAMS } from '../../game/teams.js';
import { illuminance } from '../../render/lights.js';

const COL = {
  one: [1, 1, 1], concrete: [0.95, 0.94, 0.92], pale: [0.72, 0.72, 0.7], white: [0.74, 0.74, 0.72], night: lin('#101a30'), coral: lin('#ff6a45'),
  dark: [0.02, 0.02, 0.024], grey: [0.2, 0.2, 0.21], steel: [0.36, 0.37, 0.39], roof: [0.05, 0.06, 0.08],
  post: [0.04, 0.042, 0.046], pier: [0.74, 0.745, 0.75], door: [0.115, 0.12, 0.13],
  tecRed: [0.5, 0.022, 0.018], tecGrey: [0.36, 0.37, 0.39],
  lamp: [1.0, 0.96, 0.9], wood: [0.9, 0.78, 0.62], stone: [0.55, 0.54, 0.52], tarmac: [0.85, 0.85, 0.87],
};

// ---- barriers ---------------------------------------------------------------------------------------------------
// Profiles in (q, h): q metres from the barrier line toward the track, h above the ground; listed up the track face,
// over the top and down the back so the outward normal is (dh, -dq).
const WALL_PTS = [[0, 0], [0, 0.1], [-0.13, 0.36], [-0.17, 1.05], [-0.42, 1.05], [-0.46, 0.36], [-0.6, 0]];
const PROFILES = {
  [BARRIER.ARMCO]: [
    { mat: SM.RAIL, col: COL.one, pts: [[-0.085, 0.27], [-0.07, 0.285], [-0.022, 0.33], [-0.022, 0.35], [-0.07, 0.4], [-0.07, 0.42], [-0.022, 0.47], [-0.022, 0.49], [-0.07, 0.535], [-0.085, 0.55]] },
    { mat: SM.RAIL, col: COL.one, pts: [[-0.085, 0.59], [-0.07, 0.605], [-0.022, 0.65], [-0.022, 0.67], [-0.07, 0.72], [-0.07, 0.74], [-0.022, 0.79], [-0.022, 0.81], [-0.07, 0.855], [-0.085, 0.87]] },
  ],
  [BARRIER.WALL]: [{ mat: SM.BARRIER, col: COL.concrete, pts: WALL_PTS }],
  [BARRIER.WALL_FENCE]: [{ mat: SM.BARRIER, col: COL.concrete, pts: WALL_PTS }, { mat: SM.FENCE, col: COL.one, pts: [[-0.3, 1.05], [-0.3, 3.3], [0.3, 3.95]], mesh: true }],
  [BARRIER.PITWALL]: [{ mat: SM.BARRIER, col: COL.concrete, pts: WALL_PTS.map((p) => [p[0], p[1] * 1.05]) }, { mat: SM.FENCE, col: COL.one, pts: [[-0.3, 1.1], [-0.3, 2.7]], mesh: true }],
  [BARRIER.TIRES]: [
    { mat: SM.BELT, col: null, pts: [[0, 0], [0, 1.02]] },
    { mat: SM.BELT, col: null, pts: [[0, 1.02], [-0.92, 1.02]] },
    { mat: SM.BELT, col: null, pts: [[-0.92, 1.02], [-0.92, 0]] },
  ],
};

function station(track, i, side) {
  const n = track.n, k = ((i % n) + n) % n, sg = side === 0 ? 1 : -1;
  const s = k * track.length / n;
  const p = track.toWorld(s, sg * track.wall[side][k]);
  return { x: p[0], y: p[1], z: p[2], tx: track.tx[k], tz: track.tz[k], lx: -sg * track.lx[k], lz: -sg * track.lz[k], s: i, type: track.barType[side][k], side };
}
// How far a point stands inside the barrier the cars meet (the nearest projection, as track.surface()), m.
function insideBarrier(track, x, z, o = {}) {
  track.locate(x, z, -1, o);
  const w = track.wall[o.d >= 0 ? 0 : 1], b = (o.i + 1) % track.n;
  return w[o.i] + (w[b] - w[o.i]) * o.u - Math.abs(o.d);
}
// Whether a barrier drawn at point (x, z), facing the track along (lx, lz), would stand in the run-off: its face or its
// back (1 m behind; posts and tyres reach 0.92) more than 0.3 m inside the barrier the cars meet.
const inRunoff = (track, x, z, lx, lz, o) => insideBarrier(track, x, z, o) > 0.3 || insideBarrier(track, x - lx, z - lz, o) > 0.3;
// Where the barrier is wider than the corner is tight, the line `wall` metres off each station folds back on itself
// (a swallowtail) and its points there stand in the run-off, inside the barrier the cars meet. Marks those stations.
function foldedStations(track, side) {
  const o = {};
  return Uint8Array.from({ length: track.n }, (_, k) => { const S = station(track, k, side); return inRunoff(track, S.x, S.z, S.lx, S.lz, o); });
}
// A segment end from A toward B that stops where the line enters the fold (A clear, B folded).
function clipToFold(track, A, B) {
  let t0 = 0, t1 = 1;
  for (let it = 0; it < 12; it++) {
    const t = (t0 + t1) / 2;
    if (inRunoff(track, A.x + (B.x - A.x) * t, A.z + (B.z - A.z) * t, A.lx, A.lz, {})) t1 = t; else t0 = t;
  }
  const m = (a, b) => a + (b - a) * t0;
  return { ...A, x: m(A.x, B.x), y: m(A.y, B.y), z: m(A.z, B.z), s: m(A.s, B.s) };
}

function buildBarriers(track, scene) {
  const n = track.n, CHUNK = 104, STEP = 2, folded = [foldedStations(track, 0), foldedStations(track, 1)], modern = modernVenue(track);
  for (let c0 = 0; c0 < n; c0 += CHUNK) {
    const solid = new GeomBuilder(), mesh = new GeomBuilder(), boards = new GeomBuilder();
    const end = Math.min(c0 + CHUNK, n);
    for (let side = 0; side < 2; side++) {
      const fold = (i) => folded[side][((i % n) + n) % n];
      // a tyre-wall board from station i to i + 6
      const board = (i) => {
        for (let j = i; j <= i + 6; j++) if (fold(j)) return false;
        const a = station(track, i, side), c = station(track, i + 6, side), o = {};
        return a.type === BARRIER.TIRES && c.type === BARRIER.TIRES && ![a, c].some((S) => inRunoff(track, S.x - S.lx * 1.6, S.z - S.lz * 1.6, S.lx, S.lz, o));
      };
      let A = station(track, c0, side);
      for (let i = Math.min(c0 + STEP, end); ; i = Math.min(i + STEP, end)) {
        const B = station(track, i, side);
        const type = A.type, mid = i - A.s > 1 && fold(A.s + 1), fa = fold(A.s) || mid, fb = fold(i) || mid;
        // the drawn segment, cut where it enters a fold
        const P = fa ? (fb ? null : clipToFold(track, B, A)) : A, Q = fb ? (fa ? null : clipToFold(track, A, B)) : B;
        if (P) for (const pr of PROFILES[type]) {
          const mb = (pr.mesh ? mesh : solid).mb, m = pr.mat / 255;
          let col = pr.col;
          // energy-absorbing blocks: at the venues of the 2030s the red and grey of the homologated polyethylene
          // barriers (Tecpro: red absorbing blocks backed by grey reinforced ones), in runs of four modules
          if (!col) col = modern ? (Math.floor(A.s / 6) % 2 ? COL.tecGrey : COL.tecRed) : Math.floor(A.s / 6) % 2 ? COL.night : COL.white;
          let v = 0;
          for (let j = 0; j + 1 < pr.pts.length; j++) {
            const [q0, h0] = pr.pts[j], [q1, h1] = pr.pts[j + 1];
            const len = Math.hypot(q1 - q0, h1 - h0), nq = (h1 - h0) / len, nh = -(q1 - q0) / len;
            const e = (S, q, h, vv) => mb.vertex(S.x + S.lx * q, S.y + h, S.z + S.lz * q, S.lx * nq, nh, S.lz * nq, S.s, vv, col[0], col[1], col[2], m);
            const i0 = e(P, q0, h0, v), i1 = e(Q, q0, h0, v), i2 = e(Q, q1, h1, v + len), i3 = e(P, q1, h1, v + len);
            mb.tri(i0, i1, i2); mb.tri(i0, i2, i3);
            v += len;
          }
        }
        // posts
        if (A.s % 4 === 0 && !fa) {
          if (type === BARRIER.ARMCO) {
            // an I-section post behind the rails with a spacer block at each rail
            solid.box(A, -0.05, 0.05, -0.2, -0.19, -0.3, 0.92, SM.GALV, COL.pale, 'bt');
            solid.box(A, -0.05, 0.05, -0.11, -0.1, -0.3, 0.92, SM.GALV, COL.pale, 'bt');
            solid.box(A, -0.006, 0.006, -0.19, -0.11, -0.3, 0.92, SM.GALV, COL.pale, 'bt');
            for (const h of [0.41, 0.73]) solid.box(A, -0.04, 0.04, -0.1, -0.07, h - 0.1, h + 0.1, SM.GALV, COL.pale, 'n');
          } else if (type === BARRIER.WALL_FENCE || type === BARRIER.PITWALL) {
            // slim graphite post bolted to the back of the wall on a foot plate, cranked toward the track at its head
            const top = type === BARRIER.PITWALL ? 2.72 : 3.32, base = type === BARRIER.PITWALL ? 1.1 : 1.05;
            solid.box(A, -0.035, 0.035, -0.39, -0.3, base - 0.5, top, SM.PAINT, COL.post, 'b');
            solid.box(A, -0.11, 0.11, -0.43, -0.3, base - 0.5, base - 0.48, SM.PAINT, COL.post, '');
            if (type === BARRIER.WALL_FENCE) for (const [a, n] of [[-0.035, [-A.tx, 0, -A.tz]], [0.035, [A.tx, 0, A.tz]]]) {
              solid.quad(pt(A, a, -0.39, 3.3), pt(A, a, -0.3, 3.36), pt(A, a, 0.32, 4.0), pt(A, a, 0.3, 3.9), SM.PAINT, COL.post, n);
            }
            if (type === BARRIER.WALL_FENCE) solid.quad(pt(A, -0.035, -0.3, 3.36), pt(A, 0.035, -0.3, 3.36), pt(A, 0.035, 0.32, 4.0), pt(A, -0.035, 0.32, 4.0), SM.PAINT, COL.post, UP);
          }
        }
        // sponsor boards behind the tyre walls, three of a kind in a row
        if (A.s % 6 === 0 && i + 4 <= n && board(A.s)) {
          const C = station(track, A.s + 6, side);
          const rect = SIGNS.brand(Math.floor(A.s / 18) + side * 5);
          const p0 = side === 0 ? A : C, p1 = side === 0 ? C : A, d0 = side === 0 ? 0.03 : -0.03;        // u runs along the viewer's right; inset both ends toward center
          boards.quad(pt(p0, d0, -1.3, 2.37), pt(p1, -d0, -1.3, 2.37), pt(p1, -d0, -1.3, 1.18), pt(p0, d0, -1.3, 1.18), SM.LED, COL.one, [A.lx, 0, A.lz], rect);
          boards.quad(pt(p0, 0, -1.34, 2.4), pt(p1, 0, -1.34, 2.4), pt(p1, 0, -1.34, 1.15), pt(p0, 0, -1.34, 1.15), SM.PAINT, COL.grey, [-A.lx, 0, -A.lz]);
          // aluminium frame top and bottom, a post at each end with a stay to the ground behind
          for (const h of [1.15, 2.37]) {
            boards.quad(pt(A, 0, -1.28, h), pt(C, 0, -1.28, h), pt(C, 0, -1.28, h + 0.03), pt(A, 0, -1.28, h + 0.03), SM.GALV, COL.pale, [A.lx, 0, A.lz]);
            boards.quad(pt(A, 0, -1.28, h + (h > 2 ? 0.03 : 0)), pt(C, 0, -1.28, h + (h > 2 ? 0.03 : 0)), pt(C, 0, -1.34, h + (h > 2 ? 0.03 : 0)), pt(A, 0, -1.34, h + (h > 2 ? 0.03 : 0)), SM.GALV, COL.pale, h > 2 ? UP : DOWN);
          }
          const addPost = (S) => {
            boards.box(S, -0.04, 0.04, -1.42, -1.27, -0.4, 2.42, SM.GALV, COL.pale);
            boards.quad(pt(S, -0.03, -1.42, 2.1), pt(S, 0.03, -1.42, 2.1), pt(S, 0.03, -2.6, -0.3), pt(S, -0.03, -2.6, -0.3), SM.GALV, COL.pale, [-S.lx, 0.5, -S.lz]);
          };
          addPost(A);
          if (A.s + 12 > n || !board(A.s + 6)) addPost(C);
        }
        A = B;
        if (i === end) break;
      }
    }
    scene.add(solid.mb, true, 'barrier');
    scene.add(mesh.mb, false, 'fence');
    scene.add(boards.mb, true, 'boards');
  }
}

// Frame at track position s (metres); mirror = true makes +l point to the right of the direction of travel.
function frameAt(track, s, mirror = false) {
  const f = track.frame(track.wrapS(s), {});
  return { x: f.x, y: f.y, z: f.z, tx: f.tx, tz: f.tz, lx: mirror ? -f.lx : f.lx, lz: mirror ? -f.lz : f.lz, hw: f.hw };
}
// Frame moved sideways / along so structures can be laid out from their own origin.
const shift = (F, a, l, h = 0) => ({ ...F, x: F.x + F.tx * a + F.lx * l, y: F.y + h, z: F.z + F.tz * a + F.lz * l });
// On the inside of a tight corner a point offset along its own station's normal can project onto a neighbouring
// station whose barrier is further out, and so stand in the run-off. Pushes F along +l until every footprint sample
// [a, l, clear] is at least `clear` metres behind the barrier the cars meet. Returns the frame, the outward shift and
// whether it got clear.
function clearBarrier(track, F, pts) {
  const o = {};
  let shifted = 0;
  for (let pass = 0; pass < 8; pass++) {
    let intrusion = -Infinity;
    for (const [a, l, clear] of pts) intrusion = Math.max(intrusion, insideBarrier(track, F.x + a * F.tx + l * F.lx, F.z + a * F.tz + l * F.lz, o) + clear);
    if (intrusion < 0.005) return { F, shift: shifted, ok: true };
    F = shift(F, 0, intrusion + 0.05, 0);
    shifted += intrusion + 0.05;
  }
  return { F, shift: shifted, ok: false };
}
// Frame at track position s shifted `gap` metres behind the barrier on `side` (0 left, 1 right), seated on local ground.
// Each footprint sample [a, l] (default: a mast's base) stays at least 0.3 m behind the barrier. Where that takes more
// than `gap` of extra shift (the inside of a tight corner), the positions `along` the track are tried in turn.
// Returns { F, reach (distance from the centreline) }, or null if none clears.
const MAST_FOOT = [[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]], ALONG = [0, 10, -10, 20, -20, 30, -30];
function wallFrame(track, s, side, gap, foot = MAST_FOOT, along = ALONG) {
  const pts = foot.map(([a, l]) => [a, l, 0.3]);
  for (const ds of along) {
    const wall = track.wall[side][track.nearestIndex(s + ds)];
    const c = clearBarrier(track, shift(frameAt(track, s + ds, side === 1), 0, wall + gap, 0), pts);
    if (!c.ok || c.shift > gap) continue;
    const reach = wall + gap + c.shift;
    c.F.y = track.toWorld(s + ds, (side === 0 ? 1 : -1) * reach)[1];
    return { F: c.F, reach };
  }
  return null;
}

// With venue.followGrade the start/finish frame takes the straight's grade between a0 and a1 (see pt()).
function graded(track, F, a0, a1, follow) {
  if (!follow) return F;
  const ya = track.frame(track.wrapS(a0), {}).y, yb = track.frame(track.wrapS(a1), {}).y, gy = (yb - ya) / (a1 - a0);
  return { ...F, y: ya - gy * a0, gy };
}

// The first circuit's main grandstand: one covered tier on a podium (see KINDS.tribune in grandstands.js) behind
// an apron, on the same ground as before.
function mainGrandstand(track, scene, lights, V) {
  const { a0, a1 } = V.grandstand;
  const F = graded(track, frameAt(track, 0), a0 - 30, a1 + 30, V.followGrade), solid = new GeomBuilder();
  solid.quad(pt(F, a0 - 30, 11.5, 0.03), pt(F, a1 + 30, 11.5, 0.03), pt(F, a1 + 30, 16.2, 0.03), pt(F, a0 - 30, 16.2, 0.03), SM.ASPHALT, COL.tarmac, UP);
  scene.add(solid.mb, true, 'tribune');
  buildStand(scene, lights, straightStand(F, a0, a1, 16, KINDS.tribune, 'Tribune principale'), 5);
}

function pitComplex(track, scene, lights, V) {
  const { a0, a1, lane: [p0, p1] } = V.pits;
  const F = graded(track, frameAt(track, 0, true), p0, p1, V.followGrade), B = new GeomBuilder(), toTrack = [-F.lx, 0, -F.lz];
  // pit lane and its lines (surveyed circuits paint the lane on the ground, following the real wall and crossfall)
  if (!track.surveyRoad) {
    B.quad(pt(F, p0, 9.8, 0.03), pt(F, p1, 9.8, 0.03), pt(F, p1, 27, 0.03), pt(F, p0, 27, 0.03), SM.ASPHALT, COL.tarmac, UP);
    for (const l of [13.4, 20.2]) B.quad(pt(F, p0 + 16, l, 0.045), pt(F, p1 - 16, l, 0.045), pt(F, p1 - 16, l + 0.13, 0.045), pt(F, p0 + 16, l + 0.13, 0.045), SM.PAINT, COL.white, UP);
    B.quad(pt(F, p0, 45, 0.03), pt(F, p1, 45, 0.03), pt(F, p1, 82, 0.03), pt(F, p0, 82, 0.03), SM.ASPHALT, [0.7, 0.7, 0.72], UP);
  }
  // garages: concrete piers, a team board over each door; most doors rolled up on a lit bay with the team's
  // cabinets and tyres along its walls, the rest shut. A timing stand on the pit wall for every second bay.
  const bays = Math.max(1, Math.round((a1 - a0) / 7.5)), bw = (a1 - a0) / bays;
  for (let k = 0; k < bays; k++) {
    const a = a0 + k * bw, tc = lin(TEAMS[(k >> 1) % TEAMS.length].primary).map((v) => v * 0.7 + 0.02);    // paint, not light: a little duller than the livery
    B.box(F, a - 0.45, a + 0.45, 27, 28, 0, 4.4, SM.CLAD, COL.pier);
    B.occ = 0.3;                                               // inside a bay: sky through the door only (a floor for the tiers without traced sky occlusion)
    B.box(F, a - 0.08, a + 0.08, 28, 34, 0, 4.4, SM.PAINT, [0.3, 0.3, 0.3], 'bn');
    B.occ = 0;
    B.quad(pt(F, a + 1.4, 26.35, 4.66), pt(F, a + bw - 1.4, 26.35, 4.66), pt(F, a + bw - 1.4, 26.35, 5.1), pt(F, a + 1.4, 26.35, 5.1), SM.PAINT, tc, toTrack);
    if (hash(k) < 0.22) B.quad(pt(F, a + 0.45, 27.6, 0), pt(F, a + bw - 0.45, 27.6, 0), pt(F, a + bw - 0.45, 27.6, 4.4), pt(F, a + 0.45, 27.6, 4.4), SM.SHUTTER, COL.door, toTrack);
    else {
      B.occ = 0.3;
      B.quad(pt(F, a + 0.45, 27.6, 3.85), pt(F, a + bw - 0.45, 27.6, 3.85), pt(F, a + bw - 0.45, 27.6, 4.4), pt(F, a + 0.45, 27.6, 4.4), SM.SHUTTER, COL.door, toTrack);
      B.quad(pt(F, a, 34, 0), pt(F, a + bw, 34, 0), pt(F, a + bw, 34, 4.4), pt(F, a, 34, 4.4), SM.CLAD, [0.4, 0.4, 0.4], toTrack);
      B.quad(pt(F, a + 0.6, 33.9, 3.0), pt(F, a + bw - 0.6, 33.9, 3.0), pt(F, a + bw - 0.6, 33.9, 3.9), pt(F, a + 0.6, 33.9, 3.9), SM.PAINT, tc, toTrack);
      for (const l of [29.6, 32.2]) B.quad(pt(F, a + 1.2, l, 4.37), pt(F, a + bw - 1.2, l, 4.37), pt(F, a + bw - 1.2, l + 0.25, 4.37), pt(F, a + 1.2, l + 0.25, 4.37), SM.LAMP, COL.lamp, DOWN, [3200, 1, 3200, 1]);
      B.box(F, a + 4.7, a + 6.6, 33.0, 33.85, 0, 1.9, SM.PAINT, [0.1, 0.1, 0.11], 'b');
      B.box(F, a + 1.0, a + 3.2, 33.1, 33.85, 0, 1.05, SM.PAINT, [0.13, 0.13, 0.14], 'b');
      B.box(F, a + 0.3, a + 1.0, 29.2, 31.9, 0, 1.25, SM.RUBBER, COL.dark, 'b');
      B.box(F, a + 6.6, a + 7.2, 28.6, 30.4, 0, 1.5, SM.PAINT, [0.07, 0.07, 0.075], 'b');
      B.box(F, a + 0.6, a + bw - 0.6, 28.9, 29.02, 3.3, 3.42, SM.PAINT, tc, '');
      B.occ = 0;
      // the light of the bay's strips, on its floor, walls and cabinets and spilling out of the door; a working garage
      // keeps them on all day, so they are not dimmed with the floodlights (lights.js always)
      lights.push({ pos: pt(F, a + bw * 0.5, 30.8, 4.15), at: pt(F, a + bw * 0.5, 30.2, 0), color: [1.0, 0.96, 0.9], cd: 12000, range: 12, outer: 84, inner: 40, radius: 1.2, always: true });
    }
    // (not on surveyed circuits: their pit wall is the surveyed barrier, not the lane edge laid out here)
    if (k % 2 === 0 && k + 1 < bays && !track.surveyRoad) {
      const c = a + bw;
      B.box(F, c - 1.7, c + 1.7, 10.25, 12.0, 2.45, 2.58, SM.PAINT, [0.1, 0.1, 0.11], '');
      for (const da of [-1.6, 1.6]) for (const l of [10.35, 11.9]) B.box(F, c + da - 0.035, c + da + 0.035, l - 0.035, l + 0.035, 0, 2.45, SM.GALV, COL.pale, 'bt');
      B.box(F, c - 1.55, c + 1.55, 10.4, 11.0, 0, 1.05, SM.PAINT, [0.09, 0.09, 0.1], 'b');
      B.box(F, c - 1.56, c + 1.56, 10.39, 11.01, 0.78, 0.98, SM.PAINT, tc, 'bt');
      for (const da of [-0.95, 0, 0.95]) B.quad(pt(F, c + da - 0.27, 11.02, 1.2), pt(F, c + da + 0.27, 11.02, 1.2), pt(F, c + da + 0.27, 10.96, 1.54), pt(F, c + da - 0.27, 10.96, 1.54), SM.LAMP, [0.1, 0.16, 0.3], [F.lx, 0, F.lz], [90, 1, 90, 1]);
    }
  }
  B.box(F, a1 - 0.45, a1 + 0.45, 27, 28, 0, 4.4, SM.CLAD, COL.pier);
  B.occ = 0.35;
  B.quad(pt(F, a0, 28, 4.4), pt(F, a1, 28, 4.4), pt(F, a1, 34, 4.4), pt(F, a0, 34, 4.4), SM.PAINT, COL.grey, DOWN);
  B.occ = 0.25;
  B.quad(pt(F, a0, 27.2, 0.035), pt(F, a1, 27.2, 0.035), pt(F, a1, 34, 0.035), pt(F, a0, 34, 0.035), SM.CONCRETE, COL.pale, UP);
  B.occ = 0;
  // lintel band, upper storey, balcony, roof with overhang
  B.box(F, a0 - 0.5, a1 + 0.5, 26.4, 28, 4.4, 5.0, SM.PAINT, COL.night, 'ft');
  B.quad(pt(F, a0 - 0.5, 26.36, 4.42), pt(F, a1 + 0.5, 26.36, 4.42), pt(F, a1 + 0.5, 26.36, 4.6), pt(F, a0 - 0.5, 26.36, 4.6), SM.PAINT, COL.coral, toTrack);
  B.box(F, a0, a1, 34, 45, 0, 9.4, SM.CLAD, COL.pale, 'bn');
  B.quad(pt(F, a0, 28.2, 5.2), pt(F, a1, 28.2, 5.2), pt(F, a1, 28.2, 9.4), pt(F, a0, 28.2, 9.4), SM.CURTAIN, [0.1, 0.42, 0], toTrack);
  for (const a of [a0, a1]) B.quad(pt(F, a, 28.2, 5.2), pt(F, a, 34, 5.2), pt(F, a, 34, 9.4), pt(F, a, 28.2, 9.4), SM.CLAD, COL.pale, [a === a0 ? -F.tx : F.tx, 0, a === a0 ? -F.tz : F.tz]);
  B.box(F, a0, a1, 25.2, 28.2, 5.0, 5.2, SM.CONCRETE, COL.concrete, '');
  B.box(F, a0, a1, 25.2, 25.26, 6.2, 6.27, SM.PAINT, COL.steel, '');
  for (let a = a0; a <= a1; a += 2.5) B.box(F, a - 0.02, a + 0.02, 25.2, 25.25, 5.2, 6.2, SM.PAINT, COL.steel, 'bt');
  B.box(F, a0 - 2, a1 + 2, 23.2, 46, 9.4, 9.95, SM.ROOF, COL.roof, 'bn');
  B.quad(pt(F, a0 - 2, 23.2, 9.4), pt(F, a1 + 2, 23.2, 9.4), pt(F, a1 + 2, 46, 9.4), pt(F, a0 - 2, 46, 9.4), SM.DECK, COL.pale, DOWN);
  B.quad(pt(F, a0 - 2, 23.2, 9.4), pt(F, a1 + 2, 23.2, 9.4), pt(F, a1 + 2, 23.2, 9.95), pt(F, a0 - 2, 23.2, 9.95), SM.PAINT, COL.night, toTrack);
  for (let a = a0 + 2; a < a1; a += 7.5) B.quad(pt(F, a, 24.2, 9.37), pt(F, a + 3.5, 24.2, 9.37), pt(F, a + 3.5, 24.7, 9.37), pt(F, a, 24.7, 9.37), SM.LAMP, COL.lamp, DOWN, [52000, 0, 52000, 0]);
  for (let a = a0 + 8; a < a1; a += 22.5) lights.push({ pos: pt(F, a, 24.4, 9.2), at: pt(F, a, 16, 0), color: [1.0, 0.95, 0.88], cd: 70000, range: 36, outer: 68 });
  // race control tower
  B.box(F, a1 + 0.5, a1 + 19, 27, 45, 0, 19.5, SM.CLAD, COL.pale);
  B.quad(pt(F, a1 + 0.5, 26.95, 13.6), pt(F, a1 + 19, 26.95, 13.6), pt(F, a1 + 19, 26.95, 18.4), pt(F, a1 + 0.5, 26.95, 18.4), SM.GLASS, [0.3, 0.1, 0], toTrack);
  B.quad(pt(F, a1 + 19.05, 27, 13.6), pt(F, a1 + 19.05, 45, 13.6), pt(F, a1 + 19.05, 45, 18.4), pt(F, a1 + 19.05, 27, 18.4), SM.GLASS, [0.5, 0.3, 0], [F.tx, 0, F.tz]);
  B.box(F, a1 - 0.3, a1 + 19.8, 26.2, 45.8, 19.5, 20.1, SM.ROOF, COL.night, 'b');
  B.sign(pt(F, a1 + 9.75, 26.9, 11.6), [-F.tx, 0, -F.tz], 16.8, 1.05, SIGNS.circuit);
  // paddock: team transporters
  for (let k = 0, nk = Math.min(20, Math.floor((a1 - a0 - 6) / 17.4)); k < nk; k++) {
    const a = a0 + 6 + k * 17.4, tm = TEAMS[(k >> 1) % TEAMS.length];
    B.box(F, a, a + 2.55, 50, 63.6, 1.05, 4.0, SM.PAINT, lin(tm.primary), '');
    B.box(F, a + 0.1, a + 2.45, 63.9, 66.2, 0.9, 3.5, SM.PAINT, lin(tm.accent), '');
    B.box(F, a + 0.2, a + 2.35, 51, 66, 0.25, 1.05, SM.PAINT, COL.dark, '');
  }
  if (V.pitWing) pitWing(B, F, a0, a1, lights);
  // Night-race floodlighting of the straight (a 2030s LED system lit for television: about a thousand lux on the
  // track, even from the back of the grid to the line): floods along the roof edge of the pit building, every
  // 15 m, aimed across the track at its far and near halves in turn so their beams overlap into an even field.
  {
    const fl = V.pitWing ? 20.7 : 23.7, fh = V.pitWing ? 14.0 : 9.0;
    for (let a = a0 + 4, k = 0; a <= a1 - 4; a += 15, k++) {
      B.box(F, a - 0.55, a + 0.55, fl - 0.15, fl + 0.45, fh, fh + 0.55, SM.PAINT, COL.dark, '');
      B.quad(pt(F, a - 0.5, fl - 0.17, fh + 0.05), pt(F, a + 0.5, fl - 0.17, fh + 0.05), pt(F, a + 0.5, fl - 0.02, fh + 0.5), pt(F, a - 0.5, fl - 0.02, fh + 0.5), SM.LAMP, COL.lamp, toTrack, [90000, 0, 90000, 0]);
      lights.push({ pos: pt(F, a, fl - 0.4, fh + 0.2), at: pt(F, a, k % 2 ? 1.5 : -4.5, 0), color: [1.0, 0.97, 0.93], cd: 700000, range: 80, outer: 46, inner: 18, radius: 0.5 });
    }
  }
  scene.add(B.mb, true, 'pits');
}

// Optional (venue.pitWing): a glazed storey over the pit building under a floating wing roof in the language of the
// grandstand opposite (see grandstands.js): thin at its leading edge over the pit lane, a light line along it,
// a pale soffit with translucent strips, carried on slim columns behind the building.
function pitWing(B, F, a0, a1, lights) {
  const toTrack = [-F.lx, 0, -F.lz], away = [F.lx, 0, F.lz], A = a0 - 4, Z = a1 + 0.4;
  const soffit = [0.52, 0.56, 0.8], roofTop = [0.6, 0.61, 0.62];
  B.quad(pt(F, a0, 28.2, 9.95), pt(F, a1, 28.2, 9.95), pt(F, a1, 28.2, 12.9), pt(F, a0, 28.2, 12.9), SM.CURTAIN, [0.4, 0.295, 0], toTrack, [0, 0, a1 - a0, 2.95]);
  B.quad(pt(F, a0, 46, 9.95), pt(F, a1, 46, 9.95), pt(F, a1, 46, 12.9), pt(F, a0, 46, 12.9), SM.CURTAIN, [0.7, 0.295, 0], away, [0, 0, a1 - a0, 2.95]);
  for (const a of [a0, a1]) B.quad(pt(F, a, 28.2, 9.95), pt(F, a, 46, 9.95), pt(F, a, 46, 12.9), pt(F, a, 28.2, 12.9), SM.PAINT, COL.pale, [a === a0 ? -F.tx : F.tx, 0, a === a0 ? -F.tz : F.tz]);
  // wing: profile from the back (t = 0, l = 49) to the leading edge (t = 1, l = 20)
  const prof = [];
  for (let j = 0; j <= 4; j++) { const t = j / 4, bot = 13.4 + 0.9 * t + 0.3 * t * t; prof.push({ l: 49 - 29 * t, bot, top: bot + 1.1 - 0.85 * Math.pow(t, 0.8) }); }
  const n = Math.max(1, Math.round((Z - A) / 7.5));
  for (let i = 0; i < n; i++) {
    const u0 = A + (Z - A) * i / n, u1 = A + (Z - A) * (i + 1) / n;
    for (let j = 0; j < 4; j++) {
      const p = prof[j], q = prof[j + 1];
      B.quad(pt(F, u0, p.l, p.top), pt(F, u1, p.l, p.top), pt(F, u1, q.l, q.top), pt(F, u0, q.l, q.top), SM.ROOF, roofTop, UP);
      B.quad(pt(F, u0, p.l, p.bot), pt(F, u1, p.l, p.bot), pt(F, u1, q.l, q.bot), pt(F, u0, q.l, q.bot), SM.SOFFIT, soffit, DOWN, [i * 7.7, p.l, (i + 1) * 7.7, q.l]);
    }
    const e = prof[4], b = prof[0];
    B.quad(pt(F, u0, e.l, e.bot - 0.3), pt(F, u1, e.l, e.bot - 0.3), pt(F, u1, e.l, e.top), pt(F, u0, e.l, e.top), SM.PAINT, COL.white, toTrack);
    B.quad(pt(F, u0, e.l + 0.05, e.bot - 0.31), pt(F, u1, e.l + 0.05, e.bot - 0.31), pt(F, u1, e.l + 0.5, e.bot - 0.26), pt(F, u0, e.l + 0.5, e.bot - 0.26), SM.LAMP, COL.lamp, DOWN, [2600, 0, 2600, 0]);
    B.quad(pt(F, u0, b.l, b.bot), pt(F, u1, b.l, b.bot), pt(F, u1, b.l, b.top), pt(F, u0, b.l, b.top), SM.PAINT, COL.night, away);
    if (i % 2 === 0) {
      // slim column behind the building, a rafter under the soffit, a downlight onto the pit lane
      const a = u0 + 0.3;
      B.box(F, a - 0.3, a + 0.3, 47.4, 48.0, 0, b.bot, SM.PAINT, COL.white);
      for (let j = 0; j < 4; j++) { const p = prof[j], q = prof[j + 1]; B.quad(pt(F, a, p.l, p.bot), pt(F, a, q.l, q.bot), pt(F, a, q.l, q.bot - 0.25 - 0.9 * (1 - (j + 1) / 4)), pt(F, a, p.l, p.bot - 0.25 - 0.9 * (1 - j / 4)), SM.PAINT, COL.white, [F.tx, 0, F.tz]); }
      if (i % 4 === 0) lights.push({ pos: pt(F, a + 3.7, 22, e.bot - 0.6), at: pt(F, a + 3.7, 18, 0), color: [1.0, 0.95, 0.88], cd: 30000, range: 30, outer: 65 });
    }
  }
  for (const [u, s] of [[A, -1], [Z, 1]]) for (let j = 0; j < 4; j++) { const p = prof[j], q = prof[j + 1]; B.quad(pt(F, u, p.l, p.bot), pt(F, u, q.l, q.bot), pt(F, u, q.l, q.top), pt(F, u, p.l, p.top), SM.PAINT, COL.white, [F.tx * s, 0, F.tz * s]); }
}

function startGantry(track, scene) {
  if (track.def.startGrid?.gantry == null) return [];
  const gs = track.def.startGrid.gantry, F = frameAt(track, gs), B = new GeomBuilder(), H0 = 7.45, H1 = 9.0, c = COL.night;
  const gk = track.nearestIndex(gs);
  const lL = Math.max(12.4, track.wall[0][gk] + 1.1), lR = -Math.max(10.9, track.wall[1][gk] + 1.1);
  const L0 = lR - 0.5, L1 = lL + 0.5;
  for (const l of [lL, lR]) {
    B.box(F, -0.8, 0.8, l - 0.6, l + 0.6, -0.5, 0.45, SM.CONCRETE, COL.concrete);
    for (const a of [-0.45, 0.45]) B.box(F, a - 0.13, a + 0.13, l - 0.13, l + 0.13, 0.45, H1, SM.PAINT, c);
    for (let h = 0.8, i = 0; h < H0 - 1.4; h += 1.5, i++) B.beam(pt(F, i % 2 ? 0.45 : -0.45, l, h), pt(F, i % 2 ? -0.45 : 0.45, l, h + 1.5), 0.07, 0.07, 0.07, SM.PAINT, c);
  }
  // the beam: four chords, verticals and diagonals on both faces, ties across
  for (const a of [-0.45, 0.45]) {
    for (const h of [H0, H1]) B.beam(pt(F, a, L0, h), pt(F, a, L1, h), 0.16, 0.16, 0.16, SM.PAINT, c);
    for (let l = L0, i = 0; l < L1 - 0.1; l += 1.62, i++) {
      const l2 = Math.min(L1, l + 1.62);
      B.beam(pt(F, a, l, H0), pt(F, a, l, H1), 0.08, 0.08, 0.08, SM.PAINT, c);
      B.beam(pt(F, a, l, i % 2 ? H1 : H0), pt(F, a, l2, i % 2 ? H0 : H1), 0.07, 0.07, 0.07, SM.PAINT, c);
    }
  }
  for (let l = L0; l < L1; l += 3.24) for (const h of [H0, H1]) B.beam(pt(F, -0.45, l, h), pt(F, 0.45, l, h), 0.07, 0.07, 0.07, SM.PAINT, c);
  // sign boxes on both faces
  B.box(F, -0.62, -0.5, -8.4, 9.4, 7.6, 8.9, SM.PAINT, COL.dark, '');
  B.box(F, 0.5, 0.62, -8.4, 9.4, 7.6, 8.9, SM.PAINT, COL.dark, '');
  // (at the venues of the 2030s the gantry's faces are LED displays, and a light line runs under the beam)
  const gantryMat = modernVenue(track) ? SM.LED : SM.SIGN;
  B.sign(pt(F, -0.63, 0.5, 8.25), [-F.lx, 0, -F.lz], 17.6, 1.1, SIGNS.circuit, COL.one, gantryMat);
  B.sign(pt(F, 0.63, 0.5, 8.25), [F.lx, 0, F.lz], 17.6, 1.1, SIGNS.wordmark, COL.one, gantryMat);
  if (modernVenue(track)) B.quad(pt(F, -0.12, L0 + 0.6, H0 - 0.1), pt(F, 0.12, L0 + 0.6, H0 - 0.1), pt(F, 0.12, L1 - 0.6, H0 - 0.1), pt(F, -0.12, L1 - 0.6, H0 - 0.1), SM.LAMP, [0.75, 0.9, 1.0], DOWN, [4200, 0, 4200, 0]);
  // five-lamp start panel hanging below the beam, facing the grid
  for (const l of [-2.0, 2.0]) B.box(F, -0.71, -0.65, l - 0.04, l + 0.04, 7.2, 7.5, SM.PAINT, c, '');
  B.box(F, -0.78, -0.6, -2.3, 2.3, 6.2, 7.3, SM.PAINT, COL.dark, '');
  const lamps = [];
  for (let k = 0; k < 5; k++) {
    const l = 1.8 - k * 0.9, C = new GeomBuilder(), normal = [-F.tx, 0, -F.tz];
    B.box(F, -0.80, -0.78, l - 0.31, l + 0.31, 6.45, 7.05, SM.PAINT, [0.14, 0.018, 0.012], '');
    C.quad(pt(F, -0.81, l - 0.3, 6.45), pt(F, -0.81, l + 0.3, 6.45), pt(F, -0.81, l + 0.3, 7.05), pt(F, -0.81, l - 0.3, 7.05), SM.LAMP, [1.0, 0.025, 0.012], normal, [9000, 1, 9000, 1]);
    lamps.push(C.mb);
  }
  scene.add(B.mb, true, 'gantry');
  return lamps;
}

function bridge(track, scene, s, rect) {
  const F = frameAt(track, s), B = new GeomBuilder(), FM = new GeomBuilder();
  const k = track.nearestIndex(s);
  const wl = track.wall[0][k] + 1.6, wr = track.wall[1][k] + 1.6;
  for (const l of [wl + 1.2, -(wr + 1.2)]) { B.box(F, -2.2, 2.2, l - 1.2, l + 1.2, -4, 7.7, SM.CONCRETE, COL.concrete); addKeepOut(F.x + F.lx * l, F.z + F.lz * l, 9); }
  B.box(F, -1.9, 1.9, -(wr + 1.4), wl + 1.4, 6.3, 7.5, SM.CLAD, COL.night, '');
  for (const a of [-1.9, 1.9]) B.beam(pt(F, a, -(wr + 1.4), 8.62), pt(F, a, wl + 1.4, 8.62), 0.07, 0.07, 0.07, SM.GALV, COL.pale);
  for (let l = -(wr + 1.4); l <= wl + 1.4; l += 2.5) for (const a of [-1.9, 1.9]) B.beam(pt(F, a, l, 7.5), pt(F, a, l, 8.62), 0.06, 0.06, 0.06, SM.GALV, COL.pale);
  FM.box(F, -1.95, -1.85, -(wr + 1.4), wl + 1.4, 7.5, 8.6, SM.FENCE, COL.one, 'bt');
  FM.box(F, 1.85, 1.95, -(wr + 1.4), wl + 1.4, 7.5, 8.6, SM.FENCE, COL.one, 'bt');
  const span = Math.min(17.6, wl + wr - 2);
  B.sign(pt(F, -1.93, (wl - wr) / 2, 6.9), [-F.lx, 0, -F.lz], span, span / 16, rect);
  B.sign(pt(F, 1.93, (wl - wr) / 2, 6.9), [F.lx, 0, F.lz], span, span / 16, rect);
  scene.add(B.mb, true, 'bridge');
  scene.add(FM.mb, false, 'bridge-fence');
}

// Open stand on scaffolding beyond the barrier: `gap` metres behind the barrier line.
function cornerStand(track, scene, s, side, gap, length, rows) {
  const wall = track.wall[side][track.nearestIndex(s)];
  let F = shift(frameAt(track, s, side === 1), 0, wall + gap, 0);
  F.y = track.toWorld(s, (side === 0 ? 1 : -1) * (wall + gap))[1];
  if (track.surveyRoad) {
    // A long, straight stand can clear the wall at its centre and cross the runoff at its ends.
    const pts = [], count = Math.ceil(length / 2);
    for (let i = 0; i <= count; i++) for (const l of [0, rows * 0.82 + 0.5]) pts.push([length * (i / count - 0.5), l, gap]);
    F = clearBarrier(track, F, pts).F;
    const contact = {};
    const ground = a => {
      track.surveyRoad.land(F.x+a*F.tx,F.z+a*F.tz,contact);
      return contact.y;
    };
    const from=ground(-length/2), to=ground(length/2);
    F.y=(from+to)/2; F.gy=(to-from)/length;
  }
  const depth = rows * 0.82;
  buildStand(scene, [], straightStand(F, -length / 2, length / 2, 0, scaffoldKind(rows), 'stand', side === 0 ? 1 : -1), (((s | 0) % 97) + 97) % 97);
  if (modernVenue(track) && rows >= 10) standCanopy(scene, F, length, rows);
  addKeepOut(F.x + F.lx * depth * 0.5, F.z + F.lz * depth * 0.5, length * 0.5 + 8);
}

// The venues of the 2030s: permanent circuits rebuilt for the decade (cantilevered canopies over the stands, LED
// fascia ribbons, marshal posts with light panels). The Nordschleife keeps its posts in the forest as they were.
function modernVenue(track) { return !/nurburgring|nordschleife/.test(track.def.id || ''); }

// A cantilevered canopy over a corner stand: a thin wing of white composite rising toward the track from a row of
// raked steel columns behind the top row, its leading edge a continuous LED ribbon (the circuit's wordmark), the
// soffit lit along its length. F: the stand's frame (l runs from its front row away from the track).
function standCanopy(scene, F, length, rows) {
  const B = new GeomBuilder(), depth = rows * 0.82, top = 1.6 + rows * 0.4;
  const lf = -1.6, lb = depth + 1.3, hf = top + 4.9, hb = top + 3.1, th = 0.3, a0 = -length / 2 - 0.8, a1 = length / 2 + 0.8;
  const hAt = (l) => hb + (hf - hb) * (lb - l) / (lb - lf);
  const toTrack = [-F.lx, 0, -F.lz], away = [F.lx, 0, F.lz];
  const n = Math.max(1, Math.round((a1 - a0) / 6));
  for (let i = 0; i < n; i++) {
    const u0 = a0 + (a1 - a0) * i / n, u1 = a0 + (a1 - a0) * (i + 1) / n;
    B.quad(pt(F, u0, lf, hf + th), pt(F, u1, lf, hf + th), pt(F, u1, lb, hb + th), pt(F, u0, lb, hb + th), SM.ROOF, [0.78, 0.79, 0.8], UP);
    B.quad(pt(F, u0, lf, hf), pt(F, u1, lf, hf), pt(F, u1, lb, hb), pt(F, u0, lb, hb), SM.PAINT, COL.white, DOWN);
    B.quad(pt(F, u0, lb, hb), pt(F, u1, lb, hb), pt(F, u1, lb, hb + th), pt(F, u0, lb, hb + th), SM.PAINT, COL.white, away);
    // the soffit's light line, a third of the way back from the leading edge (on from dusk)
    const ll = lf + (lb - lf) * 0.3;
    B.quad(pt(F, u0 + 0.3, ll, hAt(ll) - 0.02), pt(F, u1 - 0.3, ll, hAt(ll) - 0.02), pt(F, u1 - 0.3, ll + 0.22, hAt(ll + 0.22) - 0.02), pt(F, u0 + 0.3, ll + 0.22, hAt(ll + 0.22) - 0.02), SM.LAMP, COL.lamp, DOWN, [5200, 0, 5200, 0]);
  }
  // the LED ribbon on the leading edge: the wordmark, 16:1, repeated along the stand
  const rh = 0.86, rl = rh * 16, m = Math.max(1, Math.round((a1 - a0) / rl));
  const rightIsA = F.lx * F.tz - F.lz * F.tx > 0;
  for (let i = 0; i < m; i++) {
    const u0 = a0 + (a1 - a0) * i / m, u1 = a0 + (a1 - a0) * (i + 1) / m;
    // (the artwork's u runs along the viewer's right, seen from the track: that is +a or -a by the frame's handedness)
    const uL = rightIsA ? u0 : u1, uR = rightIsA ? u1 : u0, ht = hf + th + 0.12;
    B.quad(pt(F, uL, lf - 0.03, ht), pt(F, uR, lf - 0.03, ht), pt(F, uR, lf - 0.03, ht - rh), pt(F, uL, lf - 0.03, ht - rh), SM.LED, COL.one, toTrack, i % 2 ? SIGNS.circuit : SIGNS.wordmark);
  }
  for (const a of [a0, a1]) B.quad(pt(F, a, lf, hf), pt(F, a, lb, hb), pt(F, a, lb, hb + th), pt(F, a, lf, hf + th), SM.PAINT, COL.white, [F.tx * Math.sign(a), 0, F.tz * Math.sign(a)]);
  // columns behind the top row, each with a raking strut out under the wing
  const cols = Math.max(2, Math.round(length / 11) + 1), lc = depth + 0.75, ls = depth * 0.42;
  for (let i = 0; i < cols; i++) {
    const a = -length / 2 + 1 + (length - 2) * i / (cols - 1);
    B.pole(F, a, lc, -2.5, hAt(lc), 0.24, 0.19, SM.GALV, COL.pale);
    B.beam(pt(F, a, lc, top + 0.6), pt(F, a, ls, hAt(ls)), 0.2, 0.34, 0.2, SM.GALV, COL.pale);
    B.beam(pt(F, a, lc, hAt(lc) - 0.2), pt(F, a, lf + 0.5, hAt(lf + 0.5) - 0.02), 0.18, 0.3, 0.12, SM.GALV, COL.pale);
  }
  scene.add(B.mb, true, 'canopy');
}

// ---- surveyed structures (see footprints.js) ----------------------------------------------------------------------
// Quads over the footprint in bands of `band` metres of distance from the track; fn(u0, u1, dA, dB) per piece.
function bands(F, d0, d1, band, step, fn) {
  for (let dA = d0; dA < d1 - 0.05; dA += band) {
    const dB = Math.min(d1, dA + band);
    for (const [ua, ub] of spansAt(F, (dA + dB) / 2)) {
      const n = Math.max(1, Math.ceil((ub - ua) / step));
      for (let j = 0; j < n; j++) fn(ua + (ub - ua) * j / n, ua + (ub - ua) * (j + 1) / n, dA, dB);
    }
  }
}
// Walls around the footprint from below ground up to top(dd); outward normals from the (u, dd) outline.
function outlineWalls(B, F, top, mat, col) {
  const P = F.poly;
  for (let i = 0; i < P.length; i++) {
    const A = P[i], C = P[(i + 1) % P.length], len = Math.hypot(C[0] - A[0], C[1] - A[1]);
    if (len < 0.05) continue;
    const n = Math.max(1, Math.ceil(len / 3)), nu = (C[1] - A[1]) / len, nd = -(C[0] - A[0]) / len;
    for (let j = 0; j < n; j++) {
      const t0 = j / n, t1 = (j + 1) / n;
      const u0 = A[0] + (C[0] - A[0]) * t0, d0 = A[1] + (C[1] - A[1]) * t0, u1 = A[0] + (C[0] - A[0]) * t1, d1 = A[1] + (C[1] - A[1]) * t1;
      const p = F.world(u0, d0, 0), q = F.world(u0 + nu, d0 + nd, 0);
      B.quad(F.world(u0, d0, -3), F.world(u1, d1, -3), F.world(u1, d1, top(d1)), F.world(u0, d0, top(d0)), mat, col, [q[0] - p[0], 0, q[2] - p[2]]);
    }
  }
}
// Building on its footprint: plain walls with parapet and a flush flat roof.
function footprintBuilding(track, scene, b) {
  const F = prepareFootprint(track, b.pts);
  if (!F) return;
  const B = new GeomBuilder(), h = (b.levels || 2) * 3.1 + 1.2;
  outlineWalls(B, F, () => h + 0.25, SM.CLAD, [0.6, 0.58, 0.54]);
  bands(F, F.dd0 - 0.4, F.dd1 + 0.4, 3, 4, (u0, u1, dA, dB) => B.quad(F.world(u0, dA, h), F.world(u1, dA, h), F.world(u1, dB, h), F.world(u0, dB, h), SM.ROOF, [0.15, 0.065, 0.045], UP));
  scene.add(B.mb, true, 'building');
}

// Floodlight mast `gap` metres behind the barrier, aimed across the track.
// W: the mast's wallFrame, when the caller has it already.
function mast(track, scene, lights, s, side, gap, height = 24, cd = 260000, W = wallFrame(track, s, side, gap)) {
  if (!W) return;
  const { F, reach } = W, B = new GeomBuilder();
  B.pole(F, 0, 0, -5, 3, 0.34, 0.32, SM.GALV, COL.pale);
  B.pole(F, 0, 0, 3, height - 0.2, 0.32, 0.16, SM.GALV, COL.pale);
  B.box(F, -0.42, 0.42, -0.42, 0.42, -0.2, 0.12, SM.CONCRETE, COL.concrete);
  for (const h of [height - 2.25, height - 0.85]) {
    B.box(F, -2.45, 2.45, -0.3, -0.18, h - 0.06, h + 0.06, SM.GALV, COL.pale, '');
    for (let c = 0; c < 4; c++) {
      const a = -2.25 + c * 1.5;
      // a floodlight: a dark housing tilted toward the track, its glass lit
      B.box(F, a - 0.42, a + 0.42, -0.72, -0.3, h - 0.42, h + 0.42, SM.PAINT, COL.dark, 'n');
      B.quad(pt(F, a - 0.4, -0.7, h - 0.4), pt(F, a + 0.4, -0.7, h - 0.4), pt(F, a + 0.4, -0.78, h + 0.4), pt(F, a - 0.4, -0.78, h + 0.4), SM.LAMP, [0.42, 0.41, 0.39], [-F.lx, 0, -F.lz], [124000, 0, 124000, 0]);
      B.quad(pt(F, a - 0.44, -0.72, h + 0.42), pt(F, a + 0.44, -0.72, h + 0.42), pt(F, a + 0.44, -0.98, h + 0.46), pt(F, a - 0.44, -0.98, h + 0.46), SM.PAINT, COL.dark, UP);
    }
  }
  for (const a of [-1.2, 1.2]) B.beam(pt(F, a, -0.24, height - 2.25), pt(F, a, -0.24, height - 0.85), 0.05, 0.05, 0.05, SM.GALV, COL.pale);
  addKeepOut(F.x, F.z, 5);
  lights.push(mastLamp(F, reach, height, cd));
  scene.add(B.mb, true, 'mast');
}
// The light of a mast's floods, aimed at the centreline (the mast stands `reach` metres from it).
function mastLamp(F, reach, height, cd) {
  return { pos: pt(F, 0, -1.2, height - 1), at: pt(F, 0, -reach, 0), color: [1.0, 0.96, 0.9], cd, range: 95, outer: 52 };
}

// The ends of the floodlit straight. Under its floods the road is lit to some 3000 lux; past the last of them the
// level would fall to the few hundred lux of a corner mast, or to nothing, within a second at racing speed, far
// faster than the eye adapts to the dark. Road lighting grades such a step the way it grades a tunnel's ends
// (CIE 88:2004: a transition zone of steps no more than about 3:1 apart): beyond each end, masts that bring the road
// to a third, a ninth and a twenty-seventh of the straight's level, about 45 m apart, each sized from what the
// lights already there put on the road (a step that is lit already gets no mast).
function gradeLitEnds(track, scene, lights, side) {
  const road = (s) => illuminance(lights, track.toWorld(track.wrapS(s), 0));
  const level = [0, 40, 80, 120].reduce((e, s) => e + road(s), 0) / 4;
  for (const dir of [1, -1]) {
    let s = 0;
    while (Math.abs(s) < 900 && road(s) > level / 3) s += dir * 5;
    for (let k = 1; k <= 3; k++) {
      const sm = s + dir * (k * 45 - 25), want = level / 3 ** k, have = road(sm);
      if (have >= want * 0.8) continue;
      // not moved along the track: there it could stand beside the next step's mast (the next step makes up for it)
      const W = wallFrame(track, sm, side, 4.5, MAST_FOOT, [0]);
      if (!W) continue;
      const unit = illuminance([mastLamp(W.F, W.reach, 24, 1)], track.toWorld(track.wrapS(sm), 0));
      if (unit > 0) mast(track, scene, lights, sm, side, 4.5, 24, Math.min((want - have) / unit, 700000), W);
    }
  }
}

function marshalPost(track, B, FM, s, side) {
  const modern = modernVenue(track);
  const W = wallFrame(track, s, side, 1.6, modern ? [[-1.95, -0.18], [-1.55, -0.75], [1.55, -0.75], [-1.55, 2.45], [1.55, 2.45]] : [[-1.2, -0.1], [1.2, -0.1], [-1.2, 2.3], [1.2, 2.3]]);
  if (!W) return;
  const { F } = W;
  if (modern) {
    // A marshal post of the 2030s: a dark composite shelter on a plinth, glazed toward the track, under a thin white
    // roof with a light line along its lip, and beside it the light panel that has replaced the waved flag (the FIA's
    // homologated panels: an LED matrix about 0.8 m square on a mast, shown to oncoming cars), green while the
    // track is clear.
    B.box(F, -1.3, 1.3, 0, 2.3, -0.6, 0.35, SM.CONCRETE, COL.concrete);
    B.box(F, -1.3, 1.3, 2.16, 2.3, 0.35, 2.5, SM.CLAD, COL.dark, 'bt');
    for (const a of [-1.3, 1.24]) B.box(F, a, a + 0.06, 0.9, 2.16, 0.35, 2.5, SM.CLAD, COL.dark, 'bt');
    FM.box(F, -1.3, 1.3, 0, 0.04, 0.35, 1.45, SM.SCREENGLASS, COL.one, 'bt');
    B.box(F, -1.55, 1.55, -0.75, 2.45, 2.5, 2.6, SM.PAINT, COL.white, '');
    B.quad(pt(F, -1.5, -0.76, 2.51), pt(F, 1.5, -0.76, 2.51), pt(F, 1.5, -0.76, 2.59), pt(F, -1.5, -0.76, 2.59), SM.LAMP, [0.7, 0.9, 1.0], [-F.lx, 0, -F.lz], [3200, 0, 3200, 0]);
    for (const a of [-1.24, 1.24]) B.box(F, a - 0.035, a + 0.035, 0.02, 0.09, 0.35, 2.5, SM.GALV, COL.pale, 'bt');
    // the light panel, both faces lit: on a mast at the upstream end of the post, clear of its roof
    const ap = -1.95;
    B.pole(F, ap, 0.3, -0.6, 2.75, 0.07, 0.06, SM.GALV, COL.pale);
    B.box(F, ap - 0.07, ap + 0.07, -0.18, 0.78, 2.7, 3.66, SM.PAINT, COL.dark, '');
    for (const [da, n] of [[-0.075, [-F.tx, 0, -F.tz]], [0.075, [F.tx, 0, F.tz]]]) {
      B.quad(pt(F, ap + da, -0.12, 2.76), pt(F, ap + da, 0.72, 2.76), pt(F, ap + da, 0.72, 3.6), pt(F, ap + da, -0.12, 3.6), SM.LAMP, [0.03, 1.0, 0.16], n, [7000, 2, 7000, 2]);
    }
    return;
  }
  B.box(F, -1.1, 1.1, 0, 2.2, -0.6, 0.5, SM.CONCRETE, COL.concrete);
  B.box(F, -1.1, 1.1, 0, 2.2, 0.5, 1.5, SM.PAINT, COL.coral, 'bt');
  FM.box(F, -1.1, 1.1, 0, 0.06, 1.5, 2.5, SM.FENCE, COL.one, 'bt');
  B.box(F, -1.2, 1.2, -0.1, 2.3, 2.5, 2.62, SM.PAINT, COL.white, '');
  for (const a of [-1.05, 1.05]) for (const l of [0.05, 2.15]) B.box(F, a - 0.04, a + 0.04, l - 0.04, l + 0.04, 1.5, 2.5, SM.PAINT, COL.white, 'bt');
}

function distanceBoards(track, B, s0, side) {
  [200, 100, 50].forEach((dist, i) => {
    // not moved along the track: a board moved 10 m would show the wrong distance
    const W = wallFrame(track, s0 - dist, side, 0.9, [[0, -0.55], [0, 0.55]], [0]);
    if (!W) return;
    const { F } = W;
    B.box(F, -0.04, 0.04, -0.04, 0.04, -0.6, 1.3, SM.PAINT, COL.grey, 'b');
    B.sign(pt(F, -0.06, 0, 1.85), side === 0 ? [-F.lx, 0, -F.lz] : [F.lx, 0, F.lz], 1.1, 1.1, SIGNS.distance(i), COL.one, SM.BOARD);
    B.quad(pt(F, 0.02, -0.55, 1.3), pt(F, 0.02, 0.55, 1.3), pt(F, 0.02, 0.55, 2.4), pt(F, 0.02, -0.55, 2.4), SM.PAINT, COL.grey, [F.tx, 0, F.tz]);
  });
}

// House on the slope: a wooden chalet, or (style 'farm') a plastered farmhouse under a tiled roof.
const HOUSE = {
  chalet: { wall: SM.WOOD, col: COL.wood, roof: [0.09, 0.08, 0.075], pitch: 0.36 },
  farm: { wall: SM.PAINT, col: [0.62, 0.56, 0.46], roof: [0.15, 0.065, 0.045], pitch: 0.5 },
};
function chalet(B, sampler, x, z, yaw, w, d, h, style = 'chalet') {
  const S = HOUSE[style];
  const tx = Math.sin(yaw), tz = Math.cos(yaw);
  let y = -Infinity;
  for (const [a, l] of [[-1, -1], [1, -1], [1, 1], [-1, 1], [0, 0]]) y = Math.max(y, sampler.height(x + tx * a * w / 2 + tz * l * d / 2, z + tz * a * w / 2 - tx * l * d / 2));
  const F = { x, y: y - 0.3, z, tx, tz, lx: tz, lz: -tx };       // sits at the uphill ground level on a stone base
  B.box(F, -w / 2, w / 2, -d / 2, d / 2, -9, 1.1, SM.CONCRETE, COL.stone, 'b');
  B.box(F, -w / 2, w / 2, -d / 2, d / 2, 1.1, h, S.wall, S.col, 'bt');
  const rh = h + d * S.pitch, ov = 0.9;
  for (const sg of [-1, 1]) {
    B.quad(pt(F, -w / 2 - ov, sg * (d / 2 + ov), h - 0.35), pt(F, w / 2 + ov, sg * (d / 2 + ov), h - 0.35), pt(F, w / 2 + ov, 0, rh), pt(F, -w / 2 - ov, 0, rh), SM.ROOF, S.roof, [sg * F.lx * 0.5, 1, sg * F.lz * 0.5]);
    B.tri(pt(F, sg * w / 2, -d / 2, h), pt(F, sg * w / 2, d / 2, h), pt(F, sg * w / 2, 0, rh - 0.3), S.wall, S.col, [sg * tx, 0, sg * tz]);
    for (let a = -w / 2 + 1.2; a + 1.3 < w / 2; a += 2.6) B.quad(pt(F, a, sg * (d / 2 + 0.03), 1.9), pt(F, a + 1.3, sg * (d / 2 + 0.03), 1.9), pt(F, a + 1.3, sg * (d / 2 + 0.03), 3.1), pt(F, a, sg * (d / 2 + 0.03), 3.1), SM.GLASS, [hash(x * 0.07 + a * 0.13 + sg * 3.1), 0.4, 0], [sg * F.lx, 0, sg * F.lz], [0, 0, 1.4, 3.3]);
  }
  addKeepOut(x, z, Math.max(w, d) * 0.5 + 7);
}

// Builds everything from the circuit's venue description (track.def.venue).
// The permanent gantry goes in the scene. Its five switched emissive panels are returned as startLamps.
function buildTrackside(track, sampler, scene) {
  const V = track.def.venue;
  const lights = [], S = (ref) => track.sOf(ref);
  buildBarriers(track, scene);
  if (V.grandstand) mainGrandstand(track, scene, lights, V);
  if (V.pits) pitComplex(track, scene, lights, V);
  // and opposite the pits, where no grandstand roof carries floods (the back of the grid to the pit entry): masts
  if (V.pits && V.grandstand) for (let a = V.grandstand.a0 - 22; a > V.pits.lane[0] - 30; a -= 44) mast(track, scene, lights, a, 0, 4.5, 26, 700000);
  const startLamps = startGantry(track, scene);
  // bridges: [position, sign]; a position is a lap reference or { at: [x, z] } (a surveyed crossing)
  for (const [ref, sign] of V.bridges) bridge(track, scene, Array.isArray(ref.at) ? trackCoords(track, ...ref.at).s : S(ref), SIGNS[sign]);
  // corner stands: [position, side (0 left, 1 right), gap behind the barrier, length, rows]
  for (const [ref, ...st] of V.stands || []) cornerStand(track, scene, S(ref), ...st);
  // surveyed grandstands and buildings, built on their footprints
  if (V.grandstands) buildGrandstands(track, scene, lights, V.grandstands);
  for (const b of V.footprintBuildings || []) footprintBuilding(track, scene, b);
  // floodlight masts at the corners, outside and inside
  for (const [id, side] of V.lit) {
    const sa = S([id, 0, 'start']), sb = S([id, 0, 'end']);
    mast(track, scene, lights, sa - 22, side, 4.5);
    mast(track, scene, lights, sb + 22, side, 4.5);
    if (sb - sa > 110) mast(track, scene, lights, (sa + sb) / 2, side, 4.5);
  }
  const pm = V.paddockMasts;                                    // paddock side of the pit straight
  for (let a = pm.from; a <= pm.to; a += pm.step) mast(track, scene, lights, a, pm.side, pm.gap, pm.height);
  if (V.pits) gradeLitEnds(track, scene, lights, 0);
  const misc = new GeomBuilder(), miscFence = new GeomBuilder();
  for (let s = V.marshal.from, k = 0; s < track.length - 150; s += V.marshal.every, k++) marshalPost(track, misc, miscFence, s, k % 2);
  for (const id of V.boards) {
    const seg = track.segs[track._idIndex.get(id)];
    distanceBoards(track, misc, S([id, 0, 'start']), seg && seg.a > 0 ? 1 : 0);
  }
  // houses: [anchor, [[ds, d, yaw, width, depth, height], ...]]
  const f = {};
  const place = (s, d, yaw, w, dd, h) => { track.frame(track.wrapS(s), f); chalet(misc, sampler, f.x + f.lx * d, f.z + f.lz * d, Math.atan2(f.tx, f.tz) + yaw, w, dd, h, V.houseStyle); };
  for (const [ref, list] of V.houses) { const s0 = S(ref); for (const [ds, ...h] of list) place(s0 + ds, ...h); }
  scene.add(misc.mb, true, 'misc');
  scene.add(miscFence.mb, false, 'misc-fence');
  return { lights, startLamps };
}

export { buildTrackside };
