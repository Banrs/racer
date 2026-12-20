// Trackside: barriers along the whole circuit and the built venue — main grandstand, pit complex, start gantry,
// bridges, corner stands, floodlight masts, marshal posts, chalets, sponsor and distance boards.
// Everything is generated into world-space static meshes (see src/render/static.js for the materials).
import { stadiumAt, stadiumSignals, flagPanel, timingStations, garageDetail, accents, controlTower, enduranceBoxes, hospitality } from './stadium.js';
import { SM } from '../../render/static.js';
import { BARRIER } from '../track/track.js';
import { SIGNS } from './signs.js';
import { marshalCrew, pitCrew, garageCrew } from './crew.js';
import { addKeepOut } from '../terrain/terraingen.js';
import { prepareFootprint, spansAt, trackCoords } from './footprints.js';
import { buildGrandstands, buildStand, straightStand, scaffoldKind, permanentKind, floodMount, KINDS } from './grandstands.js';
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
  [BARRIER.NONE]: [],
};
// Where a run ends at an opening or a step, the solid kinds' end: their outline (closed by the ground).
// End caps: a fan about `centre` (the wall outline is concave on its track face, so a fan from its first point would
// stick out of the face), or about the first point where the outline is convex.
const wallCap = (pr) => ({ ...pr, centre: [-0.3, 0.5] });
const CAPS = {
  [BARRIER.WALL]: wallCap(PROFILES[BARRIER.WALL][0]), [BARRIER.WALL_FENCE]: wallCap(PROFILES[BARRIER.WALL_FENCE][0]),
  [BARRIER.PITWALL]: wallCap(PROFILES[BARRIER.PITWALL][0]),
  [BARRIER.TIRES]: { mat: SM.BELT, col: null, pts: [[0, 0], [0, 1.02], [-0.92, 1.02], [-0.92, 0]] },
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
  // the point and 0.3 m either side along the track: at the fold's edge the nearest projection flips within centimetres
  return Uint8Array.from({ length: track.n }, (_, k) => {
    const S = station(track, k, side);
    return [-0.3, 0, 0.3].some((a) => inRunoff(track, S.x + S.tx * a, S.z + S.tz * a, S.lx, S.lz, o));
  });
}
// A segment end from A toward B that stops where the line enters the fold (A clear, B folded).
function clipToFold(track, A, B) {
  let t0 = 0, t1 = 1;
  for (let it = 0; it < 12; it++) {
    const t = (t0 + t1) / 2;
    if (inRunoff(track, A.x + (B.x - A.x) * t, A.z + (B.z - A.z) * t, A.lx, A.lz, {})) t1 = t; else t0 = t;
  }
  // the nearest projection jumps between the fold's branches at its edge: stop half a metre short of it
  t0 = Math.max(0, t0 - 0.5 / Math.max(Math.hypot(B.x - A.x, B.z - A.z), 1e-6));
  const m = (a, b) => a + (b - a) * t0;
  return { ...A, x: m(A.x, B.x), y: m(A.y, B.y), z: m(A.z, B.z), s: m(A.s, B.s) };
}

// Whether the barrier is drawn from station k to k + 1 on `side`, per k (track.barLink: not at an opening, nor across
// a step between two runs). The cars collide with the same links (src/sim/vehicle.js collideWalls).
function barrierLinks(track, side) {
  return track.barLink[side];
}

function buildBarriers(track, scene) {
  const road=track.surveyRoad, fronts=[];
  if (!road) {
    drawBarrierRuns(track,scene);
    return fronts;
  }
  const v=road.data.walls, base=road.data.wallBase;
  if (base?.length !== v.length/2) throw new Error('Missing surveyed barrier heights for '+track.id);
  for (const {first,size,side,kind,building} of road.runs) {
    // The garage facade is already solid. Drawing a second pit wall
    // here fences the working lane off from all of its garage doors.
    if (building) continue;
    const points=[], sign=side ? 1 : -1;
    const style = track.def.venue.stadium && kind !== BARRIER.ARMCO;
    const loc = {};
    let along=0;
    for (let s=0;s<size;s++) {
      const a=2*(first+s), b=s ? a-2 : a, c=s<size-1 ? a+2 : a;
      const dx=v[c]-v[b], dz=v[c+1]-v[b+1], inv=1/Math.hypot(dx,dz);
      const tx=dx*inv, tz=dz*inv, lx=sign*tz, lz=-sign*tx, x=v[a], z=v[a+1];
      along+=Math.hypot(x-v[b],z-v[b+1]);
      const y=base[first+s];
      if (style && !(s % 12)) track.locate(x,z,-1,loc);
      points.push({x,y,z,tx,tz,lx,lz,s,along,type:kind,side,stadium:style && stadiumAt(track,loc.s)});
    }
    // Historic garages replace the fence on the existing collision
    // boundary. Preserve the open service passage under the bridge.
    if (track.id === 'spa' && side === 1 && kind === BARRIER.WALL_FENCE) {
      track.locate(points[0].x,points[0].z,-1,loc);
      if (loc.s > 705 && loc.s < 720) {
        const cut = s => points.findIndex(p => track.locate(p.x,p.z,-1,loc).s >= s);
        const a = cut(735), b = cut(813), c = cut(868), d = cut(1005);
        if (a > 0 && b > a && c > b && d > c) {
          // Each door spans two collision segments. Follow every
          // segment at ground level with its own concrete sill.
          for (const row of [points.slice(a,b+1),points.slice(c,d+1)]) {
            const sill = new GeomBuilder();
            for (let i=1; i<row.length; i++) {
              const p=row[i-1], q=row[i];
              sill.quad(pt(p,0,0,-.65),pt(q,0,0,-.65),pt(q,0,0,.19),pt(p,0,0,.19),
                SM.CONCRETE,COL.concrete,[p.lx,0,p.lz]);
              sill.quad(pt(p,0,0,.19),pt(q,0,0,.19),pt(q,0,-.25,.19),pt(p,0,-.25,.19),SM.PAINT,COL.dark,UP);
            }
            scene.add(sill.mb,true,'barrier');
            fronts.push(row);
          }
          for (const run of [points.slice(0,a+1),points.slice(b,c+1),points.slice(d)]) {
            run.forEach((p,i) => { p.s=i; });
            drawBarrierRuns(track,scene,run);
          }
          continue;
        }
      }
    }
    drawBarrierRuns(track,scene,points);
  }
  return fronts;
}

// Seat both sides below the verge, including the back of a retaining
// wall facing a lower road. One profile per run keeps every cap, post
// and LOD on the same section without adding triangles.
function seatedProfiles(road,points) {
  const type=points[0].type, foot={};
  const width=type===BARRIER.TIRES ? .92 : .6;
  let rear=.32;
  let prev;
  for (const p of points) {
    const x=p.x-width*p.lx, z=p.z-width*p.lz;
    if (prev) {
      const steps=Math.ceil(Math.hypot(x-prev.x,z-prev.z)/.5);
      for (let j=0;j<steps;j++) {
        const u=j/steps;
        const ground=road.sample(x+u*(prev.x-x),z+u*(prev.z-z),foot);
        rear=Math.max(rear,p.y+u*(prev.y-p.y)-ground.y+.18);
      }
    } else rear=Math.max(rear,p.y-road.sample(x,z,foot).y+.18);
    prev={ x,y:p.y,z };
  }
  const lower = pr => ({ ...pr, pts:pr.pts.map(([q,h]) => [q,h || (q===0 ? -.18 : -rear)]) });
  return { profiles:PROFILES[type].map(lower), cap:lower(CAPS[type]) };
}

function drawBarrierRuns(track,scene,points=null) {
  const n=points ? points.length-1 : track.n, CHUNK=points ? 40 : 104, STEP=points ? 1 : 2;
  const folded=points?null:[foldedStations(track,0),foldedStations(track,1)];
  const links=points?null:[barrierLinks(track,0),barrierLinks(track,1)];
  const point=(i,side)=>points ? points[i] : station(track,i,side);
  const seated = points && CAPS[points[0].type] ? seatedProfiles(track.surveyRoad,points) : null;
  const markers = track.def.venue.delineators;
  for (let c0 = 0; c0 < n; c0 += CHUNK) {
    const solid = new GeomBuilder(), mesh = new GeomBuilder(), boards = new GeomBuilder();
    // Second index ranges over the same vertices. At a distance, each rail still has its
    // own silhouette and gap, while the corrugations, brackets and posts are subpixel.
    const distant = [], signs = [];
    const end = Math.min(c0 + CHUNK, n);
    for (let side = 0; side < 2; side++) {
      if (points && points[0].side!==side) continue;
      const fold=points ? () => false : (i) => folded[side][((i % n) + n) % n];
      const drawn=points ? i => i>=0 && i<n : i => links[side][((i % n) + n) % n];
      // a tyre-wall board from station i to i + 6
      const board = (i) => {
        if (points) return false;
        for (let j = i; j <= i + 6; j++) if (fold(j) || (j < i + 6 && !drawn(j))) return false;
        const a = station(track, i, side), c = station(track, i + 6, side), o = {};
        return a.type === BARRIER.TIRES && c.type === BARRIER.TIRES && ![a, c].some((S) => inRunoff(track, S.x - S.lx * 1.6, S.z - S.lz * 1.6, S.lx, S.lz, o));
      };
      // energy-absorbing blocks: at the venues of the 2030s the red and grey of the homologated polyethylene
      // barriers (Tecpro: red absorbing blocks backed by grey reinforced ones), in runs of four modules
      const blocks = (p) => {
        const alt = Math.floor((p.along ?? p.s) / 6) % 2;
        if (p.stadium || !['nordschleife','nurburgring24h'].includes(track.id)) return alt ? COL.tecGrey : COL.tecRed;
        return alt ? COL.night : COL.white;
      };
      // the barrier from station S to station T (one or two on), cut where it enters a fold; where its run starts
      // (capS) or ends (capT) at an opening or a step, a solid barrier is closed by its end
      const piece = (S, T, capS, capT) => {
        const mid = T.s - S.s > 1 && fold(S.s + 1), fa = fold(S.s) || mid, fb = fold(T.s) || mid;
        const P = fa ? (fb ? null : clipToFold(track, T, S)) : S, Q = fb ? (fa ? null : clipToFold(track, S, T)) : T;
        if (!P) return;
        for (const pr of seated?.profiles ?? PROFILES[S.type]) {
          const stadiumWall = S.stadium && pr.mat === SM.BARRIER;
          const mb = (pr.mesh ? mesh : solid).mb, m = (stadiumWall ? SM.PIT : pr.mat) / 255;
          const col = stadiumWall ? accents[track.id] : pr.col || blocks(S);
          const start = mb.vcount;
          // Anchor the paint and strap channels at the fitted grade.
          let v = Math.min(0,pr.pts[0][1]);
          for (let j = 0; j + 1 < pr.pts.length; j++) {
            const [q0, h0] = pr.pts[j], [q1, h1] = pr.pts[j + 1];
            const len = Math.hypot(q1 - q0, h1 - h0), nq = (h1 - h0) / len, nh = -(q1 - q0) / len;
            const e = (S, q, h, vv) => mb.vertex(S.x + S.lx * q, S.y + h, S.z + S.lz * q, S.lx * nq, nh, S.lz * nq, S.along ?? S.s, vv, col[0], col[1], col[2], m);
            const i0 = e(P, q0, h0, v), i1 = e(Q, q0, h0, v), i2 = e(Q, q1, h1, v + len), i3 = e(P, q1, h1, v + len);
            mb.tri(i0, i1, i2); mb.tri(i0, i2, i3);
            v += len;
          }
          if (pr.mesh) continue;
          // The end vertices of every profile face are duplicated for the hard normals.
          const span = (lo, hi) => {
            const a = start + lo * 4, b = start + hi * 4 - 2;
            distant.push(a, a + 1, b, a, b, b + 1);
          };
          if (pr.mat === SM.BARRIER) { span(0, 3); span(3, 4); span(4, 6); }
          else span(0, pr.pts.length - 1);
        }
        const cap = seated?.cap ?? CAPS[S.type];
        if (!cap) return;
        for (const [E, dir] of [[capS && P === S && P, -1], [capT && Q === T && Q, 1]]) {
          if (!E) continue;
          const mb = solid.mb, m = cap.mat / 255, col = cap.col || blocks(E);
          const vx = ([q, h]) => mb.vertex(E.x + E.lx * q, E.y + h, E.z + E.lz * q, dir * E.tx, 0, dir * E.tz, E.s, h, col[0], col[1], col[2], m);
          const first = mb.icount, ids = cap.pts.map(vx);
          if (cap.centre) {
            const c = vx(cap.centre);
            for (let j = 0; j < ids.length; j++) mb.tri(c, ids[j], ids[(j + 1) % ids.length]);
          } else for (let j = 1; j + 1 < ids.length; j++) mb.tri(ids[0], ids[j], ids[j + 1]);
          for (let j = first; j < mb.icount; j++) distant.push(mb.idx[j]);
        }
      };
      let A = point(c0,side);
      for (let i = Math.min(c0 + STEP, end); ; i = Math.min(i + STEP, end)) {
        const B = point(i,side);
        const type = A.type, mid = i - A.s > 1 && fold(A.s + 1), fa = fold(A.s) || mid;
        let whole = true;
        for (let j = A.s; j < i; j++) if (!drawn(j)) whole = false;
        if (whole) piece(A, B, !drawn(A.s - 1), !drawn(i));
        else {
          // only the drawn stretches: nothing over an opening, nothing across a step between two runs
          for (let j = A.s; j < i; j++) {
            if (!drawn(j)) continue;
            let k = j + 1;
            while (k < i && drawn(k)) k++;
            piece(station(track, j, side), k === i ? B : station(track, k, side), !drawn(j - 1), !drawn(k));
            j = k;
          }
        }
        // posts (none at a run's end where the barrier steps out: the foot plate would stand in the step)
        const W = track.wall[side], k = ((A.s % n) + n) % n, stepped = Math.abs(W[(k + 1) % n] - W[k]) > 1 || Math.abs(W[(k + n - 1) % n] - W[k]) > 1;
        if (points || (A.s % 4 === 0 && !fa && !stepped && (drawn(A.s) || drawn(A.s - 1)))) {
          if (type === BARRIER.ARMCO) {
            // an I-section post behind the rails with a spacer block at each rail
            solid.box(A, -0.05, 0.05, -0.2, -0.19, -0.3, 0.92, SM.GALV, COL.pale, 'bt');
            solid.box(A, -0.05, 0.05, -0.11, -0.1, -0.3, 0.92, SM.GALV, COL.pale, 'bt');
            solid.box(A, -0.006, 0.006, -0.19, -0.11, -0.3, 0.92, SM.GALV, COL.pale, 'bt');
            for (const h of [0.41, 0.73]) solid.box(A, -0.04, 0.04, -0.1, -0.07, h - 0.1, h + 0.1, SM.GALV, COL.pale, 'n');
            if (markers && A.s % markers === 0) {
              // Clipped to an existing post. The reflector returns the
              // approaching beam, including its occlusion by other cars.
              solid.box(A, -0.043, 0.043, -0.235, -0.058, 0.91, 1.26, SM.PAINT, COL.white);
              const face = (a, l, r, b, t, m, c) => solid.quad(pt(A, a, l, b), pt(A, a, r, b),
                pt(A, a, r, t), pt(A, a, l, t), m, c, [-A.tx, 0, -A.tz]);
              face(-0.045, -0.235, -0.058, 0.996, 1.226, SM.PAINT, COL.dark);
              face(-0.048, -0.207, -0.086, 1.041, 1.181, SM.REFLECTOR, side ? COL.white : [0.88, 0.33, 0.034]);
            }
          } else if (type === BARRIER.WALL_FENCE || type === BARRIER.PITWALL) {
            const top = type === BARRIER.PITWALL ? 2.72 : 3.32, base = type === BARRIER.PITWALL ? 1.1 : 1.05;
            if (A.stadium && whole) {
              // Continuous capping rail on the mesh and a bolted shoe
              // seated on the coping. Retain the survey's collision face.
              const h = type === BARRIER.PITWALL ? 2.7 : 3.3;
              solid.beam(pt(A,0,-.3,h),pt(B,0,-.3,h),.075,.075,.075,SM.PAINT,COL.post);
              solid.box(A,-.15,.15,-.42,-.18,base,base+.06,SM.GALV,COL.steel);
            }
            // slim graphite post bolted to the back of the wall on a foot plate, cranked toward the track at its head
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
          const first = boards.mb.icount;
          boards.quad(pt(p0, d0, -1.3, 2.37), pt(p1, -d0, -1.3, 2.37), pt(p1, -d0, -1.3, 1.18), pt(p0, d0, -1.3, 1.18), SM.LED, COL.one, [A.lx, 0, A.lz], rect);
          boards.quad(pt(p0, 0, -1.34, 2.4), pt(p1, 0, -1.34, 2.4), pt(p1, 0, -1.34, 1.15), pt(p0, 0, -1.34, 1.15), SM.PAINT, COL.grey, [-A.lx, 0, -A.lz]);
          for (let j = first; j < boards.mb.icount; j++) signs.push(boards.mb.idx[j]);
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
    scene.add(solid.mb, true, 'barrier', { distant });
    scene.add(mesh.mb, false, 'fence', null, true);
    scene.add(boards.mb, true, 'boards', { distant: signs });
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
    // There may be another drivable road immediately behind this wall.
    if (track.surveyRoad?.pitAt(c.F.x, c.F.z, null, 3.5)) continue;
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
  const garage = track.surveyRoad?.garage;
  const [p0, p1] = V.pits.lane;
  const a0 = garage ? 0 : V.pits.a0, a1 = garage ? garage.length : V.pits.a1;
  // Local bay geometry has its first pier at lateral coordinate 27.
  const F = garage ? shift(garage, 0, -27)
    : graded(track, frameAt(track, 0, true), p0, p1, V.followGrade);
  const B = new GeomBuilder(), toTrack = [-F.lx, 0, -F.lz];
  const PS = pitStand(track, V);
  // pit lane and its lines (surveyed circuits paint the lane on the ground, following the real wall and crossfall)
  if (!track.surveyRoad) {
    B.quad(pt(F, p0, 9.8, 0.03), pt(F, p1, 9.8, 0.03), pt(F, p1, 27, 0.03), pt(F, p0, 27, 0.03), SM.ASPHALT, COL.tarmac, UP);
    for (const l of [13.4, 20.2]) B.quad(pt(F, p0 + 16, l, 0.045), pt(F, p1 - 16, l, 0.045), pt(F, p1 - 16, l + 0.13, 0.045), pt(F, p0 + 16, l + 0.13, 0.045), SM.PAINT, COL.white, UP);
    B.quad(pt(F, p0, 45, 0.03), pt(F, p1, 45, 0.03), pt(F, p1, 82, 0.03), pt(F, p0, 82, 0.03), SM.ASPHALT, [0.7, 0.7, 0.72], UP);
  }
  if (garage) B.box(F, a0 - .46, a1 + .46, 27, 45, -1.1, .025, SM.CONCRETE, COL.concrete, 'bt');
  // garages: concrete piers, a team board over each door; most doors rolled up on a lit bay with the team's
  // cabinets and tyres along its walls, the rest shut. A timing stand on the pit wall for every second bay.
  const bays = Math.max(1, Math.round((a1 - a0) / 7.5)), bw = (a1 - a0) / bays;
  if (garage) timingStations(track,scene,bays,bw);
  let crew = new GeomBuilder();
  for (let k = 0; k < bays; k++) {
    const team = (k >> 1) % TEAMS.length;
    const a = a0 + k * bw, tc = lin(TEAMS[team].primary).map((v) => v * 0.7 + 0.02);    // paint, not light: a little duller than the livery
    if (garage) garageDetail(crew,F,a,bw,team,k);
    B.box(F, a - 0.45, a + 0.45, 27, 28, 0, 4.4, SM.CLAD, COL.pier);
    B.occ = 0.3;                                               // inside a bay: sky through the door only (a floor for the tiers without traced sky occlusion)
    B.box(F, a - 0.08, a + 0.08, 28, 34, 0, 4.4, SM.PAINT, [0.3, 0.3, 0.3], 'bn');
    B.occ = 0;
    // The driver sees the garages on the right. The fascia reads
    // against the lap direction and the number sits on the near pier.
    const right = [-F.tx, 0, -F.tz];
    B.sign(pt(F, a + bw * 0.5, 26.31, 4.81), right, 3.98, 0.55, SIGNS.team(team), COL.one, SM.SIGN, toTrack);
    B.sign(pt(F, a, 26.96, 3.64), right, 0.79, 0.79, SIGNS.car(2 * team + k % 2), COL.one, SM.SIGN, toTrack);
    B.box(F, a - 0.45, a + 0.45, 26.975, 27.4, 0.2, 1.8, SM.PAINT, tc, 'bf');
    for (const edge of [a + 0.5, a + bw - 0.5]) {
      B.box(F, edge - 0.05, edge + 0.05, 27.08, 27.49, 0, 4.38, SM.GALV, COL.steel, 'btf');
    }
    if (hash(k) < 0.22) B.quad(pt(F, a + 0.45, 27.6, 0), pt(F, a + bw - 0.45, 27.6, 0), pt(F, a + bw - 0.45, 27.6, 4.4), pt(F, a + 0.45, 27.6, 4.4), SM.SHUTTER, COL.door, toTrack);
    else {
      garageCrew(crew, F, a, bw, team, k);
      // Work lights, partitions and the timing bank are visible through
      // the open shutter, even from the opposite side of the track.
      B.quad(pt(F, a + 0.65, 27.53, 3.72), pt(F, a + bw - 0.65, 27.53, 3.72), pt(F, a + bw - 0.65, 27.53, 3.81), pt(F, a + 0.65, 27.53, 3.81), SM.LAMP, COL.lamp, toTrack, [2300, 1, 2300, 1]);
      B.sign(pt(F, a + bw * 0.5, 33.82, 3.42), right, 5.15, 0.74, SIGNS.team(team), COL.one, SM.SIGN, toTrack);
      for (const offset of [1.1, 2.38]) {
        B.quad(pt(F, a + offset, 32.98, 1.31), pt(F, a + offset + 1.16, 32.98, 1.31), pt(F, a + offset + 1.16, 32.98, 2.02), pt(F, a + offset, 32.98, 2.02), SM.LAMP, [0.12, 0.31, 0.55], toTrack, [360, 1, 360, 1]);
      }
      B.box(F, a + 0.28, a + 0.45, 28.12, 32.3, 2.54, 2.96, SM.PAINT, tc, 'n');
      B.occ = 0.3;
      B.quad(pt(F, a + 0.45, 27.6, 3.85), pt(F, a + bw - 0.45, 27.6, 3.85), pt(F, a + bw - 0.45, 27.6, 4.4), pt(F, a + 0.45, 27.6, 4.4), SM.SHUTTER, COL.door, toTrack);
      B.quad(pt(F, a, 34, 0), pt(F, a + bw, 34, 0), pt(F, a + bw, 34, 4.4), pt(F, a, 34, 4.4), SM.CLAD, [0.4, 0.4, 0.4], toTrack);
      B.quad(pt(F, a + 0.6, 33.9, 3.0), pt(F, a + bw - 0.6, 33.9, 3.0), pt(F, a + bw - 0.6, 33.9, 3.9), pt(F, a + 0.6, 33.9, 3.9), SM.PAINT, tc, toTrack);
      for (const l of [29.6, 32.2]) B.quad(pt(F, a + 1.2, l, 4.37), pt(F, a + bw - 1.2, l, 4.37), pt(F, a + bw - 1.2, l + 0.25, 4.37), pt(F, a + 1.2, l + 0.25, 4.37), SM.LAMP, COL.lamp, DOWN, [3200, 1, 3200, 1]);
      B.box(F, a + 4.7, a + 6.6, 33.0, 33.85, 0, 1.9, SM.PAINT, [0.1, 0.1, 0.11], 'b');
      B.box(F, a + 1.0, a + 3.2, 33.1, 33.85, 0, 1.05, SM.PAINT, [0.13, 0.13, 0.14], 'b');
      B.box(F, a + 0.3, a + 1.0, 29.2, 31.9, 0, 1.25, SM.RUBBER, COL.dark, 'b');
      B.box(F, a + 6.6, a + 7.2, 28.6, 30.4, 0, 1.5, SM.PAINT, [0.07, 0.07, 0.075], 'b');
      B.box(F, a + 0.6, a + bw - 0.6, 28.9, 29.02, 3.18, 3.42, SM.PAINT, tc, '');
      B.occ = 0;
      // the light of the bay's strips, on its floor, walls and cabinets and spilling out of the door; a working garage
      // keeps them on all day, so they are not dimmed with the floodlights (lights.js always)
      lights.push({ pos: pt(F, a + bw * 0.5, 30.8, 4.15), at: pt(F, a + bw * 0.5, 30.2, 0), color: [1.0, 0.96, 0.9], cd: 12000, range: 12, outer: 84, inner: 40, radius: 1.2, always: true });
    }
    // (not on surveyed circuits: their pit wall is the surveyed barrier, not the lane edge laid out here)
    if (k % 2 === 0 && k + 1 < bays && !track.surveyRoad) {
      const c = a + bw;
      pitCrew(crew, F, c, team, k);
      B.box(F, c - 1.7, c + 1.7, 10.25, 12.0, 2.45, 2.58, SM.PAINT, [0.1, 0.1, 0.11], '');
      for (const da of [-1.6, 1.6]) for (const l of [10.35, 11.9]) B.box(F, c + da - 0.035, c + da + 0.035, l - 0.035, l + 0.035, 0, 2.45, SM.GALV, COL.pale, 'bt');
      B.box(F, c - 1.55, c + 1.55, 10.4, 11.0, 0, 1.05, SM.PAINT, [0.09, 0.09, 0.1], 'b');
      B.box(F, c - 1.56, c + 1.56, 10.39, 11.01, 0.78, 0.98, SM.PAINT, tc, 'bt');
      for (const da of [-0.95, 0, 0.95]) B.quad(pt(F, c + da - 0.27, 11.02, 1.2), pt(F, c + da + 0.27, 11.02, 1.2), pt(F, c + da + 0.27, 10.96, 1.54), pt(F, c + da - 0.27, 10.96, 1.54), SM.LAMP, [0.1, 0.16, 0.3], [F.lx, 0, F.lz], [90, 1, 90, 1]);
    }
    if (k % 4 === 3 || k + 1 === bays) {
      scene.add(crew.mb, false, 'pit-crew', { near: 118 });
      crew = new GeomBuilder();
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
  B.quad(pt(F, a0 - 0.5, 26.36, 4.42), pt(F, a1 + 0.5, 26.36, 4.42), pt(F, a1 + 0.5, 26.36, 4.6), pt(F, a0 - 0.5, 26.36, 4.6), SM.PAINT, accents[track.id] || COL.coral, toTrack);
  B.box(F, a0, a1, 34, 45, 0, 9.4, SM.CLAD, COL.pale, PS ? 'bnt' : 'bn');
  B.quad(pt(F, a0, 28.2, 5.2), pt(F, a1, 28.2, 5.2), pt(F, a1, 28.2, 9.4), pt(F, a0, 28.2, 9.4), SM.CURTAIN, [0.1, 0.42, 0], toTrack);
  for (const a of [a0, a1]) B.quad(pt(F, a, 28.2, 5.2), pt(F, a, 34, 5.2), pt(F, a, 34, 9.4), pt(F, a, 28.2, 9.4), SM.CLAD, COL.pale, [a === a0 ? -F.tx : F.tx, 0, a === a0 ? -F.tz : F.tz]);
  B.box(F, a0, a1, 25.2, 28.2, 5.0, 5.2, SM.CONCRETE, COL.concrete, '');
  B.box(F, a0, a1, 25.2, 25.26, 6.2, 6.27, SM.PAINT, COL.steel, '');
  for (let a = a0; a <= a1; a += 2.5) B.box(F, a - 0.02, a + 0.02, 25.2, 25.25, 5.2, 6.2, SM.PAINT, COL.steel, 'bt');
  if (PS) {
    // the pit grandstand on the roof, its front cantilevered over the pit lane (the soffit under it replaces the roof)
    const SF = { ...F, y: F.y + PS.raise };
    buildStand(scene, lights, straightStand(SF, a0, a1, PS.front, KINDS.pit, 'Pit grandstand', -1), 11);
  } else {
    B.box(F, a0 - 2, a1 + 2, 23.2, 46, 9.4, 9.95, SM.ROOF, COL.roof, 'bn');
    B.quad(pt(F, a0 - 2, 23.2, 9.4), pt(F, a1 + 2, 23.2, 9.4), pt(F, a1 + 2, 46, 9.4), pt(F, a0 - 2, 46, 9.4), SM.DECK, COL.pale, DOWN);
    B.quad(pt(F, a0 - 2, 23.2, 9.4), pt(F, a1 + 2, 23.2, 9.4), pt(F, a1 + 2, 23.2, 9.95), pt(F, a0 - 2, 23.2, 9.95), SM.PAINT, COL.night, toTrack);
  }
  for (let a = a0; a < a1; a += bw) {
    // Cantilevered balcony brackets and narrow sun fins break up the
    // highlights on the continuous band of glass above the garage doors.
    B.box(F, a - 0.08, a + 0.08, 25.2, 28.14, 5.22, 9.38, SM.PAINT, COL.steel, 'btf');
    B.beam(pt(F, a, 26.82, 4.1), pt(F, a, 25.31, 4.94), 0.17, 0.21, 0.11, SM.PAINT, COL.steel);
  }
  for (let a = a0 + 2; a < a1; a += 7.5) B.quad(pt(F, a, 24.2, 9.37), pt(F, a + 3.5, 24.2, 9.37), pt(F, a + 3.5, 24.7, 9.37), pt(F, a, 24.7, 9.37), SM.LAMP, COL.lamp, DOWN, [52000, 0, 52000, 0]);
  for (let a = a0 + 8; a < a1; a += 22.5) lights.push({ pos: pt(F, a, 24.4, 9.2), at: pt(F, a, 16, 0), color: [1.0, 0.95, 0.88], cd: 70000, range: 36, outer: 68 });
  // race control tower
  if (garage) hospitality(B,F,a0,a1,bw,track.id);
  if (V.pits.tower === 'round') {
    controlTower(B, F, a1 + 10);
  } else if (V.pits.tower !== false) {
  if (PS) {
    // beside a pit grandstand: a glazed tower rising above the grandstand's roof, race control in its top two
    // storeys behind a raked glass wall over the line, under a thin roof plate cantilevered toward the track
    const T0 = a1 + 0.5, T1 = a1 + 19, H = 26.9;
    B.box(F, T0, T1, 29, 45, 0, H, SM.CLAD, [0.13, 0.135, 0.15], 'b');
    B.quad(pt(F, T0, 28.95, 0.4), pt(F, T1, 28.95, 0.4), pt(F, T1, 28.95, H - 6.2), pt(F, T0, 28.95, H - 6.2), SM.CURTAIN, [0.6, 0.36, 0], toTrack, [0, 0, T1 - T0, H - 6.6]);
    B.quad(pt(F, T1 + 0.05, 29, 0.4), pt(F, T1 + 0.05, 45, 0.4), pt(F, T1 + 0.05, 45, H - 6.2), pt(F, T1 + 0.05, 29, H - 6.2), SM.CURTAIN, [0.8, 0.36, 0], [F.tx, 0, F.tz], [0, 0, 16, H - 6.6]);
    B.box(F, T0, T1, 26.4, 29, H - 6.4, H - 6.0, SM.PAINT, COL.white, '');
    B.quad(pt(F, T0, 26.6, H - 6.0), pt(F, T1, 26.6, H - 6.0), pt(F, T1, 28.9, H - 0.2), pt(F, T0, 28.9, H - 0.2), SM.GLASS, [0.3, 0.1, 0], toTrack, [0, 0, T1 - T0, 6]);
    for (const a of [T0, T1]) B.tri(pt(F, a, 26.6, H - 6.0), pt(F, a, 28.9, H - 6.0), pt(F, a, 28.9, H - 0.2), SM.GLASS, [0.3, 0.1, 0], [a === T0 ? -F.tx : F.tx, 0, a === T0 ? -F.tz : F.tz]);
    B.box(F, T0 - 0.6, T1 + 0.6, 24.6, 45.6, H, H + 0.5, SM.PAINT, COL.white, '');
    B.quad(pt(F, T0 - 0.5, 24.7, H - 0.01), pt(F, T1 + 0.5, 24.7, H - 0.01), pt(F, T1 + 0.5, 25.0, H - 0.01), pt(F, T0 - 0.5, 25.0, H - 0.01), SM.LAMP, COL.lamp, DOWN, [2600, 0, 2600, 0]);
  } else {
    B.box(F, a1 + 0.5, a1 + 19, 27, 45, 0, 19.5, SM.CLAD, COL.pale);
    B.quad(pt(F, a1 + 0.5, 26.95, 13.6), pt(F, a1 + 19, 26.95, 13.6), pt(F, a1 + 19, 26.95, 18.4), pt(F, a1 + 0.5, 26.95, 18.4), SM.GLASS, [0.3, 0.1, 0], toTrack);
    B.quad(pt(F, a1 + 19.05, 27, 13.6), pt(F, a1 + 19.05, 45, 13.6), pt(F, a1 + 19.05, 45, 18.4), pt(F, a1 + 19.05, 27, 18.4), SM.GLASS, [0.5, 0.3, 0], [F.tx, 0, F.tz]);
    B.box(F, a1 - 0.3, a1 + 19.8, 26.2, 45.8, 19.5, 20.1, SM.ROOF, COL.night, 'b');
  }
  B.sign(pt(F, a1 + 9.75, 26.9, 11.6), [-F.tx, 0, -F.tz], 16.8, 1.05, SIGNS.circuit);
  }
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
    const fl = PS ? PS.flood[0] : V.pitWing ? 20.7 : 23.7, fh = PS ? PS.flood[1] : V.pitWing ? 14.0 : 9.0;
    for (let a = a0 + 4, k = 0; a <= a1 - 4; a += 15, k++) {
      // (under a pit grandstand's roof its own housings, one a bay, carry them; none where the roof rakes back at its ends)
      if (PS) { if (a - a0 > 24 && a1 - a > 24) lights.push({ pos: pt(F, a, fl - 0.4, fh + 0.2), at: pt(F, a, k % 2 ? 1.5 : -4.5, 0), color: [1.0, 0.97, 0.93], cd: 700000, range: 80, outer: 46, inner: 18, radius: 0.5 }); continue; }
      B.box(F, a - 0.55, a + 0.55, fl - 0.15, fl + 0.45, fh, fh + 0.55, SM.PAINT, COL.dark, '');
      B.quad(pt(F, a - 0.5, fl - 0.17, fh + 0.05), pt(F, a + 0.5, fl - 0.17, fh + 0.05), pt(F, a + 0.5, fl - 0.02, fh + 0.5), pt(F, a - 0.5, fl - 0.02, fh + 0.5), SM.LAMP, COL.lamp, toTrack, [90000, 0, 90000, 0]);
      lights.push({ pos: pt(F, a, fl - 0.4, fh + 0.2), at: pt(F, a, k % 2 ? 1.5 : -4.5, 0), color: [1.0, 0.97, 0.93], cd: 700000, range: 80, outer: 46, inner: 18, radius: 0.5 });
    }
  }
  scene.add(B.mb, true, 'pits');
}

// The pit grandstand of the 2030s venues (not where the venue has its pitWing, nor on the Nordschleife): where its
// front stands from the centreline (9.2 m out over the pit lane from the Paddock Club's glass at 28.2 m), how far
// its floor frame is raised (its soffit level with the top of the Paddock Club storey, 9.4 m), and where the
// straight's floods hang under its roof's leading edge (l, h). The leading edge stops over the pit wall's line.
function pitStand(track, V) {
  if (!modernVenue(track) || V.pitWing || V.pits.roofStand === false) return null;
  const K = KINDS.pit, front = 28.2 - K.raised.over, floorH = 9.4 + 0.6 + K.skirt, raise = floorH - 0.6, m = floodMount(K);
  return { front, raise, flood: [front + m.l, floorH + m.h - 0.65] };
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

// A steel lattice portal across the track in frame F: two lattice posts at l = lL and lR (each on a concrete footing
// whose top is base(l) above F.y, so a post stands on its own ground) and a box-truss beam with chords at H0 and H1.
// Returns the beam's ends [L0, L1].
function latticePortal(B, F, lL, lR, H0, H1, c, base = () => 0) {
  const L0 = lR - 0.5, L1 = lL + 0.5;
  for (const l of [lL, lR]) {
    const b = base(l);
    B.box(F, -0.8, 0.8, l - 0.6, l + 0.6, b - 0.5, b + 0.45, SM.CONCRETE, COL.concrete);
    for (const a of [-0.45, 0.45]) B.box(F, a - 0.13, a + 0.13, l - 0.13, l + 0.13, b + 0.45, H1, SM.PAINT, c);
    for (let h = b + 0.8, i = 0; h < H0 - 1.4; h += 1.5, i++) B.beam(pt(F, i % 2 ? 0.45 : -0.45, l, h), pt(F, i % 2 ? -0.45 : 0.45, l, h + 1.5), 0.07, 0.07, 0.07, SM.PAINT, c);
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
  return [L0, L1];
}

// A surveyed overhead portal (venue.gantries; the sign and timing portals over public-road circuits): the lattice
// portal on posts 1.1 m behind the barriers, its beam's soffit `clear` m over the highest road surface under it, and
// the circuit's name board on both faces where the beam is long enough to carry it.
function portal(track, scene, s, clear = 6.5) {
  const F = frameAt(track, s), B = new GeomBuilder(), k = track.nearestIndex(s), c = COL.night;
  const lL = track.wall[0][k] + 1.1, lR = -(track.wall[1][k] + 1.1);
  const ground = (l) => track.toWorld(s, l)[1] - F.y;
  let top = -Infinity;
  for (let l = lR + 1.1; l <= lL - 1.1; l += 0.5) for (const a of [-0.6, 0, 0.6]) top = Math.max(top, track.toWorld(s + a, l)[1] - F.y);
  const H0 = top + clear, H1 = H0 + 1.2;
  const [L0, L1] = latticePortal(B, F, lL, lR, H0, H1, c, ground);
  if (L1 - L0 > 19.5) {
    const m = (L0 + L1) / 2, hm = (H0 + H1) / 2;
    B.box(F, -0.62, -0.5, m - 8.9, m + 8.9, H0 + 0.05, H1 - 0.05, SM.PAINT, COL.dark, '');
    B.box(F, 0.5, 0.62, m - 8.9, m + 8.9, H0 + 0.05, H1 - 0.05, SM.PAINT, COL.dark, '');
    B.sign(pt(F, -0.63, m, hm), [-F.lx, 0, -F.lz], 17.6, 1.1, SIGNS.circuit, COL.one, SM.SIGN);
    B.sign(pt(F, 0.63, m, hm), [F.lx, 0, F.lz], 17.6, 1.1, SIGNS.wordmark, COL.one, SM.SIGN);
  }
  scene.add(B.mb, true, 'portal');
}

function startGantry(track, scene) {
  if (track.def.startGrid?.gantry == null) return [];
  const gs = track.def.startGrid.gantry, F = frameAt(track, gs), B = new GeomBuilder(), H0 = 7.45, H1 = 9.0, c = COL.night;
  const gk = track.nearestIndex(gs);
  const lL = Math.max(12.4, track.wall[0][gk] + 1.1), lR = -Math.max(10.9, track.wall[1][gk] + 1.1);
  const [L0, L1] = latticePortal(B, F, lL, lR, H0, H1, c);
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
    // Recessed circular lens, black bezel and the hood screening the midday sun.
    const lamp = (a, r, angle) => pt(F, a, l + r * Math.cos(angle), 6.75 + r * Math.sin(angle));
    const lens = (a, angle) => {
      const p = lamp(a, angle == null ? 0 : 0.289, angle || 0);
      return C.mb.vertex(...p, ...normal, 22500, 1, 1, 0.017, 0.008, SM.LAMP / 255);
    };
    const centre = lens(-0.84), ring = lens(-0.84, 0);
    for (let i = 0; i < 16; i++) {
      const a = i * Math.PI / 8, b = (i + 1) * Math.PI / 8;
      B.tri(lamp(-0.83, 0, 0), lamp(-0.83, 0.30, a), lamp(-0.83, 0.30, b), SM.PAINT, [0.079, 0.006, 0.004], normal);
      B.quad(lamp(-0.856, 0.298, a), lamp(-0.856, 0.345, a), lamp(-0.856, 0.345, b), lamp(-0.856, 0.298, b), SM.PAINT, COL.post, normal);
      if (i < 8) B.quad(lamp(-0.78, 0.348, a), lamp(-1.045, 0.342, a), lamp(-1.045, 0.342, b), lamp(-0.78, 0.348, b), SM.PAINT, COL.dark, UP);
      C.mb.tri(centre, ring + i, i === 15 ? ring : lens(-0.84, b));
    }
    lamps.push(C.mb);
  }
  scene.add(B.mb, true, 'gantry');
  return lamps;
}

// ---- footbridges ----------------------------------------------------------------------------------------------------
// A footbridge as the circuits of the 2020s build one (Silverstone's Wing-to-hotel bridge of 2022 over the Hamilton
// Straight is the model): an enclosed walkway, a steel Warren truss whose diagonals show through its glass sides, a
// white soffit and roof, carried on a white V-pier behind the barrier at each end, with a short back span to an open
// stair-and-lift core (or, where the bank behind the barrier rises to the deck, to an abutment on the bank). An LED
// ribbon on the deck edge faces the traffic each way (rect: the artwork, from SIGNS; printed on the classic circuits).
// What it keeps to (checked in test/trackside.test.mjs):
//  - clearance: its soffit FB.clear over the highest ground between the barriers anywhere under the deck, grade and
//    crossfall included (FIA Appendix O, art. 10: an overhead structure in front of the first line of protection
//    clears the ground by at least 4.5 m)
//  - supports: every footing FB.back behind the face of the barrier, so a metre behind the back of a tyre wall (0.92 m
//    deep) and out of the run-off (Appendix O, art. 10: structures behind the first line of protection at least 1 m
//    behind it)
//  - span: the truss at least a twelfth as deep as the clear span between the piers' heads (steel footbridge trusses
//    run 1/10 to 1/15)
//  - a walkway 3.2 m wide between the glass under 2.7 m of headroom; stairs of 0.30 m goings and risers of at most
//    0.17 m, at most 12 risers a flight with a landing at every turn (UK Approved Document M, external stepped
//    access), and a lift beside them.
const FB = { clear: 5.0, A: 1.75, deck: 0.95, walk: 2.7, roof: 0.3, back: 2.0, foot: 0.8, vee: 2.2, riser: 0.17, going: 0.3, flight: 12, land: 1.6 };

// The plan of a footbridge at lap position s (plain numbers, for the tests and bridge()): F (frame, +l left), top
// (highest ground between the barriers under the deck, above F.y), H0 (soffit), floor, and for each side (0 left,
// 1 right): sg, ground(e) (e metres out from the centreline), pier (e of its centre, or null where the deck lands on
// the bank first), end (e where the deck ends), abut (whether that end is an abutment on the bank rather than a core).
// The three kinds (a venue's bridges entry names one; see bridge()): deck depth, least walkway headroom, roof plate,
// how far the support's head reaches either side of its centre, and where the deck ends behind the support.
const BRIDGE = {
  modern: { deck: 0.95, walk: 2.7, roof: 0.3, head: FB.vee, end: FB.vee + 0.3 },
  classic: { deck: 0.45, walk: 2.3, roof: 0, head: 0.9, end: 1.0 },
  tyre: { deck: 1.0, walk: 2.4, roof: 0, head: 1.3, end: 1.3 },
};
function planBridge(track, s, kind = 'modern') {
  const F = frameAt(track, s), o = {}, { A } = FB, K = BRIDGE[kind];
  const at = (a, l) => pt(F, a, l, 0);
  const inside = (a, l) => { const p = at(a, l); return insideBarrier(track, p[0], p[2], o); };
  const ground = (a, l) => track.toWorld(s + a, l)[1] - F.y;
  const sides = [0, 1].map((side) => {
    const sg = side === 0 ? 1 : -1, wall = track.wall[side][track.nearestIndex(s)];
    // On the GP straight the gallery continues across the entire pit
    // lane into the upper storey. Land on the facade, leaving both the
    // working lane and the through lane clear below the span.
    const bay = track.surveyRoad?.garage;
    if (bay && kind === 'modern') {
      const bearing = sg * (F.lx * bay.lx + F.lz * bay.lz);
      if (bearing > .95) {
        const e = ((bay.x-F.x)*bay.lx + (bay.z-F.z)*bay.lz + 1.24)/bearing;
        const p = at(0, sg * e), u = (p[0]-bay.x)*bay.tx + (p[2]-bay.z)*bay.tz;
        if (e > wall && e < 48 && u > A && u < bay.length-A)
          return { side, sg, wall, pier:e, building:true, ground: l => ground(0,sg*l) };
      }
    }
    // the pier's centre: out from the barrier until the whole footing is FB.back behind it
    let pier = wall + FB.back + FB.foot;
    for (let it = 0; it < 60; it++) {
      let worst = -Infinity;
      for (const a of [-A - 0.1, 0, A + 0.1]) for (const dl of [-FB.foot, 0, FB.foot]) worst = Math.max(worst, inside(a, sg * (pier + dl)));
      if (worst <= -FB.back) break;
      pier += 0.25;
    }
    return { side, sg, wall, pier, ground: (e) => ground(0, sg * e) };
  });
  // the highest ground between the barriers under the deck and its edges
  let top = -Infinity;
  for (let l = -sides[1].pier; l <= sides[0].pier; l += 0.5) for (const a of [-A - 0.15, 0, A + 0.15]) {
    const p = at(a, l);
    track.surface(p[0], p[2], -1, o);
    if (o.wallDist > -0.05 || track.surveyRoad?.pitAt(p[0], p[2])) top = Math.max(top, o.y - F.y);
  }
  const span = sides[0].pier + sides[1].pier - 2 * K.head;
  const walk = Math.max(K.walk, span / 12 - K.deck - K.roof);
  const H0 = top + FB.clear, floor = H0 + K.deck;
  for (const S of sides) {
    if (S.building) { S.end = S.pier; S.pier = null; continue; }
    // where a bank behind the barrier rises to within 1.5 m of the deck the bridge lands on it
    let bank = null;
    for (let e = S.wall + FB.back + 0.6; e <= S.pier + K.head + 9; e += 0.5) if (S.ground(e) >= floor - 1.5) { bank = e; break; }
    if (bank !== null && bank < S.pier + K.end) {
      S.abut = true; S.end = Math.max(bank, S.wall + FB.back + 0.6);
      if (S.end < S.pier + 0.5) S.pier = null;
    } else { S.abut = false; S.end = S.pier + K.end; }
  }
  return { F, s, kind, top, H0, floor, walk, span, depth: K.deck + walk + K.roof, sides };
}

// kind: 'modern', 'classic' or 'tyre' (see the venue's bridges list). By default the stadium section (within 1.2 km
// of the line at the venues of the 2030s) has modern bridges, the rest classic ones.
function bridge(track, scene, s, rect, kind) {
  kind ??= modernVenue(track,s) && Math.abs(track.deltaS(0, s)) < 1200 ? 'modern' : 'classic';
  if (kind === 'classic') return classicBridge(track, scene, planBridge(track, s, kind), rect);
  if (kind === 'tyre') return tyreBridge(track, scene, planBridge(track, s, kind), rect);
  const P = planBridge(track, s, kind), { F, H0, floor, walk } = P, { A } = FB;
  const B = new GeomBuilder(), S = new GeomBuilder(), G = new GeomBuilder();
  const white = [0.8, 0.8, 0.79], tread = [0.5, 0.5, 0.49];
  const L0 = -P.sides[1].end, L1 = P.sides[0].end, roofTop = floor + walk + FB.roof;
  // deck (the bottom chord and floor beams inside it): white sides and soffit, a granite-grey walking surface
  B.box(F, -A, A, L0, L1, H0, floor, SM.PAINT, white, 't');
  B.quad(pt(F, -A, L0, floor), pt(F, A, L0, floor), pt(F, A, L1, floor), pt(F, -A, L1, floor), SM.CONCRETE, tread, UP);
  // a light line along the soffit's centre (downlights over the track at night)
  B.quad(pt(F, -0.12, L0 + 0.5, H0 - 0.01), pt(F, 0.12, L0 + 0.5, H0 - 0.01), pt(F, 0.12, L1 - 0.5, H0 - 0.01), pt(F, -0.12, L1 - 0.5, H0 - 0.01), SM.LAMP, COL.lamp, DOWN, [900, 0, 900, 0]);
  // truss: top chords, verticals and Warren diagonals in the plane of each glass side
  const np = Math.max(2, Math.round((L1 - L0) / 3.2)), pl = (L1 - L0) / np, ht = floor + walk - 0.11;
  for (const a of [-A + 0.08, A - 0.08]) {
    B.beam(pt(F, a, L0, ht), pt(F, a, L1, ht), 0.2, 0.22, 0.22, SM.PAINT, white);
    for (let i = 0; i <= np; i++) {
      const l = L0 + i * pl;
      B.beam(pt(F, a, l, floor), pt(F, a, l, ht), 0.14, 0.14, 0.14, SM.PAINT, white);
      if (i < np) B.beam(pt(F, a, i % 2 ? l : l + pl, floor + 0.05), pt(F, a, i % 2 ? l + pl : l, ht - 0.05), 0.12, 0.12, 0.12, SM.PAINT, white);
    }
  }
  // glass sides (the screens the races need: nothing thrown onto the track), a handrail inside each
  for (const sgA of [-1, 1]) {
    const a = sgA * (A - 0.02);
    for (let i = 0; i < np; i++) {
      const l = L0 + i * pl;
      G.quad(pt(F, a, l, floor), pt(F, a, l + pl, floor), pt(F, a, l + pl, floor + walk - 0.22), pt(F, a, l, floor + walk - 0.22), SM.SCREENGLASS, COL.one, [sgA * F.tx, 0, sgA * F.tz], [0, 0.1, 1.5, 2.1]);   // (a mullion at each vertical only)
    }
    B.beam(pt(F, sgA * (A - 0.2), L0, floor + 1.0), pt(F, sgA * (A - 0.2), L1, floor + 1.0), 0.05, 0.05, 0.05, SM.GALV, COL.pale);
  }
  // roof: a thin white plate over the top chords, a light line under it along the walkway
  B.box(F, -A - 0.25, A + 0.25, L0 - 0.3, L1 + 0.3, floor + walk, roofTop, SM.PAINT, white, '');
  B.quad(pt(F, -0.15, L0, floor + walk - 0.01), pt(F, 0.15, L0, floor + walk - 0.01), pt(F, 0.15, L1, floor + walk - 0.01), pt(F, -0.15, L1, floor + walk - 0.01), SM.LAMP, COL.lamp, DOWN, [2400, 0, 2400, 0]);
  // the LED ribbon on the deck edge, centred over the main span, on both faces
  const lL = P.sides[0].pier ?? P.sides[0].end, lR = -(P.sides[1].pier ?? P.sides[1].end), mid = (lL + lR) / 2;
  const span = Math.min(12.8, lL - lR - 3), sh = span / 16, mat = modernVenue(track,s) ? SM.LED : SM.SIGN;
  for (const a of [-1, 1]) B.sign(pt(F, a * (A + 0.02), mid, (H0 + floor) / 2), [a * F.lx, 0, a * F.lz], span, sh, rect, COL.one, mat);
  // piers, cores, abutments (behind the barriers)
  for (const side of P.sides) bridgeEnd(S, G, F, P, side);
  scene.add(B.mb, true, 'bridge');
  scene.add(S.mb, true, 'bridge-pier');
  scene.add(G.mb, false, 'bridge-glass');
}

// Open steel stairs from a deck end down to the ground, straight out along the bridge's axis: risers of at most
// FB.riser, goings of 0.28 m, a 1.5 m landing after every FB.flight risers, stringers, posts and handrails.
function openStairs(S, F, P, side, col) {
  const { A } = FB, { sg, ground } = side, L = (e) => sg * e;
  let h = P.floor, v = side.end, n = 0, k = 0;
  const g0 = ground(side.end + 6), N = Math.max(1, Math.ceil((P.floor - g0) / FB.riser)), r = (P.floor - g0) / N;
  const run = [];
  while (h > ground(v) + 0.05 && k < 80) {
    if (n === FB.flight) {
      // landing on two posts
      S.box(F, -A, A, Math.min(L(v), L(v + 1.5)), Math.max(L(v), L(v + 1.5)), h - 0.2, h, SM.PAINT, col, '');
      for (const a of [-A + 0.1, A - 0.1]) S.beam(pt(F, a, L(v + 1.4), ground(v + 1.4) - 0.3), pt(F, a, L(v + 1.4), h - 0.2), 0.12, 0.12, 0.12, SM.PAINT, col);
      v += 1.5; n = 0;
    }
    const hn = Math.max(ground(v + 0.28), h - r);
    S.quad(pt(F, -A, L(v), h), pt(F, A, L(v), h), pt(F, A, L(v), hn), pt(F, -A, L(v), hn), SM.GALV, COL.pale, [sg * F.lx, 0, sg * F.lz]);
    S.quad(pt(F, -A, L(v), hn), pt(F, A, L(v), hn), pt(F, A, L(v + 0.28), hn), pt(F, -A, L(v + 0.28), hn), SM.GALV, COL.pale, UP);
    run.push([v, h]);
    h = hn; v += 0.28; n++; k++;
  }
  // stringers and handrails, flight by flight (along the treads' nosings)
  for (const a of [-A - 0.04, A + 0.04]) for (let i = 0; i + 1 < run.length; i++) {
    const [v0, h0] = run[i], [v1, h1] = run[i + 1];
    if (v1 - v0 > 0.5) continue;
    S.beam(pt(F, a, L(v0), h0 - 0.15), pt(F, a, L(v1), h1 - 0.15), 0.06, 0.3, 0.3, SM.PAINT, col);
    S.beam(pt(F, a, L(v0), h0 + 1.0), pt(F, a, L(v1), h1 + 1.0), 0.05, 0.05, 0.05, SM.GALV, COL.pale);
  }
  const p = pt(F, 0, L(side.end + 5), 0); addKeepOut(p[0], p[2], 7);
}

// A classic circuit footbridge (the forests of Spa, the Nordschleife): an open steel Warren through-truss on a braced
// steel trestle behind each barrier, mesh screens along the walkway, open stairs down each side, and a printed board
// on each face of the truss toward the traffic.
function classicBridge(track, scene, P, rect) {
  const { F, H0, floor, walk } = P, { A } = FB, B = new GeomBuilder(), S = new GeomBuilder(), M = new GeomBuilder();
  const paint = [0.07, 0.1, 0.085], L0 = -P.sides[1].end, L1 = P.sides[0].end, top = floor + walk;
  B.box(F, -A, A, L0, L1, H0, floor, SM.CONCRETE, COL.concrete, '');
  const np = Math.max(2, Math.round((L1 - L0) / 2.5)), pl = (L1 - L0) / np;
  for (const a of [-A - 0.12, A + 0.12]) {
    for (const h of [floor - 0.1, top]) B.beam(pt(F, a, L0, h), pt(F, a, L1, h), 0.24, 0.3, 0.3, SM.PAINT, paint);
    for (let i = 0; i <= np; i++) {
      const l = L0 + i * pl;
      B.beam(pt(F, a, l, floor - 0.1), pt(F, a, l, top), 0.14, 0.14, 0.14, SM.PAINT, paint);
      if (i < np) B.beam(pt(F, a, l, i % 2 ? top : floor - 0.1), pt(F, a, l + pl, i % 2 ? floor - 0.1 : top), 0.14, 0.14, 0.14, SM.PAINT, paint);
    }
    // mesh screen on the inside of the truss, to the top chord
    M.quad(pt(F, a * 0.93, L0, floor), pt(F, a * 0.93, L1, floor), pt(F, a * 0.93, L1, top), pt(F, a * 0.93, L0, top), SM.FENCE, COL.one, [Math.sign(a) * F.tx, 0, Math.sign(a) * F.tz]);
  }
  for (let i = 0; i <= np; i += 2) B.beam(pt(F, -A - 0.12, L0 + i * pl, top), pt(F, A + 0.12, L0 + i * pl, top), 0.12, 0.12, 0.12, SM.PAINT, paint);
  // the board, hung on the truss over the middle of the span
  const lL = P.sides[0].pier ?? P.sides[0].end, lR = -(P.sides[1].pier ?? P.sides[1].end), mid = (lL + lR) / 2;
  const span = Math.min(14, lL - lR - 4), sh = span / 16;
  for (const a of [-1, 1]) {
    B.box(F, a < 0 ? -A - 0.3 : A + 0.22, a < 0 ? -A - 0.22 : A + 0.3, mid - span / 2 - 0.1, mid + span / 2 + 0.1, floor + 0.2 - 0.05, floor + 0.2 + sh + 0.05, SM.PAINT, COL.grey, '');
    B.sign(pt(F, a * (A + 0.31), mid, floor + 0.2 + sh / 2), [a * F.lx, 0, a * F.lz], span, sh, rect, COL.one, SM.SIGN);
  }
  for (const side of P.sides) {
    const { sg, ground } = side, L = (e) => sg * e;
    if (side.pier !== null) {
      // braced trestle: four legs on pads, cross-braced on each face, a cross-head under the deck
      const e = side.pier, g = Math.min(ground(e - 0.9), ground(e), ground(e + 0.9));
      for (const a of [-A, A]) for (const d of [-0.9, 0.9]) {
        S.box(F, a - 0.35, a + 0.35, L(e + d) - 0.35, L(e + d) + 0.35, g - 0.6, g + 0.15, SM.CONCRETE, COL.concrete);
        S.beam(pt(F, a, L(e + d), g + 0.15), pt(F, a, L(e + d), H0), 0.2, 0.2, 0.2, SM.PAINT, paint);
      }
      for (let h = g + 0.3; h + 1.0 < H0; h += 1.8) {
        const h1 = Math.min(H0 - 0.1, h + 1.8);
        for (const a of [-A, A]) S.beam(pt(F, a, L(e - 0.9), h), pt(F, a, L(e + 0.9), h1), 0.08, 0.08, 0.08, SM.PAINT, paint);
        for (const d of [-0.9, 0.9]) S.beam(pt(F, -A, L(e + d), h), pt(F, A, L(e + d), h1), 0.08, 0.08, 0.08, SM.PAINT, paint);
      }
      S.box(F, -A - 0.2, A + 0.2, Math.min(L(e - 1.1), L(e + 1.1)), Math.max(L(e - 1.1), L(e + 1.1)), H0 - 0.4, H0, SM.PAINT, paint, '');
      const p = pt(F, 0, L(e), 0); addKeepOut(p[0], p[2], 4);
    }
    if (side.abut) bridgeEnd(S, M, F, P, side, false);
    else openStairs(S, F, P, side, paint);
  }
  scene.add(B.mb, true, 'bridge');
  scene.add(S.mb, true, 'bridge-pier');
  scene.add(M.mb, false, 'bridge-glass');
}

// The tyre bridge of Le Mans (the Dunlop bridge over the crest after the first chicane): the walkway inside a giant
// tyre's arc, its sidewalls toward the traffic carrying the lettering over a coloured band, its tread on the arc's
// back, carried on a square white pylon behind the barrier at each end, open stairs down behind the pylons.
function tyreBridge(track, scene, P, rect) {
  const { F, H0 } = P, B = new GeomBuilder(), S = new GeomBuilder(), M = new GeomBuilder();
  const W = 1.9, sideL = P.sides[0], sideR = P.sides[1];
  const eL = (sideL.pier ?? sideL.end) + 1.3, eR = (sideR.pier ?? sideR.end) + 1.3, half = (eL + eR) / 2, mid = (eL - eR) / 2;
  const rise = Math.max(4.5, 0.2 * half * 2), N = 28;
  // arcs (l from -eR to eL): the tread's crown and the underside, which rises a little toward the middle
  const crown = (t) => { const x = (t - 0.5) * 2; return H0 + 0.6 + rise * (1 - x * x); };
  const under = (t) => { const x = (t - 0.5) * 2; return H0 + 0.7 * (1 - x * x); };
  const lAt = (t) => -eR + (eL + eR) * t;
  const rubber = [0.035, 0.036, 0.04], band = lin('#e9b51f');
  for (let i = 0; i < N; i++) {
    const t0 = i / N, t1 = (i + 1) / N, l0 = lAt(t0), l1 = lAt(t1), c0 = crown(t0), c1 = crown(t1), u0 = under(t0), u1 = under(t1);
    for (const a of [-W, W]) {
      const n = [Math.sign(a) * F.tx, 0, Math.sign(a) * F.tz];
      B.quad(pt(F, a, l0, u0 + 1.0), pt(F, a, l1, u1 + 1.0), pt(F, a, l1, c1), pt(F, a, l0, c0), SM.RUBBER, rubber, n);
      B.quad(pt(F, a, l0, u0), pt(F, a, l1, u1), pt(F, a, l1, u1 + 1.0), pt(F, a, l0, u0 + 1.0), SM.PAINT, band, n);
      // tread blocks showing over the sidewall's shoulder
      if (i % 2 === 0) B.quad(pt(F, a * 1.01, l0, c0 - 0.05), pt(F, a * 1.01, l1, c1 - 0.05), pt(F, a * 1.01, l1, c1 - 0.7), pt(F, a * 1.01, l0, c0 - 0.5), SM.RUBBER, [0.012, 0.012, 0.014], n);
    }
    B.quad(pt(F, -W, l0, c0), pt(F, W, l0, c0), pt(F, W, l1, c1), pt(F, -W, l1, c1), SM.RUBBER, rubber, UP);
    B.quad(pt(F, -W, l0, u0), pt(F, W, l0, u0), pt(F, W, l1, u1), pt(F, -W, l1, u1), SM.PAINT, rubber, DOWN);
  }
  for (const [l, t] of [[-eR, 0], [eL, 1]]) B.quad(pt(F, -W, l, under(t)), pt(F, W, l, under(t)), pt(F, W, l, crown(t)), pt(F, -W, l, crown(t)), SM.RUBBER, rubber, [Math.sign(l) * F.lx, 0, Math.sign(l) * F.lz]);
  // lettering on each sidewall, over the band
  const sw = Math.min(0.62 * (eL + eR), 22), sh = sw / 16;
  for (const a of [-1, 1]) B.sign(pt(F, a * (W + 0.03), mid, crown(0.5) - (crown(0.5) - under(0.5) - 1.0) * 0.55), [a * F.lx, 0, a * F.lz], sw, Math.min(sh * 2.2, rise * 0.45), rect, COL.one, SM.SIGN);
  for (const side of P.sides) {
    const { sg, ground } = side, L = (e) => sg * e;
    if (side.pier !== null) {
      const e = side.pier, g = Math.min(ground(e - 1.3), ground(e), ground(e + 1.3));
      S.box(F, -1.6, 1.6, Math.min(L(e - 1.3), L(e + 1.3)), Math.max(L(e - 1.3), L(e + 1.3)), g - 0.6, H0 + 0.2, SM.CONCRETE, [0.86, 0.86, 0.85]);
      const p = pt(F, 0, L(e), 0); addKeepOut(p[0], p[2], 5);
    }
    if (side.abut) bridgeEnd(S, M, F, { ...P, floor: H0 + 1.0 }, side, false);
    else openStairs(S, F, { ...P, floor: H0 + 1.0 }, { ...side, end: side.end + 0.1 }, [0.2, 0.2, 0.21]);
  }
  scene.add(B.mb, true, 'bridge');
  scene.add(S.mb, true, 'bridge-pier');
  scene.add(M.mb, false, 'bridge-glass');
}

// One end of a footbridge: the V-pier on its footing and the open stair-and-lift core, or the abutment on the bank.
function bridgeEnd(S, G, F, P, side, vpier = true) {
  if (side.building) return;
  const { A } = FB, { sg, ground } = side, { H0, floor, walk } = P, white = [0.8, 0.8, 0.79], steel = [0.24, 0.25, 0.27], tread = [0.5, 0.5, 0.49];
  const L = (e) => sg * e;                                         // signed lateral offset of a distance out from the centreline
  const box = (a0, a1, e0, e1, h0, h1, mat, col, skip) => S.box(F, a0, a1, Math.min(L(e0), L(e1)), Math.max(L(e0), L(e1)), h0, h1, mat, col, skip);
  const keep = (e, r) => { const p = pt(F, 0, L(e), 0); addKeepOut(p[0], p[2], r); };
  if (vpier && side.pier !== null) {
    // V-pier: two legs either side of the deck from one footing, their heads under the soffit FB.vee either way
    const e = side.pier, g = Math.min(ground(e - FB.foot), ground(e), ground(e + FB.foot));
    box(-A - 0.1, A + 0.1, e - FB.foot, e + FB.foot, g - 0.8, g + 0.3, SM.CONCRETE, COL.concrete);
    for (const a of [-(A - 0.35), A - 0.35]) for (const d of [-FB.vee, FB.vee]) S.beam(pt(F, a, L(e), g + 0.3), pt(F, a, L(e + d), H0 + 0.05), 0.36, 0.36, 0.3, SM.PAINT, white);
    keep(e, 4);
  }
  if (side.abut) {
    // abutment on the bank: a concrete seat under the deck end, a landing and steps down to the path behind
    const e = side.end, g = ground(e);
    box(-A - 0.3, A + 0.3, e - 0.6, e + 0.6, g - 1.2, floor, SM.CONCRETE, COL.concrete);
    let h = floor, k = 0;
    for (let v = e + 0.6; h > ground(v) + 0.05 && k < 30; v += FB.going, k++) {
      const gv = ground(v);
      h = Math.max(gv, h - FB.riser);
      box(-A, A, v, v + FB.going + 0.02, gv - 0.5, h, SM.CONCRETE, COL.concrete);
    }
    keep(e + 2, 5);
    return;
  }
  // core: the deck lands on the top landing (v from 0 to FB.land); two lanes of switchback flights between it and a
  // far landing, the lift shaft beside the top landing; glazed on all sides under a roof level with the walkway's
  const ci = side.end;
  let g = Infinity;
  for (let v = 0; v <= 7; v += 1) g = Math.min(g, ground(ci + v));
  const N0 = Math.max(1, Math.ceil((floor - g) / FB.riser)), nf = Math.ceil(N0 / FB.flight), n = Math.ceil(N0 / nf);
  const run = n * FB.going, vd = FB.land + run + FB.land - 0.2;
  const r = (floor - g) / (nf * n);                               // the risers: at most FB.riser
  const V = (v) => ci + v;
  box(-3.4, 3.4, V(-0.2), V(vd + 0.2), g - 0.6, g + 0.08, SM.CONCRETE, COL.concrete);
  // frame and roof
  for (const a of [-3.2, 3.2]) for (const v of [0, vd]) box(a - 0.12, a + 0.12, V(v) - 0.12, V(v) + 0.12, g, floor + walk, SM.PAINT, white);
  box(-3.45, 3.45, V(-0.25), V(vd + 0.25), floor + walk, floor + walk + FB.roof, SM.PAINT, white, '');
  // lift shaft (dark, with its overrun above the roof)
  box(1.05, 3.05, V(0.35), V(2.75), g, floor + walk + 0.9, SM.CLAD, [0.13, 0.135, 0.15]);
  // top landing (the deck's floor carried on into the core), turn landings, flights
  box(-3.05, 1.0, V(0), V(FB.land), floor - 0.3, floor, SM.CONCRETE, tread);
  const lanes = [[-1.0, 0.85], [-3.0, -1.15]];
  for (let k = 0; k < nf; k++) {
    const hA = floor - k * n * r, hB = hA - n * r, out = k % 2 === 0, [u0, u1] = lanes[k % 2];
    const vA = out ? FB.land : FB.land + run, dv = out ? FB.going : -FB.going;
    for (let i = 0; i < n; i++) {
      const v0 = vA + i * dv, v1 = v0 + dv, h = hA - (i + 1) * r;
      S.quad(pt(F, u0, L(V(v0)), h + r), pt(F, u1, L(V(v0)), h + r), pt(F, u1, L(V(v0)), h), pt(F, u0, L(V(v0)), h), SM.CONCRETE, tread, [sg * Math.sign(dv) * F.lx, 0, sg * Math.sign(dv) * F.lz]);
      S.quad(pt(F, u0, L(V(v0)), h), pt(F, u1, L(V(v0)), h), pt(F, u1, L(V(v1)), h), pt(F, u0, L(V(v1)), h), SM.CONCRETE, tread, UP);
    }
    const vB = vA + n * dv;
    S.quad(pt(F, u0, L(V(vA)), hA - 0.35), pt(F, u1, L(V(vA)), hA - 0.35), pt(F, u1, L(V(vB)), hB - 0.35), pt(F, u0, L(V(vB)), hB - 0.35), SM.PAINT, COL.pale, DOWN);
    for (const u of [u0, u1]) S.beam(pt(F, u, L(V(vA)), hA - 0.15), pt(F, u, L(V(vB)), hB - 0.15), 0.06, 0.36, 0.36, SM.PAINT, steel);
    if (k < nf - 1) {
      const far = out, v0 = far ? FB.land + run : 0, v1 = far ? vd : FB.land;
      box(-3.05, 0.85, V(v0), V(v1), hB - 0.3, hB, SM.CONCRETE, tread);
    }
  }
  // glazing: the two long sides and the far end full height, the track-side end around the walkway
  const gl = (p0, p1, p2, p3, hint) => G.quad(p0, p1, p2, p3, SM.SCREENGLASS, COL.one, hint);
  for (const a of [-3.2, 3.2]) gl(pt(F, a, L(V(0)), g + 0.08), pt(F, a, L(V(vd)), g + 0.08), pt(F, a, L(V(vd)), floor + walk), pt(F, a, L(V(0)), floor + walk), [Math.sign(a) * F.tx, 0, Math.sign(a) * F.tz]);
  const outN = [sg * F.lx, 0, sg * F.lz], inN = [-sg * F.lx, 0, -sg * F.lz];
  gl(pt(F, -3.2, L(V(vd)), g + 0.08), pt(F, 3.2, L(V(vd)), g + 0.08), pt(F, 3.2, L(V(vd)), floor + walk), pt(F, -3.2, L(V(vd)), floor + walk), outN);
  gl(pt(F, -3.2, L(V(0)), g + 0.08), pt(F, 3.2, L(V(0)), g + 0.08), pt(F, 3.2, L(V(0)), H0), pt(F, -3.2, L(V(0)), H0), inN);
  for (const [a0, a1] of [[-3.2, -A], [A, 3.2]]) gl(pt(F, a0, L(V(0)), H0), pt(F, a1, L(V(0)), H0), pt(F, a1, L(V(0)), floor + walk), pt(F, a0, L(V(0)), floor + walk), inN);
  keep(ci + vd / 2, 7);
}

// A corner stand `gap` metres behind the barrier line: at the venues of the 2030s a permanent stand under a roof (see
// permanentKind in grandstands.js) where it has ten rows or more, otherwise an open stand on scaffolding.
function cornerStand(track, scene, lights, s, side, gap, length, rows, along=0) {
  const K = KINDS[rows] || (modernVenue(track,s) && rows >= 10 ? permanentKind(rows) : scaffoldKind(rows));
  const wall = track.wall[side][track.nearestIndex(s)];
  let F = shift(frameAt(track, s, side === 1), along, wall + gap, 0);
  F.y = track.toWorld(s, (side === 0 ? 1 : -1) * (wall + gap))[1];
  if (track.surveyRoad) {
    // A long, straight stand can clear the wall at its centre and cross the runoff at its ends.
    const pts = [], count = Math.ceil(length / 2);
    for (let i = 0; i <= count; i++) for (const l of [0, K.depth / 2, K.depth]) pts.push([length * (i / count - 0.5), l, gap]);
    const clear = clearBarrier(track, F, pts);
    if (!clear.ok) return;
    F = clear.F;
    // A stand between two roads must clear both over its entire depth.
    for (let i=0; i<=count; i++) for (let d=0; d<=K.depth+1; d+=2) {
      const a=length*(i/count-.5);
      if (track.surveyRoad.pitAt(F.x+F.tx*a+F.lx*d, F.z+F.tz*a+F.lz*d, null, 2)) return;
    }
    const contact = {};
    const ground = a => {
      track.surveyRoad.land(F.x+a*F.tx,F.z+a*F.tz,contact);
      return contact.y;
    };
    const from=ground(-length/2), to=ground(length/2);
    F.y=(from+to)/2; F.gy=(to-from)/length;
  }
  const stand = straightStand(F,-length/2,length/2,0,K,'stand',side ? -1 : 1);
  if (stadiumAt(track,s)) stand.venue=track.id;
  buildStand(scene, stand.venue ? lights : [], stand, (((s | 0) % 97) + 97) % 97);
  addKeepOut(F.x + F.lx * K.depth * 0.5, F.z + F.lz * K.depth * 0.5, length * 0.5 + 8);
}

// The venues of the 2030s: permanent circuits rebuilt for the decade (stands under knife-edge roofs, LED fascia
// ribbons, marshal posts with light panels). The Nordschleife keeps its posts in the forest as they were.
function modernVenue(track, s=0) { return !track.surveyRoad || stadiumAt(track,s); }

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

function marshalPost(track, scene, B, FM, s, side) {
  const modern = modernVenue(track,s);
  const W = wallFrame(track, s, side, 1.6, modern ? [[-1.95, -0.18], [-1.55, -0.75], [1.55, -0.75], [-1.55, 2.45], [1.55, 2.45]] : [[-1.2, -0.1], [1.2, -0.1], [-1.2, 2.3], [1.2, 2.3]]);
  if (!W) return;
  const { F } = W;
  const staff = new GeomBuilder(1024, 3072);
  marshalCrew(staff, F, s, modern);
  scene.add(staff.mb, false, 'marshals', { near: 145 });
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
    flagPanel(B,F,ap,.3,3.18,.84);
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
  const fronts=buildBarriers(track,scene);
  fronts.forEach((row,i) => enduranceBoxes(scene,row,i===0));
  if (V.grandstand) mainGrandstand(track, scene, lights, V);
  if (V.pits) pitComplex(track, scene, lights, V);
  // and opposite the pits, where no grandstand roof carries floods (the back of the grid to the pit entry): masts
  if (V.pits && V.grandstand) for (let a = V.grandstand.a0 - 22; a > V.pits.lane[0] - 30; a -= 44) mast(track, scene, lights, a, 0, 4.5, 26, 700000);
  stadiumSignals(track,scene);
  const startLamps = startGantry(track, scene);
  // bridges: [position, sign, kind?]; a position is a lap reference or { at: [x, z] } (a surveyed crossing); kind as
  // in bridge(): 'modern', 'classic' or 'tyre'
  for (const [ref, sign, kind] of V.bridges) bridge(track, scene, Array.isArray(ref.at) ? trackCoords(track, ...ref.at).s : S(ref), SIGNS[sign], kind);
  // overhead portals: [position, clearance (m, optional)]; a position as for bridges
  for (const [ref, clear] of V.gantries || []) portal(track, scene, Array.isArray(ref.at) ? trackCoords(track, ...ref.at).s : S(ref), clear);
  // corner stands: [position, side (0 left, 1 right), gap behind the barrier, length, rows]
  for (const [ref, ...st] of V.stands || []) cornerStand(track, scene, lights, S(ref), ...st);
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
  for (let s = V.marshal.from, k = 0; s < track.length - 150; s += V.marshal.every, k++) marshalPost(track, scene, misc, miscFence, s, k % 2);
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

export { buildTrackside, buildBarriers, barrierLinks, bridge, planBridge, FB };
