// Trackside: barriers along the whole circuit and the built venue — main grandstand, pit complex, start gantry,
// bridges, corner stands, floodlight masts, marshal posts, chalets, sponsor and distance boards.
// Everything is generated into world-space static meshes (see src/render/static.js for the materials).
import { finish } from '../../core/pieces.js';
import { stadiumSignals, flagPanel, timingStations, accents, controlTower } from './stadium.js';
import { pitBuilding } from './pitbuilding.js';
import { SM } from '../../render/static.js';
import { BARRIER } from '../track/track.js';
import { SIGNS } from './signs.js';
import { walk, taper, bladePortal, ledMast, brakePylon, marshalPod, transporter } from './kit.js';
import { marshalCrew } from './crew.js';
import { garageBays, enduranceBoxes } from './garages.js';
import { addKeepOut } from '../terrain/terraingen.js';
import { prepareFootprint, spansAt } from './footprints.js';
import { carParks, hospitality } from './venuelife.js';
import { commandWall } from './pitwall.js';
import { buildStand } from './grandstands.js';
import { planLodge, stadiumAt, insideBarrier, frameAt, shift, clearBarrier, modernVenue, venueStands } from './placing.js';
import { buildLodge } from './lodge.js';
import { UP, DOWN, hash, lin, pt, GeomBuilder } from '../geom.js';
import { TEAMS } from '../../game/teams.js';
import { illuminance } from '../../render/lights.js';

const COL = {
  one: [1, 1, 1], concrete: [0.95, 0.94, 0.92], pale: [0.72, 0.72, 0.7], white: [0.74, 0.74, 0.72], night: lin('#101a30'), coral: lin('#ff6a45'),
  dark: [0.02, 0.02, 0.024], grey: [0.2, 0.2, 0.21], steel: [0.36, 0.37, 0.39], roof: [0.05, 0.06, 0.08],
  post: [0.04, 0.042, 0.046], pier: [0.74, 0.745, 0.75], door: [0.115, 0.12, 0.13],
  lamp: [1.0, 0.96, 0.9], wood: [0.9, 0.78, 0.62], stone: [0.55, 0.54, 0.52], tarmac: [0.85, 0.85, 0.87],
};

// ---- barriers ---------------------------------------------------------------------------------------------------
// Profiles in (q, h): q metres from the barrier line toward the track, h above the ground; listed up the track face,
// over the top and down the back so the outward normal is (dh, -dq).
// The wall: a slip-formed face that leans back a hand's breadth, a shadow gap, and a coping that stands out over both
// sides. (static.js paints it by the distance up this line: SM.BARRIER.)
const WALL_PTS = [[0, 0], [-0.04, 0.88], [-0.085, 0.9], [-0.015, 0.935], [-0.015, 1.04], [-0.05, 1.075], [-0.55, 1.075], [-0.585, 1.04], [-0.585, 0.93], [-0.54, 0.9], [-0.6, 0]];
// The catch fence's line, one curve from the coping up and over toward the track; and the clear screens of a pit wall.
const FENCE_LINE = [[-0.3, 1.07], [-0.33, 2.05], [-0.3, 2.75], [-0.19, 3.3], [0.01, 3.72], [0.3, 4.0]];
const SCREEN_TOP = 2.5;
const PROFILES = {
  [BARRIER.ARMCO]: [
    { mat: SM.RAIL, col: COL.one, pts: [[-0.085, 0.27], [-0.07, 0.285], [-0.022, 0.33], [-0.022, 0.35], [-0.07, 0.4], [-0.07, 0.42], [-0.022, 0.47], [-0.022, 0.49], [-0.07, 0.535], [-0.085, 0.55]] },
    { mat: SM.RAIL, col: COL.one, pts: [[-0.085, 0.59], [-0.07, 0.605], [-0.022, 0.65], [-0.022, 0.67], [-0.07, 0.72], [-0.07, 0.74], [-0.022, 0.79], [-0.022, 0.81], [-0.07, 0.855], [-0.085, 0.87]] },
  ],
  [BARRIER.WALL]: [{ mat: SM.BARRIER, col: COL.concrete, pts: WALL_PTS }],
  [BARRIER.WALL_FENCE]: [{ mat: SM.BARRIER, col: COL.concrete, pts: WALL_PTS }, { mat: SM.FENCE, col: COL.one, pts: FENCE_LINE, mesh: true }],
  [BARRIER.PITWALL]: [{ mat: SM.BARRIER, col: COL.concrete, pts: WALL_PTS }, { mat: SM.PANE, col: COL.one, pts: [[-0.3, 1.1], [-0.3, SCREEN_TOP]], mesh: true }],
  [BARRIER.TIRES]: [
    // (each face a run of its own: the reduced mesh and the footings take them one by one)
    { mat: SM.BELT, col: null, pts: [[0, 0], [0, 0.9]] },
    { mat: SM.BELT, col: null, pts: [[0, 0.9], [-0.035, 0.985]] },
    { mat: SM.BELT, col: null, pts: [[-0.035, 0.985], [-0.12, 1.02]] },
    { mat: SM.BELT, col: null, pts: [[-0.12, 1.02], [-0.84, 1.02]] },
    { mat: SM.BELT, col: null, pts: [[-0.84, 1.02], [-0.92, 0.94]] },
    { mat: SM.BELT, col: null, pts: [[-0.92, 0.94], [-0.92, 0]] },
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
  [BARRIER.TIRES]: { mat: SM.BELT, col: null, pts: [[0, 0], [0, 0.9], [-0.035, 0.985], [-0.12, 1.02], [-0.84, 1.02], [-0.92, 0.94], [-0.92, 0]] },
};

function station(track, i, side) {
  const n = track.n, k = ((i % n) + n) % n, sg = side === 0 ? 1 : -1;
  const s = k * track.length / n;
  const p = track.toWorld(s, sg * track.wall[side][k]);
  return { x: p[0], y: p[1], z: p[2], tx: track.tx[k], tz: track.tz[k], lx: -sg * track.lx[k], lz: -sg * track.lz[k], s: i, type: track.barType[side][k], side };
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

function buildBarriers(track, scene) { return finish(barriers(track, scene)); }
function* barriers(track, scene) {
  const road=track.surveyRoad, fronts=[];
  if (!road) {
    yield* drawBarrierRuns(track,scene);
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
            yield* drawBarrierRuns(track,scene,run);
          }
          continue;
        }
      }
    }
    yield* drawBarrierRuns(track,scene,points);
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

function* drawBarrierRuns(track,scene,points=null) {
  if (!points && track.barLink.some(links => links.includes(0))) throw new Error('Barrier openings on an authored circuit: '+track.id);
  const n=points ? points.length-1 : track.n, CHUNK=points ? 40 : 104, STEP=points ? 1 : 2;
  const folded=points?null:[foldedStations(track,0),foldedStations(track,1)];
  const point=(i,side)=>points ? points[i] : station(track,i,side);
  const seated = points && CAPS[points[0].type] ? seatedProfiles(track.surveyRoad,points) : null;
  const markers = track.def.venue.delineators;
  for (let c0 = 0; c0 < n; c0 += CHUNK, yield) {
    const solid = new GeomBuilder(), mesh = new GeomBuilder(), boards = new GeomBuilder(), cable = new GeomBuilder();
    // Second index ranges over the same vertices. At a distance, each rail still has its
    // own silhouette and gap, while the corrugations, brackets and posts are subpixel.
    const distant = [], signs = [];
    const end = Math.min(c0 + CHUNK, n);
    for (let side = 0; side < 2; side++) {
      if (points && points[0].side!==side) continue;
      const fold=points ? () => false : (i) => folded[side][((i % n) + n) % n];
      // a tyre-wall board from station i to i + 6
      const board = (i) => {
        if (points) return false;
        for (let j = i; j <= i + 6; j++) if (fold(j)) return false;
        const a = station(track, i, side), c = station(track, i + 6, side), o = {};
        return a.type === BARRIER.TIRES && c.type === BARRIER.TIRES && ![a, c].some((S) => inRunoff(track, S.x - S.lx * 1.6, S.z - S.lz * 1.6, S.lx, S.lz, o));
      };
      // energy-absorbing blocks (the homologated polyethylene barriers, Tecpro): pale, with a pair in the circuit's
      // colour every 12 m to mark the edge at speed (beltTint)
      const blocks = () => accents[track.id] || COL.coral;
      // the barrier from station S to station T (one or two on), cut where it enters a fold; where its run starts
      // (capS) or ends (capT), a solid barrier is closed by its end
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
          if (pr.mat === SM.BARRIER) { span(0, 5); span(5, 6); span(6, 10); }
          else span(0, pr.pts.length - 1);
        }
        const cap = seated?.cap ?? CAPS[S.type];
        if (!cap) return;
        for (const [E, dir] of [[capS && P === S && P, -1], [capT && Q === T && Q, 1]]) {
          if (!E) continue;
          const mb = solid.mb, m = cap.mat / 255, col = cap.col || blocks(E);
          const vx = ([q, h]) => mb.vertex(E.x + E.lx * q, E.y + h, E.z + E.lz * q, dir * E.tx, 0, dir * E.tz, E.along ?? E.s, h, col[0], col[1], col[2], m);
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
        piece(A, B, points && A.s === 0, points && i === n);
        // posts (none at a run's end where the barrier steps out: the foot plate would stand in the step)
        const W = track.wall[side], k = ((A.s % n) + n) % n, stepped = Math.abs(W[(k + 1) % n] - W[k]) > 1 || Math.abs(W[(k + n - 1) % n] - W[k]) > 1;
        if (points || (A.s % 4 === 0 && !fa && !stepped)) {
          if (type === BARRIER.ARMCO) {
            // an I-section post behind the rails with a spacer block at each rail (the flanges cover the web's edges)
            solid.box(A, -0.05, 0.05, -0.2, -0.19, -0.3, 0.92, SM.GALV, COL.pale, 'bt');
            solid.box(A, -0.05, 0.05, -0.11, -0.1, -0.3, 0.92, SM.GALV, COL.pale, 'bt');
            solid.box(A, -0.006, 0.006, -0.19, -0.11, -0.3, 0.92, SM.GALV, COL.pale, 'btnf');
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
            // both stand on a shoe bolted to the coping
            solid.box(A, -0.13, 0.13, -0.44, -0.2, 1.07, 1.1, SM.GALV, COL.steel);
            if (type === BARRIER.PITWALL) {
              // the screens' slim uprights and the rail that caps them
              solid.box(A, -0.02, 0.02, -0.37, -0.31, 1.1, SCREEN_TOP + 0.02, SM.PAINT, COL.pier, 'bt');
              for (const h of [1.12, SCREEN_TOP]) solid.beam(pt(A, 0, -0.3, h), pt(B, 0, -0.3, h), 0.05, 0.04, 0.04, SM.PAINT, COL.pier);
            } else {
              // a blade that follows the fence's curve on its outer side, tapering from the shoe to the tip
              const n = FENCE_LINE.length - 1, back = FENCE_LINE.map(([q, h], k) => {
                const [q0, h0] = FENCE_LINE[Math.max(0, k - 1)], [q1, h1] = FENCE_LINE[Math.min(n, k + 1)], len = Math.hypot(q1 - q0, h1 - h0), d = 0.17 - 0.12 * k / n;
                return [q - (h1 - h0) / len * d, h + (q1 - q0) / len * d];
              });
              const edge = (L, a, o = 0) => L.map(([q, h]) => pt(A, a, q - o, h)), w = 0.024;
              for (const [a, sg] of [[-w, -1], [w, 1]]) solid.skin([edge(FENCE_LINE, a, 0.012), edge(back, a)], SM.PAINT, COL.pier, [A.tx * sg, 0, A.tz * sg]);
              solid.skin([edge(FENCE_LINE, -w, 0.012), edge(FENCE_LINE, w, 0.012)], SM.PAINT, COL.pier, [A.lx, 0, A.lz]);
              solid.skin([edge(back, -w), edge(back, w)], SM.PAINT, COL.pier, [-A.lx, 0, -A.lz]);
              // The cable along its tip. It casts no shadow: 4 m up, the sun's own width blurs that of a 30 mm cable to next to
              // nothing, while the shadow map drew it as a dark crumbling line down the middle of the road.
              cable.beam(pt(A, 0, 0.29, 3.99), pt(B, 0, 0.29, 3.99), 0.03, 0.03, 0.03, SM.GALV, COL.pale);
            }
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
    scene.add(cable.mb, false, 'fence-cable');
    scene.add(mesh.mb, false, 'fence', null, true);
    scene.add(boards.mb, true, 'boards', { distant: signs });
  }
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

// Every stand of the circuit (see placing.js), built where it was planned.
function* stands(track, scene, lights) {
  for (const { B, seed, lit, clear } of venueStands(track)) {
    buildStand(scene, lit ? lights : [], B, seed);
    for (const c of clear || []) addKeepOut(...c);
    yield;
  }
}

function pitComplex(track, scene, lights, V) {
  const garage = track.surveyRoad?.garage;
  const [p0, p1] = V.pits.lane;
  const a0 = garage ? 0 : V.pits.a0, a1 = garage ? garage.length : V.pits.a1;
  // Local bay geometry has its first pier at lateral coordinate 27.
  const F = garage ? shift(garage, 0, -27) : frameAt(track, 0, true);
  const B = new GeomBuilder(), glass = new GeomBuilder(), toTrack = [-F.lx, 0, -F.lz];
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
  const display = modernVenue(track) ? SM.LED : SM.SIGN;
  if (garage) timingStations(track,scene,bays,bw,display);
  garageBays(scene, B, lights, walk(F), a0, bays, bw);
  // (surveyed circuits: on the strip between the surveyed walls, see timingStations)
  if (!garage) {
    const W = { shell: new GeomBuilder(), detail: new GeomBuilder() }, G = track.def.startGrid.gantry;
    const flush = () => { scene.add(W.shell.mb, true, 'timing'); scene.add(W.detail.mb, false, 'timing-crew', { near: 104 }); W.shell = new GeomBuilder(); W.detail = new GeomBuilder(); };
    commandWall(F, () => ({ front: 10.1, back: 13.0, y: F.y + 0.06 }), a0 + 1.5, a1 - 1.5, W, { id: track.id, display, bays, bw, start: a0, clear: [G, 2.6], flush });
    flush();
  }
  B.box(F, a1 - 0.45, a1 + 0.45, 27, 28, 0, 4.4, SM.CLAD, COL.pier);
  B.occ = 0.35;
  B.quad(pt(F, a0, 28, 4.4), pt(F, a1, 28, 4.4), pt(F, a1, 34, 4.4), pt(F, a0, 34, 4.4), SM.PAINT, COL.grey, DOWN);
  B.occ = 0.25;
  B.quad(pt(F, a0, 27.2, 0.035), pt(F, a1, 27.2, 0.035), pt(F, a1, 34, 0.035), pt(F, a0, 34, 0.035), SM.CONCRETE, COL.pale, UP);
  B.occ = 0;
  // the building over them, and the pit lane's light from the underside over it
  const flood = pitBuilding(B, glass, F, a0, a1, bays, { id: track.id, tower: V.pits.tower !== false, storeys: V.pits.storeys || 1, display });
  for (let a = a0 + 8; a < a1; a += 22.5) lights.push({ pos: pt(F, a, 24.4, 9.2), at: pt(F, a, 16, 0), color: [1.0, 0.95, 0.88], cd: 70000, range: 36, outer: 68 });
  // race control
  if (V.pits.tower === 'round') {
    controlTower(B, F, a1 + 10);
  } else if (V.pits.tower !== false) {
    // A slim glazed tower with rounded corners at the building's end, rising above the roof beside it. Race
    // control is the pearl-lipped lantern at its top, its glass leaning out over the line.
    const T0 = a1 + 0.8, T1 = a1 + 18.7, H = 22, m = (T0 + T1) / 2, hw = (T1 - T0) / 2, N = 5;
    const plan = (g, front) => {                       // a rounded rectangle, grown by g, its front at l = front
      const x = hw + g, l0 = front, l1 = 45 + g, r = 3.2, out = [];
      for (const [cx, cl, t0] of [[-x + r, l1 - r, 1], [-x + r, l0 + r, 2], [x - r, l0 + r, 3], [x - r, l1 - r, 4]]) for (let i = 0; i <= N; i++) {
        const t = (t0 + i / N) * Math.PI / 2;
        out.push([m + cx + r * Math.cos(t), cl + r * Math.sin(t)]);
      }
      return out;
    };
    // (sides of one storey band between two plans: a flat pane per step of the plan, each facing out)
    const band = (P0, h0, P1, h1, mat, col, uv) => {
      let run = 0;
      for (let i = 0; i + 1 < P0.length; i++) {
        const [a, l] = P0[i], [c, d] = P0[i + 1], w = Math.hypot(c - a, d - l), ca = (a + c) / 2 - m, cl = (l + d) / 2 - 37, q = Math.hypot(ca, cl);
        B.quad(pt(F, a, l, h0), pt(F, c, d, h0), pt(F, ...P1[i + 1], h1), pt(F, ...P1[i], h1), mat, col, [(F.tx * ca + F.lx * cl) / q, 0, (F.tz * ca + F.lz * cl) / q], uv && [run, 0, run + w, uv]);
        run += w;
      }
    };
    const cap = (P, h, hint, mat, col) => { for (let i = 0; i + 1 < P.length; i++) B.tri(pt(F, m, 37, h), pt(F, ...P[i], h), pt(F, ...P[i + 1], h), mat, col, hint); };
    const shaft = plan(0, 29), lip = plan(0.35, 27), eye0 = plan(0.1, 27.3), eye1 = plan(0.7, 25.6), roof = plan(1.5, 24.4);
    for (const P of [shaft, lip, eye0, eye1, roof]) P.push(P[0]);
    band(shaft, 0, shaft, H - 6.4, SM.CURTAIN, [0.6, 0.36, 0], H - 6.4);
    band(shaft, H - 6.4, lip, H - 6.2, SM.PAINT, COL.pier); band(lip, H - 6.2, lip, H - 5.6, SM.PAINT, COL.pier); cap(lip, H - 5.6, UP, SM.PAINT, COL.pier);
    band(eye0, H - 5.6, eye1, H, SM.CURTAIN, [0.3, 0.45, 0], 5.6);
    cap(roof, H, DOWN, SM.SOFFIT, COL.pier); band(roof, H, roof, H + 0.28, SM.PAINT, COL.pier); cap(roof, H + 0.28, UP, SM.PAINT, COL.pier);
    B.sign(pt(F, m, 28.94, H - 8.2), [-F.tx, 0, -F.tz], 11, 0.69, SIGNS.circuit);
  }
  // paddock: team transporters
  for (let k = 0, nk = Math.min(20, Math.floor((a1 - a0 - 6) / 17.4)); k < nk; k++) {
    transporter(B, F, a0 + 6 + k * 17.4, 50, (k >> 1) % TEAMS.length);
  }
  // and beyond their lane the teams' hospitality, where the paddock is that deep
  const deep = V.pits.paddock || 78;
  if (deep >= 86) for (let a = a0 + 4, k = 0; a + 13 < a1; a += 17.4, k++) {
    hospitality(B, glass, F, a, 74.5, 13, 9.5, k % TEAMS.length);
    const [x, , z] = pt(F, a + 6.5, 82, 0); addKeepOut(x, z, 17);
  }
  // Night-race floodlighting of the straight (a 2030s LED system lit for television: about a thousand lux on the
  // track, even from the back of the grid to the line): floods set in the roof's underside, one lamp here for every
  // 15 m of them, aimed across the track at its far and near halves in turn so their beams overlap into an even field.
  for (let a = a0 + 4, k = 0; a <= a1 - 4; a += 15, k++) {
    lights.push({ pos: pt(F, a, flood.l - 0.4, flood.h - 0.4), at: pt(F, a, k % 2 ? 1.5 : -4.5, 0), color: [1.0, 0.97, 0.93], cd: 700000, range: 80, outer: 46, inner: 18, radius: 0.5 });
  }
  scene.add(B.mb, true, 'pits');
  scene.add(glass.mb, false, 'pits-glass', null, true);
}

// The circuit's name toward the traffic and the wordmark behind, each on a dark box from h0 to h1 over a beam's face.
function nameBoards(B, F, m, h0, h1, hm, mat) {
  for (const a of [-0.62, 0.5]) B.box(F, a, a + 0.12, m - 8.9, m + 8.9, h0, h1, SM.PAINT, COL.dark, '');
  for (const [sg, rect] of [[-1, SIGNS.circuit], [1, SIGNS.wordmark]]) B.sign(pt(F, sg * 0.63, m, hm), [sg * F.lx, 0, sg * F.lz], 17.6, 1.1, rect, COL.one, mat);
}

// A surveyed overhead portal (venue.gantries; the sign and timing portals over public-road circuits): the blade portal
// (kit.js) on posts 1.1 m behind the barriers, its beam's soffit `clear` m over the highest road surface under it, and
// the circuit's name board on both faces where the beam is long enough to carry it.
function portal(track, scene, s, clear) {
  const F = frameAt(track, s), B = new GeomBuilder(), k = track.nearestIndex(s);
  const lL = track.wall[0][k] + 1.1, lR = -(track.wall[1][k] + 1.1);
  const ground = (l) => track.toWorld(s, l)[1] - F.y;
  let top = -Infinity;
  for (let l = lR + 1.1; l <= lL - 1.1; l += 0.5) for (const a of [-0.6, 0, 0.6]) top = Math.max(top, track.toWorld(s + a, l)[1] - F.y);
  const H0 = top + (clear ?? 6.5), H1 = H0 + 1.2;             // (null in the survey: not measured)
  const [L0, L1] = bladePortal(B, F, lL, lR, H0, H1, ground);
  if (L1 - L0 > 19.5) nameBoards(B, F, (L0 + L1) / 2, H0 + 0.05, H1 - 0.05, (H0 + H1) / 2, SM.SIGN);   // (out on the unlit lap: a display at a venue's brightness would dazzle)
  scene.add(B.mb, true, 'portal');
}

function startGantry(track, scene) {
  if (track.def.startGrid?.gantry == null) return [];
  const gs = track.def.startGrid.gantry, F = frameAt(track, gs), B = new GeomBuilder(), H0 = 7.45, H1 = 9.0, c = COL.night;
  const gk = track.nearestIndex(gs);
  const lL = Math.max(12.4, track.wall[0][gk] + 1.1), lR = -Math.max(10.9, track.wall[1][gk] + 1.1);
  bladePortal(B, F, lL, lR, H0, H1);
  // (at the floodlit venues its faces are LED displays)
  nameBoards(B, F, 0.5, 7.6, 8.9, 8.25, modernVenue(track) ? SM.LED : SM.SIGN);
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
// stair-and-lift core (or, over the pit lane, into the garages' upper storey). A display on the deck edge faces the
// traffic each way (rect: the artwork, from SIGNS; printed on the classic circuits).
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
// 1 right): sg, ground(e) (e metres out from the centreline), pier (e of its centre, or null where a modern bridge's
// deck lands on the garages: building), end (e where the deck ends); lL, lR, mid (the clear span's ends and middle).
// The three kinds (a venue's bridges entry names one; see bridge()): deck depth, least walkway headroom, roof plate,
// how far the support's head reaches either side of its centre, where the deck ends behind the support, its builder.
const BRIDGE = {
  modern: { deck: 0.95, walk: 2.7, roof: 0.3, head: FB.vee, end: FB.vee + 0.3, build: modernBridge },
  classic: { deck: 0.45, walk: 2.3, roof: 0, head: 0.9, end: 1.0, build: classicBridge },
  tyre: { deck: 1.0, walk: 2.4, roof: 0, head: 1.3, end: 1.3, build: tyreBridge },
};
function planBridge(track, s, kind) {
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
          return { sg, pier:e, building:true, ground: l => ground(0,sg*l) };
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
    return { sg, pier, ground: (e) => ground(0, sg * e) };
  });
  // the highest ground between the barriers under the deck and its edges
  let top = -Infinity;
  for (let l = -sides[1].pier; l <= sides[0].pier; l += 0.5) for (const a of [-A - 0.15, 0, A + 0.15]) {
    const p = at(a, l);
    track.surface(p[0], p[2], -1, o);
    if (track.wallGap(p[0], p[2], o) > -0.05 || track.surveyRoad?.pitAt(p[0], p[2])) top = Math.max(top, o.y - F.y);
  }
  const span = sides[0].pier + sides[1].pier - 2 * K.head;
  const walk = Math.max(K.walk, span / 12 - K.deck - K.roof);
  const H0 = top + FB.clear, floor = H0 + K.deck;
  for (const S of sides) {
    if (S.building) { S.end = S.pier; S.pier = null; } else S.end = S.pier + K.end;
  }
  const lL = sides[0].pier ?? sides[0].end, lR = -(sides[1].pier ?? sides[1].end);
  return { F, top, H0, floor, walk, span, depth: K.deck + walk + K.roof, sides, lL, lR, mid: (lL + lR) / 2 };
}

// kind: 'modern', 'classic' or 'tyre' (see the venue's bridges list). Builds the deck, its supports and its screens.
function bridge(track, scene, s, rect, kind) {
  const B = new GeomBuilder(), S = new GeomBuilder(), G = new GeomBuilder();
  BRIDGE[kind].build(B, S, G, planBridge(track, s, kind), rect, modernVenue(track, s) ? SM.LED : SM.SIGN);
  scene.add(B.mb, true, 'bridge');
  scene.add(S.mb, true, 'bridge-pier');
  scene.add(G.mb, false, 'bridge-glass', null, true);
}

function modernBridge(B, S, G, P, rect, mat) {
  const { F, H0, floor, walk, lL, lR, mid } = P, { A } = FB;
  const white = [0.8, 0.8, 0.79], tread = [0.5, 0.5, 0.49];
  const L0 = -P.sides[1].end, L1 = P.sides[0].end, roofTop = floor + walk + FB.roof;
  // deck (the bottom chord and floor beams inside it): white sides and soffit, a granite-grey walking surface
  B.box(F, -A, A, L0, L1, H0, floor, SM.PAINT, white, 't');
  B.quad(pt(F, -A, L0, floor), pt(F, A, L0, floor), pt(F, A, L1, floor), pt(F, -A, L1, floor), SM.CONCRETE, tread, UP);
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
      G.quad(pt(F, a, l, floor), pt(F, a, l + pl, floor), pt(F, a, l + pl, floor + walk - 0.22), pt(F, a, l, floor + walk - 0.22), SM.PANE, COL.one, [sgA * F.tx, 0, sgA * F.tz], [0, 0.1, 1.5, 2.1]);   // (a mullion at each vertical only)
    }
    B.beam(pt(F, sgA * (A - 0.2), L0, floor + 1.0), pt(F, sgA * (A - 0.2), L1, floor + 1.0), 0.05, 0.05, 0.05, SM.GALV, COL.pale);
  }
  // roof: a thin white plate over the top chords, a downlight over the walkway in every panel
  B.box(F, -A - 0.25, A + 0.25, L0 - 0.3, L1 + 0.3, floor + walk, roofTop, SM.PAINT, white, '');
  for (let i = 0; i < np; i++) {
    const l = L0 + (i + 0.5) * pl, h = floor + walk - 0.01;
    B.quad(pt(F, -0.16, l - 0.16, h), pt(F, 0.16, l - 0.16, h), pt(F, 0.16, l + 0.16, h), pt(F, -0.16, l + 0.16, h), SM.LAMP, COL.lamp, DOWN, [9000, 0, 9000, 0]);
  }
  // the display on the deck edge, centred over the main span, on both faces
  const span = Math.min(12.8, lL - lR - 3), sh = span / 16;
  for (const a of [-1, 1]) B.sign(pt(F, a * (A + 0.02), mid, (H0 + floor) / 2), [a * F.lx, 0, a * F.lz], span, sh, rect, COL.one, mat);
  // piers and cores (behind the barriers)
  for (const side of P.sides) bridgeEnd(S, G, F, P, side);
}

// Open steel stairs from a deck end down to the ground, straight out along the bridge's axis: risers of at most
// FB.riser, goings of 0.28 m, a 1.5 m landing after every FB.flight risers, stringers, posts and handrails.
function openStairs(S, G, F, P, side, col) {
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
  // flight by flight: a deep plate either side under the nosings, a clear balustrade on it, a rail along its top
  for (let i = 0; i + 1 < run.length;) {
    let j = i;
    while (j + 1 < run.length && run[j + 1][0] - run[j][0] <= 0.5) j++;
    if (j > i) {
      const [v0, h0] = run[i], [v1, h1] = run[j], at = (a, v, h) => pt(F, a, L(v), h);
      for (const a of [-A - 0.05, A + 0.05]) {
        S.beam(at(a, v0 - 0.1, h0 - 0.13), at(a, v1 + 0.3, h1 - 0.3), 0.06, 0.4, 0.4, SM.PAINT, col);
        G.quad(at(a, v0, h0 + 0.06), at(a, v1, h1 + 0.06), at(a, v1, h1 + 1.0), at(a, v0, h0 + 1.0), SM.PANE, COL.one, [Math.sign(a) * F.tx, 0, Math.sign(a) * F.tz]);
        S.beam(at(a, v0, h0 + 1.02), at(a, v1, h1 + 1.02), 0.05, 0.05, 0.05, SM.GALV, COL.pale);
        for (const [v, h] of [run[i], run[j]]) S.beam(at(a, v, h - 0.1), at(a, v, h + 1.02), 0.05, 0.05, 0.05, SM.GALV, COL.pale);
      }
    }
    i = j + 1;
  }
  const p = pt(F, 0, L(side.end + 5), 0); addKeepOut(p[0], p[2], 7);
}

// The footbridge of the forest sections (Spa, the Nordschleife): a slim graphite tube of steel. Rounded larch-coloured
// hoops stand along a flat deck, tied by a tube at each corner and by crossed rods, with a fine mesh inside them, on a
// pair of raked legs behind each barrier, open stairs down each side, and a printed board on each face toward the
// traffic.
function classicBridge(B, S, M, P, rect) {
  const { F, H0, floor, walk, lL, lR, mid } = P, { A } = FB;
  const paint = COL.post, hoop = lin('#b98a5c'), L0 = -P.sides[1].end, L1 = P.sides[0].end, top = floor + walk;
  B.box(F, -A, A, L0, L1, H0 + 0.1, floor, SM.CONCRETE, COL.concrete, '');
  // the deck's edge: a rounded steel nose over its whole length
  for (const sg of [-1, 1]) B.skin([L0, L1].map((l) => [[0, H0 + 0.02], [0.16, H0], [0.28, H0 + 0.12], [0.28, floor - 0.02], [0.18, floor + 0.08], [0, floor + 0.08]].map(([d, h]) => pt(F, sg * (A - 0.05 + d), l, h))), SM.PAINT, paint, [sg * F.tx, 0, sg * F.tz]);
  B.quad(pt(F, -A, L0, H0 + 0.02), pt(F, A, L0, H0 + 0.02), pt(F, A, L1, H0 + 0.02), pt(F, -A, L1, H0 + 0.02), SM.PAINT, paint, DOWN);
  const np = Math.max(2, Math.round((L1 - L0) / 2.5)), pl = (L1 - L0) / np;
  const arch = [[A + 0.1, floor], [A + 0.2, floor + 0.8], [A + 0.16, top - 0.75], [A - 0.12, top - 0.2], [A - 0.7, top]];
  const ring = [...arch.map(([a, h]) => [-a, h]), ...arch.toReversed()];
  for (let i = 0; i <= np; i++) {
    const l = L0 + i * pl, w = 0.06, d = 0.12;
    const line = (dl, r) => ring.map(([a, h]) => { const k = 1 - r / Math.hypot(A, walk / 2); return pt(F, a * k, l + dl, floor + walk / 2 + (h - floor - walk / 2) * k); });
    for (const sg of [-1, 1]) B.skin([line(sg * w, 0), line(sg * w, d)], SM.PAINT, hoop, [sg * F.lx, 0, sg * F.lz]);
    B.skin([line(-w, 0), line(w, 0)], SM.PAINT, hoop, UP);
    B.skin([line(-w, d), line(w, d)], SM.PAINT, hoop, DOWN);
  }
  for (const sg of [-1, 1]) {
    for (const [a, h] of [[A + 0.1, floor + 1.1], [A - 0.12, top - 0.2]]) B.beam(pt(F, sg * a, L0, h), pt(F, sg * a, L1, h), 0.09, 0.09, 0.09, SM.PAINT, paint);
    for (let i = 0; i < np; i++) for (const [h0, h1] of [[floor + 0.1, top - 0.3], [top - 0.3, floor + 0.1]]) B.beam(pt(F, sg * (A + 0.1), L0 + i * pl, h0), pt(F, sg * (A + 0.1), L0 + (i + 1) * pl, h1), 0.035, 0.035, 0.035, SM.GALV, COL.pale);
    M.quad(pt(F, sg * A * 0.97, L0, floor), pt(F, sg * A * 0.97, L1, floor), pt(F, sg * A * 0.97, L1, top - 0.3), pt(F, sg * A * 0.97, L0, top - 0.3), SM.FENCE, COL.one, [sg * F.tx, 0, sg * F.tz]);
  }
  // the board, hung on the truss over the middle of the span
  const span = Math.min(14, lL - lR - 4), sh = span / 16;
  for (const a of [-1, 1]) {
    B.box(F, a < 0 ? -A - 0.3 : A + 0.22, a < 0 ? -A - 0.22 : A + 0.3, mid - span / 2 - 0.1, mid + span / 2 + 0.1, floor + 0.2 - 0.05, floor + 0.2 + sh + 0.05, SM.PAINT, COL.grey, '');
    B.sign(pt(F, a * (A + 0.31), mid, floor + 0.2 + sh / 2), [a * F.lx, 0, a * F.lz], span, sh, rect, COL.one, SM.SIGN);
  }
  for (const side of P.sides) {
    const { sg, ground } = side, L = (e) => sg * e;
    // two legs raked apart from one footing, and the cross-head they carry
    const e = side.pier, g = Math.min(ground(e - 0.5), ground(e), ground(e + 0.5)), l0 = L(e);
    S.box(F, -0.95, 0.95, l0 - 0.5, l0 + 0.5, g - 0.6, g + 0.15, SM.CONCRETE, COL.concrete);
    const quad = (a0, a1, dl, h) => [[a0, l0 - dl, h], [a1, l0 - dl, h], [a1, l0 + dl, h], [a0, l0 + dl, h]];
    for (const sg of [-1, 1]) taper(S, F, quad(...[sg * 0.25, sg * 0.75].sort((x, y) => x - y), 0.17, g + 0.15), quad(...[sg * (A - 0.3), sg * (A + 0.05)].sort((x, y) => x - y), 0.26, H0 - 0.2), SM.PAINT, paint, 'bt');
    taper(S, F, quad(-A, A, 0.24, H0 - 0.32), quad(-A - 0.15, A + 0.15, 0.42, H0), SM.PAINT, paint, '');
    const p = pt(F, 0, L(e), 0); addKeepOut(p[0], p[2], 4);
    openStairs(S, M, F, P, side, paint);
  }
}

// The tyre bridge of Le Mans (the Dunlop bridge over the crest after the first chicane): the walkway inside a giant
// tyre's arc, its sidewalls toward the traffic carrying the lettering over a coloured band, its tread on the arc's
// back, carried on a square white pylon behind the barrier at each end, open stairs down behind the pylons.
function tyreBridge(B, S, M, P, rect) {
  const { F, H0 } = P;
  const W = 1.9, eL = P.sides[0].pier + 1.3, eR = P.sides[1].pier + 1.3, half = (eL + eR) / 2, mid = (eL - eR) / 2;
  const rise = Math.max(4.5, 0.2 * half * 2), N = 36;
  // arcs (l from -eR to eL): the tread's crown and the underside, which rises a little toward the middle
  const crown = (t) => { const x = (t - 0.5) * 2; return H0 + 0.6 + rise * (1 - x * x); };
  const under = (t) => { const x = (t - 0.5) * 2; return H0 + 0.7 * (1 - x * x); };
  const lAt = (t) => -eR + (eL + eR) * t;
  const rubber = [0.03, 0.031, 0.034], tread = [0.02, 0.02, 0.022], band = lin('#e9b51f');
  // the sidewall in section, from the band to the shoulder: share of its height, metres it swells beyond W
  const wall = [[0, 0], [0.12, 0.13], [0.45, 0.2], [0.8, 0.13], [1, -0.12]];
  for (let i = 0; i < N; i++) {
    const t0 = i / N, t1 = (i + 1) / N, l0 = lAt(t0), l1 = lAt(t1), c0 = crown(t0), c1 = crown(t1), u0 = under(t0), u1 = under(t1);
    for (const sg of [-1, 1]) {
      const n = [sg * F.tx, 0, sg * F.tz], b0 = u0 + 1.0, b1 = u1 + 1.0;
      for (let j = 0; j + 1 < wall.length; j++) {
        const [v0, o0] = wall[j], [v1, o1] = wall[j + 1], a0 = sg * (W + o0), a1 = sg * (W + o1);
        B.quad(pt(F, a0, l0, b0 + (c0 - b0) * v0), pt(F, a0, l1, b1 + (c1 - b1) * v0), pt(F, a1, l1, b1 + (c1 - b1) * v1), pt(F, a1, l0, b0 + (c0 - b0) * v1),
          SM.RUBBER, rubber, [n[0], (o0 - o1) * 1.5, n[2]]);
      }
      B.quad(pt(F, sg * W, l0, u0), pt(F, sg * W, l1, u1), pt(F, sg * W, l1, b1), pt(F, sg * W, l0, b0), SM.PAINT, band, n);
    }
    // the tread: three ribs across the crown, cut by a groove between blocks
    const g = 0.12 * (l1 - l0), k = (f) => c0 + (c1 - c0) * f;
    B.quad(pt(F, -W, l0, c0 - 0.1), pt(F, W, l0, c0 - 0.1), pt(F, W, l1, c1 - 0.1), pt(F, -W, l1, c1 - 0.1), SM.RUBBER, tread, UP);
    for (const [a0, a1] of [[-W + 0.1, -0.7], [-0.55, 0.55], [0.7, W - 0.1]]) {
      const c = [[a0, l0 + g, k(0.12) - 0.1], [a1, l0 + g, k(0.12) - 0.1], [a1, l1 - g, k(0.88) - 0.1], [a0, l1 - g, k(0.88) - 0.1]];
      taper(B, F, c, c.map(([a, l, h]) => [a, l, h + 0.14]), SM.RUBBER, rubber, 'b');
    }
    B.quad(pt(F, -W, l0, u0), pt(F, W, l0, u0), pt(F, W, l1, u1), pt(F, -W, l1, u1), SM.PAINT, rubber, DOWN);
  }
  for (const [l, t] of [[-eR, 0], [eL, 1]]) B.quad(pt(F, -W, l, under(t)), pt(F, W, l, under(t)), pt(F, W, l, crown(t)), pt(F, -W, l, crown(t)), SM.RUBBER, rubber, [Math.sign(l) * F.lx, 0, Math.sign(l) * F.lz]);
  // lettering on each sidewall, over the band
  const sw = Math.min(0.62 * (eL + eR), 22), sh = sw / 16;
  for (const a of [-1, 1]) B.sign(pt(F, a * (W + 0.23), mid, crown(0.5) - (crown(0.5) - under(0.5) - 1.0) * 0.55), [a * F.lx, 0, a * F.lz], sw, Math.min(sh * 2.2, rise * 0.45), rect, COL.one, SM.SIGN);
  for (const side of P.sides) {
    const { sg, ground } = side, L = (e) => sg * e;
    const e = side.pier, g = Math.min(ground(e - 1.3), ground(e), ground(e + 1.3));
    // the pier: a clad pylon that widens to take the tyre, on a concrete footing, with a dark reveal under the bridge
    const l0 = Math.min(L(e - 1.3), L(e + 1.3)), l1 = l0 + 2.6, at = (a, m, h) => [[-a, l0 + m, h], [a, l0 + m, h], [a, l1 - m, h], [-a, l1 - m, h]];
    S.box(F, -1.6, 1.6, l0, l1, g - 0.6, g + 0.25, SM.CONCRETE, COL.concrete);
    taper(S, F, at(1.1, 0.45, g + 0.25), at(1.55, 0.05, H0 - 0.25), SM.CLAD, COL.pier, 'bt');
    S.box(F, -1.35, 1.35, l0 + 0.2, l1 - 0.2, H0 - 0.25, H0 + 0.2, SM.PAINT, COL.post, '');
    const p = pt(F, 0, L(e), 0); addKeepOut(p[0], p[2], 5);
    openStairs(S, M, F, { ...P, floor: H0 + 1.0 }, { ...side, end: side.end + 0.1 }, COL.post);
  }
}

// One end of a modern footbridge: the V-pier on its footing and the open stair-and-lift core.
function bridgeEnd(S, G, F, P, side) {
  if (side.building) return;
  const { A } = FB, { sg, ground } = side, { H0, floor, walk } = P, white = [0.8, 0.8, 0.79], steel = [0.24, 0.25, 0.27], tread = [0.5, 0.5, 0.49];
  const L = (e) => sg * e;                                         // signed lateral offset of a distance out from the centreline
  const box = (a0, a1, e0, e1, h0, h1, mat, col, skip) => S.box(F, a0, a1, Math.min(L(e0), L(e1)), Math.max(L(e0), L(e1)), h0, h1, mat, col, skip);
  const keep = (e, r) => { const p = pt(F, 0, L(e), 0); addKeepOut(p[0], p[2], r); };
  // V-pier: two legs either side of the deck from one footing, their heads under the soffit FB.vee either way
  const e = side.pier, f = Math.min(ground(e - FB.foot), ground(e), ground(e + FB.foot));
  box(-A - 0.1, A + 0.1, e - FB.foot, e + FB.foot, f - 0.8, f + 0.3, SM.CONCRETE, COL.concrete);
  for (const a of [-(A - 0.35), A - 0.35]) for (const d of [-FB.vee, FB.vee]) S.beam(pt(F, a, L(e), f + 0.3), pt(F, a, L(e + d), H0 + 0.05), 0.36, 0.36, 0.3, SM.PAINT, white);
  keep(e, 4);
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
  const gl = (p0, p1, p2, p3, hint) => G.quad(p0, p1, p2, p3, SM.PANE, COL.one, hint);
  for (const a of [-3.2, 3.2]) gl(pt(F, a, L(V(0)), g + 0.08), pt(F, a, L(V(vd)), g + 0.08), pt(F, a, L(V(vd)), floor + walk), pt(F, a, L(V(0)), floor + walk), [Math.sign(a) * F.tx, 0, Math.sign(a) * F.tz]);
  const outN = [sg * F.lx, 0, sg * F.lz], inN = [-sg * F.lx, 0, -sg * F.lz];
  gl(pt(F, -3.2, L(V(vd)), g + 0.08), pt(F, 3.2, L(V(vd)), g + 0.08), pt(F, 3.2, L(V(vd)), floor + walk), pt(F, -3.2, L(V(vd)), floor + walk), outN);
  gl(pt(F, -3.2, L(V(0)), g + 0.08), pt(F, 3.2, L(V(0)), g + 0.08), pt(F, 3.2, L(V(0)), H0), pt(F, -3.2, L(V(0)), H0), inN);
  for (const [a0, a1] of [[-3.2, -A], [A, 3.2]]) gl(pt(F, a0, L(V(0)), H0), pt(F, a1, L(V(0)), H0), pt(F, a1, L(V(0)), floor + walk), pt(F, a0, L(V(0)), floor + walk), inN);
  keep(ci + vd / 2, 7);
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
// Service building on its footprint: pale cladding on a dark plinth, a ribbon of windows on every storey of its longer
// walls, a metal coping and the plant on its flat roof.
function footprintBuilding(track, scene, b) {
  const F = prepareFootprint(track, b.pts);
  if (!F) return;
  const B = new GeomBuilder(), levels = b.levels || 2, h = levels * 3.1 + 1.2, top = h + 0.25;
  outlineWalls(B, F, () => top, SM.CLAD, COL.pier);
  bands(F, F.dd0 - 0.4, F.dd1 + 0.4, 3, 4, (u0, u1, dA, dB) => B.quad(F.world(u0, dA, h), F.world(u1, dA, h), F.world(u1, dB, h), F.world(u0, dB, h), SM.ROOF, COL.grey, UP));
  const P = F.poly;
  for (let i = 0; i < P.length; i++) {
    const A = P[i], C = P[(i + 1) % P.length], len = Math.hypot(C[0] - A[0], C[1] - A[1]);
    if (len < 1) continue;
    const tu = (C[0] - A[0]) / len, td = (C[1] - A[1]) / len;
    // a strip of the wall from a to b metres along it and h0 to h1 up, standing `out` metres proud
    const o = F.world(0, 0, 0), q = F.world(td, -tu, 0), hint = [q[0] - o[0], 0, q[2] - o[2]];
    const strip = (a, e, h0, h1, out, mat, col, uv) => {
      const W = (x, y) => F.world(A[0] + tu * x + td * out, A[1] + td * x - tu * out, y);
      B.quad(W(a, h0), W(e, h0), W(e, h1), W(a, h1), mat, col, hint, uv);
    };
    strip(-0.04, len + 0.04, -3, 0.45, 0.04, SM.CONCRETE, COL.grey);
    strip(-0.06, len + 0.06, top - 0.32, top + 0.03, 0.06, SM.PAINT, COL.post);
    if (len < 6) continue;
    for (let k = 0; k < levels; k++) {
      const y = 1.05 + k * 3.1;
      strip(0.9, len - 0.9, y - 0.06, y + 1.66, 0.02, SM.PAINT, COL.post);
      strip(1.0, len - 1.0, y, y + 1.6, 0.035, SM.CURTAIN, [hash(i * 7 + k), 0.3, 0], [0, 0.6, len - 2, 2.2]);
    }
  }
  // roof plant: two air handlers near the middle, on the widest part
  const u = P.reduce((m, p) => m + p[0], 0) / P.length, d = P.reduce((m, p) => m + p[1], 0) / P.length, O = F.world(u, d, 0), X = F.world(u + 1, d, 0);
  const R = { x: O[0], y: O[1], z: O[2], tx: X[0] - O[0], tz: X[2] - O[2], lx: -(X[2] - O[2]), lz: X[0] - O[0] };
  for (const a of [-2.6, 0.8]) B.box(R, a, a + 2.1, -0.8, 0.8, h, h + 1.25, SM.GALV, COL.pale);
  scene.add(B.mb, true, 'building');
}

// Floodlight mast `gap` metres behind the barrier, aimed across the track.
// W: the mast's wallFrame, when the caller has it already.
function mast(track, scene, lights, s, side, gap, height = 24, cd = 260000, W = wallFrame(track, s, side, gap)) {
  if (!W) return;
  const { F, reach } = W, B = new GeomBuilder();
  ledMast(B, F, height);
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
  const roof = [[-1.55, -0.75], [1.55, -0.75], [-1.55, 2.45], [1.55, 2.45]];
  const W = wallFrame(track, s, side, 1.6, [[-2.35, -0.3], [-2.35, 0.8], ...roof]);
  if (!W) return;
  const { F } = W;
  const staff = new GeomBuilder(1024, 3072);
  marshalCrew(staff, F, s);
  scene.add(staff.mb, false, 'marshals', { near: 145 });
  marshalPod(B, FM, F);
  // Its light panel stands at the upstream end, clear of the roof, face on to oncoming cars: FIA Grade 1 at the venues, a
  // 1.0 by 0.8 m one out on the Nordschleife (46 of them round its 21 km).
  const ap = -2.05, tall = modernVenue(track, s), h = tall ? 3.0 : 2.7;
  if ((track.def.venue.stadium?.signals || []).some(([q]) => Math.abs(track.deltaS(q, s)) < 90)) return;
  B.box(F, ap - 0.02, ap + 0.1, 0.19, 0.33, -0.6, h + 0.3, SM.PAINT, COL.post, 'b');
  if (tall) flagPanel(B, F, ap - 0.12, 0.26, h); else flagPanel(B, F, ap - 0.12, 0.26, h, 1.0, 0.8);
}

// Where the posts stand: one to each `every` metres of the lap, moved within its stretch to the best place for a signal,
// where the drivers come up to it on a clear line of sight and the trouble it may warn of, a corner, lies just beyond;
// on the side whose barrier is the nearer.
function postSites(track, every) {
  const L = track.length, n = Math.round(L / every), step = 6, bend = (s) => Math.abs(track.curv[track.nearestIndex(track.wrapS(s))]), out = [];
  const pits = track.def.venue.pits, lane = pits?.lane;
  for (let k = 0; k < n; k++) {
    const mid = (k + 0.5) * L / n; let best = null;
    for (let s = mid - 0.32 * L / n; s <= mid + 0.32 * L / n; s += step) {
      let before = 0, after = 0;
      for (let d = 0; d < 120; d += 10) before += bend(s - d) / 12;
      for (let d = 20; d < 140; d += 10) after = Math.max(after, bend(s + d));
      const score = Math.min(after, 0.02) * 60 - Math.min(before, 0.02) * 90 - 0.35 * Math.abs(s - mid) / (L / n);
      if (!best || score > best.score) best = { s, score };
    }
    const i = track.nearestIndex(track.wrapS(best.s)), d = track.deltaS(0, best.s), byPits = lane && d > lane[0] - 60 && d < lane[1] + 60;
    out.push([track.wrapS(best.s), byPits || track.wall[0][i] - track.hw[i] <= track.wall[1][i] - track.hw[i] ? 0 : 1]);
  }
  return out;
}

function distanceBoards(track, B, s0, side) {
  [200, 100, 50].forEach((dist, i) => {
    // not moved along the track: a board moved 10 m would show the wrong distance
    const W = wallFrame(track, s0 - dist, side, 0.9, [[0, -0.55], [0, 0.55]], [0]);
    if (!W) return;
    const { F } = W;
    brakePylon(B, F, (h) => B.sign(pt(F, -0.04, 0, h), side === 0 ? [-F.lx, 0, -F.lz] : [F.lx, 0, F.lz], 1.02, 1.02, SIGNS.distance(i), COL.one, SM.SIGN));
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

// Builds everything from the circuit's venue description (track.def.venue), except that a surveyed circuit's garages
// take their place and length from surveyRoad.garage. The start gantry's five switched panels are returned as startLamps.
function buildTrackside(track, sampler, scene) { return finish(raiseTrackside(track, sampler, scene)); }
// (the same as a job: core/pieces.js)
function* raiseTrackside(track, sampler, scene) {
  const V = track.def.venue;
  const lights = [], S = (ref) => track.sOf(ref);
  const fronts=yield* barriers(track,scene);
  for (const [i, row] of fronts.entries()) { enduranceBoxes(scene, lights, track.id, row, i === 0, SM.LED); yield; }
  if (V.pits) pitComplex(track, scene, lights, V);
  yield;
  // and opposite the pits, where no grandstand roof carries floods (the back of the grid to the pit entry): masts
  if (V.pits && V.grandstand) for (let a = V.grandstand.a0 - 22; a > V.pits.lane[0] - 30; a -= 44) mast(track, scene, lights, a, 0, 4.5, 26, 700000);
  stadiumSignals(track,scene);
  yield;
  const startLamps = startGantry(track, scene);
  // bridges: [position, sign, kind]; kind as in bridge(): 'modern', 'classic' or 'tyre'
  for (const [ref, sign, kind] of V.bridges) { bridge(track, scene, S(ref), SIGNS[sign], kind); yield; }
  // overhead portals: [position, clearance (m, optional)]
  for (const [ref, clear] of V.gantries || []) portal(track, scene, S(ref), clear);
  yield* stands(track, scene, lights);
  for (const b of V.footprintBuildings || []) { footprintBuilding(track, scene, b); yield; }
  const lodge = planLodge(track);
  if (lodge) { buildLodge(track, scene, lodge); for (const c of lodge.clear) addKeepOut(...c); }
  // floodlight masts at the corners, outside and inside
  for (const [id, side] of V.lit) {
    const sa = S([id, 0, 'start']), sb = S([id, 0, 'end']);
    mast(track, scene, lights, sa - 22, side, 4.5);
    mast(track, scene, lights, sb + 22, side, 4.5);
    if (sb - sa > 110) mast(track, scene, lights, (sa + sb) / 2, side, 4.5);
    yield;
  }
  const pm = V.paddockMasts;                                    // paddock side of the pit straight
  for (let a = pm.from; a <= pm.to; a += pm.step) mast(track, scene, lights, a, pm.side, pm.gap, pm.height);
  if (V.pits) gradeLitEnds(track, scene, lights, 0);
  const misc = new GeomBuilder(), miscFence = new GeomBuilder();
  yield;
  for (const [s, side] of postSites(track, V.marshal.every)) { marshalPost(track, scene, misc, miscFence, s, side); yield; }
  for (const id of V.boards) {
    const seg = track.segs[track._idIndex.get(id)];
    distanceBoards(track, misc, S([id, 0, 'start']), seg && seg.a > 0 ? 1 : 0);
  }
  // houses: [anchor, [[ds, d, yaw, width, depth, height], ...]]
  const f = {};
  const place = (s, d, yaw, w, dd, h) => { track.frame(track.wrapS(s), f); chalet(misc, sampler, f.x + f.lx * d, f.z + f.lz * d, Math.atan2(f.tx, f.tz) + yaw, w, dd, h, V.houseStyle); };
  for (const [ref, list] of V.houses) { const s0 = S(ref); for (const [ds, ...h] of list) place(s0 + ds, ...h); }
  scene.add(misc.mb, true, 'misc');
  yield;
  const parked = sampler?.paved ? carParks(track, sampler) : [];
  scene.add(miscFence.mb, false, 'misc-fence', null, true);
  return { lights, startLamps, parked };
}

export { buildTrackside, raiseTrackside, buildBarriers, bridge, planBridge, FB };
