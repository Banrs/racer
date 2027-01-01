// Permanent equipment in the stadium. Artwork and geometry share
// the existing sign atlas and static batches, including the mirror view.
import { SM } from '../../render/static.js';
import { BARRIER } from '../track/track.js';
import { addKeepOut } from '../terrain/terraingen.js';
import { UP, DOWN, GeomBuilder, lin, pt } from '../geom.js';
import { crewLod } from './crew.js';
import { commandWall } from './pitwall.js';
import { pitPlan } from './placing.js';
import { bspline, along, skins, wingStyle } from './kit.js';

const alloy = lin('#aeb5ba'), white = lin('#e1e4df');
const accents = { spa: lin('#bd2b27'), nurburgring24h: lin('#d12435'), sarthe: lin('#1264a3') };

// A light panel (FIA standard 3504-2019): a matt black cabinet 0.97 m square and 0.18 m deep for Grade 1, a shallow visor
// over it, its lit field (at least 0.45 square metres of it) facing the approach and a second one for the marshals
// behind. w, t: the cabinet's width and height where it is another make (the Nordschleife's are 1.0 by 0.8 m).
function flagPanel(B,F,id,a,l,h,w=.97,t=w) {
  const r=w/2, k=t/2, black=[.016,.017,.019];
  B.box(F,a-.09,a+.09,l-r,l+r,h-k,h+k,SM.PAINT,black,'');
  // visor: a folded sheet over the top and a hand's breadth down both sides
  const V=(x,q,y) => pt(F,a+x,l+q,h+y);
  B.quad(V(-.09,-r,k),V(-.09,r,k),V(-.3,r-.02,k-.03),V(-.3,-r+.02,k-.03),SM.PAINT,black,UP);
  B.quad(V(-.09,-r,k-.012),V(-.09,r,k-.012),V(-.3,r-.02,k-.042),V(-.3,-r+.02,k-.042),SM.PAINT,black,DOWN);
  for (const sg of [-1,1]) for (const side of [-1,1]) B.tri(V(-.09,sg*r,k),V(-.3,sg*(r-.02),k-.03),V(-.09,sg*r,k-.55),SM.PAINT,black,[F.lx*sg*side,0,F.lz*sg*side]);
  for (const sg of [-1,1]) {
    const x=a+.093*sg, e=.045;
    B.panel(F, x, l-r+e, l+r-e, h-k+e, h+k-e, SM.MATRIX, [id/255,0,0], [F.tx*sg,0,F.tz*sg], [0,0,w-2*e,t-2*e]);
  }
}

function stadiumSignals(track,scene,posts) {
  for (const [s,side] of track.def.venue.stadium?.signals || []) {
    const i = track.nearestIndex(s), t = track.barType[side][i];
    if (t === BARRIER.NONE) continue;
    const sign = side ? -1 : 1;
    const wall = track.wall[side][i], concrete = t === BARRIER.PITWALL || t === BARRIER.WALL_FENCE || t === BARRIER.WALL;
    // Clamp directly to a concrete wall. A free-standing pole goes
    // behind the rail/belt and must also clear any parallel pit road.
    const setback = concrete ? .33 : 1.32;
    const [x,ground,z] = track.toWorld(i*track.ds,sign*(wall+setback));
    const y = concrete ? track.toWorld(i*track.ds,sign*wall)[1] : ground;
    if (!concrete && track.surveyRoad.pitAt(x,z,null,.45)) continue;
    const F = { x,y,z,tx:track.tx[i],tz:track.tz[i],lx:sign*track.lx[i],lz:sign*track.lz[i] };
    const B = new GeomBuilder(192,384), height = t===BARRIER.WALL_FENCE ? 4.66 : 3.69;
    const base = concrete ? 1 : -.45;
    // one bent blade on a shoe, up and over the barrier to the panel
    const X=(q,y,d) => pt(F,.035+d,q,y), blade=[[.13,base],[-.13,base],[-.06,height-.5],[-.42,height-.12],[-1.5,height-.05],[-1.5,height+.05],[-.4,height+.06],[.05,height-.2]];
    for (const sg of [-1,1]) for (const f of [[0,1,2,7],[7,2,3,6],[6,3,4,5]]) B.quad(...f.map(i => X(...blade[i],sg*.035)),SM.PAINT,white,[F.tx*sg,0,F.tz*sg]);
    for (let i=1;i<blade.length;i++) { const p=blade[i], q=blade[(i+1)%blade.length]; B.quad(X(...p,-.035),X(...p,.035),X(...q,.035),X(...q,-.035),SM.PAINT,white,[F.lx*(q[1]-p[1]),-(q[0]-p[0]),F.lz*(q[1]-p[1])]); }
    B.box(F,-.12,.18,-.16,.16,base,base+.03,SM.GALV,alloy);
    flagPanel(B,F,posts.push(track.wrapS(s))-1,-.16,-1.22,height);
    scene.add(B.mb,true,'signal');
  }
}

// Intersect a cross-section of the garage with each wall rather than
// assuming the apron has a fixed width. The space BETWEEN the two
// walls belongs to the timekeepers. The strip beyond is for the cars.
function wallSection(road,a) {
  const F = road.garage, v = road.data.walls;
  const levels = road.data.wallBase;
  let front = -Infinity, back = -Infinity, h, k;
  for (const { first,size,side,kind } of road.runs) {
    const pit = kind === BARRIER.PITWALL && side === 1;
    if (!pit && !(kind === BARRIER.WALL && side === 0)) continue;
    for (let i=2*first; i<2*(first+size-1); i+=2) {
      const x=v[i]-F.x, z=v[i+1]-F.z, dx=v[i+2]-v[i], dz=v[i+3]-v[i+1];
      const span=dx*F.tx+dz*F.tz;
      if (span<.01) continue;
      const u=(a-x*F.tx-z*F.tz)/span;
      if (u<0 || u>1) continue;
      const l=(x+u*dx)*F.lx+(z+u*dz)*F.lz;
      if (l > -8 || l < -22) continue;
      const j=i/2, y=levels[j]+u*(levels[j+1]-levels[j]);
      if (pit && l>front) { front=l; h=y; }
      if (!pit && l>back) { back=l; k=y; }
    }
  }
  const width = back - front;
  if (!(width >= 1.8 && width < 4)) return null;
  return { a, front, back, width, y:Math.max(h,k)+.075, base:Math.min(h,k)-.35 };
}

// The pit lane has its own vertical profile. At Spa the two walls
// differ by over a metre near each end. Close the exposed bank under
// the timekeepers, terminating the deck where the walls separate.
function timingDeck(road,scene) {
  const G = road.garage, B = new GeomBuilder();
  let prev = null;
  for (let a=-42; a<=G.length+64; a+=2) {
    const p=wallSection(road,a);
    if (p && prev) {
      const corner = (q,d,h) => pt({...G,y:q[h],gy:0},q.a,d,0);
      const u = q => corner(q,q.front+.32,'y'), v = q => corner(q,q.back-.32,'y');
      B.quad(u(prev),u(p),v(p),v(prev),SM.CONCRETE,alloy,UP,[a-2,0,a,p.width]);
      for (const [side,top,sg] of [['front',u,-1],['back',v,1]]) {
        const foot = q => corner(q,q[side]-.32*sg,'base');
        B.quad(foot(prev),foot(p),top(p),top(prev),SM.CONCRETE,alloy,
          [G.lx*sg,0,G.lz*sg],[a-2,0,a,p.y-p.base]);
      }
    }
    prev=p;
  }
  scene.add(B.mb,true,'pit-deck');
}

// Both the surveyed lane and the authored straight split the pit wall
// into the same groups of consoles and close-up crew.
function timingStations(track, scene, bays, bw, display, { F, garage, a0, a1 } = pitPlan(track)) {
  const road = track.surveyRoad, B = {}, surface = {}, gantry = track.def.startGrid.gantry;
  if (garage) timingDeck(road, scene);
  const open = () => Object.assign(B,{ shell: new GeomBuilder(2048), detail: new GeomBuilder(6656, 30720) });
  const flush = (more = true) => {
    scene.add(B.shell.mb, true, 'timing');
    scene.add(B.detail.mb, false, 'timing-crew', crewLod(B.detail, 104));
    if (more) open();
  };
  open();
  // The start gantry has its foot on this strip.
  let foot = garage ? null : [gantry, 2.6];
  for (let a = 0; garage && a < garage.length; a++) {
    const p=wallSection(road,a);
    if (!p) continue;
    const [x,,z]=pt(garage,a,p.front,0);
    track.locate(x,z,-1,surface);
    const d=Math.abs(track.deltaS(surface.s, gantry));
    if (d<1 && (!foot || d<foot[2])) foot=[a,2.6,d];
  }
  const at = garage ? a => wallSection(road, a) : () => ({ front: 10.1, back: 13, y: F.y + 0.06 });
  commandWall(garage || F, at, a0 + 1.5, a1 - 1.5, B, { id: track.id, display, bays, bw, start: a0, clear: foot, flush });
  flush(false);
}

// The Nuerburgring's round race control, beside the pit building and in its language: the building's ribbon and glazed
// storey run on round the foot, then the shell flares like a stemmed glass, wraps over in a rounded edge and carries two
// storeys of leaning glass under a thin cap. (The real one stands 28 to 32 m high and about 24 m across.)
function controlTower(B, F, a) {
  const N = 48, centre = 36.4, style = wingStyle('nurburgring24h'), ks = Array.from({ length: N + 1 }, (_, i) => i);
  const W = (k, r, h) => { const t = 2 * Math.PI * k / N; return pt(F, a + r * Math.cos(t), centre + r * Math.sin(t), h); };
  const turn = (points, n, ref, mat = SM.WING, col = style.shell) => { const line = along(bspline(points), 0, 1, n); skins(B, W, () => line, ks, -1, N + 1, 0.92, { ref, side: [F.tx, 0, F.tz] })(0, n, mat, col); };
  const glazing = (r0, h0, r1, h1, floors) => {
    for (let k = 0; k < N; k++) {
      const p = W(k + 0.5, 1, 0), c = W(k + 0.5, 0, 0);
      B.quad(W(k, r0, h0), W(k + 1, r0, h0), W(k + 1, r1, h1), W(k, r1, h1), SM.CURTAIN, [0.18, (h1 - h0) / floors / 10, 0], [p[0] - c[0], 0, p[2] - c[2]], [k * 1.35, 0, (k + 1) * 1.35, h1 - h0]);
    }
  };
  glazing(6.9, -2, 6.9, 4.5, 1);
  turn([[6.7, 4.4], [7.2, 4.4], [7.6, 4.55], [7.7, 5.1], [7.65, 5.7], [7.45, 6.1], [7.1, 6.1], [6.8, 5.9]], 14, 6);
  glazing(6.9, 5.8, 6.9, 9.5, 1);
  turn([[6.7, 9.4], [7.05, 9.4], [7.1, 11], [7.5, 13], [8.8, 15], [10.7, 16.2], [11.35, 16.8], [11.3, 17.4], [10.9, 17.75], [10.2, 17.6]], 26, 10);
  glazing(10.35, 17.5, 11.15, 25.4, 2);
  turn([[10.4, 25.3], [11.6, 25.3], [12.2, 25.4], [12.45, 25.75], [12.2, 26.1], [10.5, 26.6], [7, 27.1], [3.5, 27.3], [0.02, 27.35]], 22, 8);
  const [x, , z] = W(0, 0, 0);
  addKeepOut(x, z, 15);
}

export { stadiumSignals, flagPanel, timingStations, accents, controlTower };
