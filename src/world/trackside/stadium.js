// Permanent equipment in the stadium. Artwork and geometry share
// the existing sign atlas and static batches, including the mirror view.
import { SM } from '../../render/static.js';
import { BARRIER } from '../track/track.js';
import { addKeepOut } from '../terrain/terraingen.js';
import { UP, DOWN, GeomBuilder, lin, pt } from '../geom.js';
import { TEAMS } from '../../game/teams.js';
import { SIGNS } from './signs.js';
import { official } from './crew.js';

const carbon = lin('#202833'), alloy = lin('#aeb5ba'), white = lin('#e1e4df');
const accents = { spa: lin('#bd2b27'), nurburgring24h: lin('#d12435'), sarthe: lin('#1264a3') };

function stadiumAt(track, s) {
  const zone = track.def.venue.stadium;
  if (!zone) return false;
  const distance = track.deltaS(0,s);
  return distance >= zone.start && distance <= zone.end;
}

// The face is normal to the approach, with a matte visor, die-cast
// surround and heat sink. UVs span the active matrix, excluding the bezel.
function flagPanel(B,F,a,l,h,size) {
  const r = size/2, k = r+.064;
  B.box(F,a-.085,a+.085,l-k,l+k,h-k,h+k,SM.PAINT,carbon,'');
  B.box(F,a-.29,a+.1,l-k-.025,l+k+.025,h+k,h+k+.046,SM.PAINT,carbon,'');
  for (const sign of [-1,1]) {
    const x = a + .09*sign;
    B.quad(pt(F,x,l-r,h-r),pt(F,x,l+r,h-r),pt(F,x,l+r,h+r),pt(F,x,l-r,h+r),
      SM.MATRIX,white,[F.tx*sign,0,F.tz*sign],[0,0,1,1]);
    const d = l + sign*(k+.012);
    B.box(F,a-.15,a+.02,d-.016,d+.016,h-k,h+k,SM.PAINT,carbon,'');
  }
}

function stadiumSignals(track,scene) {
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
    B.box(F,-.082,.082,-.082,.082,base,height+.12,SM.GALV,alloy);
    B.box(F,-.13,.13,-.106,.106,base,base+.17,SM.PAINT,carbon);
    B.beam(pt(F,0,0,height),pt(F,0,-1.35,height),.14,.15,.11,SM.PAINT,carbon);
    B.beam(pt(F,0,0,height-.76),pt(F,0,-.72,height),.07,.07,.07,SM.GALV,alloy);
    flagPanel(B,F,-.16,-1.22,height,1.04);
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

function timingStations(track,scene,bays,bw) {
  const road=track.surveyRoad, garage=road.garage, surface={};
  timingDeck(road,scene);
  let shell=new GeomBuilder(), detail=new GeomBuilder();
  for (let k=0;k+1<bays;k+=2) {
    const a=(k+1)*bw, id=(k>>1)%TEAMS.length;
    const section=wallSection(road,a);
    if (!section || section.width < 1.9) continue;
    const {front,width,y}=section;
    const [x,,z]=pt(garage,a,front,0);
    track.locate(x,z,-1,surface);
    if (Math.abs(track.deltaS(surface.s,track.def.startGrid.gantry))<3.7) continue;
    const F={...garage,x,y,z};
    const col=lin(TEAMS[id].primary), n=[F.lx,0,F.lz];
    // Seat the operators between the concrete feet, behind the desk.
    const operator = Math.min(1.38, width-.88);
    shell.box(F,-1.76,1.76,.46,width-.46,-.12,.09,SM.GALV,alloy);
    const rear=width-.19;
    shell.box(F,-1.94,1.94,.28,rear,2.56,2.71,SM.PAINT,carbon,'');
    shell.box(F,-1.88,1.88,rear-.13,rear,2.12,2.6,SM.PAINT,col,'');
    shell.sign(pt(F,0,rear+.014,2.36),[F.tx,0,F.tz],2.75,.39,SIGNS.team(id),white,SM.SIGN,n);
    for (const u of [-1.71,1.71]) {
      shell.box(F,u-.045,u+.045,.64,.74,.08,2.56,SM.GALV,alloy,'bt');
      shell.beam(pt(F,u,.7,1.83),pt(F,u,rear-.1,2.55),.065,.09,.06,SM.GALV,alloy);
    }
    shell.box(F,-1.72,1.72,.41,.8,1.08,1.16,SM.PAINT,carbon,'');
    shell.box(F,-1.9,1.9,.39,.54,2.12,2.56,SM.PAINT,col,'');
    shell.sign(pt(F,0,.38,2.34),[-F.tx,0,-F.tz],2.75,.39,SIGNS.team(id),white);
    for (const u of [-.98,0,.98]) {
      if (u || k%4) official(detail,F,u,operator,.09,.18*u,k*17+u,TEAMS[id],u>0);
      detail.box(F,u-.29,u+.29,.54,.63,1.23,1.65,SM.PAINT,carbon,'');
      detail.box(F,u-.035,u+.035,.55,.61,1.16,1.24,SM.GALV,alloy,'bt');
      detail.quad(pt(F,u-.27,.64,1.26),pt(F,u+.27,.64,1.26),pt(F,u+.27,.64,1.62),pt(F,u-.27,.64,1.62),
        SM.LAMP,[.15,.36,.57],n,[320,1,320,1]);
    }
    if (k%8===6) {
      scene.add(shell.mb,true,'timing');
      scene.add(detail.mb,false,'timing-crew',{near:104});
      shell=new GeomBuilder(); detail=new GeomBuilder();
    }
  }
  if (shell.mb.icount) {
    scene.add(shell.mb,true,'timing');
    scene.add(detail.mb,false,'timing-crew',{near:104});
  }
}

// One shaded pit perch per pair of doors, with fins, a projecting number
// visible on approach, and a service boom over the working apron only.
function garageDetail(B,F,a,bw,team,k) {
  const c=lin(TEAMS[team].primary);
  B.box(F,a-.12,a+.12,25.72,27.15,3.22,3.91,SM.PAINT,carbon,'');
  const number = SIGNS.car(2*team+k%2);
  B.sign(pt(F,a-.128,26.19,3.57),[F.lx,0,F.lz],.61,.61,number,white,SM.SIGN,[-F.tx,0,-F.tz]);
  if (k%2) return;
  const u=a+bw;
  B.beam(pt(F,u,27,4.05),pt(F,u,23.15,3.97),.23,.26,.16,SM.PAINT,carbon);
  B.beam(pt(F,u,26.99,3.18),pt(F,u,24.55,4),.1,.13,.09,SM.GALV,alloy);
  B.box(F,u-.18,u+.18,22.98,23.35,3.73,4.14,SM.PAINT,c,'');
  B.quad(pt(F,u-.12,23.08,3.72),pt(F,u+.12,23.08,3.72),pt(F,u+.12,23.3,3.72),pt(F,u-.12,23.3,3.72),SM.LAMP,white,DOWN,[2400,1,2400,1]);
}

// The old downhill boxes follow the grade and azimuth of the surveyed
// wall at both ends of every bay. The doors sit behind its collision
// plane and the two banks stop either side of the access crossing.
function enduranceBoxes(scene,points,upper) {
  const B = new GeomBuilder();
  const P = (p,l,h) => pt(p,0,-l,h);
  const depth = upper ? 13 : 10;
  for (let i=0; i<points.length-1; i+=2) {
    const f=points[i], g=points[Math.min(points.length-1,i+2)];
    const n=[f.lx,0,f.lz], width=g.along-f.along;
    const sheet = (l,h,r,j,m,c,normal=n) =>
      B.quad(P(f,l,h),P(g,l,h),P(g,r,j),P(f,r,j),m,c,normal);
    const [x,,z]=P(f,depth*.5,0);
    addKeepOut(x,z,depth*.65+2);
    sheet(.18,.075,.18,3.35,SM.SHUTTER,i%8 ? alloy : carbon);
    sheet(.04,3.35,.04,3.94,SM.PAINT,carbon);
    sheet(-.76,3.91,depth,3.91,SM.SOFFIT,alloy,DOWN);
    sheet(-.76,3.91,-.76,4.13,SM.PAINT,accents.spa);
    sheet(-.76,4.13,depth,4.13,SM.DECK,alloy,UP);
    sheet(.28,4.13,.28,5.18,SM.SCREENGLASS,white);
    sheet(1.85,4.13,1.85,6.67,SM.CURTAIN,[.21,.26,0]);
    sheet(depth,-2,depth,6.72,SM.CLAD,alloy,[-f.lx,0,-f.lz]);
    const crown=upper ? .9 : .15;
    sheet(-.2,6.62,depth,6.62,SM.SOFFIT,carbon,DOWN);
    sheet(-.2,6.62,-.2,6.9,SM.PAINT,white);
    sheet(-.2,6.9,5,6.9+crown,SM.ROOF,alloy,UP);
    sheet(5,6.9+crown,depth,6.72,SM.ROOF,alloy,UP);
    B.box(f,-.12,.12,-.42,0,-.3,4,SM.CLAD,white);
    B.beam(P(f,.28,5.2),P(g,.28,5.2),.065,.065,.065,SM.GALV,alloy);
    B.beam(P(f,1.85,4.12),P(f,.14,6.64),.12,.12,.12,SM.PAINT,white);
    if (width>3) B.sign(pt(f,width/2,.02,3.63),[-f.tx,0,-f.tz],3.25,.43,SIGNS.team((i>>2)%TEAMS.length),white,SM.SIGN,n);
  }
  for (const p of [points[0],points.at(-1)]) {
    const sign=p===points[0] ? -1 : 1, n=[p.tx*sign,0,p.tz*sign];
    B.quad(P(p,0,-2),P(p,depth,-2),P(p,depth,3.94),P(p,0,3.94),SM.CLAD,white,n);
    B.quad(P(p,1.85,4.1),P(p,depth,4.1),P(p,depth,6.72),P(p,1.85,6.72),SM.GLASS,alloy,n);
  }
  scene.add(B.mb,true,'endurance-boxes');
}

// Glazed balcony returns and the upper hospitality suites. The raised
// roof at Spa leaves an open viewing terrace in front of the lounges.
function hospitality(B,F,a0,a1,bw,id) {
  const n=[-F.lx,0,-F.lz], edge=accents[id];
  const face = (a,b,l,h,k,m,col) => B.quad(pt(F,a,l,h),pt(F,b,l,h),pt(F,b,l,k),pt(F,a,l,k),m,col,n);
  // The return is the first elevation drivers see on pit entry.
  // Put the louvres and name board over a recessed stairwell window.
  const end = [-F.tx,0,-F.tz], right = [F.lx,0,F.lz];
  const pane = (s,t,u,h,k,mat,c) => B.quad(pt(F,s,t,h),pt(F,s,u,h),pt(F,s,u,k),pt(F,s,t,k),mat,c,end);
  B.box(F,a0-.48,a0,28.1,44.7,-.25,9.4,SM.CLAD,alloy,'bt');
  pane(a0-.51,28.2,44.5,4.25,9.23,SM.CURTAIN,[.26,.5,0]);
  for (let i=0;i<14;i++) {
    const l=28.25+i*1.24;
    B.box(F,a0-.82,a0-.5,l-.055,l+.055,4.2,9.4,SM.PAINT,white,'bt');
  }
  B.box(F,a0-.88,a0-.47,28.05,44.7,4.14,5.68,SM.PAINT,carbon,'');
  pane(a0-.9,28.05,44.7,4.14,4.3,SM.PAINT,edge);
  B.sign(pt(F,a0-.91,36.38,4.99),right,15.5,.97,SIGNS.circuit,white,SM.SIGN,end);
  face(a0,a1,25.23,5.21,6.22,SM.SCREENGLASS,white);
  face(a0,a1,25.18,5,5.21,SM.PAINT,edge);
  for (let a=a0; a<a1-.1; a+=bw) {
    B.box(F,a-.085,a+.085,25.08,25.22,5.12,9.4,SM.PAINT,white,'bt');
    B.beam(pt(F,a,25.15,8.12),pt(F,a,23.36,9.41),.1,.15,.08,SM.GALV,alloy);
  }
  if (id!=='spa') return;
  // Concrete cores, recessed end glazing and a thin metal roof over
  // three setback volumes, leaving service breaks between them.
  for (const [lo,hi] of [[1,11],[12,25],[26,37]]) {
    const a=a0+lo*bw, b=Math.min(a1,a0+hi*bw);
    B.box(F,a,b,29,44,9.94,13.32,SM.CLAD,alloy,'bn');
    face(a,b,28.98,9.95,13.32,SM.CURTAIN,[.54,.34,0]);
    face(a,b,24.2,9.95,11,SM.SCREENGLASS,white);
    B.box(F,a,b,24.16,24.24,11,11.08,SM.GALV,alloy);
    B.box(F,a-.65,b+.65,23.7,45,13.32,13.69,SM.ROOF,white,'bn');
    face(a-.65,b+.65,23.68,13.32,13.69,SM.PAINT,white);
    face(a-.65,b+.65,23.68,13.13,13.32,SM.PAINT,edge);
    B.quad(pt(F,a-.65,23.7,13.32),pt(F,b+.65,23.7,13.32),pt(F,b+.65,45,13.32),pt(F,a-.65,45,13.32),SM.SOFFIT,alloy,DOWN);
    for (let k=lo;k<=hi;k++) {
      const u=a0+k*bw;
      B.beam(pt(F,u,27.48,9.93),pt(F,u,25.15,13.33),.14,.2,.12,SM.PAINT,white);
      B.box(F,u-.105,u+.105,23.8,29,13,13.32,SM.PAINT,carbon,'t');
    }
  }
}

// GP race control. Continuous glazing and projecting floor plates
// around a compact service core, clear of the pit wall at ground level.
function controlTower(B,F,a) {
  const sides=32, centre=36.4;
  const p = (i,r,h) => {
    const theta=2*Math.PI*i/sides;
    return pt(F,a+r*Math.cos(theta),centre+r*Math.sin(theta),h);
  };
  const ring = (lo,hi,r,t,m,col) => {
    for (let i=0;i<sides;i++) {
      const angle=2*Math.PI*(i+.5)/sides, x=Math.cos(angle), z=Math.sin(angle);
      const normal=[x*F.tx+z*F.lx,0,x*F.tz+z*F.lz], w=2*Math.PI*r/sides;
      B.quad(p(i,r,lo),p(i+1,r,lo),p(i+1,t,hi),p(i,t,hi),m,col,normal,[i*w,0,(i+1)*w,hi-lo]);
    }
  };
  const slab = (r,h,d,c) => {
    ring(h,h+d,r,r,SM.PAINT,c);
    for(let i=0;i<sides;i++) {
      B.tri(p(i,r,h),p(i+1,r,h),p(0,0,h),SM.PAINT,alloy,DOWN);
      B.tri(p(i,r,h+d),p(i+1,r,h+d),p(0,0,h+d),SM.ROOF,alloy,UP);
    }
  };
  ring(-2,10.8,7.2,7.2,SM.CLAD,carbon);
  for (const h of [4.8,9.5]) {
    ring(h-3.48,h,7.23,7.23,SM.CURTAIN,[.46,.35,0]);
    slab(7.64,h,.27,white);
  }
  for (const h of [10.6,14.5,18.4]) {
    slab(10.6,h,.46,white);
    ring(h+.46,h+3.9,9.2,10.1,SM.CURTAIN,[.18,.35,0]);
    for(let i=0;i<sides;i++) B.beam(p(i,9.2,h+.46),p(i,10.1,h+3.9),.1,.1,.1,SM.GALV,alloy);
  }
  slab(11.45,22.3,.67,carbon);
  ring(22.48,22.76,11.46,11.46,SM.PAINT,accents.nurburgring24h);
  ring(22.92,24.2,7.8,7.8,SM.SCREENGLASS,white);
  B.box(F,a-2,a+2,centre-2,centre+2,22.91,25.04,SM.CLAD,alloy);
  B.beam(p(0,0,25),p(0,0,30),.15,.08,.1,SM.GALV,alloy);
  const [x,,z]=p(0,0,0);
  addKeepOut(x,z,15);
}

export { stadiumAt, stadiumSignals, flagPanel, timingStations, garageDetail, accents, controlTower, enduranceBoxes, hospitality };
