// The butterfly door rotates on the line between the leading ends of
// the two recessed leaves. Studio 005/012 closed, 015/016 open.
// Authoring coordinates [aft, right, up] in metres.
import { PKG, greenhouseEdge } from './package.js';
import { emitSweep, lerp, vAdd, vScale, vSub, vNorm, linspace } from './cad.js';

const foot = [-.839, .490, .672], head = [-.682, .209, .958];
const pin = vNorm(vSub(head, foot));
const travel = 96 * Math.PI / 180;

// Both short journals terminate inside the skin. Their centres lie on
// the same axis as the door, so the leading ends turn in their sockets.
function addDoorJournals(mesh, zone) {
  for (const [origin, start, end, radius] of [[foot, -.016, -.005, .00165], [head, -.005, .0006, .0014]]) {
    emitSweep(mesh, [start, end].map(t => vAdd(origin, vScale(pin,t))),
      (_, a) => [radius*Math.cos(a), radius*Math.sin(a)], { nSect: 12, zone, ao: .42 });
  }
}

function doorHinge(side) {
  const left = side < 0;
  return {
    part: left ? PKG.PART.DOOR_L : PKG.PART.DOOR_R,
    channel: left ? 'door' : 'passengerDoor',
    pivot: [side * foot[1], foot[2], foot[0]],
    axis: [side * pin[1], pin[2], pin[0]], angle: [0, side * travel],
  };
}

function doorPair(mesh, start) {
  for (let i = start; i < mesh.vertexCount; i++) {
    mesh.part[i] = mesh.p[i * 3] < 0 ? PKG.PART.DOOR_L : PKG.PART.DOOR_R;
  }
}

// A single plan for the painted hinge and its pocket. Follow the sill
// through the transverse bonnet joint. The inset is measured in metres.
const half = .0116, front = -.849, back = -.640, heelEnd = -.702;
const centre = s => greenhouseEdge(s).w + .018;
const point = (s, d) => [s - .24*d, centre(s) + d];
// One end cap, from inboard to outboard. Keep the sections across the
// corners paired so that the two sides have the same stations.
function hingeEnd(aft, inset = 0) {
  const radius = .008 - inset, sign = aft ? 1 : -1;
  const x = aft ? back - .008 : front + .008;
  const arc = side => linspace(0, Math.PI/2, 7).map(t =>
    point(x + sign*radius*Math.cos(t), side*(half-.008 + radius*Math.sin(t))));
  return [...arc(-1).reverse(), ...arc(1)];
}

function hingeOutline(inset) {
  const row = sign => linspace(front+.008, back-.008, 23).slice(1,-1).map(x => point(x, sign*(half-inset)));
  return [...hingeEnd(false, inset).reverse(), ...row(-1), ...hingeEnd(true, inset), ...row(1).reverse()];
}

// The slot crosses the shut line. Intersect each original trim in its
// own UV chart, then carry the new edge around its end of the pocket.
function hingeNotch(face, name, surface, sample) {
  const aft = name === 'clam', loop = face.outer;
  const offset = q => {
    const [s,w] = surface.frame(q[0],q[1]).p;
    let d = w - centre(s);
    for (let i = 0; i < 5; i++) d = w - centre(s + .24*d);
    return d;
  };
  const inside = [];
  loop.forEach((q,i) => {
    const [s,w] = surface.frame(q[0],q[1]).p;
    if (q[2] === 1 && s > -.781 && s < -.761 && w > .49 && w < .53 && Math.abs(offset(q)) < half) inside.push(i);
  });
  if (!inside.length) return face;
  const first = inside[0], last = inside.at(-1);
  function cut(a,b) {
    const uv = t => [lerp(a[0],b[0],t),lerp(a[1],b[1],t),1];
    let lo = 0, hi = 1;
    for (let k = 0; k < 24; k++) {
      const t = .5*(lo+hi);
      if (Math.abs(offset(uv(t))) < half) lo = t; else hi = t;
    }
    return uv(.5*(lo+hi));
  }
  const begin = cut(loop[first], loop[first-1]), end = cut(loop[last], loop[last+1]);
  const side = Math.sign(offset(begin));
  const uv = ([s,w]) => [...sample(name,s,w,true).slice(0,2),44];
  const rail = (q,sign) => {
    const x = surface.frame(q[0],q[1]).p[0] + .24*half*sign, y = aft ? back-.008 : front+.008;
    return linspace(x, y, Math.ceil(Math.abs(x-y)/.009)+1).slice(1,-1).map(s => uv(point(s,sign*half)));
  };
  const cap = hingeEnd(aft);
  if (side > 0) cap.reverse();
  begin[2] = 44;
  const notch = [begin, ...rail(begin,side), ...cap.map(uv), ...rail(end,-side).reverse(), end];
  // Split off the inboard lip at the root of the arm. It must move with
  // the door and retain the surface and the painted edge of the clam.
  if (aft) {
    const station = q => surface.frame(q[0], q[1]).p[0];
    const sill = loop.findLastIndex((q,i) => i < first && q[2] === 4 && station(q) >= heelEnd);
    const cross = station(loop[sill]) - .001;
    const corner = uv(point(cross-.24*half, -half));
    const trim = notch.findIndex(q => station(q) >= cross-.001);
    const inset = (a, b) => {
      const t = .0008 / (station(a) - station(b));
      return [lerp(a[0], b[0], t), lerp(a[1], b[1], t)];
    };
    const heel = [inset(loop[sill], loop[sill+1]), ...loop.slice(sill+1,first), ...notch.slice(0,trim),
      inset(corner, notch[trim-1])];
    const outer = [...loop.slice(0,sill), [...loop[sill].slice(0,2),44], corner,
      ...notch.slice(notch.findIndex(q => station(q) > cross+.001)), ...loop.slice(last+1)];
    return { ...face, outer, heel: { outer: heel.map(([u,v]) => [u,v,45]), holes: [] } };
  }
  return { ...face, outer: [...loop.slice(0,first), ...notch, ...loop.slice(last+1)] };
}

export { addDoorJournals, doorHinge, doorPair, hingeOutline, hingeNotch, heelEnd };
