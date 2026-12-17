// Inner surface of the duct behind the front wheel.
import { cubicPts, linspace, lerp, sstep5, vAdd, vDot, vLerp, vScale, vSub } from './cad.js';
import { panelEdge } from './body.js';
import { loftGrid, roofEdge } from './sideCarbon.js';

// Match the underside at the rolled opening and carry the real section
// of the jamb forward to a free edge above the suspension.
function addMouthRoof(mesh) {
  const v0 = mesh.vertexCount, i0 = mesh.i.length;
  const end = panelEdge('jamb', 0, 0, [0, 8]);
  const a = end[0].p, b = end.at(-1).p;
  const section = end.map(({ p, n }) => {
    const t = (p[1] - a[1]) / (b[1] - a[1]);
    return { t, p, n };
  });
  const rows = roofEdge.map(({ p, n }, i) => {
    if (i === roofEdge.length - 1) return end;
    const x = (p[0] - roofEdge[0].p[0]) / (a[0] - roofEdge[0].p[0]);
    const seat = sstep5(.64, 1, x);
    const inner = [p[0] - .132 * (1 - x) ** 2, lerp(.625, .668, x), .595 - .010 * x];
    const sweep = vSub(inner, p);
    const tangent = vScale(n, -vDot(sweep, n));
    return section.map(({ t, p: endP, n: endN }, j) => {
      if (!j) return { p, n };
      const q = vAdd(vLerp(p, inner, t), vScale(tangent, t * (1 - t) ** 6));
      q[2] += .011 * Math.sin(Math.PI * t) ** 2;
      const diff = vSub(p, a);
      diff[1] *= 1 - sstep5(0, .88, t);
      diff[2] = (-diff[0] * endN[0] - diff[1] * endN[1]) / endN[2];
      return { p: vLerp(q, vAdd(endP, diff), seat) };
    });
  });
  loftGrid(mesh, rows, false);
  mesh.mirrorRange(v0, i0);
}

// Plenum behind the six oblique openings. The inner face slopes down
// towards the rear and narrows under the overhanging rear shoulder.
// Cross-sections are measured along the tilted face of the sidepod.
function addOutletDuct(mesh) {
  const v0 = mesh.vertexCount, i0 = mesh.i.length;
  const sections = [
    [-.335, -.143, .132, .014], [-.218, -.142, .152, .004], [-.122, -.137, .178, -.006],
    [-.035, -.129, .207, -.016], [.070, -.098, .224, -.030], [.215, -.056, .238, -.052],
    [.366, -.018, .254, -.077], [.510, .018, .261, -.108], [.648, .047, .263, -.145],
    [.716, .074, .258, -.168], [.785, .116, .247, -.187], [.820, .155, .232, -.195],
  ];
  const [top, bottom, depth] = [1, 2, 3].map(i => cubicPts(sections.map(row => [row[0], row[i]])));
  const rows = linspace(-.335, .82, 38).map(s => {
    const start = top.eval(s), end = bottom.eval(s);
    const at = (t, h) => ({ p: [s, .700 + .8 * t + .6 * h, .55 - .6 * t + .8 * h] });
    const h = depth.eval(s);
    return [at(start + .009, h - .045), at(start + .002, h - .016),
      at(start, h - .006), at(start + .002, h - .002),
      ...linspace(start + .008, end - .008, 6).map(t => at(t, h)),
      at(end - .002, h - .002), at(end, h - .006), at(end - .002, h - .016), at(end - .009, h - .045)];
  });
  loftGrid(mesh, rows, false);
  mesh.mirrorRange(v0, i0);
}

function addLiners(mesh) {
  mesh.label('outletDuct');
  addOutletDuct(mesh);
  mesh.label('mouthRoof');
  addMouthRoof(mesh);
}

export { addLiners };
