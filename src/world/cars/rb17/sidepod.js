// The undercut below the door carries on to the inboard edge of the long slot
// in the floor. The second blade is a separate pressing supported across it.
import { ZONE } from '../../carslot.js';
import { clamp, cubicPts, lerp, linspace, pchipPts, sstep5, vCross, vNorm, vSub } from './cad.js';
import { emitSkin, rollEdges } from './panels.js';
import { SERVICE_LINE, panelEdge, panelSurface, planFor } from './body.js';
import { addSideCarbon, carbonPlate } from './sideCarbon.js';

const surface = panelSurface('c_under');
const { faces: trims, frames } = planFor('c_under');
const styles = { 31: SERVICE_LINE };
const opts = { zone: ZONE.CARBON, frames };

// Intersect the upper carbon skin with the floor return at constant v.
const cut = .676;
const edge = [];
const loop = trims[0].outer;
for (let i = 0; i < loop.length; i++) {
  const a = loop[i], b = loop[(i + 1) % loop.length];
  if (a[1] < cut) edge.push(a);
  if ((a[1] < cut) !== (b[1] < cut)) {
    const u = lerp(a[0], b[0], (cut - a[1]) / (b[1] - a[1]));
    edge.push([u, cut, a[1] < cut ? 0 : a[2]]);
  }
}

const [ua, ub] = edge.filter(p => p[1] === cut).map(p => p[0]).sort((a, b) => a - b);
// The lower sweep uses this same row along the cut.
const stations = [...linspace(ua, lerp(ua, ub, .16), 21).slice(0, -1), ...linspace(lerp(ua, ub, .16), ub, 31)];
const start = edge.findIndex((p, i) => p[1] === cut && edge[(i + 1) % edge.length][1] === cut);
const rail = stations.slice(1, -1);
if (edge[start][0] > ua) rail.reverse();
edge.splice(start + 1, 0, ...rail.map(u => [u, cut, 0]));
const faces = [{ ...trims[0], outer: edge }, ...trims.slice(1)];
const seam = stations.map(u => surface.frame(u, cut));
const sillStations = seam.map(f => f.p[0]);

// Transverse landmarks in mm. The lower edge lands on the floor die. From the
// front it can be seen descending behind the upswept leading tip of the blade.
const rails = (rows, spline = pchipPts) => rows[0].slice(1).map((_, k) =>
  spline(rows.map(r => [r[0] / 1000, r[k + 1] / 1000])));
const [shoulderW, shoulderH, footW, footH] = rails([
  // station    step     floor joint
  [-405, 946.7, 149.4, 951.4, 115.9], [-385, 957.4, 148.0, 960.4, 118.2],
  [-365, 967.8, 146.0, 966.7, 120.0], [-346, 976.4, 142.5, 970.2, 121.2],
  [-319, 984.8, 135.7, 972.1, 121.3], [-287, 988.3, 125.8, 973.6, 116.8],
  [-246, 986.4, 115.3, 975.3, 105.2], [-210, 982.8, 108.7, 975.9,  94.7],
  [-155, 980.6, 100.5, 974.9,  78.1], [ -80, 979, 84, 971, 60],
  [   0, 977,  66, 967,  46],
  [  90, 976,  52, 965,  36], [ 225, 976,  48, 964,  31],
  [ 550, 976,  49, 964,  30], [ 915, 976,  49, 963,  32],
  [1190, 976,  48, 962,  35],
], cubicPts);
const sillFoot = s => [s, footW.eval(s), footH.eval(s)];

function undercutSection({ p, sv }) {
  const [s, w, h] = p, end = sillFoot(s);
  const height = shoulderH.eval(s);
  const width = shoulderW.eval(s);
  const flat = sstep5(-.21, .16, s);
  const slope = sv[2] / sv[1];
  // The long, shallow run turns down into a bevel above the slot. Hold its
  // spring line back as the section straightens out towards the rear wheel.
  const x = lerp(w, width, lerp(.50, .59, flat));
  const y = lerp(lerp(h, height, .39), h + (x - w) * slope - .002, flat);
  const section = [p];
  const cubic = (a, b, c, n) => {
    const start = section.at(-1);
    for (let i = 1; i <= n; i++) {
      const t = i / n, v = 1 - t;
      section.push([s, ...[0, 1].map(k => v ** 3 * start[k + 1] + 3 * v * t * (v * a[k] + t * b[k]) + t ** 3 * c[k])]);
    }
  };
  const d = (x - w) * .35, run = (width - x) * .29;
  const fall = (y - height) * lerp(.25, .16, flat);
  cubic([w + d, h + d * slope], [x - run, y + fall], [x, y], 5);
  cubic([x + run, y - fall], [width - run, height + .0015], [width - .0014, height + .0011], 5);
  // Tight return into the hidden bond, leaving a distinct edge on both sides.
  cubic([width + .0005, height + .00086], [width + .0004, height - .0008], [width - .00065, height - .00125], 4);
  const depth = height - end[2];
  const inset = Math.min(.0028, (width - end[1]) * .525);
  cubic([width - inset, height - .00125 - depth * .13], [end[1], end[2] + (height - end[2]) * .44], end.slice(1), 5);
  return section;
}

// The entire hollow and floor approach share one section. Follow that
// section to the leading cut, including the endpoint at the service seam.
const cheekFoot = [
  ...panelEdge('c_under', 10, 1),
  ...panelEdge('c_under', 10).filter(f => f.u < ua && f.v < cut),
  seam[0],
];

function addUndercut(mesh) {
  const v0 = mesh.vertexCount, i0 = mesh.i.length;
  for (const face of faces) {
    const chains = emitSkin(mesh, surface, face, opts);
    rollEdges(mesh, chains, styles, opts);
  }
  // Use the actual panel tessellation for the join, including the two trim
  // intersections. The first row also borrows the panel's exact normals.
  const rows = seam.map(undercutSection);
  let prev;
  for (let i = 0; i < rows.length; i++) {
    const here = rows[i], a = rows[Math.max(0, i - 1)], b = rows[Math.min(i + 1, rows.length - 1)];
    const row = here.map((p, j) => {
      const n = j ? vNorm(vCross(vSub(b[j], a[j]), vSub(here[Math.min(j + 1, here.length - 1)], here[j - 1]))) : seam[i].n;
      return mesh.v(p, n, ZONE.CARBON);
    });
    if (prev) for (let j = 1; j < row.length; j++) mesh.quad(prev[j - 1], row[j - 1], row[j], prev[j]);
    prev = row;
  }
  mesh.mirrorRange(v0, i0);
}

// Outer hem, then inner hem. 005 gives the plan of the slot, 003 and 004 the
// different falls of its edges. The outer edge runs almost parallel to the
// road after the first support, turning up slightly ahead of the tyre.
const [outW, outH, inW, inH] = rails([
  [-237, 1001, 120, 990, 116], [-210, 1004, 115, 989, 112],
  [-130, 1015,  96, 988,  94], [ -45, 1025,  77, 987,  75],
  [  45, 1034,  59, 986,  55], [ 120, 1039,  44, 985,  46],
  [ 195, 1041,  35, 985,  44], [ 260, 1041,  32, 985,  44],
  [ 625, 1041,  32, 985,  44], [ 900, 1042,  33, 985,  43],
  [1170, 1043,  35, 979,  43], [1240, 1043,  36, 970,  43],
]);
function bladeHeight(s, w) {
  const t = clamp((w - inW.eval(s)) / (outW.eval(s) - inW.eval(s)), 0, 1);
  const crown = lerp(.00045, .0022, sstep5(-.19, .21, s));
  const h = lerp(inH.eval(s), outH.eval(s), t) + 4 * crown * t * (1 - t);
  const rise = clamp((outW.eval(s) - w) / .056, 0, 1);
  const upturn = outH.eval(s) + .050 * (1 - (1 - rise) ** 1.85);
  return lerp(h, upturn, sstep5(1.112, 1.24, s));
}

function addSidepods(mesh) {
  mesh.label('undercut');
  addUndercut(mesh);
  mesh.label('sillBlade');
  const ss = [-.236, -.234, -.231, -.226, -.219, ...linspace(-.21, .30, 23), ...linspace(.35, 1.05, 13), ...linspace(1.08, 1.24, 12)];
  const blade = ss.map(x => linspace(0, 1, 9).map(t => {
    const s = x + .006 * (2 * t - 1) ** 2 * sstep5(-.205, -.236, x) - .008 * (1 - t) * sstep5(1.19, 1.24, x);
    const w = lerp(inW.eval(s), outW.eval(s), t);
    return [s, w, bladeHeight(s, w)];
  }));
  carbonPlate(mesh, blade, { half: .00145 });
  addSideCarbon(mesh, bladeHeight, surface);
}

export { addSidepods, cheekFoot, sillFoot, sillStations };
