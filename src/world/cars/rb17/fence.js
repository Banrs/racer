// The upright carbon fence ahead of the rear wheel, a hoop with an open window, standing on the blade beside the sill (003, 004,
// 006, 007). Car frame [s aft, w right, h up] in metres; tables are in mm where they say so.
import { ZONE } from '../../carslot.js';
import { bezier, clamp, emitLattice, lerp, linspace, pchipPts, vAdd, vCross, vNorm, vSub } from './cad.js';
import { curveThrough } from './carbonDetails.js';
import { sheet, spaced } from './rearShapes.js';

const HALF = .00185; // half its thickness
// Edge of the window and the outer edge in mm, from the front foot over the top and down to the rear foot, by pairs of points [s, h].
const RUNGS = [[925, 38, 715, 39], [927.5, 55, 736, 50.5], [932, 62.5, 751, 60], [941.5, 73.3, 774.5, 75], [951.6, 84.6, 797, 94.6], [961, 96.5, 818.4, 115.5], [970, 109.3, 839.2, 137.1],
  [980, 121, 865, 166], [993, 128.5, 899, 204.7], [1008, 131.6, 938.6, 249.9], [1028, 133.3, 979, 294.3], [1045, 134.2, 1002, 318], [1060, 135, 1024, 335.2], [1080, 136.3, 1053, 344.1],
  [1105, 137.6, 1090, 347.2], [1135, 138.6, 1135, 350], [1165, 138.3, 1170, 351.6], [1181, 137, 1189, 352.1], [1186, 136, 1191, 350], [1194, 133.6, 1192.5, 330], [1204, 129, 1196.8, 277.5],
  [1210, 121, 1204.3, 218], [1214.5, 110, 1211.6, 173.6], [1219, 93, 1219.6, 129.4], [1223.5, 74, 1226.8, 92], [1228, 57, 1232, 66], [1232, 43, 1237.6, 41]];
const TOP_CORNER = [17, 18]; // numbers of the two pairs at the corner above the window
// Middle of the fence: its width by station at h = .040, in mm. It leans out as it rises.
const PLAN = pchipPts([[722, 1015.5], [760, 1016.5], [802, 1018.3], [860, 1020], [939, 1023.3], [1000, 1026], [1060, 1029.7],
  [1120, 1033.5], [1190, 1036.8], [1240, 1034]].map(q => q.map(x => x * .001)));
const middle = (s, h) => [s, PLAN.eval(s) + .008 * (h - .04), h];

// `blade(s, w)`: height of the blade it stands on.
function addFence(mesh, blade) {
  const line = curveThrough(RUNGS.map(([a, b, c, d]) => [c, d, 0, a, b]), 1000, pchipPts);
  const rung = t => { const [s, h, , s0, h0] = line(t); return [[s0, h0], [s, h]]; };
  const even = spaced(t => rung(t).map(([s, h]) => [s, 0, h]), 0, line.end, .0002, .10);
  const stations = [...new Set([...even, ...TOP_CORNER.map(k => line.along[k])])].sort((a, b) => a - b), last = stations.length - 1;
  sheet(mesh, stations.map((t, i) => {
    const [window, outer] = rung(t), foot = !i || i === last;
    return linspace(0, 1, 4).map(x => {
      const [s, h] = [0, 1].map(k => lerp(window[k], outer[k], x));
      return middle(s, foot ? blade(s, PLAN.eval(s)) - .004 : h);
    });
  }), { half: HALF, ao: .9, open: (i, j, k) => i !== k || (i > 0 && i < last) });
  addFlange(mesh, blade);
}

// Outline of the front foot's flange on the blade in mm, from the front along the outer side and back along the inner one (005, 007).
const FOOT = [[704.5, 1014], [707, 1018.5], [713.5, 1023], [736, 1028.4], [782, 1031.6], [828, 1034], [878, 1035.2], [918, 1034.4], [932, 1031.5], [938, 1026.5], [935, 1021.5], [922, 1017.5],
  [896, 1012.4], [850, 1007.4], [805, 1006.5], [759, 1007.5], [725, 1010.3], [709, 1011.8]];
const FOOT_FROM = .7235, FOOT_TO = .9285; // stations between which the fence stands on it

// Hollow round from the fence, 10 mm up, down to that outline. The fence's front edge is a slope: there the round starts lower.
function addFlange(mesh, blade) {
  const line = curveThrough([...FOOT, FOOT[0]].map(q => [...q, 0])), outline = spaced(t => [line(t)], 0, line.end, .00015, .05).slice(0, -1).map(line);
  const rows = outline.map(([s, w], i) => {
    const x = clamp(s, FOOT_FROM, FOOT_TO), y = PLAN.eval(x), foot = [x, y + clamp(w - y, -HALF, HALF), blade(x, y) + .0007];
    const high = vAdd(foot, [0, 0, Math.min(.010, .0006 + .5 * (x - FOOT_FROM))]), low = [s, w, blade(s, w) + .0003], round = t => bezier(high, foot, foot, low, t);
    const around = vSub(outline[(i + 1) % outline.length], outline.at(i - 1));
    return [0, .2, .45, .7, 1].map(t => ({ p: round(t), n: vNorm(vCross(around, vSub(round(Math.min(1, t + .02)), round(Math.max(0, t - .02))))) }));
  });
  emitLattice(mesh, [...rows, rows[0]], { zone: ZONE.CARBON, ao: .85 });
}

export { addFence };
