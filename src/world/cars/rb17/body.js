// The painted skins of the RB17: stiff bicubic nets fitted to the studio photographs, cut along the measured shut lines and openings. See panels.js.
import { assetBytes } from '../../../core/assets.js';
import { inflateRaw } from '../../../core/binary.js';
import { ZONE } from '../../carslot.js';
import { clamp, linspace, pchipPts } from './cad.js';
import { decodePanel, emitPanel } from './panels.js';
import { PANEL_DATA } from './panelData.js';

// Edge styles, in the order of the style numbers in panelData.js.
const STYLES = [
  null, // joint: another skin carries straight on
  { r: 0.0009, depth: 0.010 }, // shut line
  { r: 0.0060, depth: 0.034, ao: 0.22, segs: 7, inner: ZONE.TRIM }, // rim of the suspension openings
  { r: 0.0021, depth: 0.013, turn: Math.PI, fade: 0.045, fadeJoint: true }, // hemmed lip over the fender outlets
  { r: 0.0012, depth: 0.012 }, // sill against the glass and the carbon spine
  { r: 0.0018, depth: 0.0036 }, // trailing edge
  { r: 0.0036, depth: 0.022 }, // wheel arch
  { r: 0.0003, depth: 0.004 }, // open mouth: it runs out onto the bead (sideCarbon.js)
  { r: 0.0012, depth: 0.010 }, // lamp aperture
  null, // 9: unused (no outline carries it)
  { r: 0.0020, depth: 0.012 }, // hem
  null,
  { r: 0.0034, depth: 0.007, turn: 2.6, fade: 0.032 }, // overhanging lip of a louvre
  { r: 0.0090, depth: 0.090, turn: 1.5 }, // rolled rim of the tunnel behind the side pod
  { r: 0.0075, depth: 0.024 }, // front wheel arch
  { r: 0.0140, depth: 0.016, fade: 0.045, segs: 10 }, // soft inner edge of the rear fender along the outlet slot
  { r: 0.0025, depth: 0.026, ao: 0.25, inner: ZONE.TRIM, fade: 0.012 }, // step down into the louvre field beside the suspension bay
  { r: 0.0027, depth: 0.005, turn: 2.5, fade: 0.048, segs: 7 }, // lips of the louvres in that field: long tails
];

// The control nets are an asset: loadPanels() reads it (or takes its bytes, in the car worker) before anything here
// asks for a panel.
let netBytes = null, _panels = null;
const loadPanels = async (bytes) => { netBytes ??= await inflateRaw(bytes ?? await assetBytes('rb17_panels.bin')); };
function panels() {
  if (!netBytes) throw new Error('RB17 panels used before loadPanels()');
  return _panels ??= Object.fromEntries(Object.entries(PANEL_DATA).map(([name, p]) => [name, decodePanel(p, netBytes)]));
}
const panelSurface = (name) => panels()[name].surface;

// Surface frame of a panel over a plan position: Newton on (s, w) from the nearest of a grid of seeds (nu x nv over
// the domain, kept where keep(frame) holds). The upper panels run straight along s in their first parameter.
// Seed lists are cached per panel and per grid array, so pass a constant grid and its own keep.
const seeds = new Map();
const SKIN_GRID = [64, 28], UPWARD = (f) => f.n[2] > 0.12;
function seedList(name, grid, keep) {
  let byGrid = seeds.get(name);
  if (!byGrid) seeds.set(name, byGrid = new Map());
  let list = byGrid.get(grid);
  if (!list) {
    const surf = panels()[name].surface, [u0, u1, v0, v1] = surf.domain;
    list = [];
    for (const u of linspace(u0, u1, grid[0])) for (const v of linspace(v0, v1, grid[1])) {
      const f = surf.frame(u, v);
      if (keep(f)) list.push([u, v, f.p[0], f.p[1]]);
    }
    byGrid.set(grid, list);
  }
  return list;
}
function projectOnPanel(name, s, w, grid = SKIN_GRID, keep = UPWARD, tol = 1e-7) {
  const surf = panels()[name].surface, [u0, u1, v0, v1] = surf.domain;
  let best = null, bd = Infinity;
  for (const g of seedList(name, grid, keep)) {
    const d = (g[2] - s) ** 2 + (g[3] - w) ** 2;
    if (d < bd) { bd = d; best = g; }
  }
  let [u, v] = best, f = surf.frame(u, v);
  for (let k = 0; k < 8; k++) {
    const ds = s - f.p[0], dw = w - f.p[1];
    if (Math.abs(ds) + Math.abs(dw) < tol) break;
    const det = f.su[0] * f.sv[1] - f.su[1] * f.sv[0];
    if (Math.abs(det) < 1e-9) break;
    u = clamp(u + (ds * f.sv[1] - dw * f.sv[0]) / det, u0, u1);
    v = clamp(v + (dw * f.su[0] - ds * f.su[1]) / det, v0, v1);
    f = surf.frame(u, v);
  }
  return f;
}
const over = (name, s, w) => projectOnPanel(name, s, w);

// Lazy: no spline work at module import (tests, tools and the server import graph).
let _limits = null;
const limits = () => _limits ??= {
  bonnet: pchipPts([[-2.56, 0.20], [-2.50, 0.354], [-2.40, 0.585], [-2.30, 0.766], [-2.20, 0.870], [-2.10, 0.912],
    [-2.03, 0.918], [-1.925, 0.927], [-1.75, 0.958], [-1.60, 0.972], [-1.47, 0.971], [-1.40, 0.885], [-1.34, 0.840],
    [-1.25, 0.834], [-1.10, 0.853], [-0.97, 0.894], [-0.84, 0.928], [-0.745, 0.893], [-0.6475, 0.8305]]),
  clam: pchipPts([[-0.78, 0.535], [-0.60, 0.573], [-0.40, 0.600], [-0.20, 0.614], [0.05, 0.620], [0.25, 0.627],
    [0.35, 0.638], [0.4585, 0.6885], [0.60, 0.794], [0.75, 0.893], [0.90, 0.934], [1.06, 0.953], [1.30, 0.973],
    [1.55, 0.977], [1.62, 0.905], [1.70, 0.845], [1.80, 0.842], [1.95, 0.858], [2.075, 0.876], [2.20, 0.896]]),
  recess: [-1.76, -1.095, pchipPts([[-1.76, .588], [-1.742, .604], [-1.705, .618], [-1.66, .628], [-1.58, .636], [-1.46, .651], [-1.35, .672], [-1.215, .702], [-1.095, .726]])],
  rearWallW: pchipPts([[1.36, .612], [1.47, .617], [1.612, .618], [1.685, .6204], [1.756, .6236], [1.82, .6284], [1.886, .6353], [2.0, .650]]),
  rearWall: pchipPts([[1.36, .618], [1.47, .632], [1.612, .651], [1.685, .657], [1.756, .6606], [1.886, .659], [2.0, .668]]),
};
function topFrame(s, w) {
  const y = Math.abs(w), L = limits();
  if (s < -0.80) return over(y <= L.bonnet.eval(clamp(s, -2.56, -0.6475)) ? 'bonnet' : 'fenderF', s, y);
  if (y <= L.clam.eval(clamp(s, -0.78, 2.20))) return over('clam', s, y);
  return over(s < 0.50 ? 'flank' : 'fenderR', s, y);
}
const skinHeight = (s, w) => topFrame(s, w).p[2];

// Height of one panel over a plan position, or null where the panel does not reach.
function panelHeight(name, s, w) {
  const f = over(name, s, w);
  return Math.hypot(f.p[0] - s, f.p[1] - w) < 2e-4 ? f.p[2] : null;
}

// What covers the wheels: the lower of the two layers where the fender runs on beneath the outlet lip.
function wheelCover(s, w) {
  const L = limits(), front = s < 0, upper = over(front ? 'bonnet' : 'clam', s, w);
  const limit = front ? L.bonnet.eval(clamp(s, -2.56, -0.6475)) : L.clam.eval(clamp(s, -0.78, 2.20));
  const reach = over(front ? 'fenderF' : 'fenderR', s, w);
  const held = Math.hypot(reach.p[0] - s, reach.p[1] - w) < 2e-4;
  if (front && s > L.recess[0] && s < L.recess[1] && w > 0.55 && w < L.recess[2].eval(s) + 0.07) return Math.min(upper.p[2], over('recessF', s, w).p[2]) - 0.030;
  if (!front && s > 1.22 && s < 2.1 && w > 0.55 && w < 0.74) return Math.min(upper.p[2], L.rearWall.eval(clamp(s, 1.36, 2.0)) - 0.035 + Math.max(0, w - L.rearWallW.eval(clamp(s, 1.36, 2.0)) - 0.018) * 3.0 + Math.max(0, 1.36 - s, s - 1.96) * 1.2);
  if (w > limit) return held ? reach.p[2] : upper.p[2] - 0.02;
  return held ? Math.min(upper.p[2], reach.p[2]) : upper.p[2];
}

function addSkins(mesh) {
  for (const [name, panel] of Object.entries(panels())) {
    // c_: the pod's skin carries on bare past its paint line; t_: dark hollows behind the louvres
    const zone = name.startsWith('c_') ? ZONE.CARBON : name.startsWith('t_') ? ZONE.TRIM : ZONE.PAINT;
    emitPanel(mesh, panel, { zone, styles: STYLES, aoAt: zone === ZONE.TRIM ? () => 0.06 : null });
  }
}

// Drops the decoded nets and lookup caches once the car is built (the app builds it once).
function resetBodyCaches() {
  netBytes = _panels = _limits = null;
  seeds.clear();
}

export { loadPanels, addSkins, panelSurface, panelHeight, projectOnPanel, topFrame, skinHeight, wheelCover, resetBodyCaches };
