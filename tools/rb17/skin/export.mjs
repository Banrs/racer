#!/usr/bin/env node
// Freezes the generator's top skin and its feature lines for tools/rb17/skin/solve.py.
//
//   node tools/rb17/skin/export.mjs [--out tools/rb17/skin/prior.json]
//
// The top skin is the painted upper surface as a height over the plan, h(s, w): bonnet, front fender caps,
// shoulders and rear haunches. This samples it on a grid, with a mask saying what each cell is, and writes the
// lines along which the refit must hold it: edges it shares with other surfaces, rims of openings, and the top and
// foot of every bank. Car frame [s, w, h] in metres, right-hand side.
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..', '..');
const load = p => import(pathToFileURL(join(ROOT, 'src', 'world', 'cars', 'rb17', p)).href);
const cad = await load('cad.js'), pkg = await load('package.js');
const fb = (await load('forebody.js')).skinPrior, sp = (await load('sidepod.js')).skinPrior;
const { fenderToe } = await load('frontFender.js');
const curves = JSON.parse(readFileSync(join(ROOT, 'tools', 'rb17', 'photo-curves.json'), 'utf8'));
const out = process.argv.includes('--out') ? resolve(process.argv[process.argv.indexOf('--out') + 1])
  : join(ROOT, 'tools', 'rb17', 'skin', 'prior.json');

const AFT = pkg.FOREBODY_AFT_S, GH = pkg.GH_S0, END = sp.end;
const inside = (s, w, poly) => cad.sdfPolygon(s, w, poly) < 0;
const sillW = s => (s > GH ? pkg.greenhouseEdge(s).w : 0);

// MASK: 0 nothing, 1 forebody deck, 2 shoulder and haunch deck, 3 inside an opening, 4 gilled waist ahead of its
// fork, 5 fender cap carried on beyond its lip (the shelf below is drawn from it).
function sample(s, w) {
  if (w < sillW(s) - 1e-9) return [NaN, 0];
  if (s < AFT) {
    if (!inside(s, w, fb.deckPoly)) return [NaN, 0];
    const h = fb.height(s, w);
    if (inside(s, w, fb.bay) || inside(s, w, fb.lamp)) return [h, 3];
    if (s > fb.gapRange[0] && s < fb.gapRange[1] && w > fb.gapEdgeW(s)) return [h, 5];
    return [h, 1];
  }
  if (s > END) return [NaN, 0];
  const edge = sp.deckWidth(s);
  if (w <= edge) return [sp.height(s, w), inside(s, w, sp.rearBay) ? 3 : 2];
  if (s > AFT + .17 && s < .30 && w <= sp.bladeSection(s).wt) return [sp.bladeRoof(s, w), 4];
  return [NaN, 0];
}
const S0 = -2.66, D = .0125, NS = Math.round((2.20 - S0) / D) + 1, NW = Math.round(1.08 / D) + 1;
const h = [], mask = [];
for (let i = 0; i < NS; i++) for (let j = 0; j < NW; j++) {
  const [v, m] = sample(S0 + i * D, j * D);
  h.push(m ? Math.round(v * 1e4) : 0); mask.push(m);
}

const rails = [];
const span = (a, b, step) => {
  const n = Math.max(2, Math.round((b - a) / step) + 1);
  return Array.from({ length: n }, (_, i) => a + (b - a) * i / (n - 1));
};
const prior = (s, w) => (s < AFT ? fb.height(s, w) : sp.height(s, w));
// kind: "edge" is shared with another surface and held exactly; "line" is a feature whose height is the prior,
// smoothed along its length by the solver; "measured" was triangulated from the photographs.
const rail = (name, kind, pts, extra = {}) => rails.push({ name, kind, pts: pts.map(p => p.map(v => +v.toFixed(5))), ...extra });

rail('sill', 'edge', span(GH + .05, END, .01).map(s => { const e = pkg.greenhouseEdge(s); return [s, e.w, e.h]; }));
// The first row of the skirt is the outer edge of the deck. Where the skirt is seated on the deck (lamp) or
// lifted to the fender (follow), it follows the skin and holds nothing.
const E = fb.edge, edge = [];
for (let i = 0; i < fb.edgeCount; i++) {
  const a = Math.max(0, i - 1), b = Math.min(fb.edgeCount - 1, i + 1);
  let tx = E.s[b] - E.s[a], ty = E.w[b] - E.w[a];
  const tl = Math.hypot(tx, ty) || 1; tx /= tl; ty /= tl;
  const nx = ty, ny = -tx, hold = (1 - fb.seat(i / (fb.edgeCount - 1))) * (1 - fb.follow(E.s[i], E.w[i]));
  if (E.s[i] < AFT && hold > .02) edge.push([E.s[i], E.w[i], E.h[i], nx, ny, E.gs[i] * nx + E.gw[i] * ny, hold]);
}
rail('skirt', 'edge', edge, { slope: true });
rail('centre', 'line', span(E.s[0] + .02, GH - .01, .01).map(s => [s, 0, prior(s, 0)]));
rail('shut', 'measured', curves.shut.points);
// Height along the rim of the front bay from the triangulated loop, laid onto the outline the skin is cut along.
const loop = curves.bay.points;
function near(s, w) {
  let best = Infinity, at = 0;
  for (let i = 0; i < loop.length; i++) {
    const p = loop[i], q = loop[(i + 1) % loop.length], ds = q[0] - p[0], dw = q[1] - p[1];
    const t = Math.max(0, Math.min(1, ((s - p[0]) * ds + (w - p[1]) * dw) / (ds * ds + dw * dw || 1)));
    const d = Math.hypot(s - p[0] - t * ds, w - p[1] - t * dw);
    if (d < best) { best = d; at = p[2] + t * (q[2] - p[2]); }
  }
  return [at, best];
}
let worst = 0, sum = 0;
const bayRim = fb.bay.filter((_, i) => i % 2 === 0).map(([s, w]) => {
  const [m, d] = near(s, w), p = prior(s, w);
  worst = Math.max(worst, Math.abs(m - p)); sum += Math.abs(m - p);
  return [s, w, p, m, d];
});
console.log(`front bay rim: measured against prior, mean ${(sum / bayRim.length * 1000).toFixed(1)} mm, worst ${(worst * 1000).toFixed(1)} mm`);
rail('frontBay', 'line', bayRim.map(p => p.slice(0, 3)), { closed: true, measured: bayRim.map(p => +p[3].toFixed(5)) });
rail('tongueFoot', 'line', span(-2.36, -2.06, .01).map(s => { const w = fb.loftRail(s, 2); return [s, w, prior(s, w)]; }));
for (const [name, offset, a, b] of [['fenderBankTop', .12, -2.05, -1.12], ['fenderCrown', .31, -2.20, -1.05]]) {
  rail(name, 'line', span(a, b, .01).map(s => { const w = fenderToe(s) + offset; return [s, w, prior(s, w)]; }));
}
rail('capLip', 'line', span(fb.gapRange[0] + .01, fb.gapRange[1] - .01, .01).map(s => { const w = fb.gapEdgeW(s); return [s, w, prior(s, w)]; }));
rail('bankFoot', 'measured', span(sp.footRange[0], sp.footRange[1], .01).map(s => [s, sp.footW(s), sp.footH(s)]));
rail('clamOuter', 'line', span(AFT + .02, END, .01).map(s => { const w = sp.deckWidth(s); return [s, w, prior(s, w)]; }));
const H = sp.haunchRails.map(r => s => r.eval(s));
rail('haunchToe', 'line', span(.95, 2.16, .01).map(s => [s, H[0](s), prior(s, H[0](s))]));
rail('haunchLip', 'line', span(.95, 2.16, .01).map(s => [s, H[2](s), prior(s, H[2](s))]));
rail('haunchCrest', 'line', span(.80, 2.16, .01).map(s => [s, .890, prior(s, .890)]));
rail('rearBay', 'line', sp.rearBay.filter((_, i) => i % 2 === 0).map(([s, w]) => [s, w, prior(s, w)]), { closed: true });
rail('tail', 'line', span(sillW(END) + .01, sp.tailWidth, .01).map(w => [END, w, prior(END, w)]));

writeFileSync(out, JSON.stringify({ frame: 'car [s, w, h], right side', grid: { s0: S0, d: D, ns: NS, nw: NW, unit: 1e-4, h, mask }, rails }));
console.log(`${NS} x ${NW} cells at ${D * 1000} mm, ${rails.length} lines -> ${out}`);
for (const r of rails) console.log(`  ${r.name.padEnd(14)} ${r.kind.padEnd(9)} ${String(r.pts.length).padStart(4)} points`);
