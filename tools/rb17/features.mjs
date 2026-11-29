#!/usr/bin/env node
// Writes the forebody's construction curves as 3D polylines in the car frame [s, w, h], for photo.py to project
// onto the photographs (tools/rb17/out/dump/features.json). Each curve is written for the right-hand side and,
// with the suffix "_L", mirrored for the left.
//
//   node tools/rb17/features.mjs [--out tools/rb17/out/dump/features.json]
import { mkdirSync, readFileSync, unlinkSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const dir = join(ROOT, 'src', 'world', 'cars', 'rb17');
const argv = process.argv.slice(2);
const outPath = argv.includes('--out') ? resolve(argv[argv.indexOf('--out') + 1]) : join(ROOT, 'tools', 'rb17', 'out', 'dump', 'features.json');

let text = readFileSync(join(dir, 'forebody.js'), 'utf8');
text = text.replace(/^export \{[^}]*\};\s*$/m, '');
// Appended to the module, so it sees the private construction names without the shipped file carrying QA code.
text += `
import { CarMesh as FeatureMesh } from './cad.js';
function __features() {
  const out = {};
  const on = (pts) => pts.map(([s, w]) => [s, w, deckUpper(s, w)]);
  const closed = (pts) => [...pts, pts[0]];
  const has = (f) => { try { return f() !== undefined; } catch { return false; } };
  if (has(() => _bayPoly)) out.bay = on(closed(_bayPoly));
  if (has(() => bayRim)) out.bay = closed(bayRim());
  if (has(() => _lamp.poly)) out.lamp = on(closed(_lamp.poly));
  if (has(() => LAMP_BLOCKS)) {
    LAMP_BLOCKS.forEach((b, i) => {
      const centre = vAdd(b.c, vScale(b.n, b.H + 0.0008));
      out['block' + i] = [[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]].map(([a, c]) =>
        vAdd(centre, vAdd(vScale(b.T, a * 0.0067), vScale(b.B, c * 0.0075))));
    });
  } else if (has(() => LAMP_CELLS)) {
    LAMP_CELLS.forEach((c, i) => {
      const q = [[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]].map(([a, b]) => [c.c[0] + a * c.hx * c.t[0] - b * c.hy * c.t[1], c.c[1] + a * c.hx * c.t[1] + b * c.hy * c.t[0]]);
      out['cell' + i] = on(q);
    });
  }
  const edge = [], low = [], mid = [];
  for (let i = 0; i <= 400; i++) {
    const t = i / 400;
    edge.push(_skirt.frame(t, 0).p); low.push(_skirt.frame(t, 1).p); mid.push(_skirt.frame(t, 0.5).p);
  }
  out.edge = edge; out.skirtLow = low; out.skirtMid = mid;
  const lip = [];
  for (let i = 0; i <= 120; i++) { const s = lerp(GAP_S0, GAP_S1, i / 120); lip.push([s, gapEdgeW(s), deckUpper(s, gapEdgeW(s))]); }
  out.gapLip = lip;
  const centre = [], cowl = [];
  for (let i = 0; i <= 160; i++) { const s = lerp(-2.60, FOREBODY_AFT_S, i / 160); centre.push([s, 0, deckUpper(s, 0)]); }
  out.centre = centre;
  for (let i = 0; i <= 120; i++) { const s = lerp(-1.902, FOREBODY_AFT_S, i / 120), e = greenhouseEdge(s); cowl.push([s, e.w, e.h]); }
  out.cowl = cowl;
  const tyre = [], rim = [];
  const wOut = PKG.halfTrackF + PKG.tyreF.sectionHalfW;
  const angle = p => Math.atan2(p[2] - PKG.archF.h, p[0] - PKG.archF.s);
  const arch = addSkirt(new FeatureMesh()).flatMap(loop => loop.pts.map(({u, v}) => _skirt.frame(u, v).p))
    .filter(p => {
      const a = angle(p), q = frontArchPoint(a);
      return a >= -4 * Math.PI / 180 && Math.hypot(p[0] - q[0], p[2] - q[1]) < .001;
    }).sort((a, b) => angle(a) - angle(b));
  for (let i = 0; i <= 96; i++) {
    const a = TAU * i / 96, c = Math.cos(a), sn = Math.sin(a);
    tyre.push([PKG.sFront + PKG.tyreF.radius * c, wOut - 0.045, PKG.tyreF.radius + PKG.tyreF.radius * sn]);
    rim.push([PKG.sFront + PKG.tyreF.rimFlangeR * c, wOut - 0.012, PKG.tyreF.radius + PKG.tyreF.rimFlangeR * sn]);
  }
  out.arch = arch; out.tyre = tyre; out.rim = rim;
  if (has(() => _louvres)) _louvres.forEach((L, i) => { out['louvre' + i] = on(L.centre); });
  // Sections of the deck across the car, for reading the surface against the photographs' highlights and horizons.
  for (const s of [-2.4, -2.2, -2.0, -1.8, -1.6, -1.4, -1.2, -1.0]) {
    const row = [];
    for (let i = 0; i <= 100; i++) { const w = 1.0 * i / 100; if (sdfPolygon(s, w, _deckPoly) < 0) row.push([s, w, deckUpper(s, w)]); }
    out['sec' + s.toFixed(1)] = row;
  }
  return out;
}
export { __features };
`;
const tmp = join(dir, '.features-forebody.mjs');
writeFileSync(tmp, text);
let curves;
try {
  const m = await import(pathToFileURL(tmp).href + `?t=${Date.now()}`);
  if (!m.__features) throw new Error('forebody.js has no forebodyFeatures()');
  curves = m.__features();
} finally {
  unlinkSync(tmp);
}
const out = {};
const round = (v) => +v.toFixed(5);
for (const [name, pts] of Object.entries(curves)) {
  if (!pts || pts.length < 2) continue;
  out[name] = pts.map((p) => p.map(round));
  if (pts.some((p) => Math.abs(p[1]) > 1e-6)) out[`${name}_L`] = pts.map((p) => [round(p[0]), round(-p[1]), round(p[2])]);
}
mkdirSync(dirname(outPath), { recursive: true });
writeFileSync(outPath, JSON.stringify(out));
console.log(`${Object.keys(out).length} curves -> ${outPath}`);
