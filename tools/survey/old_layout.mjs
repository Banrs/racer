// Dump a circuit's current game layout for the survey export: node tools/survey/old_layout.mjs <circuit id> <out.json>
// {id, length, n, pts: [[x east, y north] per station], segs: [{id, name, s0, s1, a, r, minor}]} in the game's map
// frame. circuit_export.segs_from_old maps every segment (straights too) onto the surveyed lap by a rigid fit, so the
// circuit definition's [segment id, offset, 'start' | 'end'] references keep working on the surveyed layout.
import fs from 'node:fs';
import { circuitById } from '../../src/world/circuits/index.js';
import { prepareCircuit } from '../../src/world/track/surveyedroad.js';
import { getTrack } from '../../src/world/track/track.js';

const [id, out] = process.argv.slice(2);
const def = circuitById(id);
await prepareCircuit(def);
const t = getTrack(id);
const pts = [];
for (let i = 0; i < t.n; i++) pts.push([+t.px[i].toFixed(3), +(-t.pz[i]).toFixed(3)]);
const segs = t.segs.map((g) => ({ id: g.id, name: g.name ?? null, s0: +g.s0.toFixed(3), s1: +g.s1.toFixed(3),
  ...(g.r !== undefined ? { a: g.a, r: g.r } : {}), ...(g.minor ? { minor: true } : {}) }));
fs.writeFileSync(out, JSON.stringify({ id, length: t.length, n: t.n, pts, segs }));
console.log(`${id}: ${t.n} stations, ${t.length.toFixed(1)} m, ${segs.length} segments -> ${out}`);
