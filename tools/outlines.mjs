// node tools/outlines.mjs: writes src/world/circuits/outlines.js, the shape of every circuit for the track selector.
// Building a circuit's track takes up to a second and tens of megabytes, too much for a page that shows them all, so its
// centreline, heights and corners are read out here once. test/survey-ground.test.mjs fails when they no longer match the track.
import { writeFileSync } from 'node:fs';
import { CIRCUITS } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';

const STEP = 16;                                  // metres between two points, near enough
const CLIMB = 100;                                // the steepest climb is over this many metres

function traceOutline(tr, def) {
  const n = Math.round(tr.length / STEP), at = (k) => Math.round(k / n * tr.n) % tr.n, pts = new Int16Array(n * 3);
  let px = 0, pz = 0, low = Infinity, high = -Infinity, climb = 0;
  for (let k = 0; k < n; k++) {                   // decimetres: x and z as steps from the point before, y above the datum
    const i = at(k), x = Math.round(tr.px[i] * 10), z = Math.round(tr.pz[i] * 10);
    if (k) pts.set([x - px, z - pz], k * 3);
    pts[k * 3 + 2] = Math.round(tr.py[i] * 10);
    px = x; pz = z;
  }
  const span = Math.round(CLIMB / tr.ds);
  for (let i = 0; i < tr.n; i++) {
    low = Math.min(low, tr.py[i]); high = Math.max(high, tr.py[i]);
    climb = Math.max(climb, (tr.py[(i + span) % tr.n] - tr.py[i]) / (span * tr.ds));
  }
  return {
    length: def.officialLength ?? Math.round(tr.length), rise: Math.round(high - low), climb: Math.round(climb * 1000) / 10,
    corners: new Set(tr.corners.filter((c) => c.name && !c.minor).map((c) => c.name)).size,
    sectors: tr.sectors.slice(0, 2).map((s) => Math.round(s / tr.length * n)),
    points: Buffer.from(pts.buffer).toString('base64'),
  };
}
async function outlines() {
  const out = {};
  for (const def of CIRCUITS) { await prepareCircuit(def); out[def.id] = traceOutline(getTrack(def.id), def); }
  return out;
}
function source(all) {
  return `// Written by tools/outlines.mjs from the circuits' own tracks; do not edit. length (m), rise: lowest to highest point (m),
// climb: the steepest 100 m (%), corners: how many have a name, sectors: points where the second and third begin, points: Int16
// triples (dm): x and z from the point before, height.
const OUTLINES = {
${Object.entries(all).map(([id, o]) => `  ${id}: ${JSON.stringify(o)},`).join('\n')}
};

export { OUTLINES };
`;
}

if (process.argv[1]?.endsWith('outlines.mjs')) {
  const all = await outlines();
  writeFileSync(new URL('../src/world/circuits/outlines.js', import.meta.url), source(all));
  for (const [id, o] of Object.entries(all)) console.log(id, { ...o, points: o.points.length + ' characters' });
}

export { outlines, source };
