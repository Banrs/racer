// What many test files set up the same way: a circuit's track, and Games with nothing drawn.
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';

async function course(id) { await prepareCircuit(circuitById(id)); return getTrack(id); }

// Makes Games on a track whose renderer and cars take every call and draw nothing. (A test that needs window.localStorage
// sets it first: some modules read it as they load.)
const model = (id, cls) => ({ id, class: cls, anchors: {}, dims: { wheelbase: 3.4, height: 1.05, width: 1.9, length: 5.2 }, body: null });
async function gamesOn(track) {
  globalThis.window ??= {};
  globalThis.window.innerHeight ??= 900;            // (snapshot() reads the window's height)
  const { Game } = await import('../src/game/game.js');
  const cars = new Proxy({}, { get: (t, k) => (k in t ? t[k] : () => {}), set: (t, k, v) => { t[k] = v; return true; } });
  return () => new Game({ track, cars, models: [model('ferrari_499p', 'lmh'), model('redbull_rb17', 'f1')], sampler: { height: () => 0 }, setEvening: null });
}

// Vertex i of the driver's figure in a pose, as people.js places it: the build's morph, the overall between its standing
// and seated shapes by how far the joints it creases with are bent, then the skin.
function posedVertex(figure, pose, i, build = 0) {
  const { positions: P, build: B, seat: S, flex, side, joints, weights } = figure, t = side[i] / 254 + .5, M = pose.bones;
  let bent = 0;
  for (let k = 0; k < 4; k++) bent += flex[i * 4 + k] / 255 * (pose.flex[k] * (1 - t) + pose.flex[4 + k] * t);
  const p = [0, 1, 2].map(k => P[i * 3 + k] + B[i * 3 + k] * build + S[i * 3 + k] * bent), out = [0, 0, 0];
  for (let k = 0; k < 4; k++) {
    const w = weights[i * 4 + k] / 255, o = joints[i * 4 + k] * 12;
    if (w) for (let r = 0; r < 3; r++) out[r] += w * (M[o + r * 4] * p[0] + M[o + r * 4 + 1] * p[1] + M[o + r * 4 + 2] * p[2] + M[o + r * 4 + 3]);
  }
  return out;
}

export { course, gamesOn, posedVertex };
