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
  return () => new Game({ track, cars, models: [model('ferrari_499p', 'lmh'), model('redbull_rb17', 'f1')], sampler: { height: () => 0 }, input: null, setEvening: null });
}

export { course, gamesOn };
