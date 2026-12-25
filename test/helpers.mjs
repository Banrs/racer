// What many test files set up the same way: a circuit's track, Games with nothing drawn, and sockets into a race room.
import { circuitById } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack } from '../src/world/track/track.js';
import { KIND, decode } from '../src/net/protocol.js';
import { CAMERA_MODES, CarCamera } from '../src/game/camera.js';

async function course(id) { await prepareCircuit(circuitById(id)); return getTrack(id); }

// Makes Games on a track whose renderer and cars take every call and draw nothing. (A test that needs window.localStorage
// sets it first: some modules read it as they load.)
const model = (id, cls) => ({ id, class: cls, anchors: { chase: [0, 0.7, 0] }, dims: { wheelbase: 3.4, trackR: 1.6, height: 1.05, width: 1.9, length: 5.2 }, body: null });
const undrawn = () => new Proxy({}, { get: (t, k) => (k in t ? t[k] : () => {}), set: (t, k, v) => { t[k] = v; return true; } });
async function gamesOn(track, models = [model('ferrari_499p', 'lmh'), model('redbull_rb17', 'f1')], o = {}) {
  globalThis.window ??= {};
  globalThis.window.innerHeight ??= 900;            // (snapshot() reads the window's height)
  const { Game } = await import('../src/game/game.js');
  return (more) => new Game({ track, models, cars: undrawn(), people: undrawn(), driverRig: undrawn(), fx: undrawn(), sampler: { height: () => 0 }, setEvening: () => {},
    lights: { clearDynamic() {}, addDynamic() {}, dynFree: () => 0 },
    renderer: { sunSin: 1, time: 0, rain: 0, rainRate: 0, wetness: 0, wind: [0, 0, 0], tracks: undrawn() }, ...o, ...more });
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

// A socket for a Room that keeps what it is sent, decoded; and the JSON messages of a type that it got.
const recorder = () => { const got = []; return { got, send(b) { got.push(decode(b)); }, close() {}, buffered: 0 }; };
const said = (sock, type) => sock.got.filter((m) => m?.kind === KIND.JSON && m.msg.type === type).map((m) => m.msg);


// How far each camera bolted to a car stands above the highest skin over or under it (m; negative: inside the bodywork).
function mountsClear({ body: { positions: P, indices: I }, anchors, dims, class: cls }) {
  const { cycle, mounts } = new CarCamera(anchors, dims, cls).rig;
  return cycle.filter((view) => mounts[view]).map((view) => {
    const [x, y, z] = mounts[view][0];
    let top = 0;
    for (let t = 0; t < I.length; t += 3) {
      const [a, b, c] = [I[t] * 3, I[t + 1] * 3, I[t + 2] * 3];
      const side = (p, q) => (P[p] - x) * (P[q + 2] - z) - (P[p + 2] - z) * (P[q] - x), u = side(b, c), v = side(c, a), w = side(a, b);
      if (Math.min(u, v, w) >= 0 !== Math.max(u, v, w) <= 0) top = Math.max(top, (u * P[a + 1] + v * P[b + 1] + w * P[c + 1]) / (u + v + w));
    }
    return [CAMERA_MODES[view], y - top];
  });
}

export { course, gamesOn, model, mountsClear, posedVertex, recorder, said };
