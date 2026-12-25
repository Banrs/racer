// The driver's figure as the game loads it: material zones, the layout of a vertex, and the loader of its baked asset
// (tools/bake/driver.mjs makes it from what figure.js, gear.js and helmet.js build round the stored body).
import { assetBytes } from '../../core/assets.js';
import { inflateRaw } from '../../core/binary.js';
import { readLevel, readWalk } from '../../core/mesh.js';
import { DRIVER_BODY } from './driverbody.js';

// Material zones of the driver figure (shaded in render/people.js).
const PZONE = {
  SUIT: 0,        // fireproof overall: woven aramid, team colours
  GLOVE: 1,       // gauntlet glove: suede palm, printed back
  BOOT: 2,        // racing boot upper
  SOLE: 3,        // boot sole: thin rubber
  BALACLAVA: 4,   // knitted fireproof hood over the neck
  SHELL: 5,       // helmet shell: painted, lacquered
  VISOR: 6,       // helmet visor: dark tinted, mirror-like
  TRIM: 7,        // the overall's belt and collar edge
  PAD: 8,         // helmet lining: dark fabric
  VENT: 9,        // recessed vent openings: near black
  RUBBER: 10,     // helmet gaskets, pivots, the shell's edge
  METAL: 11,      // screws and the restraint's posts
  TAB: 12,        // tear-off tabs on the visor
  CARBON: 13,     // the head restraint: lacquered carbon
  STRAP: 14,      // its tethers: woven webbing
  BELT: 15,       // the harness: webbing in the team's second colour
  LOCK: 16,       // its cam lock's turning handle: anodized
};

// A vertex of the figure: 15 words (render/people.js DRIVER_LAYOUT). Quantized ranges in metres.
const STRIDE = 60, BUILD_RANGE = 0.04, SEAT_RANGE = 0.25, PATTERN_RANGE = 4;
// Its numbers after the position, as the asset holds them: which view of the buffer, the first one's place in that view, how
// many, and what a step of the asset is worth there (30 um of the morphs, 0.1 degrees of the normals); the seated normals
// as they differ from the standing ones, two places before them.
const COLUMNS = [
  ['i16', 6, 3, 25],               // the build's morph
  ['i16', 9, 1, 32767 / 127],      // the side of the body
  ['i16', 10, 3, 4],               // from standing to seated
  ['i16', 14, 2, 31], ['i16', 16, 2, 31, 2],         // the normals of both, octahedral
  ['i16', 18, 3, 1],               // the pattern
  ['u8', 44, 4, 1], ['u8', 48, 4, 1],                 // joints and weights
  ['u8', 52, 1, 1], ['u8', 53, 2, 1], ['u8', 56, 4, 1],         // zone; hollows, standing and seated; creases
];

// The figure: its vertices as they go to the GPU, one list of indices (the near mesh's, the far one's, the distant one's), the
// length of each, and how many of them the belts take, and in the near one what the driver sees of themself.
async function loadFigure() {
  const raw = await inflateRaw(await assetBytes(DRIVER_BODY.asset)), length = new DataView(raw.buffer).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(raw.subarray(4, 4 + length))), { vertices: n, base, step, near, far, distant } = head;
  let at = 4 + length;
  const take = (count) => raw.subarray(at, at += count), { indices: walked, channel } = readWalk(head, take);
  const vertices = new ArrayBuffer(n * STRIDE), out = { f32: new Float32Array(vertices), i16: new Int16Array(vertices), u8: new Uint8Array(vertices) };
  for (const [view, first, count, scale, back] of [['f32', 0, 3], ...COLUMNS]) for (let k = 0; k < count; k++) {
    const to = out[view], stride = STRIDE / to.BYTES_PER_ELEMENT, numbers = channel(new Int32Array(n), 1, 0);
    for (let i = 0, o = first + k; i < n; i++, o += stride) to[o] = scale ? Math.round(numbers[i] * scale) + (back ? to[o - back] : 0) : base[k] + numbers[i] * step;
  }
  const indices = new Uint32Array(near + far.triangles * 3 + distant.triangles * 3);
  indices.set(walked.subarray(0, near)); indices.set(readLevel(far, take), near); indices.set(readLevel(distant, take), near + far.triangles * 3);
  return { vertices, count: n, indices, near, own: head.own, belts: head.belts, far: far.triangles * 3, farBelts: far.belts, distant: distant.triangles * 3, distantBelts: distant.belts };
}

export { PZONE, STRIDE, BUILD_RANGE, SEAT_RANGE, PATTERN_RANGE, COLUMNS, loadFigure };
