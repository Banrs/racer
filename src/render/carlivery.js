// Racing liveries laid out in metres on the car (x right, y up, z behind the centre). A model whose paint map is blank gets
// its colours here too, from regions; one that has a map of its own keeps it, and only the marks are laid over it.
// Regions are convex: each is a list of planes [x, y, z, d], inside where |x| x + y y + z z + d > 0 for all of them, and a
// later one covers an earlier one. `ink` is one of the car's four colours (cars.js setLiveryColors): 0 the dark parts,
// 1 the body, 2 a second dark, 3 the band. Marks are numbers, words and discs on a flat projection: `side` is read
// from either side, `front` from ahead and `back` from behind, both on what faces up.
// Ink `plain` is white over a dark paint and black over a light one.
// A region may carry a `lattice`: thin lines in triangles over it, seen from the `side` or the `top`, in another ink.
const above = (y) => [0, 1, 0, -y], below = (y) => [0, -1, 0, y], behind = (z) => [0, 0, 1, -z], ahead = (z) => [0, 0, -1, z];
const within = (x) => [-1, 0, 0, x], outside = (x) => [1, 0, 0, -x];
// behind the line up from (z0, y0) to (z1, y1), moved back by `by`; `flip` for the side ahead of it
function slant(z0, y0, z1, y1, by = 0, flip = false) {
  const l = Math.hypot(z1 - z0, y1 - y0), ny = -(z1 - z0) / l, nz = (y1 - y0) / l, d = -(ny * y0 + nz * z0) - by, s = flip ? -1 : 1;
  return [0, ny * s, nz * s, d * s];
}
// in plan: the side nearer the middle of the line through (z0, |x|0) and (z1, |x|1); `flip` for the side outside it
function plan(z0, x0, z1, x1, flip = false) {
  const l = Math.hypot(z1 - z0, x1 - x0), a = -Math.abs(z1 - z0) / l, c = Math.sign(z1 - z0) * (x1 - x0) / l, s = flip ? -1 : 1;
  return [a * s, 0, c * s, -(a * x0 + c * z0) * s];
}
// above the line from (z0, y0) back to (z1, y1), and below it
const over = (z0, y0, z1, y1) => slant(z0, y0, z1, y1, 0, true).map((k) => (z1 > z0 ? k : -k)), under = (z0, y0, z1, y1) => over(z0, y0, z1, y1).map((k) => -k);
const rear = (by, flip) => slant(0.62, 0.6, 0.05, 1.02, by, flip);
// The 499P as it raced in 2026: red, with a yellow band round the cockpit, a dark engine cover, wing and sills.
const LIVERIES = {
  ferrari_499p: {
    regions: [
      { ink: 3, planes: [above(0.6), within(0.62), slant(-1, 0.6, -0.62, 1), rear(0, true)] },
      { ink: 3, planes: [above(0.6), within(0.62), rear(0.05), rear(0.066, true)] },
      { ink: 3, planes: [above(0.77), outside(0.74), behind(-1.06), ahead(-0.78)] },
      { ink: 0, planes: [below(0.195)] },
      { ink: 0, planes: [below(0.225), ahead(-1.85)] },
      { ink: 0, planes: [above(1.035), behind(-0.5), within(0.5)] },
      { ink: 0, planes: [[0, 0.9835, 0.181, -0.9905], behind(-0.07), ahead(2.1), within(0.5)] },
      { ink: 0, planes: [above(0.825), behind(1.3)] },
      { ink: 0, planes: [outside(0.86), behind(1.95)] },
    ],
    marks: [
      { disc: true, on: 'front', at: [0, -2.03], height: 0.46, ink: 'white', box: [[0, 0.35, -2.5], [0.5, 0.8, -1.6]] },
      { number: true, on: 'front', at: [0, -2.03], height: 0.25, ink: 'body', box: [[0, 0.35, -2.5], [0.5, 0.8, -1.6]] },
      { number: true, on: 'side', at: [0.93, 0.53], height: 0.17, ink: 'white', box: [[0.5, 0.3, 0.6], [1.1, 0.7, 1.3]] },
      { word: 'VELANT', on: 'side', at: [0.32, 0.51], height: 0.085, ink: 'white', box: [[0.5, 0.4, -0.3], [1.1, 0.6, 0.8]] },
      { word: 'KRISTALP', on: 'side', at: [-0.66, 0.49], height: 0.062, ink: 'white', box: [[0.5, 0.4, -1.1], [1.1, 0.6, -0.2]] },
      { word: 'NIVALIS', on: 'side', at: [1.6, 0.71], height: 0.06, ink: 'white', box: [[0.6, 0.6, 1.2], [1.1, 0.82, 2]] },
      { word: 'ALTIVO', on: 'side', at: [2.17, 1.07], height: 0.065, ink: 'white', box: [[0.84, 0.9, 1.7], [1.1, 1.3, 2.6]] },
      { word: 'QUARZA', on: 'side', at: [2.2, 0.4], height: 0.055, ink: 'white', box: [[0.84, 0.2, 1.95], [1.1, 0.6, 2.6]] },
      { word: 'VELANT', on: 'back', at: [0, 2.31], height: 0.105, ink: 'white', box: [[0, 0.88, 2.1], [0.86, 1.02, 2.6]] },
      { word: 'ALTIVO', on: 'back', at: [0.58, 2.31], height: 0.06, ink: 'white', box: [[0, 0.88, 2.1], [0.86, 1.02, 2.6]] },
      { word: 'LUMIVA', on: 'back', at: [-0.58, 2.31], height: 0.06, ink: 'white', box: [[0, 0.88, 2.1], [0.86, 1.02, 2.6]] },
      { word: 'KRISTALP', on: 'back', at: [0, 2.31], height: 0.07, ink: 'white', box: [[0, 0.55, 2.16], [0.95, 0.75, 2.6]] },
    ],
  },
  ferrari_sf26: {
    carbon: true,       // (the wing's end plates are bare laminate, and lettered)
    marks: [
      { number: true, on: 'front', at: [0, -1.62], height: 0.17, ink: 'plain', box: [[0, 0.55, -1.75], [0.2, 0.8, -1.45]] },
      { number: true, on: 'side', at: [1.17, 0.86], height: 0.13, ink: 'plain', box: [[0, 0.75, 0.95], [0.12, 1, 1.45]] },
      { word: 'VELANT', on: 'side', at: [0.02, 0.52], height: 0.125, ink: 'plain', box: [[0.3, 0.4, -0.3], [0.8, 0.62, 0.5]] },
      { word: 'KRISTALP', on: 'side', at: [0.62, 0.8], height: 0.07, ink: 'plain', box: [[0, 0.72, 0.3], [0.4, 0.9, 0.95]] },
      { word: 'NIVALIS', on: 'side', at: [-1.2, 0.665], height: 0.055, ink: 'plain', box: [[0.05, 0.6, -1.45], [0.32, 0.75, -0.95]] },
      { word: 'ALTIVO', on: 'side', at: [2.08, 0.87], height: 0.07, ink: 'plain', box: [[0.5, 0.7, 1.8], [0.62, 1, 2.4]] },
    ],
  },
  // The 296 GT3 as it raced in 2025: a blue car with white sills, cabin and engine deck, and red panels in a lattice.
  ferrari_296gt3: {
    regions: [
      // ---- white: the nose's lower half, the splitter and its fins, the sills and the fin ahead of the rear wheel
      { ink: 2, planes: [ahead(-2.12), below(0.36)] },
      { ink: 2, planes: [ahead(-1.6), below(0.2)] },
      { ink: 2, planes: [behind(-1), ahead(1.1), under(-0.83, 0.205, 0.49, 0.353)] },
      { ink: 2, planes: [behind(0.4), ahead(1.1), under(0.4, 0.343, 0.75, 0.467), under(0.75, 0.467, 0.96, 0.287)], lattice: { on: 'side', ink: 3 } },
      { ink: 2, planes: [behind(-2.2), ahead(-1.66), outside(0.6), above(0.15), under(-2.05, 0.305, -1.69, 0.445)] },
      { ink: 3, planes: [behind(-2.2), ahead(-1.66), outside(0.6), above(0.15), under(-2.05, 0.27, -1.69, 0.41)], lattice: { on: 'side', ink: 1 } },
      // ---- the front fender: red from the lamp to the door, white louvres outside it
      { ink: 3, planes: [ahead(-1.715), above(0.5), plan(-2.09, 0.478, -1.81, 0.53, true), plan(-1.81, 0.53, -1.715, 0.633, true), plan(-2.09, 0.478, -1.95, 0.65), plan(-1.95, 0.65, -1.78, 0.8)], lattice: { on: 'top', ink: 1 } },
      { ink: 3, planes: [behind(-1.717), ahead(-0.83), above(0.6), plan(-1.715, 0.633, -0.83, 0.8, true), plan(-1.76, 0.82, -0.83, 0.905)], lattice: { on: 'top', ink: 1 } },
      { ink: 3, planes: [behind(-2.34), ahead(-2.14), outside(0.5), above(0.43), below(0.51)] },
      { ink: 2, planes: [ahead(-1.47), over(-1.85, 0.62, -1.5, 0.7), plan(-1.93, 0.747, -1.47, 0.862, true)] },
      { ink: 2, planes: [behind(-1.472), ahead(-0.83), above(0.695), plan(-1.47, 0.862, -0.83, 0.9, true)] },
      // ---- the cabin: a white collar round the windscreen, white down to the shoulder, a red band under the window
      { ink: 2, planes: [behind(-1.44), ahead(-0.8), above(0.64), plan(-1.36, 0.5, -1.17, 0.7), plan(-1.17, 0.7, -0.88, 0.775)] },
      { ink: 2, planes: [behind(-0.832), ahead(0.76), over(-0.83, 0.607, 0.36, 0.76), over(0.36, 0.76, 0.686, 0.86)] },
      { ink: 3, planes: [behind(-0.832), outside(0.6), over(-0.82, 0.662, -0.1, 0.684), over(-0.1, 0.684, 0.23, 0.83), under(-0.82, 0.745, 0.05, 0.795)], lattice: { on: 'side', ink: 2 } },
      { ink: 0, planes: [behind(-0.88), ahead(-0.34), outside(0.4), over(-0.77, 0.77, -0.36, 1.035)] },
      { ink: 1, planes: [behind(-0.6), ahead(0.66), above(0.99), within(0.425)] },
      { ink: 3, planes: [behind(-0.32), ahead(0.43), above(1.005), outside(0.527), within(0.6)] },
      // ---- the engine deck, and the red patch behind the roof
      { ink: 2, planes: [behind(0.66), ahead(1.77), above(0.72), plan(0.42, 0.76, 1.14, 0.55), plan(1.14, 0.55, 1.55, 0.36), plan(1.55, 0.36, 1.77, 0.12)] },
      { ink: 3, planes: [behind(0.457), ahead(0.65), above(0.99), within(0.22)] },
      // ---- the tail: white corners and lamp panel with a red line, dark diffuser
      { ink: 2, planes: [behind(1.6), ahead(1.93), outside(0.6), above(0.26), below(0.655)] },
      { ink: 2, planes: [behind(1.9), above(0.475), below(0.79), within(0.83)] },
      { ink: 3, planes: [behind(1.9), above(0.7), below(0.735), within(0.83)] },
      { ink: 0, planes: [behind(1.03), under(1.03, 0.09, 1.7, 0.29), below(0.29)] },
      // ---- mirrors and rear wing
      { ink: 2, planes: [behind(-0.8), ahead(-0.45), outside(0.93), above(0.68)] },
      { ink: 3, planes: [behind(-0.8), ahead(-0.45), outside(0.93), above(0.835)] },
      { ink: 2, planes: [behind(1.7), above(0.83)] },
      { ink: 3, planes: [behind(1.7), above(0.95), outside(0.91)] },
      // ---- the number's board on the door
      { ink: 2, planes: [behind(-0.735), ahead(-0.355), outside(0.6), above(0.285), below(0.605)] },
    ],
    marks: [
      { number: true, on: 'side', at: [-0.545, 0.445], height: 0.21, ink: 'plain', box: [[0.6, 0.28, -0.74], [1.1, 0.61, -0.35]] },
      { word: 'VELANT', on: 'side', at: [0.1, 0.51], height: 0.125, ink: 'white', box: [[0.5, 0.4, -0.35], [1.1, 0.62, 0.6]] },
      { word: 'ALTIVO', on: 'side', at: [-0.02, 0.245], height: 0.055, ink: 'plain', box: [[0.5, 0.2, -0.3], [1.1, 0.3, 0.3]] },
      { word: 'NIVALIS', on: 'side', at: [1.22, 0.79], height: 0.05, ink: 'white', box: [[0.6, 0.72, 0.9], [1.1, 0.87, 1.6]] },
      { word: 'VELANT', on: 'front', at: [0, -2.15], height: 0.1, ink: 'white', box: [[0, 0.4, -2.32], [0.4, 0.75, -2.0]] },
      { word: 'ALPENGLOW', on: 'front', at: [0, 0.02], height: 0.15, ink: 'white', box: [[0, 1, -0.4], [0.42, 1.3, 0.4]] },
      { word: 'KRISTALP', on: 'back', at: [0, 2.08], height: 0.13, ink: 'plain', box: [[0, 0.95, 1.8], [0.9, 1.3, 2.4]] },
    ],
  },
};
// The Arête in its works colours: snow, the coral light of the last sun along the ridge from the lamp to the tail, and dusk below it.
LIVERIES.alpenglow_arete_gt3 = {
  accent: 0,                                 // ZONE.ACCENT, the pillars and the frames of the glass: dark
  regions: [
    // ---- dusk: the foot of the nose, the sills and the tail below a line that climbs aft
    { ink: 2, planes: [ahead(-1.6), below(0.235)] },
    { ink: 2, planes: [behind(-1.0), ahead(0.95), under(-0.98, 0.235, 0.95, 0.430)] },
    { ink: 2, planes: [behind(0.60), under(0.60, 0.395, 2.10, 0.600)] },
    // ---- the light above it
    { ink: 3, planes: [behind(-1.0), ahead(0.95), over(-0.98, 0.235, 0.95, 0.430), under(-0.98, 0.252, 0.95, 0.500)] },
    { ink: 3, planes: [behind(0.60), over(0.60, 0.395, 2.10, 0.600), under(0.60, 0.465, 2.10, 0.636)] },
    // ---- a dark bonnet and roof between two edges of the light, which open towards the cabin
    { ink: 3, planes: [ahead(-1.0), above(0.45), plan(-2.30, 0.300, -1.10, 0.520)] },
    { ink: 2, planes: [ahead(-1.0), above(0.45), plan(-2.30, 0.270, -1.10, 0.490)] },
    { ink: 3, planes: [behind(-0.45), ahead(0.85), above(0.95), plan(-0.45, 0.400, 0.85, 0.330)] },
    { ink: 2, planes: [behind(-0.45), ahead(0.85), above(0.95), plan(-0.45, 0.375, 0.85, 0.305)] },
    // ---- the wing's end plates
    { ink: 3, planes: [behind(1.8), above(0.95)] },
  ],
  marks: [
    { number: true, on: 'side', at: [-0.30, 0.560], height: 0.23, ink: 'plain', box: [[0.6, 0.34, -0.62], [1.1, 0.74, 0.05]] },
    { word: 'ALPENGLOW', on: 'side', at: [0.02, 0.215], height: 0.075, ink: 'white', box: [[0.6, 0.12, -0.9], [1.1, 0.33, 0.9]] },
    { word: 'NIVALIS', on: 'side', at: [1.36, 0.830], height: 0.055, ink: 'plain', box: [[0.6, 0.76, 0.9], [1.1, 0.92, 1.9]] },
    { word: 'VELANT', on: 'side', at: [2.30, 1.265], height: 0.055, ink: 'white', box: [[0.85, 1.10, 2.0], [1.1, 1.40, 2.5]] },
    { word: 'ALPENGLOW', on: 'front', at: [0, 0.295], height: 0.085, ink: 'white', box: [[0, 1, 0.22], [0.42, 1.3, 0.38]] },
    { number: true, on: 'front', at: [0, -1.86], height: 0.19, ink: 'white', box: [[0, 0.45, -2.05], [0.3, 0.9, -1.72]] },
  ],
};
const WORDS = [...new Set(Object.values(LIVERIES).flatMap((l) => l.marks.map((m) => m.word).filter(Boolean)))];
const ROW = 128, SHEET = [1024, ROW * (1 + Math.ceil(WORDS.length / 2))];
// where a word stands on the sheet: [u, v, width, height] and its width over its height
const cell = (word) => { const i = WORDS.indexOf(word); return [(i % 2) / 2, (1 + (i >> 1)) * ROW / SHEET[1], 0.5, ROW / SHEET[1]]; };
const ASPECT = SHEET[0] / 2 / ROW;

// White on black: the ten digits along the top, then the words, two in a row.
function liveryMarks() {
  const canvas = document.createElement('canvas'), [w, h] = [canvas.width, canvas.height] = SHEET, x = canvas.getContext('2d');
  x.fillStyle = '#000'; x.fillRect(0, 0, w, h); x.fillStyle = '#fff'; x.textAlign = 'center'; x.textBaseline = 'alphabetic';
  const put = (text, cx, y, room, font) => {
    x.font = font;
    const m = x.measureText(text), tall = m.actualBoundingBoxAscent, k = (ROW - 16) / tall, across = Math.min(1, (room - 16) / (m.width * k));
    x.setTransform(k * across, 0, 0, k, cx, y + ROW - 8); x.fillText(text, 0, 0); x.setTransform(1, 0, 0, 1, 0, 0);
  };
  for (let d = 0; d < 10; d++) put(String(d), (d + 0.5) * w / 10, 0, w / 10, '800 100px "Helvetica Neue", Arial, sans-serif');
  for (const word of WORDS) { const [u, v] = cell(word); put(word, (u + 0.25) * w, v * h, w / 2, 'italic 800 100px "Helvetica Neue", Arial, sans-serif'); }
  return canvas;
}

// The ink at a point of the body: what the traced reflections give a whole triangle (rtscene.js).
function liveryInk(id, x, y, z) {
  let ink = 1;
  for (const r of LIVERIES[id].regions ?? []) if (r.planes.every(([a, b, c, d]) => a * Math.abs(x) + b * y + c * z + d > 0)) ink = r.ink;
  return ink;
}

const LATTICE = 0.125;
const f = (n) => { const s = String(+n.toFixed(5)); return /[.e]/.test(s) ? s : `${s}.0`; }, v = (a) => `vec${a.length}f(${a.map(f).join(', ')})`;
const one = (ink) => v([0, 1, 2, 3].map((k) => +(k === ink)));
// fn paintwork(lp, dx, dy, n, number) -> Paintwork: the weights of the four colours, and what is lettered over them.
function liveryWgsl(id) {
  const spec = LIVERIES[id], ON = { side: 0, front: 1, back: 2 }, INKS = ['white', 'body', 'plain'];
  return `
struct Paintwork { ink: vec4f, white: f32, body: f32, plain: f32 }
// the paint under the marks, and what they are in: white, the body's colour, or whichever of black and white stands out
fn lettered(under: vec3f, art: Paintwork, body: vec3f) -> vec3f {
  let plain = mix(vec3f(0.72, 0.72, 0.71), vec3f(0.018), step(0.3, luma(under)));
  return mix(mix(mix(under, vec3f(0.72, 0.72, 0.71), art.white), body, art.body), plain, art.plain);
}
// How much of the pixel at q (metres) the lines of a lattice of triangles cover: 8 mm wide, ${f(LATTICE)} m apart.
fn latticeOn(q: vec2f, w: f32) -> f32 {
  let k = vec3f(q.y * 0.97 + q.x * 0.24, q.x * 0.87 - q.y * 0.5, q.x * 0.71 + q.y * 0.7) / ${f(LATTICE)};
  let d = abs(fract(k + 0.5) - 0.5) * ${f(LATTICE)};
  let span = 2.0 * w;
  let c = saturate((0.004 + 0.5 * span - d) / span) * min(1.0, 0.008 / span);
  return max(c.x, max(c.y, c.z));
}
struct Flat { at: vec2f, dx: vec2f, dy: vec2f, faces: f32 }
fn markOn(q: Flat, lp: vec3f, lo: vec3f, hi: vec3f, at: vec2f, size: vec2f, part: vec4f) -> f32 {
  let c = (q.at - at) / size;
  let p = vec3f(abs(lp.x), lp.yz);
  if (q.faces <= 0.0 || any(abs(c) > vec2f(1.0)) || any(p < lo) || any(p > hi)) { return 0.0; }
  let k = vec2f(0.5, -0.5) * part.zw / size;
  // (the footprint of an output pixel, as for the car's other textures: cars.js gradScale)
  let scale = min(view.size.xy * view.outSize.zw, vec2f(1.0));
  let gx = q.dx * k * scale.x; let gy = q.dy * k * scale.y;
  let ink = textureSampleGrad(marksTex, carSamp, part.xy + (c * vec2f(0.5, -0.5) + 0.5) * part.zw, gx, gy).r;
  // Close by, an edge is drawn sharper than the sheet's texels. From a texel to the pixel on, the mips hold the share of
  // the pixel that is lettered: more contrast there would thin the words out with distance and make them flicker.
  let texels = max(length(gx * ${v(SHEET)}), length(gy * ${v(SHEET)}));
  return q.faces * saturate((ink - 0.5) / clamp(texels, 0.3, 1.0) + 0.5);
}
fn digitsOn(q: Flat, lp: vec3f, lo: vec3f, hi: vec3f, at: vec2f, half: f32, number: f32) -> f32 {
  let wide = half * 0.8;
  let tens = floor(number / 10.0); let ones = number - 10.0 * tens;
  let two = tens > 0.5;
  var c = markOn(q, lp, lo, hi, at + vec2f(select(0.0, 0.86 * wide, two), 0.0), vec2f(wide, half), vec4f(ones * 0.1, 0.0, 0.1, ${f(ROW / SHEET[1])}));
  if (two) { c = max(c, markOn(q, lp, lo, hi, at - vec2f(0.86 * wide, 0.0), vec2f(wide, half), vec4f(tens * 0.1, 0.0, 0.1, ${f(ROW / SHEET[1])}))); }
  return c;
}
fn paintwork(lp: vec3f, dx: vec3f, dy: vec3f, n: vec3f, number: f32) -> Paintwork {
  let p = vec4f(abs(lp.x), lp.yz, 1.0);
  let w = max(0.5 * length(abs(dx) + abs(dy)), 1e-4);
  var o = Paintwork(vec4f(0.0, 1.0, 0.0, 0.0), 0.0, 0.0, 0.0);
  var d = 0.0;
${(spec.regions ?? []).map(({ ink, planes, lattice }) => `  d = ${planes.map((q) => `dot(p, ${v(q)})`).reduce((a, b) => `min(${a}, ${b})`)};
  o.ink = mix(o.ink, ${lattice ? `mix(${one(ink)}, ${one(lattice.ink)}, latticeOn(p.${lattice.on === 'top' ? 'zx' : 'zy'}, w))` : one(ink)}, smoothstep(-w, w, d));`).join('\n')}
  let s = select(1.0, -1.0, lp.x > 0.0);     // (lettered on the outside of each side only)
  let flats = array<Flat, 3>(
    Flat(vec2f(s * lp.z, lp.y), vec2f(s * dx.z, dx.y), vec2f(s * dy.z, dy.y), smoothstep(0.3, 0.45, -s * n.x)),
    Flat(vec2f(-lp.x, lp.z), vec2f(-dx.x, dx.z), vec2f(-dy.x, dy.z), smoothstep(0.2, 0.35, n.y)),
    Flat(vec2f(lp.x, -lp.z), vec2f(dx.x, -dx.z), vec2f(dy.x, -dy.z), smoothstep(0.2, 0.35, n.y)));
${spec.marks.map((m) => {
    const [a, b] = m.at, half = m.height / 2, q = `flats[${ON[m.on]}]`, lo = v(m.box[0]), hi = v(m.box[1]);
    // (the flat's own axes: a side runs forward or back with the side seen, so its centre does too)
    const at = m.on === 'side' ? `vec2f(s * ${f(a)}, ${f(b)})` : m.on === 'front' ? v([-a, b]) : v([a, -b]);
    const cover = m.disc ? `select(0.0, ${q}.faces, all(p.xyz > ${lo} - 1e-3) && all(p.xyz < ${hi})) * (1.0 - smoothstep(-w, w, distance(${q}.at, ${at}) - ${f(half)}))`
      : m.number ? `digitsOn(${q}, lp, ${lo}, ${hi}, ${at}, ${f(half)}, number)`
      : `markOn(${q}, lp, ${lo}, ${hi}, ${at}, ${v([half * ASPECT, half])}, ${v(cell(m.word))})`;
    return `  d = ${cover};\n${INKS.map((k) => `  o.${k} = mix(o.${k}, ${m.ink === k ? '1.0' : '0.0'}, d);`).join('\n')}`;
  }).join('\n')}
  return o;
}`;
}

export { LIVERIES, liveryInk, liveryMarks, liveryWgsl };
