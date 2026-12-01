import { clamp, lerp } from '../../core/math.js';

// Signed lateral distance to the gravel and paved boundaries in each surveyed cross section.
// Both the wheels and the shader interpolate between the same measured transitions.
function runoffDistances(labels, span, step, gravel, paved) {
  const distances = new Uint8Array(labels.length * 2);
  const stride = Math.round(32 * step);
  for (let base = 0; base < labels.length; base += span) {
    for (const [channel, material] of [[0, gravel], [1, paved]]) {
      let last = -Infinity, next = Infinity;
      for (let x = 0; x < span; x++) {
        const p = base + x, inside = labels[p] === material;
        if (x && inside !== (labels[p-1] === material)) last = x - .5;
        distances[2*p+channel] = Math.min(127, (x-last)*stride);
      }
      for (let x = span-1; x >= 0; x--) {
        const p = base+x, inside = labels[p] === material;
        if (x+1 < span && inside !== (labels[p+1] === material)) next = x + .5;
        const near = Math.round(Math.min(distances[2*p+channel], (next-x)*stride));
        distances[2*p+channel] = 128 + (inside ? near : -near);
      }
    }
  }
  return distances;
}

function runoffMaterial(map, station, side, e, grass, gravel, paved) {
  const { distances, span, step, count } = map;
  const x = clamp(e / step - 0.5, 0, span - 1);
  const cell = Math.floor(x), next = Math.min(cell + 1, span - 1), u = x - cell;
  const row = Math.floor(station), v = station - row;
  const a = ((row % count) * 2 + side) * span * 2, b = (((row + 1) % count) * 2 + side) * span * 2;
  const level = (c) => lerp(
    lerp(distances[a + 2 * cell + c], distances[a + 2 * next + c], u),
    lerp(distances[b + 2 * cell + c], distances[b + 2 * next + c], u), v);
  const g = level(0), p = level(1);
  return Math.max(g, p) < 128 ? grass : g > p ? gravel : paved;
}

export { runoffDistances, runoffMaterial };
