// The shape of a circuit without building it (outlines.js, written by tools/outlines.mjs), for the track selector and the
// loading screen: { id, name, length (m), rise (m), climb (%), corners, points [x, z, ...] (m), heights (m over the lowest
// point), box [x0, z0, x1, z1], sectorMarks (indices of points) }
import { circuitById } from './index.js';
import { OUTLINES } from './outlines.js';

const shapes = new Map();
function circuitShape(id) {
  if (shapes.has(id)) return shapes.get(id);
  const { points: packed, sectors, ...facts } = OUTLINES[id], bytes = Uint8Array.from(atob(packed), (c) => c.charCodeAt(0));
  const raw = new Int16Array(bytes.buffer), n = raw.length / 3, points = new Float32Array(n * 2), heights = new Float32Array(n), box = [Infinity, Infinity, -Infinity, -Infinity];
  let x = 0, z = 0, low = Infinity;
  for (let i = 0; i < n; i++) {
    x += raw[i * 3]; z += raw[i * 3 + 1];
    points[i * 2] = x / 10; points[i * 2 + 1] = z / 10; heights[i] = raw[i * 3 + 2] / 10;
    low = Math.min(low, heights[i]);
    box[0] = Math.min(box[0], x / 10); box[1] = Math.min(box[1], z / 10); box[2] = Math.max(box[2], x / 10); box[3] = Math.max(box[3], z / 10);
  }
  for (let i = 0; i < n; i++) heights[i] -= low;
  const shape = { id, name: circuitById(id).name, ...facts, points, heights, box, sectorMarks: sectors };
  shapes.set(id, shape);
  return shape;
}

export { circuitShape };
