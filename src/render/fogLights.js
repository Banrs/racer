// Cull moving lights once per 16 x 16 x 2 block of the camera-aligned
// fog volume. The grid is at most 160 x 90 x 96. The two masks answer
// different questions: who can illuminate it and who can reject history?
import { V } from './common.js';

const X = 10, Y = 6, Z = 48, STRIDE = X * Y;
const WGSL_FOG_LIGHTS = /* wgsl */`
struct FogLights { masks: array<vec4u, ${STRIDE * Z / 2}> }
fn fogLights(id: vec3u) -> vec2u {
  let i = (id.z >> 1u) * ${STRIDE}u + (id.y >> 4u) * ${X}u + (id.x >> 4u);
  let m = fogU.masks[i >> 1u];
  return select(m.xy, m.zw, (i & 1u) != 0u);
}`;

class FogLights {
  constructor() {
    this.masks = new Uint32Array(STRIDE * Z * 2);
    this.cos = new Float64Array(32);
    this.sin = new Float64Array(32);
    this.dist = new Float64Array(32);
  }

  build(view, u, grid) {
    const { masks, cos, sin, dist } = this;
    const nx = grid[0], ny = grid[1], nz = grid[2], count = u[4];
    const words = 2 * STRIDE * Math.ceil(nz / 2);
    if (!count) { masks.fill(0, 0, words); return words; }
    const tx = view[V.misc], ty = view[V.misc + 1];
    const p = V.camPos, r = V.camRight, t = V.camUp, f = V.camFwd;
    for (let i = 0, o = 8; i < count; i++, o += 16) {
      const kind = u[o + 7];
      cos[i] = kind < 0.5 ? -1 : kind < 1.5 ? u[o + 11] : 1 / Math.sqrt(1 + u[o + 13] ** 2);
      sin[i] = Math.sqrt(Math.max(0, 1 - cos[i] ** 2));
    }
    let lo = grid[4];
    for (let z = 0; z < nz; z += 2) {
      const hi = grid[4] * Math.exp(grid[6] * Math.min(z + 2, nz) / nz);
      const mid = (lo + hi) * 0.5, dz = (hi - lo) * 0.5;
      for (let y = 0; y < ny; y += 16) {
        const h = Math.min(16, ny - y);
        const v = (1 - (2 * y + h) / ny) * ty;
        const dy = h * ty * hi / ny + Math.abs(v) * dz;
        let j = 2 * ((z >> 1) * STRIDE + (y >> 4) * X);
        for (let x = 0; x < nx; x += 16) {
          const w = Math.min(16, nx - x);
          const a = ((2 * x + w) / nx - 1) * tx;
          const dx = w * tx * hi / nx + Math.abs(a) * dz;
          // Bound all eight corners, including the full depth jitter and
          // sub-cell offsets. Inflate for FP32 positions on long tracks.
          const rad = Math.sqrt(dx * dx + dy * dy + dz * dz) + 0.05;
          const cx = view[p] + mid * (view[f] + view[r] * a + view[t] * v);
          const cy = view[p + 1] + mid * (view[f + 1] + view[r + 1] * a + view[t + 1] * v);
          const cz = view[p + 2] + mid * (view[f + 2] + view[r + 2] * a + view[t + 2] * v);
          let lit = 0, best = Infinity, nearest = 0;
          for (let i = 0, o = 8; i < count; i++, o += 16) {
            const ax = cx - u[o], ay = cy - u[o + 1], az = cz - u[o + 2];
            const d2 = ax * ax + ay * ay + az * az;
            dist[i] = d2;
            if (d2 < best) { best = d2; nearest = 1 << i; }
            if (d2 > (Math.abs(u[o + 3]) + rad) ** 2) continue;
            if (cos[i] >= 0 && d2 > rad * rad) {
              const along = ax * u[o + 8] + ay * u[o + 9] + az * u[o + 10];
              if (along < cos[i] * Math.sqrt(d2 - rad * rad) - sin[i] * rad - 0.01) continue;
            }
            lit |= 1 << i;
          }
          // The nearest lamp at the centre is at most bestDistance + rad
          // from any point. Only lamps within another radius can beat it.
          // Proximity saturates at 18 m and vanishes completely by 75 m.
          const limit = Math.sqrt(best) + rad;
          if (limit > 18) {
            nearest = 0;
            const cutoff = (Math.min(limit, 75) + rad) ** 2;
            for (let i = 0; i < count; i++) if (dist[i] <= cutoff) nearest |= 1 << i;
          }
          masks[j++] = lit;
          masks[j++] = nearest;
        }
      }
      lo = hi;
    }
    return words;
  }
}

export { FogLights, WGSL_FOG_LIGHTS };
