// Stationary detail below the probe grid. One RG layer per lit garage, x across
// the bay and y from 26 to 34 m. R is diffuse visibility, G the ceiling strips.
import { breathe } from '../core/pieces.js';
import { gpu, texture } from '../gpu/device.js';

const N = 96;
function floorLight(width, blockers, bytes, start = 0) {
  const step = width / N, centre = width / 2;
  for (const [x, z, radius, height, half = 0] of blockers) {
    // Project the blocker onto the ground away from the lamp. An extended
    // source of radius 1.2 m softens the edge in proportion to the separation.
    const proj = height / (4.115 - height), sx = x + (x - centre) * proj, sz = z + (z - 30.8) * proj;
    const r = radius * (1 + proj), blur = Math.max(0.05, 1.2 * proj);
    const reach = Math.max(radius * 5, r + blur) + half * (1 + proj);
    const x0 = Math.max(0, Math.floor((Math.min(x, sx) - reach) / step));
    const x1 = Math.min(N, Math.ceil((Math.max(x, sx) + reach) / step));
    const z0 = Math.max(0, Math.floor((Math.min(z, sz) - reach - 26) * (N / 8)));
    const z1 = Math.min(N, Math.ceil((Math.max(z, sz) + reach - 26) * (N / 8)));
    for (let j = z0; j < z1; j++) {
      const v = 26 + (j + 0.5) * (8 / N);
      for (let i = x0, k = start + 2 * (N * j + x0); i < x1; i++, k += 2) {
        const u = (i + 0.5) * step;
        // Projected solid angle of a sphere above a horizontal receiver,
        // cos(theta) sin²(alpha). Use the closest sphere along long cabinets.
        const dx = Math.max(Math.abs(u - x) - half, 0), d2 = dx * dx + (v - z) ** 2 + height * height;
        const occ = radius * radius * height / (d2 * Math.sqrt(d2));
        const du = Math.max(Math.abs(u - sx) - half * (1 + proj), 0);
        const penumbra = (r + blur - Math.sqrt(du * du + (v - sz) ** 2)) / (2 * blur);
        const shadow = Math.min(1, Math.max(0, penumbra)) * Math.min(1, r * r / (blur * blur));
        bytes[k] = Math.min(bytes[k], Math.round(255 * (1 - occ)));
        bytes[k + 1] = Math.min(bytes[k + 1], Math.round(255 * (1 - shadow)));
      }
    }
  }
}

async function floorAtlas(bays) {
  const layers = Math.max(1, bays.length), size = bays.length ? N : 1, mips = bays.length ? 5 : 1;
  const bytes = new Uint8Array(layers * size * size * 2).fill(255);
  for (let i = 0; i < bays.length; i++) {
    floorLight(bays[i][0], bays[i][1], bytes, i * size * size * 2);
    if ((i & 3) === 3) await breathe();
  }
  const tex = texture('bay floor', 'rg8unorm', size, size, {
    layers, mips, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  for (let mipLevel = 0, n = size; mipLevel < mips; mipLevel++, n >>= 1) {
    if (mipLevel) {
      const row = n * 4;
      for (let j = 0, k = 0; j < layers * n; j++) {
        for (let i = 0, o = j * 2 * row; i < n; i++, o += 4) for (let c = o; c <= o + 1; c++) {
          bytes[k++] = (bytes[c] + bytes[c + 2] + bytes[c + row] + bytes[c + row + 2] + 2) >> 2;
        }
      }
    }
    gpu.device.queue.writeTexture({ texture: tex, mipLevel }, bytes, { bytesPerRow: 2 * n, rowsPerImage: n }, [n, n, layers]);
  }
  return tex.createView({ dimension: '2d-array' });
}

export { floorAtlas, floorLight, N as BAY_SIZE };
