// The sky a car hides from the road under and around it, baked once for each model from its own mesh (Kontkanen and Laine,
// "Ambient Occlusion Fields", I3D 2005): the cosine-weighted share of the hemisphere left open to a level point, over a
// grid in the car's frame, at the road's height and a hand above it. It moves with the car, so at speed it has neither
// noise nor a history to lose, which rays from a road that passes at 90 m/s always do.
import { packCarBlas } from './rtscene.js';

const NX = 30, NZ = 104, HALF_X = 3, HALF_Z = 5.2, RAYS = 64;          // (one half: a car is symmetric enough)
const FIELD = NX * NZ, LEVEL = 0.25;

const inverse = (d) => 1 / (Math.abs(d) < 1e-9 ? 1e-9 : d);
// Whether a ray meets the body.
function blocked({ nodes: n, words: u, tris: t }, o, d, stack) {
  const [ox, oy, oz] = o, [dx, dy, dz] = d, ix = inverse(dx), iy = inverse(dy), iz = inverse(dz);
  let sp = 1; stack[0] = 0;
  while (sp) {
    const k = stack[--sp] * 8;
    const ax = (n[k] - ox) * ix, bx = (n[k + 4] - ox) * ix, ay = (n[k + 1] - oy) * iy, by = (n[k + 5] - oy) * iy, az = (n[k + 2] - oz) * iz, bz = (n[k + 6] - oz) * iz;
    if (Math.max(Math.min(ax, bx), Math.min(ay, by), Math.min(az, bz), 0) > Math.min(Math.max(ax, bx), Math.max(ay, by), Math.max(az, bz))) continue;
    const first = u[k + 3], count = u[k + 7];
    if (!count) { stack[sp++] = first; stack[sp++] = first + 1; continue; }
    for (let b = first * 16; b < (first + count) * 16; b += 16) {
      const ex = t[b + 4], ey = t[b + 5], ez = t[b + 6], fx = t[b + 8], fy = t[b + 9], fz = t[b + 10];
      const px = dy * fz - dz * fy, py = dz * fx - dx * fz, pz = dx * fy - dy * fx, det = ex * px + ey * py + ez * pz;
      if (Math.abs(det) < 1e-12) continue;
      const x = ox - t[b], y = oy - t[b + 1], z = oz - t[b + 2], v = (x * px + y * py + z * pz) / det;
      if (v < 0 || v > 1) continue;
      const qx = y * ez - z * ey, qy = z * ex - x * ez, qz = x * ey - y * ex, w = (dx * qx + dy * qy + dz * qz) / det;
      if (w >= 0 && v + w <= 1 && (fx * qx + fy * qy + fz * qz) / det > 1e-4) return true;
    }
  }
  return false;
}
// Whether it meets a wheel: a cylinder along the car's x axis.
function meetsWheel([wx, r, wz, half], [ox, oy, oz], [dx, dy, dz]) {
  const y = oy - r, z = oz - wz, a = dy * dy + dz * dz, b = y * dy + z * dz, D = b * b - a * (y * y + z * z - r * r);
  if (D <= 0 || a < 1e-9) return false;
  const s = Math.sqrt(D), i = inverse(dx), p = (wx - half - ox) * i, q = (wx + half - ox) * i;
  return Math.max((-b - s) / a, Math.min(p, q), 0) < Math.min((-b + s) / a, Math.max(p, q));
}
// One model's field: for every cell the open share at the road and a hand above it.
function bakeCarShade(body, dims) {
  const { nodes, tris } = packCarBlas({ body }), words = new Uint32Array(nodes.buffer, nodes.byteOffset, nodes.length);
  const mesh = { nodes, words, tris }, stack = new Uint32Array(128), z = dims.wheelbase / 2, front = dims.wheelRadius, rear = dims.wheelRadiusR ?? front;
  const wheels = [-1, 1].flatMap((side) => [[side * dims.trackF / 2, front, -z, 0.15], [side * dims.trackR / 2, rear, z, 0.18]]);
  const raw = new Float32Array(FIELD * 2);
  for (let j = 0; j < NZ; j++) for (let i = 0; i < NX; i++) for (let level = 0; level < 2; level++) {
    const o = [(i + 0.5) / NX * HALF_X, level ? LEVEL : 0.01, ((j + 0.5) / NZ * 2 - 1) * HALF_Z], turn = (i * 7 + j * 13) % 16 / 16;
    let open = 0;
    for (let k = 0; k < RAYS; k++) {
      const r2 = (k + 0.5) / RAYS, r = Math.sqrt(r2), a = 2 * Math.PI * (k * 0.6180339887 + turn), d = [r * Math.cos(a), Math.sqrt(1 - r2), r * Math.sin(a)];
      if (!wheels.some((w) => meetsWheel(w, o, d)) && !blocked(mesh, o, d, stack)) open++;
    }
    raw[(j * NX + i) * 2 + level] = open / RAYS;
  }
  // (the rays' last grain, over neighbours a hand apart; the car's middle mirrors, its far edge repeats)
  const out = new Float32Array(FIELD * 2), at = (i, j, l) => raw[(Math.min(NZ - 1, Math.max(0, j)) * NX + Math.min(NX - 1, i < 0 ? -1 - i : i)) * 2 + l];
  for (let j = 0; j < NZ; j++) for (let i = 0; i < NX; i++) for (let l = 0; l < 2; l++) {
    let s = 0;
    for (let y = -1; y <= 1; y++) for (let x = -1; x <= 1; x++) s += at(i + x, j + y, l) * (2 - Math.abs(x)) * (2 - Math.abs(y));
    out[(j * NX + i) * 2 + l] = s / 16;
  }
  return out;
}

// The including shader declares carShades, one field after another in the order of the cars' models.
const WGSL_CAR_SHADE = /* wgsl */`
fn shadeCell(model: u32, x: i32, z: i32) -> vec2f {
  return carShades[model * ${FIELD}u + u32(clamp(z, 0, ${NZ - 1}) * ${NX} + clamp(x, 0, ${NX - 1}))];
}
// The share of the sky a car leaves open over a level point l of its own frame.
fn carShade(model: u32, l: vec3f) -> f32 {
  let g = vec2f(abs(l.x) * ${(NX / HALF_X).toFixed(4)}, (l.z + ${HALF_Z}) * ${(NZ / HALF_Z / 2).toFixed(4)}) - 0.5;
  let i = vec2i(floor(g)); let f = fract(g);
  let v = mix(mix(shadeCell(model, i.x, i.y), shadeCell(model, i.x + 1, i.y), f.x),
              mix(shadeCell(model, i.x, i.y + 1), shadeCell(model, i.x + 1, i.y + 1), f.x), f.y);
  let edge = smoothstep(0.72, 1.0, max(abs(l.x) / ${HALF_X.toFixed(1)}, abs(l.z) / ${HALF_Z}));
  return mix(mix(v.x, v.y, sat(l.y / ${LEVEL})), 1.0, edge);
}`;

export { bakeCarShade, WGSL_CAR_SHADE };
