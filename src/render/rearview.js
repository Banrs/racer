// Ferrari's 296 GT3 cockpit has a rear camera with optional radar to the driver's right.
// The import discarded the video quad. Reconstruct it 0.3 mm inside the four bezel corners
// (121.1 × 68.3 mm). The 78-degree video field is narrower than the radar's close sector.
const GT3_SCREEN = {
  kind: 2, C: [-0.08231, 0.76025, -0.70979], U: [0.93948, -0.00149, 0.34260],
  V: [0.08887, 0.96689, -0.23923], N: [-0.33090, 0.25519, 0.90851],
  hu: 0.0606, hv: 0.03415, ku: 0, kv: 0, front: 0,
  camera: { radar: true, pos: [0, 0.74, 2.16], hfov: 78, active: [0.1211, 0.0682], lcd: [800, 480], nits: 1200, contrast: 500, fps: 60 },
};

// Bosch CAS-M3 EVO data sheet and operation manual sections 8.1–3. The 76–77 GHz sensor's
// sector narrows with range. Use the relative velocities of the two bodies for Doppler
// and project the targets through the camera at the moment its image is sampled.
const distances = new Float32Array(4);
const CONES = [85, 70, 50, 42, 20].map(a => Math.tan(a * Math.PI / 360));
// Test a ray to the radar return against the centre section of each nearer car.
// Neither a ghost nor the unused tail of a previous grid can occlude traffic.
function screened(cars, origin, target, dx, dy, dz) {
  const B = cars.body, stride = B.length / cars.count;
  for (let i = 0; i < cars.visible; i++) {
    if (i === target || i === cars.cabinCar || !cars.velocities[i]) continue;
    const j = i * stride;
    const x = B[j + 3] - origin[0], y = B[j + 7] - origin[1], z = B[j + 11] - origin[2];
    const t = (x * B[j + 2] + y * B[j + 6] + z * B[j + 10]) / (dx * B[j + 2] + dy * B[j + 6] + dz * B[j + 10]);
    if (!(t > 0 && t < 1)) continue;
    const u = dx * t - x, v = dy * t - y, w = dz * t - z;
    if (Math.abs(u * B[j] + v * B[j + 4] + w * B[j + 8]) >= B[j + 28]) continue;
    const h = u * B[j + 1] + v * B[j + 5] + w * B[j + 9];
    if (h > 0 && h < cars.models[cars.modelIndex[i]].dims.height) return true;
  }
  return false;
}

function sampleRear(out, cars, origin, camera, dt, walls) {
  const { body: B, count, velocities, yawRates, cabinCar: me } = cars;
  const stride = B.length / count, o = stride * me, v = velocities[me];
  const fx = 0.5 / Math.tan(camera.hfov * Math.PI / 360), fy = fx * camera.active[0] / camera.active[1];
  // Header: enable, count, time remaining for the left and right warnings. Then four
  // records in order of range: image X and Y, closing speed in km/h and time gap.
  out[0] = 1; out[1] = 0;
  out[2] = Math.max(0, out[2] - dt); out[3] = Math.max(0, out[3] - dt);
  if (!v) return;
  for (let i = 0; i < cars.visible; i++) {
    const u = velocities[i];
    if (i === me || !u) continue;
    const j = stride * i, dx = B[j + 3] - origin[0], dy = B[j + 7] - origin[1], dz = B[j + 11] - origin[2];
    const z = dx * B[o + 2] + dy * B[o + 6] + dz * B[o + 10];
    if (z <= 0 || z > 98) continue;
    const x = dx * B[o] + dy * B[o + 4] + dz * B[o + 8];
    const y = dx * B[o + 1] + dy * B[o + 5] + dz * B[o + 9] + 0.7;
    const range = Math.hypot(x, z), nose = Math.max(0, range - B[j + 30]);
    if (nose > 95 || Math.abs(y) > Math.min(3, 1.15 + range * 0.09)) continue;
    const cone = CONES[nose < 29 ? 0 : nose < 46 ? 1 : nose < 73 ? 2 : nose < 78 ? 3 : 4];
    if (Math.abs(x) > z * cone + B[j + 28]) continue;
    const h = cars.models[cars.modelIndex[i]].dims.height || 1.15;
    const targetY = dy + h * 0.52;
    const range3 = Math.hypot(dx, targetY, dz);
    if (walls?.trace(origin[0], origin[1], origin[2], dx, targetY, dz, range3) > 0 ||
        screened(cars, origin, i, dx, targetY, dz)) continue;
    // Colour follows Doppler speed. For the arrows compute when the nose
    // draws alongside and on which side, accounting for relative lateral motion.
    const vx = v[0] - u[0], vy = v[1] - u[1], vz = v[2] - u[2];
    const closing = (vx * dx + vy * targetY + vz * dz) / range3;
    const catchUp = vx * B[o + 2] + vy * B[o + 6] + vz * B[o + 10];
    if (catchUp > 0 && catchUp > z - B[j + 30]) {
      const t = Math.max(0, z - B[j + 30]) / catchUp;
      // Predict in the rotating road frame. Estimate its angular velocity
      // between cars from their mean yaw rate. Otherwise a car following
      // the same curve can appear to sweep across the rear view to pass.
      const turn = 0.5 * (yawRates[me] + yawRates[i]);
      const side = x - t * (vx * B[o] + vy * B[o + 4] + vz * B[o + 8] + turn * z);
      if (Math.abs(side) > 0.75) out[side < 0 ? 2 : 3] = 1;
    }
    const sy = 0.5 - fy * (y + h - 0.7) / z, sx = 0.5 + fx * x / z;
    if (sx < 0 || sx > 1 || sy < 0 || sy > 1) continue;
    let k = out[1];
    while (k && distances[k - 1] > range) k--;
    if (k === 4) continue;
    const a = 4 + k * 4;
    distances.copyWithin(k + 1, k, 3); distances[k] = range;
    out.copyWithin(a + 4, a, 16); out[1] = Math.min(4, out[1] + 1);
    out[a] = sx; out[a + 1] = sy; out[a + 2] = closing * 3.6;
    // Time to pass the driver's current cross-section. Ignore receding traffic
    // in reverse or an adjacent lane heading in the opposite direction.
    const following = -(u[0] * B[o + 2] + u[1] * B[o + 6] + u[2] * B[o + 10]);
    out[a + 3] = following > 1 ? (z + camera.pos[2]) / following : 3;
  }
}

export { GT3_SCREEN, sampleRear };
