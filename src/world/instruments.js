// One canvas and mip chain. The main display fills the top 304 rows and the auxiliary screens
// share the strip below. The gutters keep the coarsest filter taps on dark pixels.
const DISPLAY_SIZE = [512, 304], ATLAS_HEIGHT = 448;
const MARSHAL = [6, 310, 230, 132], TIMING = [248, 312, 256, 64];
const SIGNAL = [248, 382, 256, 20], DIODES = [[248, 410, 32, 32], [288, 410, 32, 32]];

// LCD glass in model millimetres. Measure in the plane of each recess so the raised rim stays matt.
function panel(rect, x, y, z, width, height, yaw, pitch) {
  const c = Math.cos(yaw), s = Math.sin(yaw), a = Math.cos(pitch), b = Math.sin(pitch);
  const [u, v, w, h] = rect;
  return (out, X, Y, Z, normals, k) => {
    const dx = X * 1000 - x, dy = Y * 1000 - y, dz = Z * 1000 - z;
    const across = dx * c + dz * s, depth = dz * c - dx * s;
    if (Math.abs(across) > width / 2 + 0.2 || Math.abs(depth * a + dy * b) > 0.10) return false;
    const up = dy * a - depth * b;
    if (Math.abs(up) > height / 2 + 0.2) return false;
    out[0] = (u + w * (0.5 + across / width)) / DISPLAY_SIZE[0];
    out[1] = (v + h * (0.5 - up / height)) / ATLAS_HEIGHT;
    // Share the projected UV across seams, but light only flat faces. Some panels face inward.
    return Math.abs(a * (normals[k + 2] * c - normals[k] * s) + b * normals[k + 1]) > 0.99 ? 2 : 1;
  };
}
// The VBOX has two 3 mm domed lenses. Sample a uniform patch for each one.
function diode([u, v], x, z) {
  return (out, X, Y, Z) => {
    if (Math.abs(X - x) > 0.0017 || Math.abs(Y - 0.75678) > 0.0017 || Math.abs(Z - z) > 0.0015) return false;
    out[0] = (u + 16) / DISPLAY_SIZE[0]; out[1] = (v + 16) / ATLAS_HEIGHT;
    return 2;
  };
}
const PANELS = {
  ferrari_499p: [
    panel(MARSHAL, -120.34, 892.5, -679.41, 96.5, 55.3, 0, -0.3406),
    panel(SIGNAL, -120.86, 924.50, -668.38, 105.35, 8.39, 0.00072, -0.344),
  ],
  ferrari_296gt3: [
    panel(TIMING, -596.84, 739.64, -730.95, 86.5, 22, -0.348, -0.0031),
    diode(DIODES[0], -0.60815, -0.72418), diode(DIODES[1], -0.58652, -0.73209),
  ],
};

export { DISPLAY_SIZE, ATLAS_HEIGHT, MARSHAL, TIMING, SIGNAL, DIODES, PANELS };
