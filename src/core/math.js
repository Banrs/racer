// Core math. Conventions: right-handed, +Y up, metres. Matrices are column-major Float32Array(16)
// (index = col * 4 + row) and multiply as M * v. Quaternions are [x, y, z, w].
// Clip space is WebGPU's: x right, y up, z in [0, 1]. The main camera uses REVERSED, infinite-far depth.

const PI = Math.PI;
const TAU = Math.PI * 2;
const DEG = Math.PI / 180;

const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
const saturate = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);
const lerp = (a, b, t) => a + (b - a) * t;
const smoothstep = (a, b, x) => { const t = saturate((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const sign = (x) => (x > 0 ? 1 : x < 0 ? -1 : 0);
const mod = (x, m) => ((x % m) + m) % m;
const wrapAngle = (a) => { a = (a + PI) % TAU; if (a < 0) a += TAU; return a - PI; };
// Frame-rate independent exponential approach: moves `a` toward `b` with time constant ~1/rate.
const damp = (a, b, rate, dt) => b + (a - b) * Math.exp(-rate * dt);

// sRGB hex colour ('#rrggbb') to linear [r, g, b] in 0..1.
function srgbHex(hex) {
  const v = parseInt(hex.slice(1), 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255].map((c) => {
    const s = c / 255;
    return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  });
}

// Cyclic moving-average box filter over a closed-loop array.
function boxSmooth(src, radius, passes = 1) {
  const n = src.length;
  let a = Float64Array.from(src), b = new Float64Array(n);
  for (let p = 0; p < passes; p++) {
    let sum = 0;
    for (let k = -radius; k <= radius; k++) sum += a[((k % n) + n) % n];
    const inv = 1 / (2 * radius + 1);
    for (let i = 0; i < n; i++) {
      b[i] = sum * inv;
      sum += a[(i + radius + 1) % n] - a[(((i - radius) % n) + n) % n];
    }
    const t = a; a = b; b = t;
  }
  return a;
}

// ---------------------------------------------------------------- vec3
const v3 = {
  create: (x = 0, y = 0, z = 0) => new Float32Array([x, y, z]),
  set(o, x, y, z) { o[0] = x; o[1] = y; o[2] = z; return o; },
  copy(o, a) { o[0] = a[0]; o[1] = a[1]; o[2] = a[2]; return o; },
  cross(o, a, b) {
    const ax = a[0], ay = a[1], az = a[2], bx = b[0], by = b[1], bz = b[2];
    o[0] = ay * bz - az * by; o[1] = az * bx - ax * bz; o[2] = ax * by - ay * bx; return o;
  },
  normalize(o, a) {
    const l = Math.hypot(a[0], a[1], a[2]);
    const s = l > 1e-20 ? 1 / l : 0;
    o[0] = a[0] * s; o[1] = a[1] * s; o[2] = a[2] * s; return o;
  },
};

// ---------------------------------------------------------------- quaternion [x, y, z, w]
const quat = {
  normalize(o, a) {
    const l = Math.hypot(a[0], a[1], a[2], a[3]) || 1;
    o[0] = a[0] / l; o[1] = a[1] / l; o[2] = a[2] / l; o[3] = a[3] / l; return o;
  },
  rotate(o, q, v) {
    const x = v[0], y = v[1], z = v[2], qx = q[0], qy = q[1], qz = q[2], qw = q[3];
    const tx = 2 * (qy * z - qz * y), ty = 2 * (qz * x - qx * z), tz = 2 * (qx * y - qy * x);
    o[0] = x + qw * tx + (qy * tz - qz * ty);
    o[1] = y + qw * ty + (qz * tx - qx * tz);
    o[2] = z + qw * tz + (qx * ty - qy * tx); return o;
  },
  // from orthonormal basis vectors (columns: right, up, back) i.e. local +X, +Y, +Z in world space
  fromBasis(o, x, y, z) {
    const m00 = x[0], m10 = x[1], m20 = x[2], m01 = y[0], m11 = y[1], m21 = y[2], m02 = z[0], m12 = z[1], m22 = z[2];
    const tr = m00 + m11 + m22;
    if (tr > 0) {
      const s = Math.sqrt(tr + 1) * 2; o[3] = 0.25 * s; o[0] = (m21 - m12) / s; o[1] = (m02 - m20) / s; o[2] = (m10 - m01) / s;
    } else if (m00 > m11 && m00 > m22) {
      const s = Math.sqrt(1 + m00 - m11 - m22) * 2; o[3] = (m21 - m12) / s; o[0] = 0.25 * s; o[1] = (m01 + m10) / s; o[2] = (m02 + m20) / s;
    } else if (m11 > m22) {
      const s = Math.sqrt(1 + m11 - m00 - m22) * 2; o[3] = (m02 - m20) / s; o[0] = (m01 + m10) / s; o[1] = 0.25 * s; o[2] = (m12 + m21) / s;
    } else {
      const s = Math.sqrt(1 + m22 - m00 - m11) * 2; o[3] = (m10 - m01) / s; o[0] = (m02 + m20) / s; o[1] = (m12 + m21) / s; o[2] = 0.25 * s;
    }
    return quat.normalize(o, o);
  },
};

// ---------------------------------------------------------------- mat4
const m4 = {
  create() { const m = new Float32Array(16); m[0] = m[5] = m[10] = m[15] = 1; return m; },
  copy(o, a) { o.set(a); return o; },
  // out = a * b
  multiply(o, a, b) {
    const a00 = a[0], a01 = a[1], a02 = a[2], a03 = a[3], a10 = a[4], a11 = a[5], a12 = a[6], a13 = a[7];
    const a20 = a[8], a21 = a[9], a22 = a[10], a23 = a[11], a30 = a[12], a31 = a[13], a32 = a[14], a33 = a[15];
    for (let c = 0; c < 4; c++) {
      const b0 = b[c * 4], b1 = b[c * 4 + 1], b2 = b[c * 4 + 2], b3 = b[c * 4 + 3];
      o[c * 4] = a00 * b0 + a10 * b1 + a20 * b2 + a30 * b3;
      o[c * 4 + 1] = a01 * b0 + a11 * b1 + a21 * b2 + a31 * b3;
      o[c * 4 + 2] = a02 * b0 + a12 * b1 + a22 * b2 + a32 * b3;
      o[c * 4 + 3] = a03 * b0 + a13 * b1 + a23 * b2 + a33 * b3;
    }
    return o;
  },
  invert(o, a) {
    const a00 = a[0], a01 = a[1], a02 = a[2], a03 = a[3], a10 = a[4], a11 = a[5], a12 = a[6], a13 = a[7];
    const a20 = a[8], a21 = a[9], a22 = a[10], a23 = a[11], a30 = a[12], a31 = a[13], a32 = a[14], a33 = a[15];
    const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
    const b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
    const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
    const b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
    let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    det = det ? 1 / det : 0;
    o[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det; o[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
    o[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det; o[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
    o[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det; o[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
    o[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det; o[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
    o[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det; o[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
    o[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det; o[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
    o[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det; o[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
    o[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det; o[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
    return o;
  },
  // Reversed-Z perspective with the far plane at infinity. View space looks down -Z.
  // ndc.z = near / viewDistance: 1 at the near plane, 0 at infinity.
  perspective(o, fovY, aspect, near) {
    const f = 1 / Math.tan(fovY * 0.5);
    o.fill(0);
    o[0] = f / aspect; o[5] = f; o[11] = -1; o[14] = near;
    return o;
  },
  // Standard-Z orthographic (shadow maps). z maps [-near, -far] to [0, 1].
  ortho(o, l, r, b, t, near, far) {
    o.fill(0);
    o[0] = 2 / (r - l); o[5] = 2 / (t - b); o[10] = 1 / (near - far);
    o[12] = -(r + l) / (r - l); o[13] = -(t + b) / (t - b); o[14] = near / (near - far); o[15] = 1;
    return o;
  },
  // Inverse of a rigid transform (rotation + translation only).
  invertRigid(o, a) {
    const r00 = a[0], r01 = a[1], r02 = a[2], r10 = a[4], r11 = a[5], r12 = a[6], r20 = a[8], r21 = a[9], r22 = a[10];
    const tx = a[12], ty = a[13], tz = a[14];
    o[0] = r00; o[1] = r10; o[2] = r20; o[3] = 0;
    o[4] = r01; o[5] = r11; o[6] = r21; o[7] = 0;
    o[8] = r02; o[9] = r12; o[10] = r22; o[11] = 0;
    o[12] = -(r00 * tx + r01 * ty + r02 * tz);
    o[13] = -(r10 * tx + r11 * ty + r12 * tz);
    o[14] = -(r20 * tx + r21 * ty + r22 * tz); o[15] = 1;
    return o;
  },
  // Basis vectors as columns plus origin: maps local (x, y, z) to world.
  fromBasis(o, xAxis, yAxis, zAxis, origin) {
    o[0] = xAxis[0]; o[1] = xAxis[1]; o[2] = xAxis[2]; o[3] = 0;
    o[4] = yAxis[0]; o[5] = yAxis[1]; o[6] = yAxis[2]; o[7] = 0;
    o[8] = zAxis[0]; o[9] = zAxis[1]; o[10] = zAxis[2]; o[11] = 0;
    o[12] = origin[0]; o[13] = origin[1]; o[14] = origin[2]; o[15] = 1;
    return o;
  },
};

// ---------------------------------------------------------------- frustum (for CPU culling)
// Extracts 5 planes (left, right, bottom, top, near) from a view-projection matrix; the far plane is at infinity.
// Each plane is (nx, ny, nz, d) with the normal pointing inside.
function frustumPlanes(out, vp) {
  const rows = (r) => [vp[r], vp[4 + r], vp[8 + r], vp[12 + r]];
  const r0 = rows(0), r1 = rows(1), r2 = rows(2), r3 = rows(3);
  const set = (i, a, b, c, d) => {
    const l = Math.hypot(a, b, c) || 1;
    out[i * 4] = a / l; out[i * 4 + 1] = b / l; out[i * 4 + 2] = c / l; out[i * 4 + 3] = d / l;
  };
  set(0, r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]);
  set(1, r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]);
  set(2, r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]);
  set(3, r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]);
  // reversed-Z near plane: clip.z <= clip.w
  set(4, r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]);
  return out;
}
function sphereInFrustum(planes, count, x, y, z, r) {
  for (let i = 0; i < count; i++) {
    if (planes[i * 4] * x + planes[i * 4 + 1] * y + planes[i * 4 + 2] * z + planes[i * 4 + 3] < -r) return false;
  }
  return true;
}
function aabbInFrustum(planes, count, minX, minY, minZ, maxX, maxY, maxZ) {
  for (let i = 0; i < count; i++) {
    const a = planes[i * 4], b = planes[i * 4 + 1], c = planes[i * 4 + 2];
    const px = a >= 0 ? maxX : minX, py = b >= 0 ? maxY : minY, pz = c >= 0 ? maxZ : minZ;
    if (a * px + b * py + c * pz + planes[i * 4 + 3] < 0) return false;
  }
  return true;
}

// ---------------------------------------------------------------- deterministic randomness
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function hash2(x, y) {
  let h = Math.imul(x | 0, 374761393) + Math.imul(y | 0, 668265263);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

export { PI, TAU, DEG, clamp, saturate, lerp, smoothstep, sign, mod, wrapAngle, damp, srgbHex, boxSmooth, v3, quat, m4, frustumPlanes, sphereInFrustum, aabbInFrustum, mulberry32, hash2 };
