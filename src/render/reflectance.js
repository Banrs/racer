// Integrated GGX response to the environment. 128² split-sum table, two floats per cell.
// Store in a buffer since the base device's 16 sampled textures are in use by the lighting pass.
// The CPU builds the same deterministic table for every scene, once at boot.
const SIDE = 128;
function integrateGGX() {
  const count = 128, table = new Float32Array(SIDE * SIDE * 2);
  const disc = new Float64Array(count * 2);
  for (let i = 0; i < count; i++) {
    const r = Math.sqrt((i + 0.5) / count), phi = 2.399963229728653 * i;
    disc[2 * i] = r * Math.cos(phi); disc[2 * i + 1] = r * Math.sin(phi);
  }
  for (let row = 0; row < SIDE; row++) {
    const alpha = Math.max(1e-4, (row / (SIDE - 1)) ** 2), a2 = alpha * alpha;
    for (let col = 0; col < SIDE; col++) {
      const vz = Math.max(1e-4, col / (SIDE - 1)), vx = Math.sqrt(1 - vz * vz);
      const len = Math.hypot(alpha * vx, vz), sx = alpha * vx / len, sz = vz / len;
      const t = (1 + sz) / 2;
      let a = 0, b = 0;
      // Heitz visible-normal sampling in the frame where V = (vx,0,vz). The PDF cancels
      // D and the view masking term. Only correlated G2 / G1(V) remains in each sample.
      for (let i = 0; i < count; i++) {
        const u = disc[2 * i], v = (1 - t) * Math.sqrt(1 - u * u) + t * disc[2 * i + 1];
        const w = Math.sqrt(Math.max(0, 1 - u * u - v * v));
        const hx = alpha * (sx * w - sz * v), hy = alpha * u, hz = Math.max(0, sx * v + sz * w);
        const inv = 1 / Math.sqrt(hx * hx + hy * hy + hz * hz);
        const vh = Math.min(1, (vx * hx + vz * hz) * inv);
        const nl = 2 * vh * hz * inv - vz;
        if (nl <= 0) continue;
        const weight = nl * (vz + len) / (nl * len + vz * Math.sqrt(nl * nl * (1 - a2) + a2));
        const f = 1 - vh, schlick = f * f * f * f * f;
        a += (1 - schlick) * weight; b += schlick * weight;
      }
      const o = 2 * (row * SIDE + col);
      table[o] = a / count; table[o + 1] = b / count;
    }
  }
  return table;
}

const WGSL_REFLECTANCE = /* wgsl */`
fn envBRDF(f0: vec3f, rough: f32, nv: f32) -> vec3f {
  let q = clamp(vec2f(nv, rough), vec2f(0.0), vec2f(1.0)) * ${SIDE - 1}.0;
  let c = min(vec2u(q), vec2u(${SIDE - 2}u));
  let d = q - vec2f(c);
  let i = c.y * ${SIDE}u + c.x;
  let j = i + ${SIDE}u;
  let ab = mix(mix(ggxTable[i], ggxTable[i + 1u], d.x), mix(ggxTable[j], ggxTable[j + 1u], d.x), d.y);
  let single = f0 * ab.x + vec3f(ab.y);
  // Repeated returns between facets. The cosine-weighted mean of Schlick's fifth power is 1/21.
  let average = f0 + (1.0 - f0) / 21.0;
  let loss = clamp(1.0 - ab.x - ab.y, 0.0, 0.99);
  return min(vec3f(1.0), single / (1.0 - loss * average));
}

// Rough diffuse return from aggregate. The grain hides light at grazing angles and
// backscatters some of it when the camera travels immediately behind the light.
fn aggregateDiffuse(vl: f32, nv: f32, nl: f32, rough: f32) -> f32 {
  let sigma2 = sq(0.88 * rough * rough);
  let back = sat((vl - nv * nl) / max(0.1, max(nl, nv)));
  return 1.0 + sigma2 * (0.45 * back / (sigma2 + 0.09) - 0.5 / (sigma2 + 0.33));
}
// The same return for soil, rock, turf and concrete, scaled to keep its mean over the usual sun and view angles near 1
// (their albedos were set against a Lambert surface). Seen with the sun behind the camera such ground looks flat and
// bright, against the sun darker and more modelled. Smooth surfaces stay Lambert.
fn roughDiffuse(vl: f32, nv: f32, nl: f32, rough: f32) -> f32 {
  let sigma2 = sq(0.88 * rough * rough);
  let mean = 1.0 + sigma2 * (0.135 / (sigma2 + 0.09) - 0.5 / (sigma2 + 0.33));
  return mix(1.0, aggregateDiffuse(vl, nv, nl, rough) / mean, 0.75 * smoothstep(0.55, 0.8, rough));
}`;

export { integrateGGX, WGSL_REFLECTANCE };
