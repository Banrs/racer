// Spectator atlas: 64 figures (48 seated, 16 standing) composed from rounded primitives on the GPU at load.
// Each cell is 1 m x 2 m of a person seen from the front, feet on the cell's bottom edge.
//   texA rgba8: premultiplied coverage of the jacket / shirt (r), skin (g), trousers (b); a = total coverage
//   texB rgba8: premultiplied normal.xy * 0.5 + 0.5 (r, g), baked shading (b), accent coverage (a: hat, shirt under
//               an open jacket, a chest band). What is left of the coverage is hair (above the shoulders) or shoes.
// The colours are chosen per spectator in the static shader (src/render/static.js), so one atlas dresses everyone.
import { gpu, texture, unscoped, fullscreenPipeline, drawFullscreen, WGSL_DOWN_COLOR, downsampleMips } from '../gpu/device.js';
import { WGSL_COMMON } from './common.js';

const CROWD = { COLS: 16, ROWS: 4, SEATED: 48, STANDING: 16, W: 2048, H: 1024, MIPS: 6 };

const FIGURE_FS = /* wgsl */`
${WGSL_COMMON}
const TOP = 1; const SKIN = 2; const LEGS = 3; const ACC = 4; const DARK = 5;
struct Hit { z: f32, reg: i32, sh: f32, n: vec2f }

// tapered capsule a -> b, a round limb; z: depth layer (higher is nearer the viewer)
fn cap(h: Hit, p: vec2f, a: vec2f, b: vec2f, ra: f32, rb: f32, z: f32, reg: i32, sh: f32) -> Hit {
  let ba = b - a; let t = sat(dot(p - a, ba) / max(dot(ba, ba), 1e-8));
  let r = mix(ra, rb, t); let d = p - (a + ba * t); let l = length(d);
  if (l >= r) { return h; }
  let q = l / r; let nz = sqrt(1.0 - q * q); let zz = z + nz * r * 0.5;
  if (zz <= h.z) { return h; }
  return Hit(zz, reg, sh * (0.6 + 0.4 * nz), d / r * 0.92);
}
fn ell(h: Hit, p: vec2f, c: vec2f, r: vec2f, z: f32, reg: i32, sh: f32) -> Hit {
  let q = (p - c) / r; let l2 = dot(q, q);
  if (l2 >= 1.0) { return h; }
  let nz = sqrt(1.0 - l2); let rz = min(r.x, r.y); let zz = z + nz * rz * 0.5;
  if (zz <= h.z) { return h; }
  let n = normalize(vec3f(q.x / r.x, q.y / r.y, nz / rz));
  return Hit(zz, reg, sh * (0.6 + 0.4 * nz), n.xy * 0.92);
}
// repaint the surface already there (keeps its shape)
fn paint(h: Hit, reg: i32, sh: f32) -> Hit { return Hit(h.z, reg, h.sh * sh, h.n); }
fn arm(h0: Hit, p: vec2f, S: vec2f, E: vec2f, W: vec2f, r: f32, long: bool, zU: f32, zF: f32) -> Hit {
  var h = h0;
  if (long) {
    h = cap(h, p, S, E, r, r * 0.88, zU, TOP, 0.9);
    h = cap(h, p, E, W, r * 0.86, r * 0.7, zF, TOP, 0.9);
  } else {
    let M = mix(S, E, 0.6);
    h = cap(h, p, M, E, r * 0.82, r * 0.78, zU - 0.004, SKIN, 0.95);
    h = cap(h, p, S, M, r, r * 0.95, zU, TOP, 0.9);
    h = cap(h, p, E, W, r * 0.76, r * 0.6, zF, SKIN, 0.95);
  }
  return ell(h, p, W, vec2f(0.038, 0.042), zF + 0.03, SKIN, 0.95);
}

fn figure(p: vec2f, id: i32) -> Hit {
  var h = Hit(-1.0, 0, 1.0, vec2f(0.0));
  let fi = f32(id);
  let r1 = hash22(vec2f(fi * 1.37 + 3.1, 7.7));
  let r2 = hash22(vec2f(fi * 2.11 + 9.3, 1.9));
  let r3 = hash22(vec2f(fi * 0.73 + 5.9, 4.3));
  let r4 = hash22(vec2f(fi * 3.31 + 1.7, 8.1));
  let r5 = hash22(vec2f(fi * 1.93 + 6.4, 2.6));
  let r6 = hash22(vec2f(fi * 2.77 + 0.6, 5.2));
  let standing = id >= ${CROWD.SEATED};
  let k = id % 16;
  // seated: 0 hands on the thighs, 1 arms folded, 2 leaning forward, 3 one arm up, 4 both arms up, 5 phone up,
  // 6 hand at the chin, 7 clapping. standing: 8 arms down, 9 hands on hips, then 1, 3, 4, 5 as above
  var poses = array<i32, 16>(0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 5, 6, 7, 3, 4);
  var posesUp = array<i32, 16>(8, 8, 8, 8, 8, 8, 9, 9, 1, 1, 1, 5, 5, 3, 3, 4);
  var pose = poses[k];
  if (standing) { pose = posesUp[k]; }
  let child = !standing && r3.x > 0.88;
  var sz = 0.94 + 0.14 * r1.x;
  if (standing) { sz = 0.92 + 0.1 * r1.x; }
  if (child) { sz = 0.72 + 0.06 * r1.x; }
  let wide = select(0.88 + 0.3 * r1.y, 0.8, child);
  let hs = select(1.0, 0.9, child);
  let hipY = select(0.52, 0.93 * sz, standing);
  var shY = hipY + 0.5 * sz;
  if (pose == 2) { shY -= 0.08 * sz; }
  let cx = (r2.x - 0.5) * 0.06;
  let sw = 0.19 * wide * (0.55 + 0.45 * sz);
  let longSleeve = r3.y < 0.55;
  let shorts = r4.y > 0.68;
  let shin = select(LEGS, SKIN, shorts);
  var kx = 0.1 + 0.06 * step(0.55, r4.x) * r2.y;

  // ---- legs
  if (!standing) {
    for (var i = 0; i < 2; i++) {
      let sg = f32(i) * 2.0 - 1.0;
      h = cap(h, p, vec2f(sg * kx, hipY - 0.07), vec2f(sg * (kx - 0.015), 0.11), 0.05 * wide, 0.04, 0.1, shin, 0.85);
      h = ell(h, p, vec2f(sg * (kx - 0.015), 0.055), vec2f(0.055, 0.052), 0.12, DARK, 0.7);
      h = ell(h, p, vec2f(sg * kx, hipY - 0.035), vec2f(0.072, 0.07) * wide, 0.16, select(LEGS, SKIN, shorts && r5.x > 0.5), 0.95);
    }
    h = cap(h, p, vec2f(-kx, hipY - 0.02), vec2f(kx, hipY - 0.02), 0.07, 0.07, 0.08, LEGS, 0.8);
  } else {
    kx = 0.09;
    for (var i = 0; i < 2; i++) {
      let sg = f32(i) * 2.0 - 1.0;
      h = cap(h, p, vec2f(sg * 0.085 * wide, hipY), vec2f(sg * 0.09, 0.5 * hipY), 0.08 * wide, 0.058, 0.02, LEGS, 0.92);
      h = cap(h, p, vec2f(sg * 0.09, 0.5 * hipY), vec2f(sg * 0.095, 0.1), 0.058, 0.045, 0.02, shin, 0.92);
      h = ell(h, p, vec2f(sg * 0.1, 0.05), vec2f(0.06, 0.05), 0.04, DARK, 0.7);
    }
    h = cap(h, p, vec2f(-0.07 * wide, hipY + 0.02), vec2f(0.07 * wide, hipY + 0.02), 0.09, 0.09, 0.02, LEGS, 0.92);
  }
  // ---- torso and shoulders
  let wr = 0.15 * wide;
  let waistY = select(hipY + 0.05, hipY + 0.1, standing);
  var t = h;
  t = cap(t, p, vec2f(cx * 0.3, waistY), vec2f(cx, shY - 0.12), wr * 0.95, wr, 0.0, TOP, 1.0);
  t = cap(t, p, vec2f(cx - sw + 0.06, shY - 0.055), vec2f(cx + sw - 0.06, shY - 0.055), 0.06, 0.06, 0.0, TOP, 1.0);
  for (var i = 0; i < 2; i++) {
    let sg = f32(i) * 2.0 - 1.0;
    t = cap(t, p, vec2f(cx + sg * 0.03, shY), vec2f(cx + sg * (sw - 0.07), shY - 0.035), 0.04, 0.045, 0.0, TOP, 1.0);
  }
  if (t.reg == TOP) {
    let ty = (p.y - hipY) / (shY - hipY);
    let mid = abs(p.x - cx * mix(0.3, 1.0, sat(ty)));
    t.sh *= mix(0.9, 1.0, smoothstep(0.0, 0.4, ty));
    if (r5.y < 0.3 && mid < 0.02 + 0.045 * ty && ty < 0.97) { t = paint(t, ACC, 0.95); }             // open jacket
    else if (r5.y > 0.86 && ty > 0.6 && ty < 0.73) { t = paint(t, ACC, 1.0); }                       // chest band
    else if (r5.y > 0.3 && r5.y < 0.42 && mid < 0.008) { t.sh *= 0.7; }                              // zip
    else if (r5.y > 0.42 && r5.y < 0.5 && ty < 0.9 && fract(p.y / 0.075) < 0.42) { t = paint(t, ACC, 1.0); }   // hoops
    else if (r5.y > 0.5 && r5.y < 0.62 && ty > 0.5 && ty < 0.76 && mid < 0.075) { t = paint(t, ACC, 1.0); }   // a print
    else if (r5.y > 0.62 && r5.y < 0.7 && ty > 0.66) { t = paint(t, ACC, 1.0); }                    // a yoke
    else if (!child && r5.y > 0.7 && r5.y < 0.78 && abs(mid - 0.098 * wide) < 0.017) { t = paint(t, DARK, 0.9); }   // a rucksack's straps
    let nl = (p - vec2f(cx, shY + 0.005)) / vec2f(0.05, 0.03 + 0.05 * r4.x);
    if (dot(nl, nl) < 1.0) { t = paint(t, SKIN, 0.92); }                                              // neckline
  }
  h = t;
  // ---- neck, head, face
  let hc = vec2f(cx + (r2.y - 0.5) * 0.03, shY + 0.045 + 0.1 * hs);
  let hr = vec2f(0.076, 0.1) * hs;
  h = cap(h, p, vec2f(cx, shY - 0.02), vec2f(hc.x, hc.y - 0.07 * hs), 0.043 * hs, 0.043 * hs, 0.02, SKIN, 0.86);
  h = ell(h, p, hc, hr, 0.1, SKIN, 1.0);
  let q = (p - hc) / hr;
  // hair: 0 short, 1 long, 2 bald, 3 cap, 4 beanie, 5 brimmed hat, 6 hood, 7 short with a bun
  var style = 0;
  let hq = r6.x;
  if (hq > 0.34) { style = 1; } if (hq > 0.5) { style = 2; } if (hq > 0.57) { style = 3; } if (hq > 0.79) { style = 4; }
  if (hq > 0.83) { style = 5; } if (hq > 0.89) { style = 6; } if (hq > 0.92) { style = 7; }
  let glasses = r6.y < select(0.3, 0.5, style == 3 || style == 5);
  if (dot(q, q) < 1.0) {
    let e = p - vec2f(hc.x, hc.y + 0.008 * hs);
    if (glasses && abs(e.y) < 0.014 * hs && abs(e.x) < 0.062 * hs) { h = paint(h, DARK, 0.12); }
    else if (abs(e.y) < 0.008 && abs(abs(e.x) - 0.03 * hs) < 0.014) { h.sh *= 0.5; }
    if (abs(p.y - (hc.y - 0.048 * hs)) < 0.005 && abs(p.x - hc.x) < 0.02) { h.sh *= 0.7; }
    if (!child && r4.x < 0.12 && q.y < -0.28 + 0.3 * abs(q.x)) { h = paint(h, DARK, 0.9); }           // beard
    if (style == 3 || style == 5) { h.sh *= mix(0.7, 1.0, 1.0 - smoothstep(-0.03, 0.03, p.y - hc.y)); }   // brim shadow
  }
  if (style == 0 || style == 7) {
    let cut = hc.y + (0.045 - 0.065 * smoothstep(0.55, 1.0, abs(q.x))) * hs;
    if (p.y > cut) { h = ell(h, p, hc + vec2f(0.0, 0.008), hr * vec2f(1.08, 1.07), 0.16, DARK, 1.0); }
    if (style == 7) { h = ell(h, p, hc + vec2f(0.0, hr.y + 0.02), vec2f(0.042, 0.036), 0.05, DARK, 0.95); }
  } else if (style == 1) {
    let fq = (p - (hc - vec2f(0.0, 0.016))) / (hr * vec2f(0.72, 0.84));
    if (dot(fq, fq) > 1.0 || p.y > hc.y + 0.05 * hs) { h = ell(h, p, hc + vec2f(0.0, 0.012), hr * vec2f(1.22, 1.13), 0.16, DARK, 1.0); }
    for (var i = 0; i < 2; i++) {
      let sg = f32(i) * 2.0 - 1.0;
      h = cap(h, p, hc + vec2f(sg * 0.078, -0.01), vec2f(hc.x + sg * 0.088, shY - 0.05), 0.036, 0.042, 0.09, DARK, 0.9);
    }
  } else if (style == 2) {
    if (p.y > hc.y + 0.055 * hs) { h.sh = min(h.sh * 1.18, 1.25); }
  } else if (style == 3) {
    if (p.y > hc.y + 0.026 * hs) { h = ell(h, p, hc + vec2f(0.0, 0.006), hr * vec2f(1.1, 1.08), 0.16, ACC, 1.0); }
    else if (abs(q.x) > 0.8 && p.y > hc.y - 0.02) { h = ell(h, p, hc, hr * 1.04, 0.16, DARK, 0.9); }
    h = ell(h, p, hc + vec2f(0.0, 0.028 * hs), vec2f(0.092, 0.019), 0.2, ACC, 0.75);
  } else if (style == 4) {
    if (p.y > hc.y + 0.02 * hs) {
      h = ell(h, p, hc + vec2f(0.0, 0.01), hr * vec2f(1.12, 1.14), 0.16, ACC, select(1.0, 0.8, p.y < hc.y + 0.05 * hs));
    }
  } else if (style == 5) {
    if (p.y > hc.y + 0.04 * hs) { h = ell(h, p, hc + vec2f(0.0, 0.004), hr * vec2f(1.08, 1.06), 0.16, ACC, 1.0); }
    h = ell(h, p, hc + vec2f(0.0, 0.045 * hs), vec2f(0.138, 0.024), 0.2, ACC, 0.8);
  } else {
    let fq = (p - (hc - vec2f(0.0, 0.01))) / (hr * vec2f(0.8, 0.9));
    if (dot(fq, fq) > 1.0) { h = ell(h, p, hc + vec2f(0.0, 0.004), hr * vec2f(1.3, 1.2), 0.16, TOP, 0.95); }
  }
  // ---- arms
  let ra = 0.05 * wide;
  for (var i = 0; i < 2; i++) {
    let sg = f32(i) * 2.0 - 1.0;
    let S = vec2f(cx + sg * (sw - 0.025), shY - 0.06);
    var E = vec2f(cx + sg * (sw + 0.03), hipY + 0.19);
    var W = vec2f(sg * kx, hipY + 0.035);
    var zU = 0.06; var zF = 0.2;
    var ps = pose;
    if ((ps == 3 || ps == 6) && i == 0) { ps = select(0, 8, standing); }      // the other arm rests
    if (ps == 1) {
      let wy = select(hipY, shY - 0.47, standing);
      E = vec2f(cx + sg * (sw + 0.015), wy + 0.2); W = vec2f(cx - sg * 0.07, wy + 0.255 + sg * 0.02); zF = 0.14 + 0.01 * sg;
    } else if (ps == 2) {
      E = vec2f(sg * (kx + 0.03), hipY + 0.06); W = vec2f(cx + sg * 0.025, hipY + 0.16);
    } else if (ps == 3) {
      E = vec2f(cx + sg * (sw + 0.11), shY + 0.03); W = vec2f(cx + sg * (sw + 0.13), shY + 0.32); zU = 0.2;
    } else if (ps == 4) {
      E = vec2f(cx + sg * (sw + 0.1), shY + 0.1); W = vec2f(cx + sg * (sw + 0.06), shY + 0.37); zU = 0.2;
    } else if (ps == 5) {
      E = vec2f(cx + sg * (sw + 0.03), shY - 0.22); W = vec2f(hc.x + sg * 0.05, hc.y - 0.04); zF = 0.24;
    } else if (ps == 6) {
      E = vec2f(cx + sg * (sw + 0.01), hipY + 0.15); W = vec2f(hc.x + sg * 0.03, hc.y - 0.1); zF = 0.24;
    } else if (ps == 7) {
      E = vec2f(cx + sg * (sw + 0.035), hipY + 0.22); W = vec2f(cx + sg * 0.03, shY - 0.17);
    } else if (ps == 8) {
      E = vec2f(cx + sg * (sw + 0.03), shY - 0.3); W = vec2f(cx + sg * (sw + 0.02), hipY - 0.04); zF = 0.06;
    } else if (ps == 9) {
      E = vec2f(cx + sg * (sw + 0.1), shY - 0.26); W = vec2f(cx + sg * (sw - 0.03), hipY + 0.06);
    }
    h = arm(h, p, S, E, W, ra, longSleeve, zU, zF);
  }
  if (pose == 5) {
    let d = abs(p - vec2f(hc.x, hc.y - 0.02)) - vec2f(0.04, 0.072);
    if (max(d.x, d.y) < 0.0) { h = Hit(0.4, DARK, 0.1, vec2f(0.0)); }
  }
  return h;
}

// The share of the open light the figure leaves its own surface at p (n: the normal there, z: the depth): the horizon
// that nearer parts raise over the surface, cos^2 of it averaged over six directions, looked for at two distances.
fn openTo(p: vec2f, id: i32, z: f32, n: vec2f) -> f32 {
  let tilt = n / sqrt(max(1.0 - dot(n, n), 0.1));
  var sum = 0.0;
  for (var k = 0; k < 6; k++) {
    let a = (f32(k) + 0.5) * 1.0471976;
    let d = vec2f(cos(a), sin(a));
    var up = 0.0;
    for (var m = 0; m < 2; m++) {
      let r = select(0.035, 0.09, m == 1);
      let o = figure(p + d * r, id);
      if (o.reg == 0) { continue; }
      // (a round limb does not shade itself; the layers stand further apart than the limbs they order)
      let dz = max((o.z - z) * 0.6 + min(dot(tilt, d), 0.0) * r * 0.3 - 0.003, 0.0);
      up = max(up, dz * dz / (dz * dz + r * r));
    }
    sum += 1.0 - up;
  }
  return sum / 6.0;
}

struct Out { @location(0) a: vec4f, @location(1) b: vec4f }
@fragment fn fs_main(in: FsOut) -> Out {
  let dim = vec2f(${CROWD.W}.0, ${CROWD.H}.0);
  let cell = vec2f(${CROWD.COLS}.0, ${CROWD.ROWS}.0);
  let px = in.uv * dim;
  let c = floor(in.uv * cell);
  let id = i32(c.y) * ${CROWD.COLS} + i32(c.x);
  let sizePx = dim / cell;
  var top = 0.0; var skin = 0.0; var legs = 0.0; var acc = 0.0; var cov = 0.0; var sh = 0.0; var n = vec2f(0.0); var z = 0.0;
  for (var j = 0; j < 4; j++) { for (var i = 0; i < 4; i++) {
    let q = (floor(px) + (vec2f(f32(i), f32(j)) + 0.5) / 4.0 - c * sizePx) / sizePx;      // 0..1 in the cell
    let p = vec2f(q.x - 0.5, (1.0 - q.y) * 2.0);
    // a clear margin round every cell so neighbours never bleed
    if (q.x < 0.03 || q.x > 0.97 || q.y < 0.015 || q.y > 0.985) { continue; }
    let h = figure(p, id);
    if (h.reg == 0) { continue; }
    cov += 1.0; sh += h.sh; n += h.n; z += h.z;
    if (h.reg == TOP) { top += 1.0; } else if (h.reg == SKIN) { skin += 1.0; } else if (h.reg == LEGS) { legs += 1.0; } else if (h.reg == ACC) { acc += 1.0; }
  } }
  if (cov > 0.0) {
    let q = (floor(px) + 0.5 - c * sizePx) / sizePx;
    sh *= openTo(vec2f(q.x - 0.5, (1.0 - q.y) * 2.0), id, z / cov, n / cov);
  }
  var o: Out;
  o.a = vec4f(top, skin, legs, cov) / 16.0;
  o.b = vec4f((n * 0.5 + 0.5 * cov) / 16.0, sh * 0.8 / 16.0, acc / 16.0);
  return o;
}`;

let cached = null;
// Bakes the atlas once (it outlives circuit switches, so it is kept out of the world's allocation scope).
async function crowdAtlas() {
  if (cached) return cached;
  const [pFig, pDown] = await Promise.all([
    fullscreenPipeline('crowd-figures', FIGURE_FS, [{ format: 'rgba8unorm' }, { format: 'rgba8unorm' }]),
    fullscreenPipeline('crowd-mip', WGSL_DOWN_COLOR, [{ format: 'rgba8unorm' }]),
  ]);
  const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT;
  const [a, b] = unscoped(() => ['crowdA', 'crowdB'].map((label) => texture(label, 'rgba8unorm', CROWD.W, CROWD.H, { mips: CROWD.MIPS, usage })));
  const enc = gpu.device.createCommandEncoder();
  drawFullscreen(enc, pFig, [a.createView({ baseMipLevel: 0, mipLevelCount: 1 }), b.createView({ baseMipLevel: 0, mipLevelCount: 1 })], [], 'crowd-figures', [0, 0, 0, 0]);
  for (const t of [a, b]) downsampleMips(enc, t, pDown, 0, 'crowd-mip');
  gpu.device.queue.submit([enc.finish()]);
  return cached = { a, b };
}

export { CROWD, crowdAtlas };
