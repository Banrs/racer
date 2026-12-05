// Foliage spray atlas, baked on the GPU at load: every layer is a branchlet built from real needle, twig and leaf
// geometry (thousands of thin quads and leaf polygons), rendered top-down with 4x MSAA into
//   albedo  rgba8unorm-srgb  rgb albedo, a coverage
//   normal  rgba8unorm       xy tangent-space normal (x across the card, y along it), z thickness, w self-occlusion
// Transparent texels carry the colour of the nearest geometry (a fattened under-pass), so filtering never pulls in
// black; mips are alpha-weighted. Card space: x across 0..256, y along 0 (base) .. 512 (tip); sampled uv.y = 1 at
// the base.
import { gpu, shader, renderPipeline, fullscreenPipeline, vertexBuffer, indexBuffer, uniformBuffer } from '../../gpu/device.js';
import { mulberry32, saturate } from '../../core/math.js';

const FOLIAGE = { SPRUCE: 0, FIR: 1, LARCH: 2, PINE: 3, OAK: 4, POPLAR: 5, HEDGE: 6, FERN: 7, BUSH: 8, DEAD: 9 };
const FOLIAGE_LAYERS = 10;
// per layer: translucency of the material (thin broad leaves pass more light than needles)
const FOLIAGE_TRANS = [0.45, 0.4, 0.65, 0.45, 0.75, 0.8, 0.7, 0.85, 0.75, 0.15];
const W = 256, H = 512;          // card space the branchlets are built in
const BAKE = 2;                   // texels per card unit: needles are a couple of units wide and keep their outline

// Leaf colours are sRGB, set so their linear values follow measured leaf reflectance (LOPEX93 leaf database,
// PROSPECT model, Jacquemoud & Baret 1990): the green peak of a fresh broad leaf or larch needle is about 0.10-0.13
// over the sRGB green band, chlorophyll holds blue to about a third of that and red to about half; spruce and fir
// needles are darker (green about 0.06). Brighter or more saturated foliage reads lime under a white lamp.
const lin = (c) => Math.pow(c / 255, 2.2);
// Primitive list: per vertex base xyz, offset xy (fattened in the under-pass), normal xy, thickness, rgb (linear)
class Prims {
  constructor() { this.v = []; this.i = []; this.n = 0; }
  _vtx(bx, by, z, ox, oy, nx, ny, th, c) { this.v.push(bx, by, z, ox, oy, nx, ny, th, lin(c[0]), lin(c[1]), lin(c[2])); return this.n++; }
  // a tapered strip a->b (needle, twig): rounded across its width
  seg(ax, ay, bx, by, w0, w1, c0, c1, z0, z1, th = 0.5, round = 0.8) {
    let px = -(by - ay), py = bx - ax; const l = Math.hypot(px, py) || 1; px /= l; py /= l;
    const a = this._vtx(ax, ay, z0, -px * w0 / 2, -py * w0 / 2, -px * round, -py * round, th, c0);
    this._vtx(ax, ay, z0, px * w0 / 2, py * w0 / 2, px * round, py * round, th, c0);
    this._vtx(bx, by, z1, -px * w1 / 2, -py * w1 / 2, -px * round, -py * round, th, c1);
    this._vtx(bx, by, z1, px * w1 / 2, py * w1 / 2, px * round, py * round, th, c1);
    this.i.push(a, a + 1, a + 3, a, a + 3, a + 2);
  }
  // a leaf: fan from the petiole; outline(t) gives the half-width at t in 0..1 along the blade
  leaf(x, y, ang, len, wid, c0, c1, z, th, outline, fold = 0.35, tilt = [0, 0]) {
    const dx = Math.cos(ang), dy = Math.sin(ang), sx = -dy, sy = dx, N = 10;
    const cx = x + dx * len * 0.5, cy = y + dy * len * 0.5;
    const centre = this._vtx(cx, cy, z + 0.02, 0, 0, tilt[0], tilt[1], th, c1);
    const ring = [];
    for (let k = 0; k <= N; k++) ring.push([k / N, -1]);
    for (let k = N - 1; k >= 1; k--) ring.push([k / N, 1]);
    const first = this.n;
    for (const [t, side] of ring) {
      const hw = outline(t) * wid * 0.5 * side;
      const px = x + dx * len * t + sx * hw, py = y + dy * len * t + sy * hw;
      const ft = fold * side;
      this._vtx(cx, cy, z, px - cx, py - cy, tilt[0] + sx * ft, tilt[1] + sy * ft, th, c0);
    }
    const m = ring.length;
    for (let k = 0; k < m; k++) this.i.push(centre, first + k, first + ((k + 1) % m));
  }
}
const mix3 = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

// Needles along a twig a->b. o: { step, per, len, wid, ang, dark, mid, light, fresh, z }
function needles(P, rnd, ax, ay, bx, by, o) {
  const L = Math.hypot(bx - ax, by - ay), dx = (bx - ax) / L, dy = (by - ay) / L;
  const twigC = o.twig || [70, 50, 34];
  P.seg(ax, ay, bx, by, o.tw0 || 3, o.tw1 || 1.4, twigC, twigC, o.z, o.z + 0.02, 0.2, 0.6);
  for (let d = o.step * 0.4; d < L + o.step * 0.5; d += o.step * (0.8 + 0.4 * rnd())) {
    const f = Math.min(d, L) / L, px = ax + dx * Math.min(d, L), py = ay + dy * Math.min(d, L);
    const fresh = o.fresh && f > 1 - o.fresh;
    for (let k = 0; k < o.per; k++) {
      const side = (k & 1) ? 1 : -1;
      const a = Math.atan2(dy, dx) + side * o.ang * (0.75 + 0.5 * rnd()) * (d > L ? 0.35 : 1) + (rnd() - 0.5) * 0.3;
      const nl = o.len * (0.75 + 0.5 * rnd()) * (0.7 + 0.3 * Math.min(1, (1 - f) * 4 + 0.3));
      const t = rnd();
      let c = mix3(o.dark, o.mid, saturate(f * 1.2 + t * 0.4 - 0.2));
      if (t > 0.6) c = mix3(c, o.light, (t - 0.6) * 2);
      if (fresh) c = mix3(c, o.fresh_c, 0.55 + 0.4 * rnd());
      if (o.shade) c = [c[0] * o.shade, c[1] * o.shade, c[2] * o.shade];
      const z = o.z + 0.05 + rnd() * 0.25 + (fresh ? 0.1 : 0);
      P.seg(px, py, px + Math.cos(a) * nl, py + Math.sin(a) * nl, o.wid, o.wid * 0.55, mix3(c, o.dark, 0.35), c, z - 0.04, z, o.th || 0.4);
    }
    // needles standing up toward the viewer read as short stubs
    if (o.up && rnd() < o.up) {
      const a = rnd() * 6.283, nl = o.len * 0.3;
      const c = fresh ? o.fresh_c : mix3(o.mid, o.light, rnd());
      P.seg(px, py, px + Math.cos(a) * nl, py + Math.sin(a) * nl, o.wid * 1.1, o.wid * 0.8, c, c, o.z + 0.35, o.z + 0.4, o.th || 0.4);
    }
  }
}

// Pinnate branchlet: main axis with alternating side twigs (spruce, fir), each carrying needles.
function conifer(P, rnd, o) {
  const tip = H * 0.98;
  const wave = (y) => 128 + Math.sin(y * 0.012 + o.wave) * 6;
  const twigs = [];
  for (let y = o.first; y < tip - 20; y += o.gap * (0.8 + 0.4 * rnd())) {
    const f = y / tip;
    for (const side of [-1, 1]) {
      if (rnd() < 0.08) continue;
      const len = (o.side * Math.pow(1 - f, o.taper) + 24) * (0.6 + 0.7 * rnd());
      const a = Math.PI / 2 - side * (o.sideAng + (rnd() - 0.5) * 0.5);
      twigs.push([wave(y), y + side * 3, a, len, f]);
    }
  }
  const base = { ...o.n, z: 0.3 };
  for (const [x, y, a, len, f] of twigs) {
    const bx = x + Math.cos(a) * len, by = y + Math.sin(a) * len;
    const shade = 0.72 + 0.5 * rnd();
    needles(P, rnd, x, y, bx, by, { ...base, tw0: 2.4, tw1: 1.1, z: 0.3 + 0.1 * f, shade });
    // tertiary twigs on the longer side twigs
    if (len > 60) {
      const m = Math.floor(len / o.gap3);
      for (let j = 1; j <= m; j++) {
        const g = j / (m + 1), sx = x + (bx - x) * g, sy = y + (by - y) * g, sd = (j & 1) ? 1 : -1;
        const l2 = len * (1 - g) * 0.45 + 12, a2 = a + sd * (0.7 + 0.2 * rnd());
        needles(P, rnd, sx, sy, sx + Math.cos(a2) * l2, sy + Math.sin(a2) * l2, { ...base, tw0: 1.4, tw1: 0.9, z: 0.35, shade: shade * (0.85 + 0.3 * rnd()) });
      }
    }
  }
  needles(P, rnd, 128, 0, wave(tip), tip, { ...base, tw0: 5, tw1: 2, z: 0.25 });
}

function larch(P, rnd) {
  const o = { dark: [41, 64, 37], mid: [59, 85, 50], light: [71, 99, 59] };
  const rosette = (x, y, r, z) => {
    const n = 14 + Math.floor(rnd() * 12);
    for (let k = 0; k < n; k++) {
      const a = rnd() * 6.283, l = r * (0.5 + 0.6 * rnd()), c = mix3(o.mid, o.light, rnd());
      P.seg(x, y, x + Math.cos(a) * l, y + Math.sin(a) * l, 1.6, 0.9, mix3(c, o.dark, 0.4), c, z, z + 0.15, 0.3);
    }
  };
  const twig = (x, y, a, len, depth) => {
    const ex = x + Math.cos(a) * len, ey = y + Math.sin(a) * len;
    P.seg(x, y, ex, ey, depth === 0 ? 4 : 2, depth === 0 ? 2 : 1, [92, 70, 52], [104, 82, 60], 0.2, 0.22, 0.2, 0.6);
    const n = Math.max(2, Math.floor(len / 13));
    for (let i = 1; i <= n; i++) {
      const f = i / n;
      rosette(x + (ex - x) * f + (rnd() - 0.5) * 4, y + (ey - y) * f + (rnd() - 0.5) * 4, 10 + 5 * rnd(), 0.4 + 0.4 * rnd());
    }
    if (depth < 2) {
      const m = Math.floor(len / (depth === 0 ? 30 : 34));
      for (let j = 1; j <= m; j++) {
        const f = j / (m + 1), sd = (j & 1) ? 1 : -1;
        const l2 = (depth === 0 ? W * 0.4 * Math.pow(1 - f, 0.7) + 16 : len * (1 - f) * 0.5 + 10) * (0.75 + 0.5 * rnd());
        twig(x + (ex - x) * f, y + (ey - y) * f, a + sd * (0.75 + 0.4 * (rnd() - 0.5)), l2, depth + 1);
      }
    }
  };
  twig(128, 0, Math.PI / 2, H * 0.95, 0);
}

// maritime pine: forked twigs whose outer half carries long paired needles in a brush
function pineTuft(P, rnd) {
  const c = { dark: [32, 48, 30], mid: [52, 74, 47], light: [75, 97, 62] };
  const brush = (x, y, a, len) => {
    const ex = x + Math.cos(a) * len, ey = y + Math.sin(a) * len;
    P.seg(x, y, ex, ey, 4, 2.5, [112, 76, 48], [120, 86, 54], 0.2, 0.25, 0.2, 0.6);
    for (let d = len * 0.25; d <= len; d += 2.2) {
      const f = d / len, px = x + Math.cos(a) * d, py = y + Math.sin(a) * d;
      for (let k = 0; k < 2; k++) {
        const side = k ? 1 : -1, na = a + side * (0.25 + 0.55 * rnd() * (1 - f * 0.5)) + (rnd() - 0.5) * 0.2;
        const nl = (90 + 70 * rnd()) * (0.55 + 0.45 * Math.sin(Math.PI * Math.min(1, f * 1.1)));
        const t = rnd(), col = t < 0.08 ? [120, 96, 60] : mix3(c.mid, c.light, t);
        const z = 0.35 + 0.5 * rnd();
        // gently curved needle in two pieces
        const mx = px + Math.cos(na) * nl * 0.55, my = py + Math.sin(na) * nl * 0.55, na2 = na + side * 0.12;
        P.seg(px, py, mx, my, 2.2, 1.8, mix3(col, c.dark, 0.5), col, z - 0.1, z, 0.4);
        P.seg(mx, my, mx + Math.cos(na2) * nl * 0.45, my + Math.sin(na2) * nl * 0.45, 1.8, 0.8, col, mix3(col, c.light, 0.3), z, z + 0.05, 0.4);
      }
    }
    if (rnd() < 0.5) P.seg(ex, ey, ex + Math.cos(a) * 14, ey + Math.sin(a) * 14, 7, 3, [150, 110, 70], [170, 130, 80], 0.95, 0.95, 0.2);
  };
  brush(128, 0, Math.PI / 2 + (rnd() - 0.5) * 0.1, 250);
  brush(128, 120, Math.PI / 2 - 0.42, 210);
  brush(128, 140, Math.PI / 2 + 0.45, 200);
  brush(120, 250, Math.PI / 2 + 0.2, 160);
}

const OUT = {
  oak: (t) => { const lobes = 0.72 + 0.28 * Math.abs(Math.sin(t * Math.PI * 4.5)); return Math.pow(Math.sin(Math.PI * Math.min(1, t * 1.05)), 0.7) * (0.35 + 0.65 * Math.min(1, t * 1.6)) * lobes; },
  poplar: (t) => (t < 0.45 ? t / 0.45 : Math.pow(1 - (t - 0.45) / 0.55, 0.9)) * 1.0,
  oval: (t) => Math.pow(Math.sin(Math.PI * t), 0.75),
  pinnule: (t) => Math.pow(Math.sin(Math.PI * t), 0.6),
};
// Broadleaf spray: a zig-zag twig carrying leaves on short petioles, crowded toward the tip.
function leafSpray(P, rnd, o) {
  const twig = (x, y, a, len, depth) => {
    const n = Math.max(2, Math.round(len / o.node));
    let px = x, py = y, aa = a;
    for (let i = 1; i <= n; i++) {
      aa += (i & 1 ? 1 : -1) * 0.12 + (rnd() - 0.5) * 0.1;
      const nx = px + Math.cos(aa) * len / n, ny = py + Math.sin(aa) * len / n;
      P.seg(px, py, nx, ny, Math.max(1.2, 3.6 - depth * 1.1), Math.max(1, 3.2 - depth * 1.1), o.twig, o.twig, 0.2, 0.2, 0.2, 0.6);
      const f = i / n, side = (i & 1) ? 1 : -1;
      const leaves = f > 0.6 ? 2 : 1;
      for (let k = 0; k < leaves; k++) {
        const la = aa + side * (o.spread + 0.35 * rnd()) * (k ? -1 : 1);
        const ll = o.len * (0.7 + 0.45 * rnd()) * (0.75 + 0.25 * f);
        const pet = o.petiole * ll;
        const lx = nx + Math.cos(la) * pet, ly = ny + Math.sin(la) * pet;
        if (pet > 2) P.seg(nx, ny, lx, ly, 1.4, 1, o.twig, o.twig, 0.3, 0.3, 0.3);
        const t = rnd(), c0 = mix3(o.dark, o.light, t * 0.7), c1 = mix3(o.dark, o.light, Math.min(1, t * 0.7 + 0.3));
        const tilt = [(rnd() - 0.5) * 0.5, (rnd() - 0.5) * 0.5];
        P.leaf(lx, ly, la + (rnd() - 0.5) * 0.4, ll, ll * o.aspect, c0, c1, 0.35 + 0.6 * rnd(), o.th, o.outline, o.fold, tilt);
      }
      if (depth < 2 && i < n && rnd() < o.branch) twig(nx, ny, aa + side * (0.6 + 0.3 * rnd()), len * (1 - f) * 0.7 + 30, depth + 1);
      px = nx; py = ny;
    }
  };
  twig(128, 0, Math.PI / 2, H * 0.92, 0);
  if (o.extra) { twig(128, 20, Math.PI / 2 - 0.45, H * 0.6, 1); twig(128, 30, Math.PI / 2 + 0.45, H * 0.6, 1); }
}

function fern(P, rnd) {
  const dark = [39, 71, 34], light = [69, 99, 56];
  let x = 128, y = 0, a = Math.PI / 2 + 0.05;
  const N = 34;
  for (let i = 0; i < N; i++) {
    const f = i / N, seg = (H * 0.96) / N;
    const nx = x + Math.cos(a) * seg, ny = y + Math.sin(a) * seg;
    P.seg(x, y, nx, ny, 4.5 * (1 - f) + 1.2, 4.5 * (1 - f - 1 / N) + 1.2, [62, 85, 48], [62, 85, 48], 0.3, 0.3, 0.3, 0.6);
    if (f > 0.08) {
      const plen = 118 * Math.pow(Math.sin(Math.PI * Math.min(1, (f - 0.05) * 1.02)), 0.8) * (1 - f * 0.35);
      for (const side of [-1, 1]) {
        const pa = a - side * (1.15 - f * 0.25) + (rnd() - 0.5) * 0.08;
        const pn = Math.max(3, Math.floor(plen / 8));
        // pinna: rachilla with alternating pinnules
        P.seg(x, y, x + Math.cos(pa) * plen, y + Math.sin(pa) * plen, 1.6, 0.8, [65, 90, 50], [65, 90, 50], 0.4, 0.4, 0.4);
        for (let j = 0; j < pn; j++) {
          const g = (j + 0.5) / pn, qx = x + Math.cos(pa) * plen * g, qy = y + Math.sin(pa) * plen * g;
          const pl = 14 * (1 - g * 0.65) * (0.8 + 0.4 * rnd()) * (0.6 + 0.4 * Math.sin(Math.PI * Math.min(1, f * 1.3)));
          const t = rnd(), c0 = mix3(dark, light, t * 0.6 + f * 0.25), c1 = mix3(c0, light, 0.4);
          for (const s2 of [-1, 1]) P.leaf(qx, qy, pa + s2 * 1.2 + side * 0.3, pl, pl * 0.55, c0, c1, 0.45 + 0.4 * rnd(), 0.8, OUT.pinnule, 0.25);
        }
      }
    }
    x = nx; y = ny; a -= 0.004;
  }
}

function deadTwigs(P, rnd) {
  const twig = (x, y, a, len, w, depth) => {
    const ex = x + Math.cos(a) * len, ey = y + Math.sin(a) * len;
    const g = 96 + rnd() * 30;
    P.seg(x, y, ex, ey, w, w * 0.6, [g, g * 0.85, g * 0.72], [g * 1.1, g, g * 0.85], 0.3 + depth * 0.1, 0.32 + depth * 0.1, 0.1, 0.7);
    if (rnd() < 0.35) {
      // beard lichen
      for (let k = 0; k < 6; k++) {
        const t = rnd(), lx = x + (ex - x) * t, ly = y + (ey - y) * t, la = rnd() * 6.28, ll = 6 + 10 * rnd();
        P.seg(lx, ly, lx + Math.cos(la) * ll, ly + Math.sin(la) * ll, 1.6, 0.8, [130, 140, 108], [160, 170, 136], 0.8, 0.85, 0.5);
      }
    }
    for (let k = 0; k < len / 9; k++) if (rnd() < 0.25) {
      const t = rnd(), px = x + (ex - x) * t, py = y + (ey - y) * t, na = a + (rnd() < 0.5 ? 1 : -1) * (0.6 + 0.4 * rnd());
      P.seg(px, py, px + Math.cos(na) * 10, py + Math.sin(na) * 10, 1.6, 0.8, [104, 74, 46], [120, 88, 54], 0.7, 0.7, 0.3);
    }
    if (depth < 3) {
      const m = 1 + Math.floor(rnd() * 3);
      for (let j = 0; j < m; j++) {
        const f = 0.3 + 0.6 * rnd(), sd = rnd() < 0.5 ? 1 : -1;
        twig(x + (ex - x) * f, y + (ey - y) * f, a + sd * (0.5 + 0.5 * rnd()), len * (0.35 + 0.3 * rnd()), w * 0.65, depth + 1);
      }
    }
  };
  twig(128, 0, Math.PI / 2, H * 0.9, 5, 0);
}

function build(layer) {
  const P = new Prims(), rnd = mulberry32(4242 + layer * 131);
  const spruceN = { step: 2.4, per: 3, len: 11, wid: 2.4, ang: 1.0, up: 0.85, dark: [12, 26, 16], mid: [24, 46, 28], light: [46, 72, 42], fresh: 0.16, fresh_c: [71, 99, 59], twig: [74, 52, 36], th: 0.35 };
  switch (layer) {
    case FOLIAGE.SPRUCE: conifer(P, rnd, { first: 20, gap: 27, side: 104, taper: 0.5, sideAng: 0.95, gap3: 18, wave: 0.7, n: spruceN }); break;
    case FOLIAGE.FIR: conifer(P, rnd, { first: 22, gap: 31, side: 96, taper: 0.5, sideAng: 1.1, gap3: 34, wave: 2.1,
      n: { step: 2.4, per: 2, len: 16, wid: 3.0, ang: 1.35, up: 0.1, dark: [11, 28, 18], mid: [20, 46, 28], light: [38, 70, 44], fresh: 0.14, fresh_c: [65, 95, 58], twig: [80, 64, 44], th: 0.35 } }); break;
    case FOLIAGE.LARCH: larch(P, rnd); break;
    case FOLIAGE.PINE: pineTuft(P, rnd); break;
    case FOLIAGE.OAK: leafSpray(P, rnd, { node: 34, len: 66, aspect: 0.55, petiole: 0.08, spread: 0.9, dark: [31, 54, 28], light: [65, 92, 52], twig: [74, 60, 44], th: 0.6, outline: OUT.oak, fold: 0.3, branch: 0.55, extra: true }); break;
    case FOLIAGE.POPLAR: leafSpray(P, rnd, { node: 24, len: 50, aspect: 0.95, petiole: 0.55, spread: 1.0, dark: [39, 65, 35], light: [70, 99, 58], twig: [96, 90, 70], th: 0.7, outline: OUT.poplar, fold: 0.2, branch: 0.35 }); break;
    case FOLIAGE.HEDGE: leafSpray(P, rnd, { node: 16, len: 30, aspect: 0.6, petiole: 0.15, spread: 1.0, dark: [34, 59, 30], light: [67, 93, 53], twig: [70, 56, 42], th: 0.65, outline: OUT.oval, fold: 0.35, branch: 0.8, extra: true }); break;
    case FOLIAGE.FERN: fern(P, rnd); break;
    case FOLIAGE.BUSH: leafSpray(P, rnd, { node: 22, len: 40, aspect: 0.62, petiole: 0.1, spread: 0.95, dark: [37, 62, 33], light: [68, 95, 55], twig: [80, 58, 40], th: 0.65, outline: OUT.oval, fold: 0.3, branch: 0.7, extra: true }); break;
    default: deadTwigs(P, rnd);
  }
  return P;
}

const BAKE_WGSL = /* wgsl */`
struct BU { fat: vec4f }
@group(0) @binding(0) var<uniform> bu: BU;
struct VI { @location(0) b: vec3f, @location(1) o: vec2f, @location(2) n: vec2f, @location(3) th: f32, @location(4) col: vec3f }
struct VO { @builtin(position) pos: vec4f, @location(0) n: vec2f, @location(1) th: f32, @location(2) col: vec3f, @location(3) z: f32 }
@vertex fn vs(v: VI) -> VO {
  var o: VO;
  let fat = bu.fat.x;
  let k = mix(1.0, 3.5, fat);
  let p = v.b.xy + v.o * k + normalize(v.o + vec2f(1e-5, 0.0)) * (3.0 * fat);
  let z = mix(v.b.z * 0.9 + 0.1, v.b.z * 0.05, fat);
  o.pos = vec4f(p.x / ${W / 2}.0 - 1.0, p.y / ${H / 2}.0 - 1.0, z, 1.0);
  o.n = v.n; o.th = v.th; o.col = v.col; o.z = v.b.z;
  return o;
}
struct FO { @location(0) a: vec4f, @location(1) n: vec4f }
@fragment fn fs(i: VO) -> FO {
  var o: FO;
  var n = i.n;
  let l = length(n); if (l > 0.95) { n = n * (0.95 / l); }
  o.a = vec4f(i.col, 1.0 - bu.fat.x);
  o.n = vec4f(n * 0.5 + 0.5, i.th, 0.5 + 0.5 * clamp(i.z, 0.0, 1.0));
  return o;
}`;

// Alpha-weighted 2x2 downsample of an albedo + normal pair (also used for the impostor atlases).
const DOWNSAMPLE_WGSL = /* wgsl */`
@group(0) @binding(0) var srcA: texture_2d<f32>;
@group(0) @binding(1) var srcN: texture_2d<f32>;
struct FO2 { @location(0) a: vec4f, @location(1) n: vec4f }
@fragment fn fs_main(in: FsOut) -> FO2 {
  let p = vec2i(in.pos.xy) * 2;
  let lim = vec2i(textureDimensions(srcA)) - 1;
  var ca = vec3f(0.0); var cn = vec4f(0.0); var w = 0.0; var al = 0.0;
  for (var k = 0; k < 4; k++) {
    let q = min(p + vec2i(k & 1, k >> 1), lim);
    let a = textureLoad(srcA, q, 0); let n = textureLoad(srcN, q, 0);
    let wk = a.a + 0.015;
    ca += a.rgb * wk; cn += n * wk; w += wk; al += a.a;
  }
  var o: FO2;
  o.a = vec4f(ca / w, al * 0.25);
  o.n = cn / w;
  return o;
}`;

function downsamplePipeline() {
  return fullscreenPipeline('foliage-down', DOWNSAMPLE_WGSL, [{ format: 'rgba8unorm-srgb' }, { format: 'rgba8unorm' }]);
}
// Fills mips 1.. of every layer of an albedo/normal array pair (pipe: from downsamplePipeline()).
function buildMips(enc, pipe, texA, texN, layers, mips) {
  const d = gpu.device;
  const v = (t, layer, m) => t.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: m, mipLevelCount: 1 });
  for (let L = 0; L < layers; L++) for (let m = 1; m < mips; m++) {
    const g = d.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: v(texA, L, m - 1) }, { binding: 1, resource: v(texN, L, m - 1) }] });
    const pass = enc.beginRenderPass({ colorAttachments: [v(texA, L, m), v(texN, L, m)].map((view) => ({ view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] })) });
    pass.setPipeline(pipe); pass.setBindGroup(0, g); pass.draw(3); pass.end();
  }
}

function createAlbedoNormalPair(label, w, h, layers, mips) {
  const d = gpu.device, usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC;
  return {
    albedo: d.createTexture({ label: `${label}-albedo`, format: 'rgba8unorm-srgb', size: [w, h, layers], mipLevelCount: mips, usage }),
    normal: d.createTexture({ label: `${label}-normal`, format: 'rgba8unorm', size: [w, h, layers], mipLevelCount: mips, usage }),
  };
}
function createMsaaTargets(w, h) {
  const d = gpu.device, usage = GPUTextureUsage.RENDER_ATTACHMENT;
  return {
    msA: d.createTexture({ format: 'rgba8unorm-srgb', size: [w, h], sampleCount: 4, usage }),
    msN: d.createTexture({ format: 'rgba8unorm', size: [w, h], sampleCount: 4, usage }),
    msD: d.createTexture({ format: 'depth32float', size: [w, h], sampleCount: 4, usage }),
  };
}
function msaaResolvePass(enc, msaa, dstA, dstN, layer, clearA, clearN) {
  const view = (t) => t.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: 0, mipLevelCount: 1 });
  return enc.beginRenderPass({
    colorAttachments: [
      { view: msaa.msA.createView(), resolveTarget: view(dstA), loadOp: 'clear', storeOp: 'discard', clearValue: clearA },
      { view: msaa.msN.createView(), resolveTarget: view(dstN), loadOp: 'clear', storeOp: 'discard', clearValue: clearN },
    ],
    depthStencilAttachment: { view: msaa.msD.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'discard' },
  });
}

let cachedFoliage = null;
async function createFoliageTextures() {
  if (cachedFoliage) return cachedFoliage;
  const d = gpu.device, prevScope = gpu.scope;
  gpu.scope = null; // circuit-independent shared atlas: survives circuit switches
  try {
    const TW = W * BAKE, TH = H * BAKE;
    const mips = Math.floor(Math.log2(Math.max(TW, TH))) + 1;
    const { albedo, normal } = createAlbedoNormalPair('foliage', TW, TH, FOLIAGE_LAYERS, mips);
    const msaa = createMsaaTargets(TW, TH);
    const module = shader('foliage-bake', BAKE_WGSL);
    const pipe = await renderPipeline({
      label: 'foliage-bake', layout: 'auto',
      vertex: { module, entryPoint: 'vs', buffers: [{ arrayStride: 44, attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x2' }, { shaderLocation: 2, offset: 20, format: 'float32x2' },
        { shaderLocation: 3, offset: 28, format: 'float32' }, { shaderLocation: 4, offset: 32, format: 'float32x3' }] }] },
      fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm-srgb' }, { format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater-equal' },
      multisample: { count: 4 },
    });
    const ubo = [0, 1].map((f) => { const b = uniformBuffer('foliage-fat', 16); d.queue.writeBuffer(b, 0, new Float32Array([f, 0, 0, 0])); return b; });
    const groups = ubo.map((b) => d.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: b } }] }));
    const enc = d.createCommandEncoder();
    const temp = [msaa.msA, msaa.msN, msaa.msD, ...ubo];
    for (let L = 0; L < FOLIAGE_LAYERS; L++) {
      const P = build(L);
      const vb = vertexBuffer('foliage-vb', new Float32Array(P.v));
      const ib = indexBuffer('foliage-ib', new Uint32Array(P.i));
      temp.push(vb, ib);
      // the clear colour: the layer's mean colour, so even texels far from any geometry filter to something sensible
      let r = 0, g = 0, b = 0;
      for (let k = 0; k < P.v.length; k += 11) { r += P.v[k + 8]; g += P.v[k + 9]; b += P.v[k + 10]; }
      const n = P.v.length / 11;
      const pass = msaaResolvePass(enc, msaa, albedo, normal, L, [r / n, g / n, b / n, 0], [0.5, 0.5, 0.4, 0.5]);
      pass.setPipeline(pipe); pass.setVertexBuffer(0, vb); pass.setIndexBuffer(ib, 'uint32');
      pass.setBindGroup(0, groups[1]); pass.drawIndexed(P.i.length);
      pass.setBindGroup(0, groups[0]); pass.drawIndexed(P.i.length);
      pass.end();
    }
    buildMips(enc, await downsamplePipeline(), albedo, normal, FOLIAGE_LAYERS, mips);
    d.queue.submit([enc.finish()]);
    for (const t of temp) t.destroy();
    cachedFoliage = { albedo, normal, mips };
    return cachedFoliage;
  } finally { gpu.scope = prevScope; }
}

export { FOLIAGE, FOLIAGE_TRANS, downsamplePipeline, buildMips, createAlbedoNormalPair, createMsaaTargets, msaaResolvePass, createFoliageTextures };
