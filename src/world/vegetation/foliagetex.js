// Foliage spray atlas, baked on the GPU at load: every layer is a branchlet or leafy shoot built from real needle, twig
// and leaf geometry (thousands of thin quads and leaf blades with their veins, each blade carrying its own 3D
// orientation in the normal map), rendered top-down with 4x MSAA into
//   albedo  rgba8unorm-srgb  rgb albedo, a coverage
//   normal  rgba8unorm       xy tangent-space normal (x across the card, y along it), z thickness, w self-occlusion
// Transparent texels carry the colour of the nearest geometry (a fattened under-pass), so filtering never pulls in
// black; mips are alpha-weighted. Card space: x across 0..256, y along 0 (base) .. 512 (tip); sampled uv.y = 1 at
// the base.
import { breathe } from '../../core/pieces.js';
import { gpu, unscoped, shader, renderPipeline, fullscreenPipeline, drawFullscreen, texture, buffer, vertexBuffer, indexBuffer, bindGroup } from '../../gpu/device.js';
import { mulberry32, saturate } from '../../core/math.js';

const FOLIAGE = { SPRUCE: 0, FIR: 1, LARCH: 2, PINE: 3, OAK: 4, POPLAR: 5, HEDGE: 6, FERN: 7, BUSH: 8, DEAD: 9, BEECH: 10, CHESTNUT: 11 };
const FOLIAGE_LAYERS = 12;
// per layer: translucency of the material (thin broad leaves pass more light than needles; the leathery chestnut and
// the waxy oak less than the thin beech and poplar leaf)
const FOLIAGE_TRANS = [0.16, 0.14, 0.35, 0.18, 0.6, 0.7, 0.55, 0.7, 0.58, 0.1, 0.72, 0.52];
// per layer: specular roughness of the leaves (shaders.js; trees.js gives it to the impostors)
const LEAF_ROUGH = [0.72, 0.72, 0.72, 0.72, 0.6, 0.6, 0.6, 0.6, 0.6, 0.62, 0.6, 0.52];
// The length in metres a card of each layer stands for at scale 1: the cluster drawn on it then keeps its leaves and
// needles at their measured sizes (below, per species), and treegen.js sizes its cards from this.
const CARD_M = [1.0, 0.95, 0.95, 0.8, 1.0, 0.75, 0.6, 0.85, 0.75, 0.9, 1.0, 1.25];
const W = 256, H = 512;          // card space the branchlets are built in
const BAKE = 2;                   // texels per card unit: needles are a couple of units wide and keep their outline

// Leaf colours are sRGB. Their brightness follows measured leaf reflectance (LOPEX93 leaf database, PROSPECT model,
// Jacquemoud & Baret 1990): the green peak of a fresh broad leaf or larch needle is about 0.10-0.13 over the sRGB green
// band; spruce and fir needles are darker (green about 0.06). Their hue is that of scanned leaves (Poly Haven's fir,
// fern, nettle and shrub scans): red is 0.65-0.75 of green, blue 0.2-0.3, both linear. A leaf is olive, never emerald.
const lin = (c) => Math.pow(c / 255, 2.2);
// Primitive list: per vertex base xyz, offset xy (fattened in the under-pass), normal xy, thickness, rgb (linear)
class Prims {
  constructor() { this.v = []; this.i = []; this.n = 0; }
  _vtx(bx, by, z, ox, oy, nx, ny, th, c) { this.v.push(bx, by, z, ox, oy, nx, ny, th, lin(c[0]), lin(c[1]), lin(c[2])); return this.n++; }
  // a tapered strip a->b (needle, twig): rounded across its width; tilt: the xy of its normal where it leaves the card
  // plane (a needle pointing up toward the viewer shows its upper flank, whose normal leans back along it)
  seg(ax, ay, bx, by, w0, w1, c0, c1, z0, z1, th = 0.5, round = 0.8, tilt = null) {
    let px = -(by - ay), py = bx - ax; const l = Math.hypot(px, py) || 1; px /= l; py /= l;
    const tx = tilt ? tilt[0] : 0, ty = tilt ? tilt[1] : 0;
    const a = this._vtx(ax, ay, z0, -px * w0 / 2, -py * w0 / 2, tx - px * round, ty - py * round, th, c0);
    this._vtx(ax, ay, z0, px * w0 / 2, py * w0 / 2, tx + px * round, ty + py * round, th, c0);
    this._vtx(bx, by, z1, -px * w1 / 2, -py * w1 / 2, tx - px * round, ty - py * round, th, c1);
    this._vtx(bx, by, z1, px * w1 / 2, py * w1 / 2, tx + px * round, ty + py * round, th, c1);
    this.i.push(a, a + 1, a + 3, a, a + 3, a + 2);
  }
  // a small leaf or pinnule: fan from the petiole; outline(t) gives the half-width at t in 0..1 along the blade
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
  // A leaf blade as seen from above, built as a strip along its midrib (any outline whose width is single-valued along
  // the blade: lobes, teeth, a cordate base). Its normal carries the blade's own orientation out of the card plane:
  //   tilt: xy of the blade's unit normal (its inclination and roll),
  //   fold: the V of the two halves about the midrib (leaves are keeled, Niklas 1999),
  //   droop: the blade bends down toward its tip, so the normal leans back toward the petiole more and more along it.
  // Lateral veins are drawn over the blade, paler and slightly sunk (their normal bends into them).
  blade(x, y, ang, len, wid, c0, c1, z, th, outline, o) {
    const dx = Math.cos(ang), dy = Math.sin(ang), sx = -dy, sy = dx, N = o.n || 16;
    const tl = o.tilt || [0, 0], fold = o.fold ?? 0.3, droop = o.droop || 0;
    const first = this.n;
    for (let k = 0; k <= N; k++) {
      const t = k / N, hw = outline(t) * wid * 0.5;
      const bx = x + dx * len * t, by = y + dy * len * t;
      const dr = droop * (t - 0.3), zz = z - Math.max(0, droop) * t * t * 0.08;
      let nx = tl[0] - dx * dr, ny = tl[1] - dy * dr;
      const nl = Math.hypot(nx, ny); if (nl > 0.6) { nx *= 0.6 / nl; ny *= 0.6 / nl; }
      const cm = o.vary ? mix3(c0, c1, 0.35 + 0.65 * t) : c1;
      this._vtx(bx, by, zz + 0.004, 0, 0, nx, ny, th, cm);
      this._vtx(bx, by, zz, -sx * hw, -sy * hw, nx - sx * fold, ny - sy * fold, th, c0);
      this._vtx(bx, by, zz, sx * hw, sy * hw, nx + sx * fold, ny + sy * fold, th, c0);
    }
    for (let k = 0; k < N; k++) {
      const a = first + k * 3, b = a + 3;
      this.i.push(a, a + 1, b + 1, a, b + 1, b, a, b, b + 2, a, b + 2, a + 2);
    }
    // midrib and lateral veins
    const vc = o.vein || mix3(c1, [150, 160, 110], 0.25);
    this.seg(x, y, x + dx * len * 0.97, y + dy * len * 0.97, o.rib || 1.8, 0.6, vc, vc, z + 0.006, z + 0.006 - Math.max(0, droop) * 0.08, th, -0.25, [tl[0], tl[1]]);
    const nv = o.veins || 0;
    for (let k = 1; k <= nv; k++) {
      const t = (k - 0.3) / (nv + 0.4);
      for (const side of [-1, 1]) {
        const t1 = Math.min(0.98, t + (o.veinRise ?? 0.12)), hw = outline(t1) * wid * 0.5 * 0.86;
        const ax = x + dx * len * t, ay = y + dy * len * t;
        const bx = x + dx * len * t1 + sx * hw * side, by = y + dy * len * t1 + sy * hw * side;
        this.seg(ax, ay, bx, by, 0.9, 0.5, vc, mix3(vc, c0, 0.5), z + 0.005, z + 0.005, th, -0.3, [tl[0] + sx * side * fold, tl[1] + sy * side * fold]);
      }
    }
  }
}
const mix3 = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

// ---- conifer shoots ----------------------------------------------------------------------------------------------
// Needles all round a shoot (Norway spruce, Picea abies: needles 10-25 mm, four-angled, set spirally all round the
// twig; Farjon, "A Handbook of the World's Conifers", 2010): needle k at azimuth k x 137.5 deg (spiral phyllotaxis)
// around the axis, inclined alpha forward of it. Drawn in the card's top view, each is foreshortened by how far it
// leaves the card plane, so a shoot is a bottle-brush (needles pointing up read as short stubs on top, those pointing
// down are hidden under the twig), not a flat comb of fern pinnae. pectinate: the two-ranked fir shoot (Abies alba:
// needles 15-30 mm, flat, spread in two ranks, the upper ones shorter).
function shoot3(P, rnd, ax, ay, bx, by, o) {
  const L = Math.hypot(bx - ax, by - ay), ux = (bx - ax) / L, uy = (by - ay) / L, vx = -uy, vy = ux;
  const twigC = o.twig || [70, 50, 34];
  P.seg(ax, ay, bx, by, o.tw0 || 3, o.tw1 || 1.4, twigC, twigC, o.z, o.z + 0.02, 0.2, 0.6);
  let phi = rnd() * 6.283;
  for (let d = o.step * 0.4; d < L + o.step * 0.3; d += o.step * (0.85 + 0.3 * rnd())) {
    const f = Math.min(d, L) / L, px = ax + ux * Math.min(d, L), py = ay + uy * Math.min(d, L);
    const fresh = o.fresh && f > 1 - o.fresh;
    const per = o.per || 1;
    for (let k = 0; k < per; k++) {
      phi += o.pect ? Math.PI + (rnd() - 0.5) * 0.5 : 2.39996;
      let up, side;
      if (o.pect) { up = (rnd() - 0.3) * 0.35; side = Math.cos(phi) >= 0 ? 1 : -1; }
      else {
        up = Math.sin(phi); side = Math.cos(phi);
        // on a lateral shoot the needles beneath turn out sideways and up toward the light (Farjon 2010)
        if (up < 0) { up *= 0.45; side = side >= 0 ? Math.max(side, 0.6) : Math.min(side, -0.6); }
      }
      const alpha = o.alpha * (0.85 + 0.3 * rnd()) * (1 - 0.3 * f) * (d > L ? 0.4 : 1);
      // 3D needle direction: (along the shoot, across it in the card plane, out of the card)
      const sa = Math.sin(alpha), ca = Math.cos(alpha);
      const da = ca, ds = sa * side, du = sa * up;
      const n3 = Math.hypot(da, ds, du), pa = da / n3, ps = ds / n3, pu = du / n3;
      const short = o.pect && up > 0.1 ? 0.7 : 1;
      const nl = o.len * (0.78 + 0.44 * rnd()) * (0.72 + 0.28 * Math.min(1, (1 - f) * 4 + 0.3)) * short;
      const ex = px + (ux * pa + vx * ps) * nl, ey = py + (uy * pa + vy * ps) * nl;
      const t = rnd();
      let c = mix3(o.dark, o.mid, saturate(f * 1.1 + t * 0.4 - 0.2 + pu * 0.3));
      if (t > 0.62) c = mix3(c, o.light, (t - 0.62) * 2);
      if (fresh) c = mix3(c, o.fresh_c, 0.55 + 0.4 * rnd());
      if (o.shade) c = [c[0] * o.shade, c[1] * o.shade, c[2] * o.shade];
      // needles above the twig on top, those below under it; the flank of a rising needle faces back along it
      const z = o.z + 0.12 + 0.22 * (pu + 1) + rnd() * 0.06;
      const pl = Math.hypot(ex - px, ey - py) || 1, tilt = [-(ex - px) / pl * pu * 0.8, -(ey - py) / pl * pu * 0.8];
      P.seg(px, py, ex, ey, o.wid, o.wid * 0.55, mix3(c, o.dark, 0.3), c, z - 0.05, z + pu * 0.08, o.th || 0.4, 0.7, tilt);
    }
  }
}

// Branchlet of a spruce or fir: main axis with alternating side shoots (2nd order) and their own side shoots (3rd
// order), each carrying needles (shoot3). The side shoots shorten toward the tip (the branchlet's outline is a
// narrow triangle), and spruce side shoots hang a little (the "comb" form of Picea abies).
function conifer(P, rnd, o) {
  const tip = H * 0.98;
  const wave = (y) => 128 + Math.sin(y * 0.012 + o.wave) * 6;
  const twigs = [];
  for (let y = o.first; y < tip - 20; y += o.gap * (0.8 + 0.4 * rnd())) {
    const f = y / tip;
    for (const side of [-1, 1]) {
      if (rnd() < 0.08) continue;
      const len = (o.side * Math.pow(1 - f, o.taper) + 22) * (0.65 + 0.6 * rnd());
      const a = Math.PI / 2 - side * (o.sideAng + (rnd() - 0.5) * 0.45);
      twigs.push([wave(y), y + side * 3, a, len, f]);
    }
  }
  const base = { ...o.n, z: 0.3 };
  for (const [x, y, a, len, f] of twigs) {
    const bx = x + Math.cos(a) * len, by = y + Math.sin(a) * len;
    const shade = 0.74 + 0.48 * rnd();
    shoot3(P, rnd, x, y, bx, by, { ...base, tw0: 2.2, tw1: 1.0, z: 0.3 + 0.1 * f, shade });
    if (len > 50) {
      const m = Math.floor(len / o.gap3);
      for (let j = 1; j <= m; j++) {
        const g = j / (m + 1), sx = x + (bx - x) * g, sy = y + (by - y) * g, sd = (j & 1) ? 1 : -1;
        const l2 = len * (1 - g) * 0.5 + 12, a2 = a + sd * (0.75 + 0.2 * rnd());
        shoot3(P, rnd, sx, sy, sx + Math.cos(a2) * l2, sy + Math.sin(a2) * l2, { ...base, tw0: 1.3, tw1: 0.8, z: 0.36, shade: shade * (0.85 + 0.3 * rnd()) });
      }
    }
  }
  shoot3(P, rnd, 128, 0, wave(tip), tip, { ...base, tw0: 4.4, tw1: 1.8, z: 0.25 });
}

function larch(P, rnd) {
  const o = { dark: [42, 51, 32], mid: [58, 70, 43], light: [73, 86, 53] };
  // European larch (Larix decidua): needles 12-30 mm, soft, in rosettes of 30-40 on short shoots along the long
  // shoots, single and spiral on the year's new shoots (Farjon 2010)
  const rosette = (x, y, r, z) => {
    const n = 18 + Math.floor(rnd() * 16);
    for (let k = 0; k < n; k++) {
      const a = rnd() * 6.283, up = rnd(), l = r * (0.45 + 0.6 * rnd()) * Math.sqrt(1 - up * up * 0.7), c = mix3(o.mid, o.light, rnd());
      const tilt = [-Math.cos(a) * up * 0.7, -Math.sin(a) * up * 0.7];
      P.seg(x, y, x + Math.cos(a) * l, y + Math.sin(a) * l, 1.6, 0.9, mix3(c, o.dark, 0.4), c, z, z + 0.15 + up * 0.1, 0.3, 0.7, tilt);
    }
  };
  const twig = (x, y, a, len, depth) => {
    const ex = x + Math.cos(a) * len, ey = y + Math.sin(a) * len;
    P.seg(x, y, ex, ey, depth === 0 ? 4 : 2, depth === 0 ? 2 : 1, [92, 70, 52], [104, 82, 60], 0.2, 0.22, 0.2, 0.6);
    const n = Math.max(2, Math.floor(len / 10));
    for (let i = 1; i <= n; i++) {
      const f = i / n;
      rosette(x + (ex - x) * f + (rnd() - 0.5) * 4, y + (ey - y) * f + (rnd() - 0.5) * 4, 11 + 5 * rnd(), 0.4 + 0.4 * rnd());
    }
    if (depth < 2) {
      const m = Math.floor(len / (depth === 0 ? 19 : 23));
      for (let j = 1; j <= m; j++) {
        const f = j / (m + 1), sd = (j & 1) ? 1 : -1;
        const l2 = (depth === 0 ? W * 0.4 * Math.pow(1 - f, 0.7) + 16 : len * (1 - f) * 0.5 + 10) * (0.75 + 0.5 * rnd());
        twig(x + (ex - x) * f, y + (ey - y) * f, a + sd * (0.75 + 0.4 * (rnd() - 0.5)), l2, depth + 1);
      }
    }
  };
  twig(128, 0, Math.PI / 2, H * 0.95, 0);
}

// maritime pine (Pinus pinaster): needles 10-25 cm in pairs, stiff, in a brush on the outer part of the shoots
function pineTuft(P, rnd) {
  const c = { dark: [40, 47, 30], mid: [61, 71, 44], light: [85, 96, 60] };
  const brush = (x, y, a, len) => {
    const ex = x + Math.cos(a) * len, ey = y + Math.sin(a) * len;
    P.seg(x, y, ex, ey, 4, 2.5, [112, 76, 48], [120, 86, 54], 0.2, 0.25, 0.2, 0.6);
    for (let d = len * 0.25; d <= len; d += 2.2) {
      const f = d / len, px = x + Math.cos(a) * d, py = y + Math.sin(a) * d;
      for (let k = 0; k < 2; k++) {
        const side = k ? 1 : -1, na = a + side * (0.25 + 0.55 * rnd() * (1 - f * 0.5)) + (rnd() - 0.5) * 0.2;
        const up = rnd() * 2 - 1;
        const nl = (90 + 70 * rnd()) * (0.55 + 0.45 * Math.sin(Math.PI * Math.min(1, f * 1.1))) * Math.sqrt(1 - up * up * 0.5);
        const t = rnd(), col = t < 0.08 ? [120, 96, 60] : mix3(c.mid, c.light, t);
        const z = 0.35 + 0.25 * (up + 1);
        const tilt = [-Math.cos(na) * up * 0.6, -Math.sin(na) * up * 0.6];
        // gently curved needle in two pieces
        const mx = px + Math.cos(na) * nl * 0.55, my = py + Math.sin(na) * nl * 0.55, na2 = na + side * 0.12;
        P.seg(px, py, mx, my, 2.2, 1.8, mix3(col, c.dark, 0.5), col, z - 0.1, z, 0.4, 0.8, tilt);
        P.seg(mx, my, mx + Math.cos(na2) * nl * 0.45, my + Math.sin(na2) * nl * 0.45, 1.8, 0.8, col, mix3(col, c.light, 0.3), z, z + 0.05, 0.4, 0.8, tilt);
      }
    }
    if (rnd() < 0.5) P.seg(ex, ey, ex + Math.cos(a) * 14, ey + Math.sin(a) * 14, 7, 3, [150, 110, 70], [170, 130, 80], 0.95, 0.95, 0.2);
  };
  brush(128, 0, Math.PI / 2 + (rnd() - 0.5) * 0.1, 250);
  brush(128, 120, Math.PI / 2 - 0.42, 210);
  brush(128, 140, Math.PI / 2 + 0.45, 200);
  brush(120, 250, Math.PI / 2 + 0.2, 160);
}

// ---- broad leaves ------------------------------------------------------------------------------------------------
// Outlines: half-width (share of the blade's width) at t along the blade, from the descriptions of each species'
// leaf (Johnson & More, "Collins Tree Guide", 2004; Mitchell, "Trees of Britain and Northern Europe", 1974).
const saw = (x) => x - Math.floor(x);
const OUT = {
  // pedunculate oak (Quercus robur): obovate, 4-6 rounded lobes a side with sinuses about half way to the midrib, two
  // small ears (auricles) at the base
  oak: (t) => {
    const env = Math.pow(Math.sin(Math.PI * Math.min(1, Math.pow(t, 0.78))), 0.75) * (0.45 + 0.55 * Math.min(1, t * 1.5));
    const lobe = 0.5 + 0.5 * Math.pow(Math.abs(Math.sin(Math.PI * (t * 5.2 + 0.15))), 0.55);
    return Math.max(t < 0.07 ? 0.32 * Math.sin(Math.PI * t / 0.07) : 0, env * lobe);
  },
  // beech (Fagus sylvatica): oval to elliptic, widest below the middle, short point, the margin wavy rather than toothed
  beech: (t) => Math.pow(Math.sin(Math.PI * t), 0.7) * (1 - 0.18 * t) * (1 + 0.04 * Math.sin(t * Math.PI * 15)) * (t > 0.9 ? 1 - (t - 0.9) * 2.5 : 1),
  // sweet chestnut (Castanea sativa): oblong-lanceolate, 16-28 cm, 15-20 coarse teeth a side ending in a bristle
  chestnut: (t) => Math.pow(Math.sin(Math.PI * Math.min(1, t * 1.02)), 0.9) * (1 - 0.1 * t) * (0.9 + 0.12 * (1 - saw(t * 17 + 0.2))),
  // Lombardy poplar (Populus nigra 'Italica'): rhombic-deltoid, widest near the base, long point, finely crenate
  poplar: (t) => (t < 0.28 ? Math.pow(t / 0.28, 0.65) : Math.pow(1 - (t - 0.28) / 0.72, 1.15)) * (0.96 + 0.05 * (1 - saw(t * 22))),
  // hawthorn (Crataegus monogyna): small, obovate, cut into 3-7 deep lobes
  hawthorn: (t) => Math.pow(Math.sin(Math.PI * Math.min(1, Math.pow(t, 0.7))), 0.8) * (0.3 + 0.7 * Math.pow(Math.abs(Math.sin(Math.PI * (t * 2.6 + 0.05))), 0.45)),
  // hazel and green alder (Corylus avellana, Alnus alnobetula): round, heart-shaped base, short point, double-toothed
  hazel: (t) => Math.pow(Math.sin(Math.PI * Math.min(1, Math.pow(t, 0.85))), 0.55) * (t > 0.88 ? 1 - (t - 0.88) * 3.5 : 1) * (0.93 + 0.08 * (1 - saw(t * 13)) + 0.03 * (1 - saw(t * 26))),
  pinnule: (t) => Math.pow(Math.sin(Math.PI * t), 0.6),
};

// The leafy end of a branch: a leader with side shoots that alternate along it, each a run of leaves, drawn from the
// base (x, y) up the card. o (per species):
//   lat: spacing of the side shoots along the leader, side: length of the longest, sub: spacing of their own side
//   shoots (all in card units), sideAng: their angle from the leader,
//   node: internode length, crowd: leaves crowd toward the shoot tip (oak: the year's leaves cluster at its end),
//   div: divergence angle between successive leaves (180 deg two-ranked, beech; 144 deg, the 2/5 spiral of oak,
//   chestnut, poplar and hazel: phyllotaxis, Jean 1994), zig: the zigzag of sympodial shoots (beech, hazel),
//   spread: angle of the leaf from the shoot, len, aspect, petiole (share of the blade), incl: mean inclination of the
//   blades out of the card plane (radians), droop, outline, veins.
// The side shoots stand a leaf's length and more apart, and the leader is bare below its last third, so that daylight
// shows between them: a card half open at the scale of its leaves still reads as leaves when it is a few pixels tall,
// where a closed one reads as a single leaf as long as the card.
// Each leaf's 3D direction around the shoot (azimuth phi) is drawn in the top view. Leaves twist on their petioles so
// their blades face the light (lamina reorientation, Niinemets & Fleck 2002, "Petiole mechanics, leaf inclination,
// morphology, and investment in support in relation to light availability in the canopy of Liriodendron tulipifera",
// Oecologia 132): the ones beneath the shoot swing out to its sides, and blades seen end-on are foreshortened. Leaf
// inclination: broadleaf trees of the temperate zone hold their leaves planophile to plagiophile rather than at random
// (Pisek, Sonnentag, Richardson & Mottus 2013, Agricultural and Forest Meteorology 169), so blade normals stay within
// some 20-50 deg of the shoot plane's normal, which treegen.js turns toward the light.
function leafSpray(P, rnd, o) {
  const leaf = (nx, ny, aa, phi, f, size, tone, zs) => {
    let side = Math.cos(phi), up = Math.sin(phi);
    if (up < 0) { up *= 0.25; side = side >= 0 ? 0.85 + 0.15 * rnd() : -0.85 - 0.15 * rnd(); }
    const sp = o.spread * (0.75 + 0.5 * rnd());
    // in-plane direction: forward along the shoot plus out to the side; out of plane: up
    const fwd = Math.cos(sp), lat = Math.sin(sp) * side, out = Math.sin(sp) * up;
    const la = aa + Math.atan2(lat, fwd) + (rnd() - 0.5) * 0.35, fore = Math.sqrt(1 - Math.min(0.8, out * out));
    const ll = o.len * size * (0.68 + 0.5 * rnd()), pet = o.petiole * ll * fore;
    const lx = nx + Math.cos(la) * pet, ly = ny + Math.sin(la) * pet;
    // the cluster stays inside its card (a leaf cut by the card's edge would show the card's straight outline)
    const tipX = lx + Math.cos(la) * ll * fore, tipY = ly + Math.sin(la) * ll * fore, hw = ll * o.aspect * 0.5;
    if (Math.max(Math.abs(tipX - W / 2), Math.abs(lx - W / 2)) + hw > W / 2 - 3 || Math.max(tipY, ly) + hw > H - 3 || Math.min(tipY, ly) - hw < 2) return;
    if (pet > 2) P.seg(nx, ny, lx, ly, 1.4, 1.0, o.twig, mix3(o.twig, o.dark, 0.5), 0.3, 0.32, 0.3, 0.6);
    // blade orientation: inclined about a random axis by incl (planophile..plagiophile), plus the foreshortening tilt
    const inc = o.incl * (0.4 + 1.2 * rnd()), az = rnd() * 6.283;  // (|tilt| capped in blade())
    const tilt = [Math.cos(az) * Math.sin(inc) - Math.cos(la) * out * 0.5, Math.sin(az) * Math.sin(inc) - Math.sin(la) * out * 0.5];
    const t = saturate(tone + (rnd() - 0.5) * 0.45);
    const c0 = mix3(o.dark, o.light, t * 0.7), c1 = mix3(o.dark, o.light, Math.min(1, t * 0.7 + 0.22));
    P.blade(lx, ly, la, ll * fore, ll * o.aspect, c0, c1, zs + 0.22 * (up + 1) + 0.1 * rnd(), o.th, o.outline,
      { n: o.n || 16, fold: o.fold, tilt, droop: o.droop * (0.6 + 0.8 * rnd()), veins: o.veins, veinRise: o.veinRise, rib: o.rib, vary: true });
  };
  // a shoot of length len with leaves from `bare` (share of its length) on
  const shoot = (x, y, a, len, depth, bare, tone, zs) => {
    const n = Math.max(2, Math.round(len / o.node)), k = 1 / (1 + (o.crowd || 0)), pts = [[x, y, a]];
    let px = x, py = y, aa = a, phi = rnd() * 6.283;
    for (let i = 1; i <= n; i++) {
      // internodes shorten toward the tip where the leaves crowd
      const f = i / n, seg = len * (Math.pow(f, k) - Math.pow((i - 1) / n, k));
      aa += (i & 1 ? 1 : -1) * (o.zig || 0.08) + (rnd() - 0.5) * 0.12;
      const nx = px + Math.cos(aa) * seg, ny = py + Math.sin(aa) * seg, w = Math.max(1, o.tw - depth * 0.9);
      P.seg(px, py, nx, ny, Math.max(0.9, w * (1.1 - 0.6 * (f - 1 / n))), Math.max(0.8, w * (1.1 - 0.6 * f)), o.twig, o.twig, 0.2, 0.2, 0.2, 0.6);
      if (f > bare) for (let q = 0; q < (o.per || 1); q++) {
        phi += o.div + (rnd() - 0.5) * 0.25;
        leaf(nx, ny, aa, phi, f, 0.7 + 0.3 * Math.min(1, f * 1.4), tone, zs);
      }
      px = nx; py = ny; pts.push([px, py, aa]);
    }
    for (let q = 0; q < 2; q++) leaf(px, py, aa, rnd() * 6.283, 1, 0.8, tone + 0.15, zs);      // the leaves of the end bud
    return pts;
  };
  const axis = shoot(W / 2 + (rnd() - 0.5) * 6, 0, Math.PI / 2 + (rnd() - 0.5) * 0.16, H * 0.9, 0, 0.5, 0.6, 0.35);
  const on = (y) => { let j = 1; while (j + 1 < axis.length && axis[j][1] < y) j++; const [p, q] = [axis[j - 1], axis[j]], t = saturate((y - p[1]) / Math.max(1, q[1] - p[1])); return [p[0] + (q[0] - p[0]) * t, y, q[2]]; };
  let sd = rnd() < 0.5 ? 1 : -1;
  for (let y = H * 0.05; y < H * 0.86; y += o.lat * (0.7 + 0.6 * rnd())) {
    sd = -sd;
    if (rnd() < 0.1) continue;
    const f = y / H, [x, , a] = on(y), sa = a - sd * o.sideAng * (0.75 + 0.5 * rnd()) * (1.12 - 0.45 * f);
    // (longest a third of the way up, so the card's outline is that of a branch end)
    const len = o.side * (0.5 + 0.5 * Math.sin(Math.PI * Math.min(1, f * 1.15 + 0.2))) * (0.6 + 0.65 * rnd()), tone = 0.2 + 0.6 * rnd(), zs = 0.12 + 0.4 * rnd();
    const pts = shoot(x, y, sa, len, 1, 0.22, tone, zs);
    if (o.sub) for (let d = o.sub, e = 1; d < len * 0.72; d += o.sub, e = -e) {
      const [qx, qy, qa] = pts[Math.min(pts.length - 1, Math.round(d / len * (pts.length - 1)))];
      if (rnd() < 0.75) shoot(qx, qy, qa + e * o.sideAng * (0.8 + 0.5 * rnd()), (len - d) * (0.45 + 0.4 * rnd()), 2, 0.2, tone + 0.1, zs);
    }
  }
}

function fern(P, rnd) {
  const dark = [50, 63, 31], light = [83, 99, 48];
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

// Card units per metre of each layer (H units span CARD_M metres): leaf and needle sizes below are given in metres.
const U = (layer, m) => m * H / CARD_M[layer];
function build(layer) {
  const P = new Prims(), rnd = mulberry32(4242 + layer * 131);
  const F = FOLIAGE;
  switch (layer) {
    case F.SPRUCE: conifer(P, rnd, { first: 10, gap: 25, side: 116, taper: 0.55, sideAng: 0.85, gap3: 17, wave: 0.7,
      n: { step: U(F.SPRUCE, 0.0024), per: 1, len: U(F.SPRUCE, 0.02), wid: U(F.SPRUCE, 0.0019), alpha: 1.05, dark: [33, 40, 26], mid: [48, 58, 36], light: [66, 78, 46], fresh: 0.16, fresh_c: [82, 95, 52], twig: [74, 52, 36], th: 0.35 } }); break;
    case F.FIR: conifer(P, rnd, { first: 12, gap: 27, side: 114, taper: 0.5, sideAng: 1.05, gap3: 24, wave: 2.1,
      n: { step: U(F.FIR, 0.0028), per: 1, pect: true, len: U(F.FIR, 0.024), wid: U(F.FIR, 0.0026), alpha: 1.3, dark: [28, 37, 27], mid: [41, 53, 36], light: [58, 72, 46], fresh: 0.14, fresh_c: [77, 91, 52], twig: [80, 64, 44], th: 0.35 } }); break;
    case F.LARCH: larch(P, rnd); break;
    case F.PINE: pineTuft(P, rnd); break;
    // oak leaves 7-12 cm, petiole 2-7 mm, crowded at the shoot tips; 5-7 pairs of veins
    case F.OAK: leafSpray(P, rnd, { lat: U(F.OAK, 0.055), side: U(F.OAK, 0.27), sub: U(F.OAK, 0.08), sideAng: 0.85, node: U(F.OAK, 0.036), crowd: 0.7, per: 1, div: 2.513, zig: 0.06, spread: 0.85, len: U(F.OAK, 0.095), aspect: 0.58, petiole: 0.05, incl: 0.36, droop: 0.3,
      dark: [45, 55, 30], light: [79, 93, 50], twig: [74, 60, 44], tw: 3.4, th: 0.6, outline: OUT.oak, fold: 0.25, veins: 6, veinRise: 0.1, n: 26 }); break;
    // Lombardy poplar: blades 5-8 cm on flattened petioles about as long, so they flutter
    case F.POPLAR: leafSpray(P, rnd, { lat: U(F.POPLAR, 0.045), side: U(F.POPLAR, 0.2), sub: U(F.POPLAR, 0.06), sideAng: 0.7, node: U(F.POPLAR, 0.028), crowd: 0.3, div: 2.513, zig: 0.05, spread: 0.9, len: U(F.POPLAR, 0.065), aspect: 0.95, petiole: 0.7, incl: 0.45, droop: 0.22,
      dark: [52, 62, 36], light: [85, 98, 55], twig: [96, 90, 70], tw: 3, th: 0.7, outline: OUT.poplar, fold: 0.15, veins: 4, veinRise: 0.2, n: 18 }); break;
    // hedgerow: hawthorn, leaves 2-4 cm on 1-2 cm petioles, densely set on short shoots
    case F.HEDGE: leafSpray(P, rnd, { lat: U(F.HEDGE, 0.026), side: U(F.HEDGE, 0.17), sub: U(F.HEDGE, 0.032), sideAng: 0.9, node: U(F.HEDGE, 0.016), crowd: 0.3, div: 2.513, zig: 0.1, spread: 1.0, len: U(F.HEDGE, 0.032), aspect: 0.8, petiole: 0.4, incl: 0.4, droop: 0.2,
      dark: [43, 53, 29], light: [76, 90, 48], twig: [70, 56, 42], tw: 2.6, th: 0.65, outline: OUT.hawthorn, fold: 0.3, veins: 0, n: 18 }); break;
    case F.FERN: fern(P, rnd); break;
    // hazel / green alder: leaves 6-10 cm, double-toothed, on zigzag shoots, 6-8 pairs of veins
    case F.BUSH: leafSpray(P, rnd, { lat: U(F.BUSH, 0.06), side: U(F.BUSH, 0.2), sub: U(F.BUSH, 0.08), sideAng: 0.9, node: U(F.BUSH, 0.034), crowd: 0.2, div: Math.PI, zig: 0.16, spread: 1.05, len: U(F.BUSH, 0.075), aspect: 0.85, petiole: 0.12, incl: 0.34, droop: 0.26,
      dark: [49, 60, 33], light: [82, 96, 52], twig: [80, 58, 40], tw: 2.8, th: 0.65, outline: OUT.hazel, fold: 0.2, veins: 7, veinRise: 0.14, n: 26 }); break;
    // beech: leaves 5-10 cm on short petioles (about 1 cm), two-ranked on zigzag shoots that lie in flat sprays; 5-9
    // pairs of straight parallel veins
    case F.BEECH: leafSpray(P, rnd, { lat: U(F.BEECH, 0.045), side: U(F.BEECH, 0.27), sub: U(F.BEECH, 0.06), sideAng: 0.85, node: U(F.BEECH, 0.032), crowd: 0.1, div: Math.PI, zig: 0.17, spread: 1.0, len: U(F.BEECH, 0.075), aspect: 0.56, petiole: 0.12, incl: 0.24, droop: 0.18,
      dark: [49, 60, 31], light: [87, 101, 51], twig: [88, 74, 60], tw: 2.6, th: 0.75, outline: OUT.beech, fold: 0.18, veins: 7, veinRise: 0.16, n: 24 }); break;
    // sweet chestnut: leaves 16-28 cm on 1-2.5 cm petioles, glossy, spiral; 15-20 pairs of straight veins
    case F.CHESTNUT: leafSpray(P, rnd, { lat: U(F.CHESTNUT, 0.075), side: U(F.CHESTNUT, 0.28), sub: 0, sideAng: 0.8, node: U(F.CHESTNUT, 0.045), crowd: 0.5, div: 2.513, zig: 0.05, spread: 0.75, len: U(F.CHESTNUT, 0.19), aspect: 0.3, petiole: 0.1, incl: 0.36, droop: 0.4,
      dark: [42, 52, 27], light: [76, 90, 45], twig: [92, 70, 50], tw: 3.6, th: 0.55, outline: OUT.chestnut, fold: 0.28, veins: 15, veinRise: 0.08, n: 40 }); break;
    default: deadTwigs(P, rnd);
  }
  return P;
}

// Mean of the thickness channel over a layer's leaves and twigs, by area.
function meanThinness({ v, i }) {
  let sum = 0, area = 0;
  const x = (k) => v[k * 11] + v[k * 11 + 3], y = (k) => v[k * 11 + 1] + v[k * 11 + 4];
  for (let q = 0; q < i.length; q += 3) {
    const a = i[q], b = i[q + 1], c = i[q + 2];
    const s = Math.abs((x(b) - x(a)) * (y(c) - y(a)) - (x(c) - x(a)) * (y(b) - y(a)));
    area += s; sum += s * (v[a * 11 + 7] + v[b * 11 + 7] + v[c * 11 + 7]) / 3;
  }
  return sum / Math.max(area, 1e-9);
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
  const v = (t, layer, m) => t.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: m, mipLevelCount: 1 });
  for (let L = 0; L < layers; L++) for (let m = 1; m < mips; m++) {
    drawFullscreen(enc, pipe, [v(texA, L, m), v(texN, L, m)], [bindGroup(pipe, 0, [v(texA, L, m - 1), v(texN, L, m - 1)])], 'foliage-mip', [0, 0, 0, 0]);
  }
}

function createAlbedoNormalPair(label, w, h, layers, mips) {
  const make = (name, format) => texture(`${label}-${name}`, format, w, h, { layers, mips });
  return { albedo: make('albedo', 'rgba8unorm-srgb'), normal: make('normal', 'rgba8unorm') };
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
  const module = shader('foliage-bake', BAKE_WGSL);
  const [pipe, down] = await Promise.all([renderPipeline({
    label: 'foliage-bake', layout: 'auto',
    vertex: { module, entryPoint: 'vs', buffers: [{ arrayStride: 44, attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x2' }, { shaderLocation: 2, offset: 20, format: 'float32x2' },
      { shaderLocation: 3, offset: 28, format: 'float32' }, { shaderLocation: 4, offset: 32, format: 'float32x3' }] }] },
    fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm-srgb' }, { format: 'rgba8unorm' }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater-equal' },
    multisample: { count: 4 },
  }), downsamplePipeline()]);
  const layers = [];
  for (let L = 0; L < FOLIAGE_LAYERS; L++) { layers.push(build(L)); await breathe(); }
  if (cachedFoliage) return cachedFoliage;                   // (asked for twice at once)
  // The atlas is the same for every circuit and survives a switch.
  return unscoped(() => {
    const TW = W * BAKE, TH = H * BAKE;
    const mips = Math.floor(Math.log2(Math.max(TW, TH))) + 1;
    const { albedo, normal } = createAlbedoNormalPair('foliage', TW, TH, FOLIAGE_LAYERS, mips);
    const msaa = createMsaaTargets(TW, TH);
    const ubo = [0, 1].map((f) => buffer('foliage-fat', new Float32Array([f, 0, 0, 0]), GPUBufferUsage.UNIFORM));
    const groups = ubo.map((b) => bindGroup(pipe, 0, [b]));
    const enc = gpu.device.createCommandEncoder();
    const temp = [msaa.msA, msaa.msN, msaa.msD, ...ubo], thinness = [];
    for (let L = 0; L < FOLIAGE_LAYERS; L++) {
      const P = layers[L];
      thinness.push(meanThinness(P));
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
    buildMips(enc, down, albedo, normal, FOLIAGE_LAYERS, mips);
    gpu.device.queue.submit([enc.finish()]);
    for (const t of temp) t.destroy();
    return cachedFoliage = { albedo, normal, thinness };
  });
}

export { FOLIAGE, FOLIAGE_TRANS, LEAF_ROUGH, CARD_M, downsamplePipeline, buildMips, createAlbedoNormalPair, createMsaaTargets, msaaResolvePass, createFoliageTextures };
