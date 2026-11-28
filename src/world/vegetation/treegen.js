// Procedural trees and undergrowth. Every plant is grown from its species parameters: a tapered trunk with a root
// flare, whorls of curved primary branches (tubes near the camera) carrying needle or leaf sprays as cards, bare
// dead branches low in the stand, a leader at the top. Broadleaves grow recursive limbs to an ellipsoidal crown.
// Each type is built at two levels of detail (full, reduced); the far level is an impostor baked from the full mesh.
//
// Vertex (standard 32-byte layout): position (tree-local m), normal.xyz = shading normal (bark: surface; foliage:
// crown normal, so the crown shades as a volume), normal.w = material code * 512 / 32767, uv (card or bark),
// colour r = ambient occlusion, g = flex (0 at the trunk .. 1 at a branch tip), b = branch phase, a = card random.
import { MeshBuilder } from '../../render/mesh.js';
import { mulberry32 } from '../../core/math.js';
import { FOLIAGE } from '../foliagetex.js';
import { UP as Y, add, cross, nrm as norm } from '../geom.js';

const CODE = { BARK: 0, TWIG: 1, ROCK: 2, WOOD: 3, LEAF: 8 };

class VegBuilder extends MeshBuilder {
  v(x, y, z, n, u, v, ao, flex, phase, r, code) {
    const l = Math.hypot(n[0], n[1], n[2]) || 1;
    const i = this.vertex(x, y, z, n[0] / l, n[1] / l, n[2] / l, u, v, ao, flex, phase, r);
    this.i16[i * 16 + 9] = code * 512;
    return i;
  }
}

function gridQuads(mb, b0, rows, cols) {
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const a = b0 + r * (cols + 1) + c;
    mb.quadN(a, a + cols + 1, a + cols + 2, a + 1);
  }
}
function capFan(mb, cx, cy, cz, n, sides, ao, ringPt) {
  const c = mb.v(cx, cy, cz, n, 0.5, 0.5, ao, 0, 0, 0.5, CODE.WOOD);
  for (let s = 0; s <= sides; s++) {
    const a = (s / sides) * Math.PI * 2, p = ringPt(a);
    mb.v(p[0], p[1], p[2], n, 0.5 + Math.cos(a) * 0.5, 0.5 + Math.sin(a) * 0.5, ao, 0, 0, 0.5, CODE.WOOD);
  }
  for (let s = 0; s < sides; s++) mb.triN(c, c + 1 + s, c + 2 + s);
}

// ---- species -------------------------------------------------------------------------------------------------
// H height, TR trunk radius at breast height, R crown radius at its base, cb crown base (share of H; below it the
// stem is bare or carries dead branches), whorl spacing (m), per branches per whorl, ang0/ang1 branch angle from
// vertical at the crown base / top, droop/upturn bend of the primaries, spray card length, bare inner share of each
// branch, hang: share of hanging sprays under the branches, profile of the crown.
const S = {
  spruce: { kind: 'conifer', H: 25, TR: 0.32, R: 3.6, cb: 0.1, whorl: 0.72, per: 5, inter: 2, ang0: 1.8, ang1: 1.05, droop: 0.5, upturn: 0.42,
    layer: FOLIAGE.SPRUCE, spray: 0.92, sprayAng: 0.75, bare: 0.14, hang: 0.7, profile: 'cone', nUp: 0.55, flare: 0.55, bark: [0.6, 0.55, 0.52], dead: 1 },
  fir: { kind: 'conifer', H: 24, TR: 0.34, R: 3.3, cb: 0.12, whorl: 0.8, per: 5, inter: 1, ang0: 1.68, ang1: 1.2, droop: 0.12, upturn: 0.1,
    layer: FOLIAGE.FIR, spray: 0.86, sprayAng: 0.95, bare: 0.2, hang: 0.0, profile: 'fir', nUp: 0.7, flare: 0.45, bark: [0.72, 0.72, 0.72], dead: 1 },
  larch: { kind: 'conifer', H: 23, TR: 0.3, R: 3.4, cb: 0.18, whorl: 0.9, per: 4, inter: 2, ang0: 1.75, ang1: 1.0, droop: 0.42, upturn: 0.45,
    layer: FOLIAGE.LARCH, spray: 0.9, sprayAng: 0.65, bare: 0.12, hang: 0.45, profile: 'larch', nUp: 0.5, flare: 0.6, bark: [0.78, 0.55, 0.46], dead: 0.6 },
  pine: { kind: 'pine', H: 23, TR: 0.29, R: 4.2, cb: 0.6, whorl: 1.25, per: 3, ang0: 1.25, ang1: 0.75, droop: 0.05, upturn: 0.32,
    layer: FOLIAGE.PINE, spray: 1.0, profile: 'umbrella', nUp: 0.8, flare: 0.35, bark: [0.88, 0.6, 0.47], dead: 0.8 },
  oak: { kind: 'broad', H: 17, TR: 0.42, R: 7.2, cb: 0.3, layer: FOLIAGE.OAK, spray: 1.25, limbs: 5, clusters: 150, cluster: 6,
    trunkTop: 0.34, ell: [0.64, 0.36], profile: 'ellipse', nUp: 0.6, flare: 0.45, bark: [0.62, 0.6, 0.57] },
  poplar: { kind: 'poplar', H: 26, TR: 0.36, R: 2.3, cb: 0.07, layer: FOLIAGE.POPLAR, spray: 1.0, clusters: 120, cluster: 5, ell: [0.56, 0.45], profile: 'column', nUp: 0.45, flare: 0.5, bark: [0.75, 0.74, 0.68] },
  hedge: { kind: 'shrub', H: 3.4, TR: 0.05, R: 2.1, cb: 0.0, layer: FOLIAGE.HEDGE, spray: 0.72, stems: 7, clusters: 90, cluster: 6, ell: [0.5, 0.5], profile: 'ellipse', nUp: 0.5, flare: 0, bark: [0.6, 0.55, 0.5] },
  bush: { kind: 'shrub', H: 1.3, TR: 0.025, R: 0.85, cb: 0.0, layer: FOLIAGE.BUSH, spray: 0.42, stems: 5, clusters: 24, cluster: 6, ell: [0.5, 0.52], profile: 'ellipse', nUp: 0.5, flare: 0, bark: [0.6, 0.5, 0.42] },
  bramble: { kind: 'shrub', H: 1.1, TR: 0.02, R: 1.0, cb: 0.0, layer: FOLIAGE.HEDGE, spray: 0.45, stems: 6, clusters: 24, cluster: 6, ell: [0.45, 0.55], profile: 'ellipse', nUp: 0.5, flare: 0, bark: [0.5, 0.38, 0.34] },
  fern: { kind: 'fern', H: 0.85, R: 0.9, layer: FOLIAGE.FERN, fronds: 11, nUp: 0.75 },
  log: { kind: 'log', H: 0.6, R: 3.5, TR: 0.27, bark: [0.66, 0.6, 0.55] },
  stump: { kind: 'stump', H: 0.55, R: 0.5, TR: 0.33, bark: [0.66, 0.6, 0.55] },
  rock: { kind: 'rock', H: 0.9, R: 1.2 },
};

// Types per environment. var: overrides on the species (variants: forest-grown, open-grown, young, leaning ...).
// lod: [full->reduced, reduced->impostor or cull] in metres at 1080p / 55 degrees; imp: has an impostor;
// shadow: furthest shadow cascade it casts into (0..3).
const T_TREE = { lod: [52, 175], imp: true, shadow: 3 };
const T_SMALL = { lod: [22, 70], imp: false, shadow: 1 };
const T_PROP = { lod: [30, 95], imp: false, shadow: 1 };
const ENV_TYPES = {
  alpine: [
    { sp: 'spruce', var: { cb: 0.3, seed: 11 }, ...T_TREE, role: 'forest' },
    { sp: 'spruce', var: { cb: 0.07, R: 3.9, seed: 23, dead: 0 }, ...T_TREE, role: 'edge' },
    { sp: 'spruce', var: { cb: 0.26, H: 21, R: 3.0, seed: 37, lean: 0.03 }, ...T_TREE, role: 'forest' },
    { sp: 'fir', var: { cb: 0.28, seed: 41 }, ...T_TREE, role: 'forest' },
    { sp: 'fir', var: { cb: 0.08, H: 20, R: 3.2, seed: 53, dead: 0 }, ...T_TREE, role: 'edge' },
    { sp: 'larch', var: { cb: 0.28, seed: 61 }, ...T_TREE, role: 'forest' },
    { sp: 'larch', var: { cb: 0.1, H: 19, R: 3.8, seed: 71, dead: 0 }, ...T_TREE, role: 'edge' },
    { sp: 'spruce', var: { H: 3.4, TR: 0.05, R: 1.15, cb: 0.02, whorl: 0.26, per: 6, inter: 0, spray: 0.62, bare: 0.05, hang: 0.3, dead: 0, flare: 0.2, bark: [0.55, 0.5, 0.48], seed: 83 }, lod: [24, 90], imp: false, shadow: 2, role: 'sapling' },
    { sp: 'bush', var: { seed: 91 }, ...T_SMALL, role: 'bush' },
    { sp: 'fern', var: { seed: 97 }, ...T_SMALL, lod: [18, 55], role: 'fern' },
    { sp: 'log', var: { seed: 101 }, ...T_PROP, role: 'log' },
    { sp: 'stump', var: { seed: 103 }, ...T_PROP, role: 'stump' },
    { sp: 'rock', var: { seed: 107 }, ...T_PROP, lod: [30, 130], role: 'rock' },
  ],
  country: [
    { sp: 'pine', var: { seed: 211 }, ...T_TREE, role: 'forest' },
    { sp: 'pine', var: { seed: 223, H: 25, lean: 0.035, R: 4.6 }, ...T_TREE, role: 'forest' },
    { sp: 'pine', var: { seed: 227, H: 16, cb: 0.42, R: 3.2, TR: 0.2 }, ...T_TREE, role: 'edge' },
    { sp: 'oak', var: { seed: 229 }, ...T_TREE, role: 'field' },
    { sp: 'oak', var: { seed: 233, H: 19, R: 5.5, trunkTop: 0.42, clusters: 120 }, ...T_TREE, role: 'broad' },
    { sp: 'poplar', var: { seed: 239 }, ...T_TREE, role: 'poplar' },
    { sp: 'hedge', var: { seed: 241 }, ...T_TREE, lod: [40, 140], role: 'hedge' },
    { sp: 'hedge', var: { seed: 251, H: 4.6, R: 2.6, clusters: 110, spray: 0.85, layer: FOLIAGE.OAK }, ...T_TREE, lod: [40, 140], role: 'hedge' },
    { sp: 'bramble', var: { seed: 257 }, ...T_SMALL, role: 'bush' },
    { sp: 'fern', var: { seed: 263, fronds: 9, H: 0.95 }, ...T_SMALL, lod: [18, 55], role: 'fern' },
    { sp: 'log', var: { seed: 269, TR: 0.22 }, ...T_PROP, role: 'log' },
    { sp: 'stump', var: { seed: 271, TR: 0.28 }, ...T_PROP, role: 'stump' },
  ],
};

function profile(P, u) {
  switch (P.profile) {
    case 'cone': return Math.pow(1 - u, 0.92) * (0.82 + 0.18 * Math.min(1, u / 0.06));
    case 'fir': return Math.pow(1 - u, 0.72) * (0.85 + 0.15 * Math.min(1, u / 0.08));
    case 'larch': return Math.pow(1 - u, 0.85);
    case 'umbrella': return Math.pow(Math.sin(Math.PI * (0.18 + 0.72 * u)), 0.6);
    case 'column': return Math.pow(Math.sin(Math.PI * Math.min(1, u * 1.04)), 0.55) * (1 - 0.25 * u);
    default: return Math.sqrt(Math.max(0, 1 - (2 * u - 1) ** 2));
  }
}

// ---- shared pieces ---------------------------------------------------------------------------------------------
class Grower {
  constructor(P, lod, seed) {
    this.P = P; this.lod = lod; this.rnd = mulberry32(seed); this.mb = null;
    this.H = P.H; this.cbH = (P.cb || 0) * P.H;
    const r = this.rnd;
    this.lean = [(r() - 0.5) * 2 * (P.lean || 0.012), (r() - 0.5) * 2 * (P.lean || 0.012)];
    this.bend = [(r() - 0.5) * 0.5, (r() - 0.5) * 0.5];
  }
  centre(y) { const t = y / this.H; return [this.lean[0] * y + this.bend[0] * Math.sin(Math.PI * t) * 0.6, this.lean[1] * y + this.bend[1] * Math.sin(Math.PI * t) * 0.6]; }
  crownR(y) { const u = (y - this.cbH) / Math.max(0.1, this.H - this.cbH); return this.P.R * profile(this.P, Math.min(1, Math.max(0, u))); }
  // outward crown normal and occlusion at a point
  crownN(p, dir) {
    const c = this.centre(p[1]), dx = p[0] - c[0], dz = p[2] - c[1], rr = Math.hypot(dx, dz);
    const u = Math.min(1, Math.max(0, (p[1] - this.cbH) / Math.max(0.1, this.H - this.cbH)));
    const h = rr > 0.05 ? [dx / rr, 0, dz / rr] : norm([dir[0], 0, dir[2]]);
    return norm([h[0], (this.P.nUp ?? 0.6) + 0.7 * u * u, h[2]]);
  }
  ao(p) {
    const c = this.centre(p[1]), rr = Math.hypot(p[0] - c[0], p[2] - c[1]);
    const rel = Math.min(1, rr / Math.max(0.35, this.crownR(p[1]) || this.P.R));
    const u = Math.min(1, Math.max(0, (p[1] - this.cbH) / Math.max(0.1, this.H - this.cbH)));
    return Math.min(1, (0.22 + 0.78 * Math.pow(rel, 0.85)) * (0.62 + 0.38 * u) + 0.06);
  }
  trunk(top, TR, opts = {}) {
    const mb = this.mb, P = this.P, rnd = this.rnd, lod = this.lod;
    const sides = opts.sides || (lod === 0 ? 10 : 6), rings = opts.rings || (lod === 0 ? 12 : 5);
    const ph = rnd() * 6.28, nU = Math.max(1, Math.round(2 * Math.PI * TR / 0.75));
    const b0 = mb.vcount;
    for (let r = 0; r <= rings; r++) {
      const t = r === 0 ? 0 : Math.pow(r / rings, 1.6), y = r === 0 ? -0.6 : t * top;
      const c = this.centre(Math.max(0, y));
      const taper = opts.flat ? TR * (1 - 0.12 * y / top) : TR * Math.pow(Math.max(0.02, 1 - 0.96 * (y / top)), opts.taperPow || 1.0) + 0.012;
      for (let s = 0; s <= sides; s++) {
        const a = (s / sides) * Math.PI * 2, cs = Math.cos(a), sn = Math.sin(a);
        const fl = (P.flare || 0) * TR * Math.exp(-Math.max(0, y) / 0.55) * (1 + 0.35 * Math.cos(5 * a + ph));
        const rad = taper + fl;
        const ao = (0.55 + 0.45 * Math.min(1, Math.max(0, y) / 1.6)) * (y > this.cbH && P.kind !== 'broad' ? 0.62 : 1);
        mb.v(c[0] + cs * rad, y, c[1] + sn * rad, [cs, 0.15 + fl * 1.5, sn], (s / sides) * nU, y / 1.3, ao, 0, 0, 0.5, CODE.BARK);
      }
    }
    gridQuads(mb, b0, rings, sides);
  }
  // A tube along points pts with radii rads (bark or twig).
  tube(pts, rads, sides, flex0, flex1, phase, code = CODE.TWIG) {
    const mb = this.mb, b0 = mb.vcount, n = pts.length;
    let len = 0;
    for (let i = 0; i < n; i++) {
      const p = pts[i], q = pts[Math.min(n - 1, i + 1)], o = pts[Math.max(0, i - 1)];
      const tg = norm([q[0] - o[0], q[1] - o[1], q[2] - o[2]]);
      const s1 = norm(Math.abs(tg[1]) > 0.95 ? cross(tg, [1, 0, 0]) : cross(tg, Y)), s2 = cross(tg, s1);
      if (i > 0) len += Math.hypot(p[0] - o[0], p[1] - o[1], p[2] - o[2]);
      const f = i / (n - 1);
      for (let s = 0; s <= sides; s++) {
        const a = (s / sides) * Math.PI * 2, cs = Math.cos(a), sn = Math.sin(a);
        const nn = [s1[0] * cs + s2[0] * sn, s1[1] * cs + s2[1] * sn, s1[2] * cs + s2[2] * sn];
        const pp = add(p, nn, rads[i]);
        mb.v(pp[0], pp[1], pp[2], nn, s / sides, len / 1.3, this.ao(pp) * 0.85, flex0 + (flex1 - flex0) * f, phase, 0.5, code);
      }
    }
    gridQuads(mb, b0, n - 1, sides);
  }
  // A spray card: base b, direction d, side s (unit), length l; bends by droop over its length.
  card(b, d, s, l, layer, flex0, flex1, phase, droop = 0.12, widthK = 0.5) {
    // near the camera a card is folded along its axis (a shallow roof), so it never collapses to a sliver edge-on
    const mb = this.mb, rows = this.lod === 0 ? 3 : 2, cols = this.lod === 0 ? 3 : 2, w = l * widthK, r = this.rnd();
    const flip = this.rnd() < 0.5;
    const up = norm(cross(s, d)), fold = this.lod === 0 ? w * 0.28 : 0;
    const b0 = mb.vcount;
    for (let i = 0; i < rows; i++) {
      const f = i / (rows - 1);
      const c = [b[0] + d[0] * l * f, b[1] + d[1] * l * f - droop * l * f * f, b[2] + d[2] * l * f];
      for (let k = 0; k < cols; k++) {
        const x = k / (cols - 1);
        const p = add(add(c, s, w * (x - 0.5)), up, cols === 3 && k === 1 ? fold * Math.sin(Math.PI * Math.min(1, f * 1.4 + 0.15)) : 0);
        const n = this.crownN(p, d);
        mb.v(p[0], p[1], p[2], n, flip ? 1 - x : x, 1 - f, this.ao(p), flex0 + (flex1 - flex0) * f, phase, r, CODE.LEAF + layer);
      }
    }
    for (let i = 0; i < rows - 1; i++) for (let k = 0; k < cols - 1; k++) { const a = b0 + i * cols + k; mb.tri(a, a + cols, a + cols + 1); mb.tri(a, a + cols + 1, a + 1); }
  }
  // Curve of a primary branch: start, unit direction, length, droop and tip upturn.
  curve(p0, dir, L, droop, upturn, n) {
    const pts = [];
    for (let i = 0; i <= n; i++) {
      const t = i / n;
      pts.push([p0[0] + dir[0] * L * t, p0[1] + dir[1] * L * t - droop * L * t * t + upturn * L * t * t * t, p0[2] + dir[2] * L * t]);
    }
    return pts;
  }
}
const along = (pts, t) => {
  const n = pts.length - 1, x = Math.min(n - 1e-4, t * n), i = Math.floor(x), f = x - i;
  const a = pts[i], b = pts[i + 1];
  return { p: [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f], t: norm([b[0] - a[0], b[1] - a[1], b[2] - a[2]]) };
};

// ---- conifers: spruce, fir, larch ------------------------------------------------------------------------------
function growConifer(g) {
  const { P, lod, rnd, H } = g;
  g.trunk(H * 0.985, P.TR);
  const big = lod === 0 ? 1 : 1.42, gap = lod === 0 ? 0.36 : 0.5;
  const branch = (y, az, L, theta, primary) => {
    const c = g.centre(y);
    const u = Math.min(1, Math.max(0, (y - g.cbH) / (H - g.cbH)));
    const dir = [Math.cos(az) * Math.sin(theta), Math.cos(theta), Math.sin(az) * Math.sin(theta)];
    const tr = P.TR * Math.max(0.05, 1 - y / H);
    const p0 = [c[0] + dir[0] * tr, y, c[1] + dir[2] * tr];
    const droop = P.droop * (1.2 - 0.7 * u) * (0.8 + 0.4 * rnd()), up = P.upturn * (0.7 + 0.6 * rnd());
    const pts = g.curve(p0, dir, L, droop, up, lod === 0 ? 4 : 2);
    const phase = rnd();
    if (lod === 0 && L > 0.5 && primary) g.tube(pts, pts.map((_, i) => Math.max(0.006, (0.008 + 0.008 * L) * (1 - 0.85 * i / (pts.length - 1)))), 4, 0, 1, phase);
    const lat = norm(cross(along(pts, 0.5).t, Y));
    const sl = P.spray * big * (0.85 + 0.3 * rnd()) * Math.min(1, 0.45 + L / 2.2);
    const bare = P.bare * (1 - 0.6 * u);
    let side = rnd() < 0.5 ? 1 : -1;
    for (let t = bare; t < 0.97; t += (gap * sl) / L * (0.8 + 0.4 * rnd())) {
      const a = along(pts, t), alpha = P.sprayAng * (0.75 + 0.4 * rnd()) * (1 - 0.35 * t);
      const ls = norm(cross(a.t, Y)), ca = Math.cos(alpha), sa = Math.sin(alpha) * side;
      const d = norm([a.t[0] * ca + ls[0] * sa, a.t[1] * ca + 0.08 * (rnd() - 0.4), a.t[2] * ca + ls[2] * sa]);
      // spray plane roughly level, rolled a little
      const roll = (rnd() - 0.5) * 1.1;
      const s0 = norm(cross(Y, d)), s = norm(add(s0, Y, roll));
      const l = sl * (0.75 + 0.35 * rnd()) * (1 - 0.3 * t);
      g.card(a.p, d, s, l, P.layer, 0.25 + 0.7 * t, 0.45 + 0.55 * t, phase, 0.1 + 0.1 * rnd());
      // a spray lying along the bough covers its centre line
      if (rnd() < 0.45) g.card(add(a.p, Y, 0.04), norm(add(a.t, ls, side * 0.25)), norm(add(cross(Y, a.t), Y, (rnd() - 0.5) * 0.4)), l * 0.9, P.layer, 0.3 + 0.7 * t, 0.5 + 0.5 * t, phase, 0.12);
      if (P.hang > 0 && rnd() < P.hang * (lod === 0 ? 1 : 0.6) && t > 0.25) {
        // hanging branchlets under the bough (the comb of a Norway spruce)
        const hd = norm([a.t[0] * 0.35 + (rnd() - 0.5) * 0.2, -1, a.t[2] * 0.35 + (rnd() - 0.5) * 0.2]);
        g.card(add(a.p, Y, -0.03), hd, lat, l * (0.75 + 0.3 * rnd()), P.layer, 0.4 + 0.6 * t, 0.6 + 0.4 * t, phase, -0.05, 0.42);
      }
      side = -side;
    }
    // the leading spray continues the branch
    const e = along(pts, 1);
    g.card(e.p, norm(add(e.t, Y, 0.1)), norm(cross(Y, e.t)), sl * 0.85, P.layer, 0.9, 1, phase, 0.05);
  };
  // live crown: whorls, plus smaller branches between them
  let az = rnd() * 6.28;
  for (let y = g.cbH; y < H * 0.955; y += P.whorl * (0.85 + 0.3 * rnd()) * (1 - 0.35 * (y / H))) {
    const u = (y - g.cbH) / (H - g.cbH);
    const n = Math.max(3, Math.round(P.per * (1 - 0.3 * u) * (lod === 0 ? 1 : 0.8)));
    for (let j = 0; j < n; j++) {
      const a = az + (j / n) * Math.PI * 2 + (rnd() - 0.5) * 0.5;
      const L = Math.max(0.3, g.crownR(y) * (0.82 + 0.3 * rnd()));
      const th = P.ang0 + (P.ang1 - P.ang0) * Math.pow(u, 0.8) + (rnd() - 0.5) * 0.2;
      branch(y, a, L, th, true);
    }
    if (lod === 0) for (let j = 0; j < P.inter; j++) {
      const yy = y + P.whorl * (0.3 + 0.4 * rnd()), a = rnd() * 6.28;
      const uu = (yy - g.cbH) / (H - g.cbH);
      if (uu < 0.97) branch(yy, a, Math.max(0.25, g.crownR(yy) * (0.5 + 0.25 * rnd())), P.ang0 + (P.ang1 - P.ang0) * uu + 0.1, false);
    }
    az += 0.7 + rnd() * 0.6;
  }
  // leader: two crossed upright sprays
  const tc = g.centre(H * 0.95), lh = Math.max(0.45, H * 0.05);
  for (let k = 0; k < 2; k++) {
    const a = k * Math.PI / 2 + rnd(), s = [Math.cos(a), 0, Math.sin(a)];
    g.card([tc[0], H * 0.94, tc[1]], Y, s, lh, P.layer, 0.9, 1, 0.3, 0, 0.42);
  }
  // dead lower branches inside the stand: bare, grey, some with lichen-hung twigs
  if (P.dead > 0 && g.cbH > 2) {
    for (let y = 1.4 + rnd(); y < g.cbH; y += 0.65 + rnd() * 0.5) {
      const n = lod === 0 ? 3 : 1;
      for (let j = 0; j < n; j++) {
        if (rnd() > P.dead * 0.85) continue;
        const a = rnd() * 6.28, L = (0.5 + 1.3 * rnd()) * Math.min(1, P.R / 3), th = 1.75 + rnd() * 0.35;
        const c = g.centre(y), dir = [Math.cos(a) * Math.sin(th), Math.cos(th), Math.sin(a) * Math.sin(th)];
        const pts = g.curve([c[0], y, c[1]], dir, L, 0.12, 0, 2);
        if (lod === 0) g.tube(pts, [0.03, 0.018, 0.006], 3, 0, 0.2, rnd(), CODE.TWIG);
        if (rnd() < 0.55) {
          const e = along(pts, 0.55);
          g.card(e.p, norm(add(dir, Y, -0.2)), norm(cross(Y, dir)), L * 0.9 * (lod ? 1.2 : 1), FOLIAGE.DEAD, 0.1, 0.2, rnd(), 0.05);
        }
      }
    }
  }
}

// ---- maritime pine: tall clean stem, upswept forking limbs, needle tufts at the ends ---------------------------------
function growPine(g) {
  const { P, lod, rnd, H } = g;
  g.trunk(H * 0.97, P.TR);
  const tuft = (p, t, phase, k) => {
    const n = lod === 0 ? k : Math.max(2, Math.round(k * 0.5));
    const sl = P.spray * (lod === 0 ? 1 : 1.3);
    for (let i = 0; i < n; i++) {
      const a = (i / n) * Math.PI * 2 + rnd();
      const sideV = norm(Math.abs(t[1]) > 0.95 ? cross(t, [1, 0, 0]) : cross(t, Y));
      const up2 = cross(sideV, t);
      const spread = 0.55 + 0.25 * rnd();
      const d = norm(add(add(t, sideV, Math.cos(a) * spread), up2, Math.sin(a) * spread + 0.25));
      const cr = cross(d, add(Y, sideV, 0.3 * Math.cos(a)));
      const s = norm(Math.hypot(cr[0], cr[1], cr[2]) > 1e-4 ? cr : cross(d, [1, 0, 0]));
      g.card(add(p, t, -0.15), d, s, sl * (0.8 + 0.35 * rnd()), P.layer, 0.6, 1, phase, 0.08, 0.55);
    }
  };
  const limb = (p0, dir, L, depth, phase) => {
    const pts = g.curve(p0, dir, L, P.droop, P.upturn * (0.6 + 0.8 * rnd()), lod === 0 ? 4 : 2);
    const sides = depth === 0 ? (lod === 0 ? 5 : 4) : 3;
    if (lod === 0 || depth === 0) g.tube(pts, pts.map((_, i) => Math.max(0.01, (depth === 0 ? 0.035 + 0.018 * L : 0.025) * (1 - 0.75 * i / (pts.length - 1)))), sides, depth * 0.3, 0.4 + depth * 0.3, phase);
    if (depth < 1) {
      const forks = 2 + (rnd() < 0.4 ? 1 : 0);
      for (let k = 0; k < forks; k++) {
        const a = along(pts, 0.5 + 0.35 * (k / forks) + 0.1 * rnd());
        const side = norm(cross(a.t, Y));
        const d = norm(add(add(a.t, side, (rnd() - 0.5) * 1.6), Y, 0.35));
        limb(a.p, d, L * (0.38 + 0.2 * rnd()), depth + 1, phase);
      }
    }
    // tufts along the outer part and at the end
    for (let t = 0.55; t < 1.0; t += lod === 0 ? 0.13 : 0.24) { const a = along(pts, t); tuft(a.p, norm(add(a.t, Y, 0.3)), phase, 3); }
    const e = along(pts, 1);
    tuft(e.p, norm(add(e.t, Y, 0.5)), phase, 5);
  };
  let az = rnd() * 6.28;
  for (let y = g.cbH; y < H * 0.93; y += P.whorl * (0.8 + 0.4 * rnd())) {
    const u = (y - g.cbH) / (H - g.cbH);
    const n = Math.max(2, Math.round(P.per * (0.8 + 0.4 * rnd())));
    for (let j = 0; j < n; j++) {
      const a = az + (j / n) * Math.PI * 2 + (rnd() - 0.5) * 0.8;
      const th = P.ang0 + (P.ang1 - P.ang0) * u + (rnd() - 0.5) * 0.3;
      const c = g.centre(y), dir = [Math.cos(a) * Math.sin(th), Math.cos(th), Math.sin(a) * Math.sin(th)];
      limb([c[0], y, c[1]], dir, Math.max(0.6, g.crownR(y) * (0.8 + 0.4 * rnd()) / Math.max(0.5, Math.sin(th))), 0, rnd());
    }
    az += 1.1 + rnd();
  }
  const c = g.centre(H * 0.95);
  tuft([c[0], H * 0.95, c[1]], Y, 0.3, 5);
  // stubs of shed branches along the clean stem
  if (lod === 0) for (let y = 2.5; y < g.cbH; y += 1.2 + rnd() * 1.5) {
    const a = rnd() * 6.28, cc = g.centre(y), dir = [Math.cos(a) * 0.8, 0.45, Math.sin(a) * 0.8];
    g.tube(g.curve([cc[0], y, cc[1]], dir, 0.35 + 0.4 * rnd(), 0, 0, 1), [0.035, 0.012], 3, 0, 0, 0);
  }
}

// ---- broadleaves, poplars and shrubs: a skeleton of limbs, then leaf clusters filling the crown shell, each joined
// to the nearest limb by a twig (a light space colonisation) ---------------------------------------------------------
function growBroad(g) {
  const { P, lod, rnd, H } = g;
  const shrub = P.kind === 'shrub', poplar = P.kind === 'poplar';
  const cy = H * P.ell[0], ry = H * P.ell[1], rx = P.R;
  const skel = [];                 // attachment points
  const limb = (p0, dir, L, rad, bend, code, sides) => {
    const pts = g.curve(p0, dir, L, bend, 0, lod === 0 ? 4 : 2);
    if (lod === 0 || rad > 0.08) g.tube(pts, pts.map((_, i) => Math.max(0.01, rad * (1 - 0.6 * i / (pts.length - 1)))), sides, 0, 0.25, rnd(), code);
    for (let t = 0.3; t <= 1.001; t += 0.14) skel.push(along(pts, Math.min(1, t)).p);
    return pts;
  };
  if (shrub) {
    for (let k = 0; k < P.stems; k++) {
      const a = (k / P.stems) * 6.28 + rnd(), th = 0.2 + 0.65 * rnd();
      limb([Math.cos(a) * 0.12 * rx, -0.1, Math.sin(a) * 0.12 * rx], [Math.cos(a) * Math.sin(th), Math.cos(th), Math.sin(a) * Math.sin(th)], H * (0.6 + 0.3 * rnd()), P.TR, 0.05, CODE.TWIG, 3);
    }
  } else if (poplar) {
    g.trunk(H * 0.97, P.TR);
    for (let y = 2.5; y < H * 0.95; y += lod === 0 ? 0.7 : 1.4) {
      const a = rnd() * 6.28, th = 0.3 + 0.3 * rnd(), c = g.centre(y);
      const L = Math.max(0.6, g.crownR(y) * 1.1 / Math.sin(th + 0.2));
      limb([c[0], y, c[1]], [Math.cos(a) * Math.sin(th), Math.cos(th), Math.sin(a) * Math.sin(th)], L, 0.05, -0.02, CODE.TWIG, 3);
    }
    for (let y = 3; y < H; y += 1) { const c = g.centre(y); skel.push([c[0], y, c[1]]); }
  } else {
    const top = H * P.trunkTop;
    g.trunk(top + 0.8, P.TR, { sides: lod === 0 ? 10 : 6, taperPow: 0.3 });
    const c = g.centre(top);
    for (let k = 0; k < P.limbs; k++) {
      const a = (k / P.limbs) * 6.28 + rnd() * 0.9, th = 0.35 + 0.45 * rnd();
      const dir = [Math.cos(a) * Math.sin(th), Math.cos(th), Math.sin(a) * Math.sin(th)];
      const pts = limb([c[0], top - 0.3 * k, c[1]], dir, Math.min(rx, ry * 1.4) * (0.75 + 0.2 * rnd()), P.TR * 0.55, -0.08, CODE.BARK, lod === 0 ? 7 : 4);
      // two forks spreading outward
      for (let f = 0; f < 2; f++) {
        const e = along(pts, 0.45 + 0.3 * f + 0.1 * rnd());
        const out = norm([e.p[0] - c[0] + (rnd() - 0.5), 0.35 + 0.5 * rnd(), e.p[2] - c[1] + (rnd() - 0.5)]);
        limb(e.p, out, rx * (0.45 + 0.25 * rnd()), P.TR * 0.25, 0.05, CODE.TWIG, lod === 0 ? 5 : 3);
      }
    }
  }
  // leaf clusters in the outer shell of the crown, lumpy, thinner underneath
  const N = lod === 0 ? P.clusters : Math.ceil(P.clusters * 0.6);
  const sl = P.spray * (lod === 0 ? 1 : 1.35);
  const lump = [rnd() * 6, rnd() * 6, rnd() * 6];
  for (let i = 0; i < N; i++) {
    let dx, dy, dz;
    do { dx = rnd() * 2 - 1; dy = rnd() * 2 - 1; dz = rnd() * 2 - 1; } while (dx * dx + dy * dy + dz * dz > 1 || (dy < -0.55 && rnd() < 0.7));
    const dl = Math.hypot(dx, dy, dz) || 1; dx /= dl; dy /= dl; dz /= dl;
    const bump = 1 + 0.14 * Math.sin(dx * 3 + lump[0]) * Math.sin(dz * 3 + lump[1]) + 0.08 * Math.sin(dy * 4 + lump[2]);
    const r = (0.6 + 0.4 * Math.sqrt(rnd())) * bump;
    const q = [dx * rx * r, cy + dy * ry * r, dz * rx * r];
    if (q[1] < 0.15) q[1] = 0.15 + rnd() * 0.3;
    // nearest limb point
    let best = null, bd = Infinity;
    for (const s2 of skel) { const d2 = (s2[0] - q[0]) ** 2 + (s2[1] - q[1]) ** 2 + (s2[2] - q[2]) ** 2; if (d2 < bd) { bd = d2; best = s2; } }
    const phase = rnd();
    if (best && lod === 0 && bd > 0.25) g.tube([best, [(best[0] + q[0]) / 2, (best[1] + q[1]) / 2 + 0.15, (best[2] + q[2]) / 2], q], [0.035, 0.022, 0.01], 3, 0.3, 0.7, phase);
    const out = norm([dx, dy * 0.7 + 0.25, dz]);
    const n = lod === 0 ? P.cluster : Math.max(2, Math.round(P.cluster * 0.55));
    for (let k = 0; k < n; k++) {
      const d = norm(add(out, [rnd() - 0.5, rnd() - 0.45, rnd() - 0.5], 1.3));
      const side = norm(cross(d, add(Y, out, (rnd() - 0.5) * 0.8)));
      const l = sl * (0.75 + 0.45 * rnd());
      g.card(add(q, d, -l * 0.45), d, side, l, P.layer, 0.55, 1, phase, 0.08 + 0.1 * rnd(), 0.58);
    }
  }
}

function growFern(g) {
  const { P, lod, rnd } = g;
  const n = lod === 0 ? P.fronds : Math.ceil(P.fronds * 0.55);
  for (let k = 0; k < n; k++) {
    const a = (k / n) * 6.28 + rnd() * 0.5, el = 0.55 + 0.6 * rnd();
    const d = norm([Math.cos(a) * Math.cos(el), Math.sin(el), Math.sin(a) * Math.cos(el)]);
    const s = norm(cross(Y, d));
    g.card([Math.cos(a) * 0.05, 0.02, Math.sin(a) * 0.05], d, norm(add(s, Y, (rnd() - 0.5) * 0.3)), P.H * (0.9 + 0.5 * rnd()), P.layer, 0.2, 1, rnd(), 0.55 + 0.25 * rnd(), 0.62);
  }
}
// Fallen trunk along x with sawn or broken ends; the stump and rock are similar small solids.
function growLog(g) {
  const { P, lod, rnd } = g, mb = g.mb;
  const sides = lod === 0 ? 9 : 6, L = P.R * 2, r0 = P.TR;
  const pts = [], rads = [];
  for (let i = 0; i <= 4; i++) { const t = i / 4; pts.push([(t - 0.5) * L, r0 * 0.82 + 0.05 * Math.sin(t * 3 + rnd()), (rnd() - 0.5) * 0.12]); rads.push(r0 * (1 - 0.25 * t)); }
  g.tube(pts, rads, sides, 0, 0, 0, CODE.BARK);
  for (const [i, sg] of [[0, -1], [4, 1]]) {
    capFan(mb, pts[i][0], pts[i][1], pts[i][2], [sg, 0, 0], sides, 0.7, (a) => [pts[i][0], pts[i][1] + Math.cos(a) * rads[i], pts[i][2] + Math.sin(a) * rads[i]]);
  }
}
function growStump(g) {
  const { P, lod } = g, mb = g.mb, sides = lod === 0 ? 10 : 6;
  g.H = P.H; g.cbH = 99;
  g.trunk(P.H, P.TR, { sides, rings: lod === 0 ? 4 : 2, flat: true });
  const ct = g.centre(P.H);
  capFan(mb, ct[0], P.H, ct[1], Y, sides, 0.8, (a) => [ct[0] + Math.cos(a) * P.TR * 0.88, P.H, ct[1] + Math.sin(a) * P.TR * 0.88]);
}
function growRock(g) {
  const { P, lod, rnd } = g, mb = g.mb;
  const nu = lod === 0 ? 14 : 8, nv = lod === 0 ? 8 : 5, b0 = mb.vcount;
  const k = [rnd() * 6, rnd() * 6, rnd() * 6];
  for (let j = 0; j <= nv; j++) for (let i = 0; i <= nu; i++) {
    const th = (j / nv) * Math.PI, ph = (i / nu) * Math.PI * 2;
    let d = [Math.sin(th) * Math.cos(ph), Math.cos(th), Math.sin(th) * Math.sin(ph)];
    const n = 1 + 0.16 * Math.sin(d[0] * 3.1 + k[0]) * Math.sin(d[1] * 2.7 + k[1]) + 0.1 * Math.sin(d[2] * 5.3 + k[2]) + 0.05 * Math.sin(d[0] * 9 + d[2] * 7);
    const p = [d[0] * P.R * n, Math.max(-0.25, d[1] * P.H * n), d[2] * P.R * 0.8 * n];
    mb.v(p[0], p[1], p[2], d, i / nu * 3, j / nv * 2, 0.55 + 0.45 * Math.max(0, d[1] + 0.3), 0, 0, 0.5, CODE.ROCK);
  }
  gridQuads(mb, b0, nv, nu);
}

const GROW = { conifer: growConifer, pine: growPine, broad: growBroad, shrub: growBroad, poplar: growBroad, fern: growFern, log: growLog, stump: growStump, rock: growRock };

// Builds both LODs of every type for an environment into one mesh. Returns { mb, types: [{ ranges: [lod0, lod1],
// bounds: { rh, y0, y1 }, P, def }] } plus a unit quad (indices 0..3) for impostors at quadFirst.
function buildVegetation(env) {
  const defs = ENV_TYPES[env];
  const mb = new VegBuilder(200000, 600000);
  // impostor quad first, so its vertex indices are 0..3
  for (let i = 0; i < 4; i++) mb.v(i & 1, i >> 1, 0, Y, 0, 0, 1, 0, 0, 0, 0);
  const quadFirst = mb.icount; mb.tri(0, 1, 3); mb.tri(0, 3, 2);
  const types = defs.map((def) => {
    const P = { ...S[def.sp], ...def.var };
    const ranges = [];
    let bounds = null;
    for (let lod = 0; lod < 2; lod++) {
      const g = new Grower(P, lod, P.seed || 1);
      g.mb = mb;
      const v0 = mb.vcount, first = mb.icount;
      GROW[P.kind](g);
      ranges.push({ first, count: mb.icount - first });
      if (lod === 0) {
        let rh = 0, y0 = Infinity, y1 = -Infinity;
        for (let i = v0; i < mb.vcount; i++) {
          const x = mb.f32[i * 8], y = mb.f32[i * 8 + 1], z = mb.f32[i * 8 + 2];
          rh = Math.max(rh, Math.hypot(x, z)); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
        }
        bounds = { rh: rh * 1.02, y0: Math.max(y0, -0.3), y1: y1 + 0.05 };
      }
    }
    return { def, P, ranges, bounds };
  });
  return { mb, types, quadFirst };
}

export { buildVegetation };
