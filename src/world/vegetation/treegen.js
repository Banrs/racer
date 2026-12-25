// Procedural trees and undergrowth. Every plant is grown from its species parameters:
//  - conifers (spruce, fir, larch): a tapered stem and whorls of boughs that sink under their own weight and lift their
//    tips, sprays lying along each bough and hanging from it as a comb, dead boughs below the live crown (stem levels
//    with their own curvature and child counts: Weber & Penn, "Creation and Rendering of Realistic Trees", SIGGRAPH 1995);
//  - everything else (broadleaves, pines, shrubs, thickets): a crown is a few masses, one to a limb, and each mass a
//    skin of clumps of leafy sprays with daylight between them. Limbs run from the stem (shrubs: from the ground) to
//    their mass and twigs from the limb to its clumps, each as thick as what it carries asks (the pipe model, Shinozaki
//    et al. 1964: r^n = sum r_i^n, n = 2.2 within the 2..3 measured).
// Then the light in the crown is worked out from the leaves themselves (bakeLight): how much of the sky reaches each
// leaf through the others, and from which side.
// Each type is built at two levels of detail that share one layout: the reduced level is a fixed random subset of the
// full level's cards, each survivor enlarged to keep the foliage's projected area (density thinning, as Ghost of
// Tsushima's grass and Horizon Zero Dawn's vegetation drop a fixed fraction rather than swap in another arrangement:
// Wohllaib, GDC 2021; Gilbert, GDC 2017), and the thicker branches. So a tree changing level keeps every branch and
// cluster where it was. The far level is an impostor baked from the full mesh.
//
// Vertex (standard 32-byte layout): position (tree-local m), normal.xyz (foliage: the side its light comes from; bark:
// surface), normal.w = material code * 512 / 32767, uv (card or bark), colour r = open sky, g = flex (0 at the trunk ..
// 1 at a branch tip), b = branch phase, a = card random. Cards are wound so their front face is the upper (adaxial)
// side of the leaves drawn on them (the shader shades the underside paler).
import { MeshBuilder } from '../../render/common.js';
import { mulberry32 } from '../../core/math.js';
import { FOLIAGE, CARD_M } from './foliagetex.js';
import { IMP } from './shaders.js';
import { UP as Y, add, cross, nrm as norm } from '../geom.js';

const CODE = { BARK: 0, TWIG: 1, ROCK: 2, WOOD: 3, LEAF: 8 };
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

class VegBuilder extends MeshBuilder {
  v(x, y, z, n, u, v, ao, flex, phase, r, code) {
    const l = Math.hypot(n[0], n[1], n[2]) || 1;
    const i = this.vertex(x, y, z, n[0] / l, n[1] / l, n[2] / l, u, v, ao, flex, phase, r);
    this.i16[i * 16 + 9] = code * 512;
    return i;
  }
}
// Appends src's geometry to dst; returns the index range.
function appendInto(dst, src) {
  const v0 = dst.vcount, first = dst.icount;
  while ((dst.vcount + src.vcount) * 32 > dst.buf.byteLength) dst._growV();
  dst.u8.set(src.u8.subarray(0, src.vcount * 32), dst.vcount * 32);
  dst.vcount += src.vcount;
  if (dst.icount + src.icount > dst.idx.length) { const n = new Uint32Array((dst.icount + src.icount) * 2); n.set(dst.idx.subarray(0, dst.icount)); dst.idx = n; }
  for (let i = 0; i < src.icount; i++) dst.idx[dst.icount++] = src.idx[i] + v0;
  return { first, count: src.icount };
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
// H height, TR stem radius at breast height, R crown radius at its widest, cb crown base (share of H; below it the
// stem is bare or carries dead branches). spray: card length in multiples of the layer's CARD_M. keep: share of the
// cards in the reduced level.
// Conifers: whorl spacing (m), per boughs to a whorl, inter boughs between whorls, ang0/ang1 bough angle from vertical
// at the crown's base / top, droop/upturn bend of the boughs, shell their leafy outer length (m), gap spacing of the
// sprays along a bough (m), hang: share of them with a hanging shoot beside, uneven: how much boughs differ in length.
// The rest: masses (number of limbs), mr radius of a mass (share of R), flat its height over its width, clump spacing
// of the clumps (m), cards per clump, pitch: rise of the sprays (-1 weeping), toss: how far they stray from level,
// rise: how steeply the limbs climb, lead: how far up the crown the stem runs as one (oak forks low, beech hardly).
// Sizes: Norway spruce 25-35 m in closed stands, silver fir similar, European larch 25-35 m with a sparse crown,
// maritime pine 20-30 m with a high flat crown, pedunculate oak 20-30 m (open-grown crowns as wide as tall), beech
// 25-35 m with a dense domed crown, silver birch 15-25 m, thin and weeping, sweet chestnut 20-30 m, Lombardy poplar
// 25-30 m and 3-4 m wide (Johnson & More, "Collins Tree Guide", 2004); stand heights here are the young-mature stands
// of a managed forest, a little lower.
// Conifer crowns, measured:
//  - width: spruces of 25 m in a closed stand carry crowns some 4-5 m across, a fifth of their height (Pretzsch et al.,
//    "Crown size and growing space efficiency of common tree species in urban and forest stands", 2015); trees along a
//    long-standing edge are open-grown on that side, wider, with live boughs nearly to the ground.
//  - cb: live crown ratio inside a stand 0.55-0.75 (Nikolova et al., Frontiers in Plant Science 12, 2021).
//  - whorl: one a year, so the spacing is the height growth: 0.3-0.45 m a year on a good montane site.
//  - shell: Norway spruce keeps 6-12 needle cohorts (Reich et al., Tree Physiology 16, 1996) of 0.15-0.2 m a year, so the
//    outer 1.0-1.8 m of a bough is green; inside, bare wood. Larch's rosettes sit on short shoots that live for years.
const S = {
  spruce: { kind: 'conifer', H: 26, TR: 0.19, R: 3.0, cb: 0.36, whorl: 0.42, per: 6, inter: 2, ang0: 1.8, ang1: 0.95, droop: 0.42, upturn: 0.3, uneven: 0.36,
    layer: FOLIAGE.SPRUCE, spray: 1.05, shell: 2.0, gap: 0.27, hang: 0.95, flare: 0.5, bark: [0.6, 0.53, 0.5], dead: 1, keep: 0.34 },
  fir: { kind: 'conifer', H: 25, TR: 0.2, R: 2.9, cb: 0.34, whorl: 0.38, per: 6, inter: 2, ang0: 1.72, ang1: 1.15, droop: 0.2, upturn: 0.12, uneven: 0.32,
    layer: FOLIAGE.FIR, spray: 1.0, shell: 1.9, gap: 0.25, hang: 0.4, flare: 0.4, bark: [0.72, 0.72, 0.72], dead: 1, keep: 0.34 },
  larch: { kind: 'conifer', H: 24, TR: 0.2, R: 3.2, cb: 0.34, whorl: 0.5, per: 5, inter: 2, ang0: 1.75, ang1: 0.95, droop: 0.4, upturn: 0.42, uneven: 0.42,
    layer: FOLIAGE.LARCH, spray: 1.0, shell: 2.8, gap: 0.27, hang: 0.9, flare: 0.55, bark: [0.78, 0.55, 0.46], dead: 0.6, keep: 0.34 },
  pine: { kind: 'crown', H: 23, TR: 0.2, R: 3.7, cb: 0.6, layer: FOLIAGE.PINE, spray: 0.95, masses: 15, mr: 0.42, flat: 0.55, clump: 0.62, cards: 8, pitch: 0.5, toss: 1.4, rise: 0.5, lead: 0.9,
    profile: 'umbrella', flare: 0.35, bark: [0.88, 0.6, 0.47], keep: 0.34 },
  oak: { kind: 'crown', H: 18, TR: 0.27, R: 5.4, cb: 0.3, layer: FOLIAGE.OAK, spray: 0.9, masses: 17, mr: 0.42, flat: 0.74, clump: 0.76, cards: 8, pitch: 0.1, toss: 1.3, rise: 0.75, lead: 0.55,
    profile: 'oak', flare: 0.45, bark: [0.62, 0.6, 0.57], keep: 0.3 },
  beech: { kind: 'crown', H: 25, TR: 0.24, R: 4.6, cb: 0.34, layer: FOLIAGE.BEECH, spray: 0.95, masses: 22, mr: 0.45, flat: 0.66, clump: 0.76, cards: 8, pitch: -0.12, toss: 0.9, rise: 1.0, lead: 0.8,
    profile: 'beech', flare: 0.4, bark: [0.85, 0.86, 0.84], keep: 0.3 },
  birch: { kind: 'crown', H: 20, TR: 0.13, R: 2.9, cb: 0.3, layer: FOLIAGE.POPLAR, spray: 0.85, masses: 19, mr: 0.4, flat: 1.15, clump: 0.62, cards: 6, pitch: -1.5, toss: 1.3, rise: 1.5, lead: 0.92,
    profile: 'beech', flare: 0.25, bark: [1.75, 1.7, 1.6], keep: 0.32 },
  chestnut: { kind: 'crown', H: 19, TR: 0.28, R: 5.0, cb: 0.3, layer: FOLIAGE.CHESTNUT, spray: 0.85, masses: 17, mr: 0.42, flat: 0.75, clump: 0.82, cards: 8, pitch: -0.1, toss: 1.2, rise: 0.9, lead: 0.62,
    profile: 'dome', flare: 0.5, bark: [0.6, 0.56, 0.52], keep: 0.3 },
  poplar: { kind: 'crown', H: 26, TR: 0.3, R: 1.9, cb: 0.05, layer: FOLIAGE.POPLAR, spray: 1.05, masses: 26, mr: 0.6, flat: 1.7, clump: 0.8, cards: 7, pitch: 1.4, toss: 0.7, rise: 3.2, lead: 0.92,
    profile: 'column', flare: 0.5, bark: [0.75, 0.74, 0.68], keep: 0.3 },
  // a stretch of a wood's mantle or of a hedge: stems of many ages side by side, green to the ground
  thicket: { kind: 'shrub', H: 3.6, TR: 0.05, R: 3.6, depth: 1.5, layer: FOLIAGE.BUSH, spray: 1.0, masses: 11, clump: 0.5, cards: 7, pitch: 0.1, toss: 1.4, bark: [0.6, 0.55, 0.5], keep: 0.4 },
  bramble: { kind: 'shrub', H: 1.0, TR: 0.012, R: 1.5, depth: 0.8, layer: FOLIAGE.HEDGE, spray: 1.1, masses: 8, clump: 0.33, cards: 5, pitch: 0.05, toss: 1.4, bark: [0.5, 0.38, 0.34], keep: 0.5 },
  fern: { kind: 'fern', H: 0.85, R: 0.9, layer: FOLIAGE.FERN, fronds: 11, keep: 0.55 },
  log: { kind: 'log', H: 0.6, R: 3.5, TR: 0.2, bark: [0.66, 0.6, 0.55] },
  stump: { kind: 'stump', H: 0.55, R: 0.5, TR: 0.26, bark: [0.66, 0.6, 0.55] },
  rock: { kind: 'rock', H: 0.9, R: 1.2 },
};

// Types per environment. var: overrides on the species (variants: forest-grown, open-grown, young, leaning ...).
// lod: [full->impostor], or without one [full->reduced, reduced->cull], in metres at 1080p / 55 degrees; imp: has an impostor;
// shadow: furthest shadow cascade it casts into (0..3). At most MAX_TYPES each. trees.js picks by role.
const T_TREE = { lod: [70], imp: true, shadow: 3 };
const T_THICKET = { lod: [56], imp: true, shadow: 3 };
const T_SMALL = { lod: [18, 80], imp: false, shadow: 1 };
const T_PROP = { lod: [30, 95], imp: false, shadow: 1 };
const HAZEL = { sp: 'thicket', var: { seed: 241 }, ...T_THICKET, role: 'thicket' };
const THORN = { sp: 'thicket', var: { seed: 251, H: 2.5, R: 3.2, depth: 1.7, layer: FOLIAGE.HEDGE, clump: 0.46, spray: 1.1, masses: 13 }, ...T_THICKET, role: 'thicket' };
const LITTER = [
  { sp: 'bramble', var: { seed: 257 }, ...T_SMALL, role: 'bush' },
  { sp: 'fern', var: { seed: 263, fronds: 9, H: 0.95 }, ...T_SMALL, lod: [14, 60], role: 'fern' },
  { sp: 'log', var: { seed: 269 }, ...T_PROP, role: 'log' },
  { sp: 'stump', var: { seed: 271 }, ...T_PROP, role: 'stump' },
];
const YOUNG_SPRUCE = { sp: 'spruce', var: { H: 5, TR: 0.05, R: 1.15, cb: 0.02, whorl: 0.32, inter: 1, spray: 0.62, shell: 9, gap: 0.17, hang: 0.7, dead: 0, flare: 0.2, seed: 83 }, lod: [20, 100], imp: false, shadow: 2, role: 'sapling' };
const ENV_TYPES = {
  // subalpine: spruce, fir and larch, with beech on the lower slopes (the fir-beech-spruce woods of 600-1400 m, Ellenberg,
  // "Vegetation Ecology of Central Europe", 1988)
  alpine: [
    { sp: 'spruce', var: { seed: 11 }, ...T_TREE, role: 'spruce' },
    { sp: 'spruce', var: { seed: 37, H: 28, R: 2.6, cb: 0.48, uneven: 0.55, broken: 0.9 }, ...T_TREE, role: 'spruce' },
    { sp: 'spruce', var: { seed: 23, H: 23, R: 3.8, cb: 0.05, TR: 0.22, dead: 0 }, ...T_TREE, role: 'spruceEdge' },
    { sp: 'spruce', var: { seed: 29, H: 15, R: 2.7, cb: 0.04, TR: 0.13, dead: 0, whorl: 0.45 }, ...T_TREE, role: 'spruceEdge' },
    { sp: 'fir', var: { seed: 41 }, ...T_TREE, role: 'fir' },
    { sp: 'fir', var: { seed: 53, H: 20, R: 3.5, cb: 0.06, dead: 0 }, ...T_TREE, role: 'firEdge' },
    { sp: 'larch', var: { seed: 61 }, ...T_TREE, role: 'larch' },
    { sp: 'larch', var: { seed: 71, H: 19, R: 3.9, cb: 0.1, dead: 0 }, ...T_TREE, role: 'larchEdge' },
    { sp: 'beech', var: { seed: 109, H: 23, R: 4.0, cb: 0.4 }, ...T_TREE, role: 'broad' },
    { sp: 'beech', var: { seed: 113, H: 17, R: 4.7, cb: 0.07, lean: 0.05, clump: 0.84 }, ...T_TREE, role: 'broadEdge' },
    { ...HAZEL, var: { seed: 91, H: 2.8 } },
    YOUNG_SPRUCE, ...LITTER,
    { sp: 'rock', var: { seed: 107 }, ...T_PROP, lod: [30, 130], role: 'rock' },
  ],
  // the Ardennes and the Eifel: planted spruce beside beech and oak, birch wherever there is light (Belgian and
  // Rhineland-Palatinate forest inventories: spruce and beech lead, oak and pioneer birch follow)
  upland: [
    { sp: 'spruce', var: { seed: 311 }, ...T_TREE, role: 'spruce' },
    { sp: 'spruce', var: { seed: 337, H: 23, R: 2.7, cb: 0.46, uneven: 0.48 }, ...T_TREE, role: 'spruce' },
    { sp: 'spruce', var: { seed: 323, H: 22, R: 3.7, cb: 0.05, TR: 0.22, dead: 0 }, ...T_TREE, role: 'spruceEdge' },
    { sp: 'beech', var: { seed: 377 }, ...T_TREE, role: 'broad' },
    { sp: 'oak', var: { seed: 333, H: 21, R: 4.4, cb: 0.38 }, ...T_TREE, role: 'broad' },
    { sp: 'beech', var: { seed: 313, H: 19, R: 5.2, cb: 0.07, lean: 0.05, clump: 0.92 }, ...T_TREE, role: 'broadEdge' },
    { sp: 'oak', var: { seed: 329, H: 16, R: 5.8, cb: 0.1, lean: 0.05, clump: 0.84 }, ...T_TREE, role: 'broadEdge' },
    { sp: 'birch', var: { seed: 341 }, ...T_TREE, role: 'birch' },
    { sp: 'birch', var: { seed: 347, H: 14, R: 2.5, cb: 0.12, TR: 0.09, lean: 0.05 }, ...T_TREE, role: 'birch' },
    HAZEL, THORN, YOUNG_SPRUCE, ...LITTER,
  ],
  // the Sarthe: maritime pine on the sands with oak, birch and sweet chestnut, hedgerow oaks and poplars (bocage)
  country: [
    { sp: 'pine', var: { seed: 211, cb: 0.52, lean: 0.045 }, ...T_TREE, role: 'pine' },
    { sp: 'pine', var: { seed: 223, H: 24, cb: 0.63, lean: 0.053 }, ...T_TREE, role: 'pine' },
    { sp: 'pine', var: { seed: 227, H: 15, cb: 0.25, R: 3.0, TR: 0.15, lean: 0.083 }, ...T_TREE, role: 'pineEdge' },
    { sp: 'oak', var: { seed: 233, H: 19, R: 4.6, cb: 0.36 }, ...T_TREE, role: 'broad' },
    { sp: 'chestnut', var: { seed: 281 }, ...T_TREE, role: 'broad' },
    { sp: 'oak', var: { seed: 229, H: 15.5, R: 6.2, lean: 0.06, cb: 0.09, clump: 0.86 }, ...T_TREE, role: 'broadEdge' },
    { sp: 'chestnut', var: { seed: 283, H: 17, R: 5.4, lean: 0.06, cb: 0.1, clump: 0.88 }, ...T_TREE, role: 'broadEdge' },
    { sp: 'birch', var: { seed: 341 }, ...T_TREE, role: 'birch' },
    { sp: 'poplar', var: { seed: 239 }, ...T_TREE, role: 'poplar' },
    HAZEL, THORN, ...LITTER,
  ],
};

// crown radius (share of R) at the share u of the crown's height
function profile(P, u) {
  switch (P.profile) {
    case 'umbrella': return Math.pow(Math.sin(Math.PI * (0.18 + 0.72 * u)), 0.6);
    case 'column': return Math.pow(Math.sin(Math.PI * Math.min(1, 0.04 + u)), 0.55) * (1 - 0.25 * u);
    // oak: widest low, flattish top; beech: ovoid; chestnut: broad dome
    case 'oak': return Math.pow(Math.sin(Math.PI * Math.min(1, Math.pow(0.05 + 0.95 * u, 0.72))), 0.6);
    case 'beech': return Math.pow(Math.sin(Math.PI * Math.min(1, Math.pow(0.05 + 0.95 * u, 0.8))), 0.62);
    case 'dome': return Math.pow(Math.sin(Math.PI * Math.min(1, Math.pow(0.05 + 0.95 * u, 0.65))), 0.55);
    // a conifer's: a spire above, falling in a little toward the shaded base
    default: return (1 - Math.pow(u, 1.25)) * (0.74 + 0.26 * Math.min(1, u / 0.22));
  }
}

// ---- shared pieces ---------------------------------------------------------------------------------------------
class Grower {
  constructor(P) {
    this.P = P; this.rnd = mulberry32(P.seed);
    this.mb = new VegBuilder(16384, 49152);       // full level
    this.mr = new VegBuilder(4096, 12288);        // reduced level
    this.H = P.H; this.cbH = (P.cb || 0) * P.H;
    this.keep = P.keep || 0.45; this.grow = 1 / Math.sqrt(this.keep);
    const r = this.rnd;
    this.lean = [(r() - 0.5) * 2 * (P.lean || 0.012), (r() - 0.5) * 2 * (P.lean || 0.012)];
    this.bend = [(r() - 0.5) * 0.5, (r() - 0.5) * 0.5];
  }
  // +- a half of k
  jit(k) { return (this.rnd() - 0.5) * k; }
  // the stem's axis at height y
  centre(y) { const t = y / this.H; return [this.lean[0] * y + this.bend[0] * Math.sin(Math.PI * t) * 0.6, y, this.lean[1] * y + this.bend[1] * Math.sin(Math.PI * t) * 0.6]; }
  // A straight stem with its root flare, into both levels. flat: a stump
  trunk(top, TR, sides, sides1, rings, flat = false) {
    const P = this.P;
    const ph = this.rnd() * 6.28, nU = Math.max(1, Math.round(2 * Math.PI * TR / 0.75));
    for (const [mb, sd, rg] of [[this.mb, sides, rings], [this.mr, sides1, Math.max(2, Math.round(rings * 0.45))]]) {
      const b0 = mb.vcount;
      for (let r = 0; r <= rg; r++) {
        const t = r === 0 ? 0 : Math.pow(r / rg, 1.6), y = r === 0 ? -0.6 : t * top;
        const c = this.centre(Math.max(0, y));
        const taper = flat ? TR * (1 - 0.12 * y / top) : TR * Math.max(0.02, 1 - 0.96 * (y / this.H)) + 0.012;
        for (let s = 0; s <= sd; s++) {
          const a = (s / sd) * Math.PI * 2, cs = Math.cos(a), sn = Math.sin(a);
          const fl = (P.flare || 0) * TR * Math.exp(-Math.max(0, y) / 0.55) * (1 + 0.35 * Math.cos(5 * a + ph));
          const rad = taper + fl;
          mb.v(c[0] + cs * rad, y, c[2] + sn * rad, [cs, 0.15 + fl * 1.5, sn], (s / sd) * nU, y / 1.3, 0.55 + 0.45 * Math.min(1, Math.max(0, y) / 1.6), 0, 0, 0.5, CODE.BARK);
        }
      }
      gridQuads(mb, b0, rg, sd);
    }
  }
  // A tube along points pts with radii rads (bark or twig), into the full level and, with sides1, the reduced one.
  // flex: wind weight along it (0 trunk .. 1 tip); flare: root flare at its base
  tube(pts, rads, sides, flex0, flex1, phase, code = CODE.TWIG, sides1 = 0, flare = 0) {
    const n = pts.length, frames = [];
    let len = 0, s1 = null;
    for (let i = 0; i < n; i++) {
      const p = pts[i], q = pts[Math.min(n - 1, i + 1)], o = pts[Math.max(0, i - 1)];
      const tg = norm([q[0] - o[0], q[1] - o[1], q[2] - o[2]]);
      // parallel transport of the ring frame, so long chains do not twist
      s1 = norm(s1 ? add(s1, tg, -dot(s1, tg)) : Math.abs(tg[1]) > 0.95 ? cross(tg, [1, 0, 0]) : cross(tg, Y));
      if (i > 0) len += Math.hypot(p[0] - o[0], p[1] - o[1], p[2] - o[2]);
      frames.push([s1, cross(tg, s1), len]);
    }
    const emit = (mb, sd, step) => {
      const b0 = mb.vcount; let rows = 0;
      for (let i = 0; i < n; i += step) {
        const ii = i + step >= n ? n - 1 : i;
        const [a1, a2, l] = frames[ii], p = pts[ii], f = ii / (n - 1);
        for (let s = 0; s <= sd; s++) {
          const a = (s / sd) * Math.PI * 2, cs = Math.cos(a), sn = Math.sin(a);
          const nn = [a1[0] * cs + a2[0] * sn, a1[1] * cs + a2[1] * sn, a1[2] * cs + a2[2] * sn];
          const pp = add(p, nn, rads[ii] * (1 + (ii === 0 ? flare * (1 + 0.35 * Math.cos(5 * a + phase * 6)) : 0)));
          mb.v(pp[0], pp[1], pp[2], nn, (s / sd) * Math.max(1, Math.round(2 * Math.PI * rads[0] / 0.75)), l / 1.3, 1, flex0 + (flex1 - flex0) * f, phase, 0.5, code);
        }
        rows++;
        if (ii === n - 1) break;
      }
      gridQuads(mb, b0, rows - 1, sd);
    };
    emit(this.mb, sides, 1);
    if (sides1) emit(this.mr, sides1, n > 4 ? 2 : 1);
  }
  // A card: base b, axis d, length l, drooping over it. up: the side its upper (front) face turns to. fold: a shallow
  // roof, so that it never collapses to a sliver edge-on. tip: only the outer half of the spray (half as long, its
  // leaves the same size), so a crown is not one picture repeated. Emitted into the full level and, for a fixed random
  // share (keep), enlarged by 1/sqrt(keep) into the reduced level so the foliage keeps its projected area.
  card(b, d, up, l, flex0, flex1, phase, droop = 0.12, fold = false, tip = false, layer = this.P.layer) {
    const r = this.rnd(), flip = this.rnd() < 0.5, kept = this.rnd() < this.keep;
    let s = cross(d, up); s = norm(Math.hypot(s[0], s[1], s[2]) > 1e-3 ? s : cross(d, Math.abs(d[0]) < 0.9 ? [1, 0, 0] : [0, 0, 1]));
    up = cross(s, d);
    const span = tip ? 0.5 : 1;
    const emit = (mb, L, rows, cols) => {
      const w = L * 0.5, h = L * span, b0 = mb.vcount;
      for (let i = 0; i < rows; i++) {
        const f = i / (rows - 1), c = [b[0] + d[0] * h * f, b[1] + d[1] * h * f - droop * h * f * f, b[2] + d[2] * h * f];
        for (let k = 0; k < cols; k++) {
          const x = k / (cols - 1), p = add(add(c, s, w * (x - 0.5)), up, k === 1 && cols === 3 ? w * 0.28 * Math.sin(Math.PI * Math.min(1, f * 1.4 + 0.15)) : 0);
          mb.v(p[0], p[1], p[2], Y, flip ? 1 - x : x, span * (1 - f), 1, flex0 + (flex1 - flex0) * f, phase, r, CODE.LEAF + layer);
        }
      }
      // wound counter-clockwise seen from the up side: (s, d) spans it with cross(s, d) = up
      for (let i = 0; i < rows - 1; i++) for (let k = 0; k < cols - 1; k++) {
        const a = b0 + i * cols + k;
        mb.tri(a, a + 1, a + cols + 1); mb.tri(a, a + cols + 1, a + cols);
      }
    };
    // (a fern's frond is one card, bent along its length)
    const rows = this.P.kind === 'fern' ? 4 : 2;
    emit(this.mb, l, rows, fold ? 3 : 2);
    if (kept) emit(this.mr, l * this.grow, rows, 2);
  }
  // Curve of a bough: start, unit direction, length, droop and tip upturn.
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
  const { P, rnd, H } = g, card0 = CARD_M[P.layer] * P.spray, top = H * (P.broken || 0.955);
  g.trunk(H * (P.broken ? P.broken + 0.03 : 0.985), P.TR, 10, 6, 12);
  const wild = rnd() * 6.28;
  const bough = (y, az, k, primary) => {
    const u = Math.min(1, Math.max(0, (y - g.cbH) / (H - g.cbH)));
    // no two boughs of a whorl are as long; whole sides of the crown have thinned where a neighbour stood
    const side = 1 - 0.5 * P.uneven * (1 + Math.sin(az + wild) * Math.sin(y * 0.31 + wild * 2)) * (1 - u);
    const L = Math.max(0.28, P.R * profile(P, u) * side * k * (1 - P.uneven * rnd()));
    const th = P.ang0 + (P.ang1 - P.ang0) * Math.pow(u, 0.8) + g.jit(0.24);
    const dir = [Math.cos(az) * Math.sin(th), Math.cos(th), Math.sin(az) * Math.sin(th)];
    const pts = g.curve(g.centre(y), dir, L, P.droop * (1.25 - 0.8 * u) * (0.7 + 0.6 * rnd()), P.upturn * (0.5 + 0.8 * rnd()), 3), phase = rnd();
    // (the reduced level, a shadow caster for the coarse cascades and the undergrowth's far mesh, keeps no boughs this
    // thin: a few centimetres are below those cascades' texels)
    if (primary && L > 1 && u < 0.75) g.tube(pts, [0.012 + 0.01 * L, 0.009 + 0.007 * L, 0.012, 0.005], 3, 0, 1, phase);
    const sl = card0 * Math.min(1, 0.5 + L / 3.6);
    let sd = rnd() < 0.5 ? 1 : -1;
    for (let t = Math.max(0.1 * (1 - u), 1 - P.shell / L); t < 0.94; t += P.gap * (0.7 + 0.6 * rnd()) / L) {
      const a = along(pts, t), out = norm(cross(a.t, Y)), l = sl * (0.7 + 0.4 * rnd()) * (1 - 0.35 * t);
      // side shoots to the left and right in turn, rolled about their own axis (a spruce shoot is a brush, green all round)
      const d = norm(add(add(a.t, out, sd * (0.55 + 0.5 * rnd())), Y, -0.12 - 0.2 * rnd()));
      g.card(a.p, d, norm(add(Y, out, g.jit(1.5))), l, 0.25 + 0.65 * t, 0.45 + 0.55 * t, phase, 0.12 + 0.2 * rnd(), true);
      // and shoots that hang from the bough in a curtain (the comb of a Norway spruce), turned any way about the vertical
      if (rnd() < P.hang) {
        const q = rnd() * 6.28;
        g.card(add(a.p, Y, 0.04), norm([a.t[0] * 0.45 + g.jit(0.5), -1, a.t[2] * 0.45 + g.jit(0.5)]), [Math.cos(q), 0.2, Math.sin(q)], l * (0.65 + 0.45 * rnd()), 0.4 + 0.5 * t, 0.6 + 0.4 * t, phase, 0);
      }
      sd = -sd;
    }
    const e = along(pts, 0.96);
    g.card(e.p, norm(add(e.t, Y, -0.15)), add(Y, cross(e.t, Y), g.jit(1.2)), sl * 0.7, 0.9, 1, phase, 0.2);
  };
  // whorls, plus weaker boughs between them; here and there a bough or a whole whorl is gone
  let az = rnd() * 6.28;
  for (let y = g.cbH; y < top; y += P.whorl * (0.75 + 0.5 * rnd()) * (1 - 0.4 * (y / H))) {
    const n = Math.max(3, Math.round(P.per * (1 - 0.3 * y / H))), strong = rnd() < 0.12 ? 0.6 : 1;
    for (let j = 0; j < n; j++) if (rnd() > 0.09) bough(y, az + (j / n) * 6.283 + g.jit(0.6), strong, true);
    for (let j = 0; j < P.inter; j++) bough(y + P.whorl * (0.3 + 0.4 * rnd()), rnd() * 6.28, 0.62, false);
    az += 0.7 + rnd() * 0.6;
  }
  // the leader: crossed upright sprays; where wind or snow broke it, a bough below has turned up to take its place
  const tip = (p, l) => { for (let k = 0; k < 3; k++) { const a = k * 2.1 + rnd(); g.card(p, norm([g.jit(0.12), 1, g.jit(0.12)]), [Math.cos(a), 0, Math.sin(a)], l * (1 - 0.2 * k), 0.9, 1, 0.3, 0); } };
  if (P.broken) for (const [a, l] of [[wild, 1.4], [wild + 2.6, 0.6]]) {
    const pts = g.curve(g.centre(top - 0.4), [Math.cos(a) * 0.4, 0.9, Math.sin(a) * 0.4], l, 0, 0.35, 3);
    g.tube(pts, [0.04, 0.03, 0.02, 0.01], 3, 0.4, 0.8, 0.3);
    for (let t = 0.1; t < 1; t += 0.18) tip(along(pts, t).p, 0.6);
  } else tip(g.centre(H * 0.94), Math.max(0.5, H * 0.06));
  // dead boughs below the live crown: bare, grey, some with lichen-hung twigs
  if (P.dead > 0) for (let y = 1.2 + rnd(); y < g.cbH + 1; y += 0.4 + rnd() * 0.4) {
    for (let j = 0; j < 3; j++) {
      if (rnd() > P.dead * 0.8) continue;
      const a = rnd() * 6.28, L = (0.4 + 1.3 * rnd()) * (0.5 + 0.5 * y / g.cbH), th = 1.7 + rnd() * 0.5;
      const dir = [Math.cos(a) * Math.sin(th), Math.cos(th), Math.sin(a) * Math.sin(th)], pts = g.curve(g.centre(y), dir, L, 0.15, 0, 2);
      g.tube(pts, [0.02, 0.012, 0.004], 3, 0, 0.2, rnd());
      if (rnd() < 0.6) g.card(along(pts, 0.4).p, norm(add(dir, Y, g.jit(0.5))), [g.jit(1), 1, g.jit(1)], L * 0.9, 0.1, 0.2, rnd(), 0.05, false, false, FOLIAGE.DEAD);
    }
  }
}

// ---- broadleaves, pines and shrubs: masses, clumps, sprays -------------------------------------------------------
function growCrown(g) {
  const { P, rnd, H } = g, shrub = P.kind === 'shrub', cb = g.cbH, card0 = CARD_M[P.layer] * P.spray;
  // the masses of the crown: ellipsoids { c, r, ry }. A tree's go up and around it, one to a limb; a thicket's stand
  // side by side on the ground, each stem as high as its age.
  const M = [];
  let az = rnd() * 6.28;
  for (let i = 0; i < P.masses; i++) {
    const u = (i + rnd()) / P.masses;
    if (shrub) {
      const x = 2 * u - 1, h = H * (0.4 + 0.6 * rnd()) * (1 - 0.35 * x * x), r = Math.min(P.depth, 0.3 * h + 0.3) * (0.7 + 0.5 * rnd());
      M.push({ c: [x * (P.R - r), h * 0.42, g.jit(2 * (P.depth - r * 0.5))], r, ry: h * 0.6, on: [] });
    } else {
      az += 2.4 + g.jit(1);
      const y = cb + (H - cb) * (0.03 + 0.92 * u), er = P.R * profile(P, u), r = P.mr * P.R * (0.7 + 0.6 * rnd()) * (0.45 + 0.55 * er / P.R);
      const c = g.centre(y), d = Math.max(0, er - r * 0.75) * (0.75 + 0.4 * rnd());
      M.push({ c: [c[0] + Math.cos(az) * d, Math.min(y, H - r * P.flat), c[2] + Math.sin(az) * d], r, ry: r * P.flat, on: [] });
    }
  }
  // clumps: points on each mass's skin, a spacing apart, none buried in the next mass
  let clumps = 0;
  for (const m of M) {
    for (let tries = Math.round(60 * m.r * (m.r + 2 * m.ry) / (P.clump * P.clump)); tries > 0; tries--) {
      const y = 1 - 1.75 * rnd(), a = rnd() * 6.28, h = Math.sqrt(1 - y * y), k = 0.55 + 0.47 * Math.sqrt(rnd()), w = [Math.cos(a) * h, y, Math.sin(a) * h];
      const p = [m.c[0] + w[0] * m.r * k, m.c[1] + y * m.ry * k, m.c[2] + w[2] * m.r * k];
      const near = (c, r, ry) => ((p[0] - c[0]) ** 2 + (p[2] - c[2]) ** 2) / (r * r) + (p[1] - c[1]) ** 2 / (ry * ry) < 1;
      if (p[1] > 0.1 && !m.on.some((q) => near(q.p, P.clump, P.clump)) && !M.some((o) => o !== m && near(o.c, 0.6 * o.r, 0.6 * o.ry))) m.on.push({ p, w });
    }
    clumps += m.on.length;
  }
  // the stem, wandering a little more at every fork
  const top = cb + (H - cb) * (P.lead || 0), stem = [], phase0 = rnd();
  if (!shrub) {
    for (let y = -0.5, wx = 0, wz = 0; y < top + 0.8; y += 0.9) { if (y > cb) { wx += g.jit(0.3); wz += g.jit(0.3); } const c = g.centre(Math.max(0, y)); stem.push([c[0] + wx, y, c[2] + wz]); }
    g.tube(stem, stem.map(([, y]) => P.TR * Math.max(0.12, 1 - 0.9 * Math.max(0, y / top) ** 1.2)), 10, 0, 0.25, phase0, CODE.BARK, 6, P.flare);
  }
  for (const m of M) {
    if (!m.on.length) continue;
    // a limb leaves the stem below its mass, climbs, and levels out into it
    const from = shrub ? [m.c[0] * 0.8 + g.jit(0.3), -0.05, m.c[2] * 0.6] : null, reach = Math.hypot(m.c[0], m.c[2]);
    const foot = from || along(stem, Math.min(0.97, (Math.max(cb * 0.75, m.c[1] - reach * P.rise - 0.4) + 0.5) / (top + 0.9))).p;
    const bow = shrub ? [foot[0], m.c[1], foot[2]] : [foot[0] + (m.c[0] - foot[0]) * 0.55 + g.jit(0.5), foot[1] + (m.c[1] - foot[1]) * (P.rise > 1 ? 0.6 : 0.4), foot[2] + (m.c[2] - foot[2]) * 0.55 + g.jit(0.5)];
    const pts = [0, 0.25, 0.5, 0.75, 1].map((t) => [0, 1, 2].map((k) => foot[k] * (1 - t) ** 2 + 2 * bow[k] * t * (1 - t) + m.c[k] * t * t));
    const r0 = P.TR * (shrub ? 0.8 : Math.min(0.62, Math.pow(m.on.length / clumps, 1 / 2.2) * 1.3)), phase = rnd();
    g.tube(pts, [1, 0.8, 0.62, 0.45, 0.25].map((k) => Math.max(0.006, r0 * k)), r0 > 0.06 ? 6 : r0 > 0.02 ? 4 : 3, shrub ? 0 : 0.2, 0.55, phase, r0 > 0.06 ? CODE.BARK : CODE.TWIG, r0 > 0.03 ? 4 : 0);
    for (const { p, w } of m.on) {
      // (every other clump shows its twig: the rest lie behind leaves)
      if (rnd() < 0.5) { const a = along(pts, 0.5 + 0.45 * rnd()).p; g.tube([a, [(a[0] + p[0]) / 2 + g.jit(0.2), (a[1] + p[1]) / 2 + 0.12, (a[2] + p[2]) / 2 + g.jit(0.2)], p], [Math.max(0.005, r0 * 0.16), Math.max(0.004, r0 * 0.1), 0.003], 3, 0.55, 0.85, phase); }
      for (let k = Math.floor(P.cards * (0.7 + 0.6 * rnd()) + rnd()); k > 0; k--) {
        const a = rnd() * 6.28, tip = rnd() < 0.45, l = card0 * (0.72 + 0.4 * rnd()), t = P.toss;
        const d = norm([w[0] + Math.cos(a) * 0.8, P.pitch + 0.35 * w[1] + g.jit(t), w[2] + Math.sin(a) * 0.8]);
        g.card(add(add(p, d, -l * (tip ? 0.1 : 0.45)), [g.jit(1), g.jit(0.7), g.jit(1)], P.clump * 0.6), d, [w[0] * 0.4 + g.jit(t), 1, w[2] * 0.4 + g.jit(t)], l, 0.8, 1, (phase + 0.12 * rnd()) % 1, 0.05 + 0.12 * rnd(), false, tip);
      }
    }
  }
}

function growFern(g) {
  const { P, rnd } = g;
  for (let k = 0; k < P.fronds; k++) {
    const a = (k / P.fronds) * 6.28 + rnd() * 0.5, el = 0.55 + 0.6 * rnd();
    g.card([Math.cos(a) * 0.05, 0.02, Math.sin(a) * 0.05], [Math.cos(a) * Math.cos(el), Math.sin(el), Math.sin(a) * Math.cos(el)], [g.jit(0.3), 1, g.jit(0.3)], P.H * (0.9 + 0.5 * rnd()), 0.2, 1, rnd(), 0.4 + 0.3 * rnd(), true);
  }
}
// Fallen trunk along x with sawn or broken ends; the stump and rock are similar small solids (both levels: the same
// solid with fewer sides).
function growLog(g) {
  const { P, rnd } = g;
  const L = P.R * 2, r0 = P.TR;
  const pts = [], rads = [];
  for (let i = 0; i <= 4; i++) { const t = i / 4; pts.push([(t - 0.5) * L, r0 * 0.82 + 0.05 * Math.sin(t * 3 + rnd()), g.jit(0.12)]); rads.push(r0 * (1 - 0.25 * t)); }
  g.tube(pts, rads, 9, 0, 0, 0, CODE.BARK, 6);
  for (const [mb, sides] of [[g.mb, 9], [g.mr, 6]]) for (const [i, sg] of [[0, -1], [4, 1]]) {
    capFan(mb, pts[i][0], pts[i][1], pts[i][2], [sg, 0, 0], sides, 0.7, (a) => [pts[i][0], pts[i][1] + Math.cos(a) * rads[i], pts[i][2] + Math.sin(a) * rads[i]]);
  }
}
function growStump(g) {
  const { P } = g, ct = g.centre(P.H);
  g.trunk(P.H, P.TR, 10, 6, 4, true);
  for (const [mb, sides] of [[g.mb, 10], [g.mr, 6]]) capFan(mb, ct[0], P.H, ct[2], Y, sides, 0.8, (a) => [ct[0] + Math.cos(a) * P.TR * 0.88, P.H, ct[2] + Math.sin(a) * P.TR * 0.88]);
}
function growRock(g) {
  const { P, rnd } = g;
  const k = [rnd() * 6, rnd() * 6, rnd() * 6];
  for (const [mb, nu, nv] of [[g.mb, 14, 8], [g.mr, 8, 5]]) {
    const b0 = mb.vcount;
    for (let j = 0; j <= nv; j++) for (let i = 0; i <= nu; i++) {
      const th = (j / nv) * Math.PI, ph = (i / nu) * Math.PI * 2;
      const d = [Math.sin(th) * Math.cos(ph), Math.cos(th), Math.sin(th) * Math.sin(ph)];
      const n = 1 + 0.16 * Math.sin(d[0] * 3.1 + k[0]) * Math.sin(d[1] * 2.7 + k[1]) + 0.1 * Math.sin(d[2] * 5.3 + k[2]) + 0.05 * Math.sin(d[0] * 9 + d[2] * 7);
      const p = [d[0] * P.R * n, Math.max(-0.25, d[1] * P.H * n), d[2] * P.R * 0.8 * n];
      mb.v(p[0], p[1], p[2], d, i / nu * 3, j / nv * 2, 0.55 + 0.45 * Math.max(0, d[1] + 0.3), 0, 0, 0.5, CODE.ROCK);
    }
    gridQuads(mb, b0, nv, nu);
  }
}

// ---- the light in the crown --------------------------------------------------------------------------------------
// The leaves are laid out in a grid of cells, and from every cell that holds a vertex rays go out all round through the
// leaf area on their way (Beer's law, with leaves at every angle: half their area counts, Ross 1981). The share of the
// sky they reach is the vertex's occlusion; the mean of the open directions is where its light comes from, the normal the
// leaves are blended toward. So every mass, tier and gap of a crown is modelled by light and shade at its own scale.
const RAYS = Array.from({ length: 22 }, (_, i) => { const y = 1 - (i + 0.5) / 11, r = Math.sqrt(1 - y * y), a = i * 2.39996; return [Math.cos(a) * r, y, Math.sin(a) * r]; });
const COVER = 0.42;                                  // share of a card its leaves cover
function bakeLight({ mb, mr }) {
  const lo = mb.min.map((v) => v - 0.01), size = mb.max.map((v, k) => v - lo[k] + 0.02), cell = Math.cbrt(size[0] * size[1] * size[2] / 14000);
  const [nx, ny, nz] = size.map((v) => Math.ceil(v / cell) + 1), area = new Float32Array(nx * ny * nz);
  const f = mb.f32, idx = mb.idx, leafy = (m, i) => m.i16[i * 16 + 9] >= CODE.LEAF * 512;
  const at = (x, y, z) => Math.floor((y - lo[1]) / cell) * nx * nz + Math.floor((z - lo[2]) / cell) * nx + Math.floor((x - lo[0]) / cell);
  for (let t = 0; t < mb.icount; t += 3) {
    if (!leafy(mb, idx[t])) continue;
    const a = idx[t] * 8, b = idx[t + 1] * 8, c = idx[t + 2] * 8;
    const ux = f[b] - f[a], uy = f[b + 1] - f[a + 1], uz = f[b + 2] - f[a + 2], vx = f[c] - f[a], vy = f[c + 1] - f[a + 1], vz = f[c + 2] - f[a + 2];
    const s = Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx) / 6;
    for (let e = 0; e < 3; e++) { const i = idx[t + e] * 8, j = idx[t + (e + 1) % 3] * 8; area[at((f[i] + f[j]) / 2, (f[i + 1] + f[j + 1]) / 2, (f[i + 2] + f[j + 2]) / 2)] += s; }
  }
  // optical depth per step of one cell
  const k = 0.5 * COVER / (cell * cell), light = [];
  const probe = (i) => {
    if (light[i]) return light[i];
    const y0 = Math.floor(i / (nx * nz)), z0 = Math.floor((i % (nx * nz)) / nx), x0 = i % nx;
    let sky = 0, up = 0, sx = 0, sy = 0.25, sz = 0;
    for (const [dx, dy, dz] of RAYS) {
      let tau = area[i] * k * 0.35;
      for (let q = 1; tau < 5; q++) {
        const x = x0 + dx * q + 0.5, y = y0 + dy * q + 0.5, z = z0 + dz * q + 0.5;
        if (x < 0 || y < 0 || z < 0 || x >= nx || y >= ny || z >= nz) break;
        tau += area[((y | 0) * nz + (z | 0)) * nx + (x | 0)] * k;
      }
      const T = Math.exp(-tau), w = dy > 0 ? 1 : 0.4;
      if (dy > 0) { up++; sky += T; }
      sx += dx * T * w; sy += dy * T * w; sz += dz * T * w;
    }
    const l = Math.hypot(sx, sy, sz) || 1;
    return light[i] = [sky / up, sx / l, sy / l, sz / l];
  };
  for (const m of [mb, mr]) for (let i = 0; i < m.vcount; i++) {
    // (the reduced level's cards are larger and may reach past the grid)
    const c = (q) => Math.min(lo[q] + size[q] - 0.01, Math.max(lo[q], m.f32[i * 8 + q])), v = probe(at(c(0), c(1), c(2)));
    m.u8[i * 32 + 28] *= 0.06 + 0.94 * v[0];
    if (leafy(m, i)) for (let q = 0; q < 3; q++) m.i16[i * 16 + 6 + q] = v[q + 1] * 32767;
  }
}

const GROW = { conifer: growConifer, crown: growCrown, shrub: growCrown, fern: growFern, log: growLog, stump: growStump, rock: growRock };

// Builds both LODs of every type for an environment into one mesh. Returns { mb, types: [{ ranges: [lod0, lod1],
// bounds: { rh, y0, y1, prof }, P, def }] } plus a unit quad (indices 0..3) for impostors at quadFirst and the hull.
// The result depends only on the environment, so the last one is kept (trimmed to size, about 11 MB) for the next
// world; callers only read it.
let cached = null;
// (a job: core/pieces.js)
function* growVegetation(env) {
  if (cached?.env !== env) cached = { env, veg: yield* grow(env) };
  return cached.veg;
}
function* grow(env) {
  const defs = ENV_TYPES[env];
  const mb = new VegBuilder(400000, 1200000);
  // impostor quad first, so its vertex indices are 0..3
  for (let i = 0; i < 4; i++) mb.v(i & 1, i >> 1, 0, Y, 0, 0, 1, 0, 0, 0, 0);
  const quadFirst = mb.icount; mb.tri(0, 1, 3); mb.tri(0, 3, 2);
  const types = [];
  for (const def of defs) {
    const P = { ...S[def.sp], ...def.var };
    const g = new Grower(P);
    GROW[P.kind](g);
    yield;
    if (P.layer !== undefined) bakeLight(g);
    const src = g.mb, f = src.f32;
    let rh = 0;
    for (let i = 0; i < src.vcount * 8; i += 8) rh = Math.max(rh, f[i] * f[i] + f[i + 2] * f[i + 2]);
    const bounds = { rh: Math.sqrt(rh) * 1.02, y0: Math.max(src.min[1], -0.3), y1: src.max[1] + 0.05 };
    // the crown's outline for the impostor hull (shaders.js vs_imp): at each of its rows in a side view, the widest
    // the mesh reaches within a row's spacing above and below, as a share of the hull's half width (so the straight
    // edges between rows enclose it), plus a margin
    const hx = bounds.rh * 1.03 + 0.05, hy = 0.5 * (bounds.y1 - bounds.y0) * 1.03 + 0.05, cy = (bounds.y0 + bounds.y1) / 2;
    const wide = new Float32Array(IMP.ROWS + 1);
    for (let i = 0; i < src.vcount * 8; i += 8) {
      const row = ((f[i + 1] - cy) / hy + 1) / 2 * IMP.ROWS, w = f[i] * f[i] + f[i + 2] * f[i + 2];
      for (let r = Math.max(0, Math.ceil(row - 1)); r <= Math.min(IMP.ROWS, row + 1); r++) wide[r] = Math.max(wide[r], w);
    }
    const prof = Array.from(wide, (w) => Math.min(1, Math.sqrt(w) / hx + 0.06));
    bounds.prof = prof;
    // Linear fit through the lower trunk. The six envelope radii leave
    // two unused floats in the impostor type for this signed slope.
    const h = 0.23 * bounds.y1;
    const foot = g.centre(h);
    bounds.stem = def.imp && P.kind !== 'shrub' ? [foot[0] / h, foot[2] / h] : [0, 0];
    const ranges = [appendInto(mb, g.mb), appendInto(mb, g.mr)];
    types.push({ def, P, ranges, bounds });
    yield;
  }
  // the impostor hull: 3 x (IMP.ROWS + 1) vertex ids (the impostor pipeline reads no vertex buffer)
  const hullFirst = mb.icount;
  for (let r = 0; r < IMP.ROWS; r++) for (let c = 0; c < 2; c++) {
    const a = r * 3 + c;
    mb.tri(a, a + 1, a + 4); mb.tri(a, a + 4, a + 3);
  }
  // copy out of the builder's growth capacity
  const out = new VegBuilder(mb.vcount, mb.icount);
  out.u8.set(mb.vertexData); out.idx.set(mb.indexData);
  out.vcount = mb.vcount; out.icount = mb.icount; out.min = mb.min; out.max = mb.max;
  return { mb: out, types, quadFirst, hull: { first: hullFirst, count: mb.icount - hullFirst } };
}

export { growVegetation };
