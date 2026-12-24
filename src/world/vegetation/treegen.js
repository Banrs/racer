// Procedural trees and undergrowth. Every plant is grown from its species parameters:
//  - conifers (spruce, fir, larch, pine): a tapered trunk with a root flare and whorls of curved primary branches
//    carrying needle sprays as cards, with dead branches low in the stand and a leader (the architecture of Weber &
//    Penn, "Creation and Rendering of Realistic Trees", SIGGRAPH 1995: stem levels with their own curvature, splits
//    and child counts);
//  - broadleaves and shrubs (oak, beech, sweet chestnut, poplar, hedgerow, bushes): a skeleton grown by space
//    colonisation (Runions, Lane & Prusinkiewicz, "Modeling Trees with a Space Colonization Algorithm", Eurographics
//    Workshop on Natural Phenomena 2007) toward attraction points filling the species' crown envelope, branch radii by
//    the pipe model (Shinozaki et al. 1964: the cross-section of a branch carries those of the twigs above it,
//    r^n = sum r_i^n, n = 2.5 within Runions' 2..3), and leaf-cluster cards on the outer shoots, their planes turned
//    toward the light.
// Each type is built at two levels of detail that share one layout: the reduced level is a fixed random subset of the
// full level's cards, each survivor enlarged to keep the foliage's projected area (density thinning, as Ghost of
// Tsushima's grass and Horizon Zero Dawn's vegetation drop a fixed fraction rather than swap in another arrangement:
// Wohllaib, GDC 2021; Gilbert, GDC 2017), and the branches above a radius. So a tree changing level keeps every
// branch and cluster where it was. The far level is an impostor baked from the full mesh.
//
// Vertex (standard 32-byte layout): position (tree-local m), normal.xyz = crown normal (foliage: the crown as a
// volume; bark: surface), normal.w = material code * 512 / 32767, uv (card or bark), colour r = ambient occlusion,
// g = flex (0 at the trunk .. 1 at a branch tip), b = branch phase, a = card random. Cards are wound so their front
// face is the upper (adaxial) side of the leaves drawn on them (the shader shades the underside paler).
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
// H height, TR trunk radius at breast height, R crown radius at its widest, cb crown base (share of H; below it the
// stem is bare or carries dead branches). Conifers: whorl spacing (m), per branches per whorl, ang0/ang1 branch
// angle from vertical at the crown base / top, droop/upturn bend of the primaries, bare inner share of each branch,
// shell its leafy outer length (m), hang: share of hanging sprays under the branches, gap: shoot spacing along a
// branch (card lengths), dup: share of shoots with a second spray along the bough, roll: largest roll of a spray
// about its axis (rad), tubeSides/tubeMin: the primaries' wood (sides, shortest branch drawn). Broadleaves: pts attraction points per m^3 of crown, D node
// length, trop tropism (upward pull per step: high in the fastigiate Lombardy poplar), cpn cards per leafy node, lead:
// how far up the crown the stem runs as one (oak forks low, beech and poplar hardly).
// spray: card length in multiples of the layer's CARD_M (its leaves at their measured size). keep: share of the
// cards in the reduced level.
// Sizes: Norway spruce 25-35 m in closed stands, silver fir similar, European larch 25-35 m with a sparse crown,
// maritime pine 20-30 m with a high flat crown, pedunculate oak 20-30 m (open-grown crowns as wide as tall), beech
// 25-35 m with a dense domed crown, sweet chestnut 20-30 m, Lombardy poplar 25-30 m and 3-4 m wide (Johnson & More,
// "Collins Tree Guide", 2004); stand heights here are the young-mature stands of a managed forest, a little lower.
// Conifer crowns, measured (the near forest edge must read as dense as the real one from the track):
//  - whorl: a spruce, fir or larch leader leaves one whorl a year, so the spacing is the height growth. A 25 m spruce
//    or fir of a good montane site is some 70-80 years old (yield tables, e.g. Assmann & Franz 1963), 0.3-0.35 m a
//    year; old subalpine spruce grows slower (25-34 m at 150-270 years: Nikolova et al., "Changes in root-shoot
//    allometric relations in Alpine Norway spruce trees after strip cutting", Frontiers in Plant Science 12, 2021);
//    larch, a pioneer, faster. (Spacing of 0.72-0.9 m would leave the crowns in a few see-through tiers.)
//  - shell: only the outer part of each branch carries needles: Norway spruce keeps 6-7 needle cohorts (Reich et
//    al., Tree Physiology 16, 1996) to about 12 (Niinemets & Lukjanova 2003), times a tip extension of some 0.15-0.2
//    m a year (estimate), so the outer 1.0-1.5 m; inside, bare wood. Larch's needle rosettes sit on short shoots that
//    live for years along the branch, so more of it is leafy.
//  - roll: a spruce shoot is a bottle-brush with needles all round, so the card that stands for it takes any roll
//    about its axis (seen from the side as often as from above); fir's pectinate shoots are flatter (Farjon 2010).
//  - gap (shoot spacing along a branch, in card lengths) and dup sets the foliage per tree: projected needle area
//    from the per-tree models of Dirnberger et al., "Is leaf area of Norway spruce and European larch affected by
//    mixture proportion and stand density?", Annals of Forest Science 74, 2017 (spruce, dbh 30 cm: ~145 m2 inside a
//    fully stocked stand, ~290 m2 for an edge tree with its longer crown and half the stocking; larch ~115 m2),
//    as card area through the shoot silhouette to total needle area ratio (~0.15: Stenberg, Linder & Smolander, Tree
//    Physiology 15, 1995) and total to projected needle area (2.2-4.0: Sellin 2000): opaque card area ~0.8 x the
//    projected needle area. With Beer's law through the crown (branch clumping 0.8) a crown seen from the side is
//    52-60% opaque inside a stand and 64-72% at an edge. The cards are more clumped than needles (they overlap at
//    the branches), so the edge trees carry a little more than the leaf area to reach that opacity (measured side
//    opacity: interior spruce 56-59%, edge 64%; fir 50% and 54%; larch 34-35%).
//  - cb: live crown ratio. Inside the stand 0.70-0.74 here (Nikolova et al. 2021 measured 62-75% for subalpine
//    spruce); trees along a long-standing edge are open-grown on that side and keep live branches nearly to the
//    ground (0.9-0.93 here).
const S = {
  spruce: { kind: 'conifer', H: 25, TR: 0.32, R: 3.6, cb: 0.1, whorl: 0.34, per: 5, inter: 2, ang0: 1.8, ang1: 1.05, droop: 0.5, upturn: 0.42,
    layer: FOLIAGE.SPRUCE, spray: 1.08, sprayAng: 0.75, bare: 0.14, hang: 0.75, profile: 'cone', nUp: 0.55, flare: 0.55, bark: [0.6, 0.55, 0.52], dead: 1, keep: 0.3, gap: 0.5, dup: 0.1, tubeSides: 3, tubeMin: 0.8, shell: 1.3, roll: 1.3 },
  fir: { kind: 'conifer', H: 24, TR: 0.34, R: 3.3, cb: 0.12, whorl: 0.34, per: 5, inter: 1, ang0: 1.68, ang1: 1.2, droop: 0.12, upturn: 0.1,
    layer: FOLIAGE.FIR, spray: 1.05, sprayAng: 1.1, bare: 0.2, hang: 0.0, profile: 'fir', nUp: 0.7, flare: 0.45, bark: [0.72, 0.72, 0.72], dead: 1, keep: 0.3, gap: 0.3, dup: 0.1, tubeSides: 3, tubeMin: 0.8, shell: 1.4, roll: 1.0 },
  larch: { kind: 'conifer', H: 23, TR: 0.3, R: 3.4, cb: 0.18, whorl: 0.45, per: 4, inter: 2, ang0: 1.75, ang1: 1.0, droop: 0.42, upturn: 0.45,
    layer: FOLIAGE.LARCH, spray: 1.1, sprayAng: 0.65, bare: 0.12, hang: 0.45, profile: 'larch', nUp: 0.5, flare: 0.6, bark: [0.78, 0.55, 0.46], dead: 0.6, keep: 0.3, gap: 0.4, dup: 0.1, tubeSides: 3, tubeMin: 0.8, shell: 2.0, roll: 1.2 },
  pine: { kind: 'pine', H: 23, TR: 0.29, R: 4.2, cb: 0.6, whorl: 1.25, per: 3, ang0: 1.43, ang1: 0.98, droop: 0.12, upturn: 0.21,
    layer: FOLIAGE.PINE, spray: 1.15, profile: 'umbrella', nUp: 0.8, flare: 0.35, bark: [0.88, 0.6, 0.47], keep: 0.3 },
  oak: { kind: 'broad', H: 17, TR: 0.42, R: 7.2, cb: 0.24, layer: FOLIAGE.OAK, spray: 1.0, pts: 2.9, D: 0.5, trop: 0.02, cpn: 5.4, lead: 0.42, lumps: 0.22,
    profile: 'oak', nUp: 0.6, flare: 0.45, bark: [0.62, 0.6, 0.57], keep: 0.3, shell: 0.55 },
  beech: { kind: 'broad', H: 24, TR: 0.36, R: 5.4, cb: 0.34, layer: FOLIAGE.BEECH, spray: 1.0, pts: 3.1, D: 0.5, trop: 0.12, cpn: 5.6, lead: 0.7, lumps: 0.2,
    profile: 'beech', nUp: 0.6, flare: 0.4, bark: [0.85, 0.86, 0.84], keep: 0.3, shell: 0.6 },
  chestnut: { kind: 'broad', H: 19, TR: 0.45, R: 6.6, cb: 0.26, layer: FOLIAGE.CHESTNUT, spray: 1.0, pts: 2.6, D: 0.5, trop: 0.06, cpn: 5.4, lead: 0.58, lumps: 0.24,
    profile: 'dome', nUp: 0.6, flare: 0.5, bark: [0.6, 0.56, 0.52], keep: 0.3, shell: 0.55 },
  poplar: { kind: 'broad', H: 26, TR: 0.36, R: 2.2, cb: 0.06, layer: FOLIAGE.POPLAR, spray: 1.0, pts: 9, D: 0.4, trop: 0.45, cpn: 6, lead: 0.85, lumps: 0.1,
    profile: 'column', nUp: 0.45, flare: 0.5, bark: [0.75, 0.74, 0.68], keep: 0.3, shell: 0.5 },
  hedge: { kind: 'shrub', H: 3.4, TR: 0.05, R: 2.1, cb: 0.0, layer: FOLIAGE.HEDGE, spray: 1.0, pts: 40, D: 0.17, trop: 0.05, cpn: 1.7, stems: 7, lumps: 0.18,
    profile: 'ellipse', nUp: 0.5, flare: 0, bark: [0.6, 0.55, 0.5], keep: 0.45, shell: 0.5 },
  bush: { kind: 'shrub', H: 1.3, TR: 0.025, R: 0.85, cb: 0.0, layer: FOLIAGE.BUSH, spray: 0.8, pts: 260, D: 0.09, trop: 0.05, cpn: 1.8, stems: 5, lumps: 0.15,
    profile: 'ellipse', nUp: 0.5, flare: 0, bark: [0.6, 0.5, 0.42], keep: 0.5, shell: 0.5 },
  bramble: { kind: 'shrub', H: 1.1, TR: 0.02, R: 1.0, cb: 0.0, layer: FOLIAGE.HEDGE, spray: 0.8, pts: 260, D: 0.09, trop: -0.05, cpn: 2, stems: 6, lumps: 0.15,
    profile: 'ellipse', nUp: 0.5, flare: 0, bark: [0.5, 0.38, 0.34], keep: 0.5, shell: 0.5 },
  fern: { kind: 'fern', H: 0.85, R: 0.9, layer: FOLIAGE.FERN, fronds: 11, nUp: 0.75, keep: 0.55 },
  log: { kind: 'log', H: 0.6, R: 3.5, TR: 0.27, bark: [0.66, 0.6, 0.55] },
  stump: { kind: 'stump', H: 0.55, R: 0.5, TR: 0.33, bark: [0.66, 0.6, 0.55] },
  rock: { kind: 'rock', H: 0.9, R: 1.2 },
};

// Types per environment. var: overrides on the species (variants: forest-grown, open-grown, young, leaning ...).
// lod: [full->impostor], or without one [full->reduced, reduced->cull], in metres at 1080p / 55 degrees; imp: has an impostor;
// shadow: furthest shadow cascade it casts into (0..3). (New types go at the end: trees.js places by index.)
const T_TREE = { lod: [70], imp: true, shadow: 3 };
const T_SMALL = { lod: [16, 70], imp: false, shadow: 1 };
const T_PROP = { lod: [30, 95], imp: false, shadow: 1 };
const ENV_TYPES = {
  alpine: [
    { sp: 'spruce', var: { cb: 0.3, seed: 11 }, ...T_TREE, role: 'forest' },
    { sp: 'spruce', var: { cb: 0.07, R: 3.9, seed: 23, dead: 0, gap: 0.3 }, ...T_TREE, role: 'edge' },
    { sp: 'spruce', var: { cb: 0.26, H: 21, R: 3.0, seed: 37, lean: 0.03 }, ...T_TREE, role: 'forest' },
    { sp: 'fir', var: { cb: 0.28, seed: 41 }, ...T_TREE, role: 'forest' },
    { sp: 'fir', var: { cb: 0.08, H: 20, R: 3.2, seed: 53, dead: 0, gap: 0.22 }, ...T_TREE, role: 'edge' },
    { sp: 'larch', var: { cb: 0.28, seed: 61 }, ...T_TREE, role: 'forest' },
    { sp: 'larch', var: { cb: 0.1, H: 19, R: 3.8, seed: 71, dead: 0, gap: 0.3 }, ...T_TREE, role: 'edge' },
    { sp: 'spruce', var: { H: 3.4, TR: 0.05, R: 1.15, cb: 0.02, whorl: 0.26, per: 6, inter: 0, spray: 0.7, bare: 0.05, hang: 0.3, dead: 0, flare: 0.2, bark: [0.55, 0.5, 0.48], seed: 83, gap: 0.3, dup: 0.5 }, lod: [20, 90], imp: false, shadow: 2, role: 'sapling' },
    { sp: 'bush', var: { seed: 91 }, ...T_SMALL, role: 'bush' },
    { sp: 'fern', var: { seed: 97 }, ...T_SMALL, lod: [14, 55], role: 'fern' },
    { sp: 'log', var: { seed: 101 }, ...T_PROP, role: 'log' },
    { sp: 'stump', var: { seed: 103 }, ...T_PROP, role: 'stump' },
    { sp: 'rock', var: { seed: 107 }, ...T_PROP, lod: [30, 130], role: 'rock' },
    // beech in the montane mixed forest of the northern Alps' lower slopes (the fir-beech-spruce woods of 600-1400 m,
    // Ellenberg, "Vegetation Ecology of Central Europe", 1988)
    { sp: 'beech', var: { seed: 109, H: 22, R: 4.6, cb: 0.4 }, ...T_TREE, role: 'beech' },
    { sp: 'beech', var: { seed: 113, H: 17, R: 5.25, cb: 0.15, lean: 0.052, lumps: 0.25 }, ...T_TREE, role: 'beechEdge' },
  ],
  country: [
    { sp: 'pine', var: { seed: 211, cb: 0.48, lean: 0.045 }, ...T_TREE, role: 'forest' },
    { sp: 'pine', var: { seed: 223, H: 24, cb: 0.59, lean: 0.053, R: 4.3 }, ...T_TREE, role: 'forest' },
    { sp: 'pine', var: { seed: 227, H: 15, cb: 0.21, R: 3.5, TR: 0.19, lean: 0.083 }, ...T_TREE, role: 'edge' },
    { sp: 'oak', var: { seed: 229, H: 15.4, R: 7.6, lean: 0.065, cb: 0.195, lumps: 0.29 }, ...T_TREE, role: 'field' },
    { sp: 'oak', var: { seed: 233, H: 19, R: 5.5, cb: 0.4 }, ...T_TREE, role: 'broad' },
    { sp: 'poplar', var: { seed: 239 }, ...T_TREE, role: 'poplar' },
    { sp: 'hedge', var: { seed: 241 }, ...T_TREE, lod: [56], role: 'hedge' },
    { sp: 'hedge', var: { seed: 251, H: 4.6, R: 2.6, layer: FOLIAGE.OAK, spray: 0.8, cpn: 1 }, ...T_TREE, lod: [56], role: 'hedge' },
    { sp: 'bramble', var: { seed: 257 }, ...T_SMALL, role: 'bush' },
    { sp: 'fern', var: { seed: 263, fronds: 9, H: 0.95 }, ...T_SMALL, lod: [14, 55], role: 'fern' },
    { sp: 'log', var: { seed: 269, TR: 0.22 }, ...T_PROP, role: 'log' },
    { sp: 'stump', var: { seed: 271, TR: 0.28 }, ...T_PROP, role: 'stump' },
    // the Sarthe's broadleaf woods: oak with beech (the Forest of Bercé), sweet chestnut on the acid sands, often as
    // standards over coppice, and chestnut and oak as hedgerow trees (bocage)
    { sp: 'beech', var: { seed: 277 }, ...T_TREE, role: 'broad' },
    { sp: 'chestnut', var: { seed: 281, H: 18, R: 5.4, cb: 0.34 }, ...T_TREE, role: 'broad' },
    { sp: 'chestnut', var: { seed: 283, R: 6.45, H: 18, lean: 0.068, cb: 0.21, lumps: 0.28 }, ...T_TREE, role: 'field' },
  ],
};

function profile(P, u) {
  switch (P.profile) {
    case 'cone': return Math.pow(1 - u, 0.92) * (0.82 + 0.18 * Math.min(1, u / 0.06));
    case 'fir': return Math.pow(1 - u, 0.72) * (0.85 + 0.15 * Math.min(1, u / 0.08));
    case 'larch': return Math.pow(1 - u, 0.85);
    case 'umbrella': return Math.pow(Math.sin(Math.PI * (0.18 + 0.72 * u)), 0.6);
    case 'column': return Math.pow(Math.sin(Math.PI * Math.min(1, u * 1.04)), 0.55) * (1 - 0.25 * u);
    // open-grown oak: widest low, flattish top; beech: ovoid; chestnut: broad dome
    case 'oak': return Math.pow(Math.sin(Math.PI * Math.min(1, Math.pow(u, 0.72))), 0.6);
    case 'beech': return Math.pow(Math.sin(Math.PI * Math.min(1, Math.pow(u, 0.85))), 0.62);
    case 'dome': return Math.pow(Math.sin(Math.PI * Math.min(1, Math.pow(u, 0.65))), 0.55);
    default: return Math.sqrt(Math.max(0, 1 - (2 * u - 1) ** 2));
  }
}

// ---- shared pieces ---------------------------------------------------------------------------------------------
class Grower {
  constructor(P, seed) {
    this.P = P; this.rnd = mulberry32(seed);
    this.mb = new VegBuilder(16384, 49152);       // full level
    this.mr = new VegBuilder(4096, 12288);        // reduced level
    this.H = P.H; this.cbH = (P.cb || 0) * P.H;
    this.keep = P.keep || 0.45; this.grow = 1 / Math.sqrt(this.keep);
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
  // Occlusion goes by the depth below the crown's surface, sideways or up, whichever is nearer: a flat pine top is open
  // to the sky at its middle too. A crown narrower than the foliage is deep (some 1.2 m; young plants less) stays
  // light to its axis, so a spire does not end in a dark leader.
  ao(p) {
    const c = this.centre(p[1]), rr = Math.hypot(p[0] - c[0], p[2] - c[1]), er = this.crownR(p[1]) || this.P.R;
    const rel = Math.min(1, 1 - Math.min(er - rr, this.H - p[1]) / Math.max(0.35, Math.min(1.2, this.P.R / 3), er));
    const u = Math.min(1, Math.max(0, (p[1] - this.cbH) / Math.max(0.1, this.H - this.cbH)));
    return Math.min(1, (0.22 + 0.78 * Math.pow(rel, 0.85)) * (0.62 + 0.38 * u) + 0.06);
  }
  trunk(top, TR, opts = {}) {
    const P = this.P, rnd = this.rnd;
    const ph = rnd() * 6.28, nU = Math.max(1, Math.round(2 * Math.PI * TR / 0.75));
    for (const [mb, sides, rings] of [[this.mb, opts.sides || 10, opts.rings || 12], [this.mr, opts.sides1 || 6, Math.max(2, Math.round((opts.rings || 12) * 0.45))]]) {
      const b0 = mb.vcount;
      for (let r = 0; r <= rings; r++) {
        const t = r === 0 ? 0 : Math.pow(r / rings, 1.6), y = r === 0 ? -0.6 : t * top;
        const c = this.centre(Math.max(0, y));
        const taper = opts.flat ? TR * (1 - 0.12 * y / top) : TR * Math.max(0.02, 1 - 0.96 * (y / top)) + 0.012;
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
  }
  // A tube along points pts with radii rads (bark or twig), into the full level and, when thick enough or asked,
  // the reduced one (fewer sides). flex: wind weight along it (0 trunk .. 1 tip). opts: { lod1: force into the
  // reduced level, sides1, aoK, flare (root flare amount at the base) }
  tube(pts, rads, sides, flex0, flex1, phase, code = CODE.TWIG, opts = {}) {
    const n = pts.length, aoK = opts.aoK ?? 0.85;
    const frames = [];
    let len = 0, s1p = null;
    for (let i = 0; i < n; i++) {
      const p = pts[i], q = pts[Math.min(n - 1, i + 1)], o = pts[Math.max(0, i - 1)];
      const tg = norm([q[0] - o[0], q[1] - o[1], q[2] - o[2]]);
      // parallel transport of the ring frame, so long chains do not twist
      let s1 = s1p ? norm(add(s1p, tg, -dot(s1p, tg))) : norm(Math.abs(tg[1]) > 0.95 ? cross(tg, [1, 0, 0]) : cross(tg, Y));
      if (!Number.isFinite(s1[0]) || Math.hypot(s1[0], s1[1], s1[2]) < 0.5) s1 = norm(Math.abs(tg[1]) > 0.95 ? cross(tg, [1, 0, 0]) : cross(tg, Y));
      s1p = s1;
      if (i > 0) len += Math.hypot(p[0] - o[0], p[1] - o[1], p[2] - o[2]);
      frames.push([s1, cross(tg, s1), len]);
    }
    const emit = (mb, sd, step) => {
      const b0 = mb.vcount; let rows = 0;
      for (let i = 0; i < n; i += step) {
        const ii = i + step >= n ? n - 1 : i;
        const [s1, s2, l] = frames[ii], p = pts[ii], f = ii / (n - 1);
        for (let s = 0; s <= sd; s++) {
          const a = (s / sd) * Math.PI * 2, cs = Math.cos(a), sn = Math.sin(a);
          const nn = [s1[0] * cs + s2[0] * sn, s1[1] * cs + s2[1] * sn, s1[2] * cs + s2[2] * sn];
          const fl = opts.flare && ii === 0 ? opts.flare * (1 + 0.35 * Math.cos(5 * a + phase * 6)) : 0;
          const pp = add(p, nn, rads[ii] * (1 + fl));
          mb.v(pp[0], pp[1], pp[2], nn, (s / sd) * Math.max(1, Math.round(2 * Math.PI * rads[0] / 0.75)), l / 1.3, this.ao(pp) * aoK, flex0 + (flex1 - flex0) * f, phase, 0.5, code);
        }
        rows++;
        if (ii === n - 1) break;
      }
      gridQuads(mb, b0, rows - 1, sd);
    };
    emit(this.mb, sides, 1);
    if (opts.lod1) emit(this.mr, opts.sides1 || Math.max(3, Math.round(sides * 0.6)), n > 4 ? 2 : 1);
  }
  // A card: base b, direction d, side s (unit), length l; bends by droop over its length. nPref: the side its upper
  // (front) face turns to. Emitted into the full level and, for a fixed random share (keep), enlarged by
  // 1/sqrt(keep) into the reduced level so the foliage keeps its projected area.
  card(b, d, s, l, layer, flex0, flex1, phase, droop = 0.12, widthK = 0.5, nPref = Y, fold = false) {
    const r = this.rnd(), flip = this.rnd() < 0.5, kept = this.rnd() < this.keep;
    let up = cross(s, d);
    if (dot(up, nPref) < 0) { s = [-s[0], -s[1], -s[2]]; up = [-up[0], -up[1], -up[2]]; }
    up = norm(up);
    const emit = (mb, L, rows, cols, fl) => {
      const w = L * widthK, b0 = mb.vcount;
      for (let i = 0; i < rows; i++) {
        const f = i / (rows - 1);
        const c = [b[0] + d[0] * L * f, b[1] + d[1] * L * f - droop * L * f * f, b[2] + d[2] * L * f];
        for (let k = 0; k < cols; k++) {
          const x = k / (cols - 1);
          // near the camera a card is folded along its axis (a shallow roof), so it never collapses to a sliver edge-on
          const p = add(add(c, s, w * (x - 0.5)), up, cols === 3 && k === 1 ? fl * Math.sin(Math.PI * Math.min(1, f * 1.4 + 0.15)) : 0);
          mb.v(p[0], p[1], p[2], this.crownN(p, d), flip ? 1 - x : x, 1 - f, this.ao(p), flex0 + (flex1 - flex0) * f, phase, r, CODE.LEAF + layer);
        }
      }
      // wound counter-clockwise seen from the up side: (s, d) spans it with cross(s, d) = up
      for (let i = 0; i < rows - 1; i++) for (let k = 0; k < cols - 1; k++) {
        const a = b0 + i * cols + k;
        mb.tri(a, a + 1, a + cols + 1); mb.tri(a, a + cols + 1, a + cols);
      }
    };
    // The centre of the parabola deviates from a straight chord by |droop|*l/4.
    // Skip the middle ring where that bend is smaller than a twig cluster. Keep
    // the cross-fold and the same tip, normal, UVs and wind weights at both ends.
    emit(this.mb, l, Math.abs(droop) * l > 0.125 ? 3 : 2, fold ? 3 : 2, fold ? l * widthK * 0.28 : 0);
    if (kept) emit(this.mr, l * this.grow, 2, 2, 0);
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
  const { P, rnd, H } = g;
  g.trunk(H * 0.985, P.TR);
  const card0 = CARD_M[P.layer], gap = P.gap ?? 0.3, dup = P.dup ?? 0.5;
  const branch = (y, az, L, theta, primary) => {
    const c = g.centre(y);
    const u = Math.min(1, Math.max(0, (y - g.cbH) / (H - g.cbH)));
    const dir = [Math.cos(az) * Math.sin(theta), Math.cos(theta), Math.sin(az) * Math.sin(theta)];
    const tr = P.TR * Math.max(0.05, 1 - y / H);
    const p0 = [c[0] + dir[0] * tr, y, c[1] + dir[2] * tr];
    const droop = P.droop * (1.2 - 0.7 * u) * (0.8 + 0.4 * rnd()), upt = P.upturn * (0.7 + 0.6 * rnd());
    const pts = g.curve(p0, dir, L, droop, upt, 4);
    const phase = rnd();
    // (the reduced level, a shadow caster for the coarse cascades and the undergrowth's far mesh, keeps no
    // branches this thin: a few centimetres are below those cascades' texels)
    if (L > (P.tubeMin ?? 0.5) && primary) g.tube(pts, pts.map((_, i) => Math.max(0.006, (0.008 + 0.008 * L) * (1 - 0.85 * i / (pts.length - 1)))), P.tubeSides ?? 4, 0, 1, phase, CODE.TWIG);
    const lat = norm(cross(along(pts, 0.5).t, Y));
    const sl = P.spray * card0 * (0.85 + 0.3 * rnd()) * Math.min(1, 0.5 + L / 2.4);
    const bare = Math.max(P.bare * (1 - 0.6 * u), 1 - (P.shell ?? 99) / L);
    let side = rnd() < 0.5 ? 1 : -1;
    for (let t = bare; t < 0.97; t += (gap * sl) / L * (0.8 + 0.4 * rnd())) {
      const a = along(pts, t), alpha = P.sprayAng * (0.75 + 0.4 * rnd()) * (1 - 0.35 * t);
      const ls = norm(cross(a.t, Y)), ca = Math.cos(alpha), sa = Math.sin(alpha) * side;
      const d = norm([a.t[0] * ca + ls[0] * sa, a.t[1] * ca + 0.1 * (rnd() - 0.4), a.t[2] * ca + ls[2] * sa]);
      // the spray's plane: roughly level, rolled and pitched a little (shoots are not all in one plane)
      const roll = (rnd() - 0.5) * 2 * (P.roll ?? 0.54);
      const s0 = norm(cross(Y, d)), s = norm(add(add([0, 0, 0], s0, Math.cos(roll)), Y, Math.sin(roll)));
      const l = sl * (0.75 + 0.35 * rnd()) * (1 - 0.3 * t);
      g.card(a.p, d, s, l, P.layer, 0.25 + 0.7 * t, 0.45 + 0.55 * t, phase, 0.1 + 0.12 * rnd(), 0.5, Y, true);
      // a spray lying along the bough covers its centre line
      if (rnd() < dup) g.card(add(a.p, Y, 0.04), norm(add(a.t, ls, side * 0.25)), norm(add(cross(Y, a.t), Y, (rnd() - 0.5) * 0.4)), l * 0.9, P.layer, 0.3 + 0.7 * t, 0.5 + 0.5 * t, phase, 0.12, 0.5, Y, true);
      if (P.hang > 0 && rnd() < P.hang && t > 0.2) {
        // hanging branchlets under the bough, a curtain (the comb of a Norway spruce)
        const hd = norm([a.t[0] * 0.35 + (rnd() - 0.5) * 0.25, -1, a.t[2] * 0.35 + (rnd() - 0.5) * 0.25]);
        const out = norm([a.t[0], 0, a.t[2]]);
        g.card(add(a.p, Y, -0.03), hd, lat, l * (0.8 + 0.35 * rnd()), P.layer, 0.4 + 0.6 * t, 0.6 + 0.4 * t, phase, -0.05, 0.42, out, false);
      }
      side = -side;
    }
    // the leading spray continues the branch
    const e = along(pts, 1);
    g.card(e.p, norm(add(e.t, Y, 0.1)), norm(cross(Y, e.t)), sl * 0.85, P.layer, 0.9, 1, phase, 0.05, 0.5, Y, true);
  };
  // live crown: whorls, plus smaller branches between them
  let az = rnd() * 6.28;
  for (let y = g.cbH; y < H * 0.955; y += P.whorl * (0.85 + 0.3 * rnd()) * (1 - 0.35 * (y / H))) {
    const u = (y - g.cbH) / (H - g.cbH);
    const n = Math.max(3, Math.round(P.per * (1 - 0.3 * u)));
    for (let j = 0; j < n; j++) {
      const a = az + (j / n) * Math.PI * 2 + (rnd() - 0.5) * 0.5;
      // Gaps in successive whorls line up on the same side of a shaded bough.
      const tier = 0.98 + 0.09 * Math.sin(y * 1.85 + a * 2) + 0.07 * Math.sin(y * 0.82 - a);
      const L = Math.max(0.3, g.crownR(y) * tier * (0.76 + 0.46 * rnd()));
      const th = P.ang0 + (P.ang1 - P.ang0) * Math.pow(u, 0.8) + (rnd() - 0.5) * 0.2;
      branch(y, a, L, th, true);
    }
    for (let j = 0; j < P.inter; j++) {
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
    g.card([tc[0], H * 0.94, tc[1]], Y, s, lh, P.layer, 0.9, 1, 0.3, 0, 0.42, [Math.cos(a + 1.57), 0, Math.sin(a + 1.57)], false);
  }
  // dead lower branches inside the stand: bare, grey, some with lichen-hung twigs
  if (P.dead > 0 && g.cbH > 2) {
    for (let y = 1.4 + rnd(); y < g.cbH; y += 0.65 + rnd() * 0.5) {
      for (let j = 0; j < 3; j++) {
        if (rnd() > P.dead * 0.85) continue;
        const a = rnd() * 6.28, L = (0.5 + 1.3 * rnd()) * Math.min(1, P.R / 3), th = 1.75 + rnd() * 0.35;
        const c = g.centre(y), dir = [Math.cos(a) * Math.sin(th), Math.cos(th), Math.sin(a) * Math.sin(th)];
        const pts = g.curve([c[0], y, c[1]], dir, L, 0.12, 0, 2);
        g.tube(pts, [0.03, 0.018, 0.006], 3, 0, 0.2, rnd(), CODE.TWIG);
        if (rnd() < 0.55) {
          const e = along(pts, 0.55);
          g.card(e.p, norm(add(dir, Y, -0.2)), norm(cross(Y, dir)), L * 0.9, FOLIAGE.DEAD, 0.1, 0.2, rnd(), 0.05);
        }
      }
    }
  }
}

// ---- maritime pine: tall clean stem, upswept forking limbs, needle tufts at the ends ---------------------------------
function growPine(g) {
  const { P, rnd, H } = g;
  g.trunk(H * 0.97, P.TR);
  const tuft = (p, t, phase, k) => {
    const sl = P.spray * CARD_M[P.layer];
    for (let i = 0; i < k; i++) {
      const a = (i / k) * Math.PI * 2 + rnd();
      const sideV = norm(Math.abs(t[1]) > 0.95 ? cross(t, [1, 0, 0]) : cross(t, Y));
      const up2 = cross(sideV, t);
      const spread = 0.74 + 0.39 * rnd();
      const d = norm(add(add(t, sideV, Math.cos(a) * spread), up2, Math.sin(a) * spread + 0.1));
      const cr = cross(d, add(Y, sideV, 0.3 * Math.cos(a)));
      const s = norm(Math.hypot(cr[0], cr[1], cr[2]) > 1e-4 ? cr : cross(d, [1, 0, 0]));
      g.card(add(p, t, -0.15), d, s, sl * (0.8 + 0.35 * rnd()), P.layer, 0.6, 1, phase, 0.08, 0.55, Y, true);
    }
  };
  const limb = (p0, dir, L, depth, phase) => {
    const pts = g.curve(p0, dir, L, P.droop, P.upturn * (0.6 + 0.8 * rnd()), 4);
    const sides = depth === 0 ? 5 : 3;
    g.tube(pts, pts.map((_, i) => Math.max(0.01, (depth === 0 ? 0.035 + 0.018 * L : 0.025) * (1 - 0.75 * i / (pts.length - 1)))), sides, depth * 0.3, 0.4 + depth * 0.3, phase, CODE.TWIG, { lod1: depth === 0, sides1: 4 });
    if (depth < 1) {
      const forks = 2 + (rnd() < 0.4 ? 1 : 0);
      for (let k = 0; k < forks; k++) {
        const a = along(pts, 0.5 + 0.35 * (k / forks) + 0.1 * rnd());
        const side = norm(cross(a.t, Y));
        const d = norm(add(add(a.t, side, (rnd() - 0.5) * 1.6), Y, 0.12));
        limb(a.p, d, L * (0.33 + 0.21 * rnd()), depth + 1, phase);
      }
    }
    // tufts along the outer part and at the end
    for (let t = 0.55; t < 1.0; t += 0.13) { const a = along(pts, t); tuft(a.p, norm(add(a.t, Y, 0.3)), phase, 3); }
    const e = along(pts, 1);
    tuft(e.p, norm(add(e.t, Y, 0.5)), phase, 5);
  };
  let az = rnd() * 6.28;
  for (let y = g.cbH; y < H * 0.93; y += P.whorl * (0.8 + 0.4 * rnd())) {
    const u = (y - g.cbH) / (H - g.cbH);
    const n = Math.max(2, Math.round(P.per * (0.85 + 0.45 * rnd())));
    for (let j = 0; j < n; j++) {
      const a = az + (j / n) * Math.PI * 2 + (rnd() - 0.5) * 0.8;
      const th = P.ang0 + (P.ang1 - P.ang0) * u + (rnd() - 0.5) * 0.3;
      const c = g.centre(y), dir = [Math.cos(a) * Math.sin(th), Math.cos(th), Math.sin(a) * Math.sin(th)];
      // A shortening leader forms broken shelves below the apex. End the
      // upper forks inside the crown rather than extending above the tree.
      const reach = g.crownR(y) * (0.75 + 0.46 * rnd()) / Math.max(0.65, Math.sin(th));
      limb([c[0], y, c[1]], dir, Math.max(0.6, Math.min(reach, (H - y) * 0.89)), 0, rnd());
    }
    az += 1.1 + rnd();
  }
  const c = g.centre(H * 0.95);
  tuft([c[0], H * 0.95, c[1]], Y, 0.3, 5);
  // stubs of shed branches along the clean stem
  for (let y = 2.5; y < g.cbH; y += 1.2 + rnd() * 1.5) {
    const a = rnd() * 6.28, cc = g.centre(y), dir = [Math.cos(a) * 0.8, 0.45, Math.sin(a) * 0.8];
    g.tube(g.curve([cc[0], y, cc[1]], dir, 0.35 + 0.4 * rnd(), 0, 0, 1), [0.035, 0.012], 3, 0, 0, 0);
  }
}

// ---- broadleaves and shrubs: space colonisation -----------------------------------------------------------------
// Attraction points fill the crown envelope (denser toward its outer shell, where a crown carries its leaves); the
// skeleton grows from the trunk top: each node takes the points nearer to it than to any other node within the
// radius of influence di, grows a node of length D toward their mean direction (plus the species' tropism), and
// points within the kill distance dk of a node are removed, until none are left or none can be reached
// (Runions et al. 2007, with dk = 2D and di = 8D).
function colonize(g, seeds, inside, box, nPts, D, trop) {
  const rnd = g.rnd, di = 8 * D, dk = 2 * D, di2 = di * di, dk2 = dk * dk;
  const X = [], Yv = [], Z = [], par = [], kids = [];
  const addNode = (x, y, z, p) => { X.push(x); Yv.push(y); Z.push(z); par.push(p); kids.push(0); if (p >= 0) kids[p]++; return X.length - 1; };
  for (const s of seeds) addNode(s[0], s[1], s[2], s[3]);
  // attraction points
  const pts = [];
  for (let tries = 0; pts.length < nPts * 3 && tries < nPts * 60; tries++) {
    const x = box[0] + (box[3] - box[0]) * rnd(), y = box[1] + (box[4] - box[1]) * rnd(), z = box[2] + (box[5] - box[2]) * rnd();
    const w = inside(x, y, z);
    if (w > 0 && rnd() < w) pts.push(x, y, z);
  }
  const np = pts.length / 3, alive = new Uint8Array(np).fill(1), near = new Int32Array(np).fill(-1), nd = new Float32Array(np).fill(Infinity);
  // points in a grid of cell di
  const cell = di, grid = new Map(), key = (i, j, k) => ((i + 1024) * 2048 + (j + 1024)) * 2048 + (k + 1024);
  for (let p = 0; p < np; p++) {
    const k = key(Math.floor(pts[p * 3] / cell), Math.floor(pts[p * 3 + 1] / cell), Math.floor(pts[p * 3 + 2] / cell));
    let l = grid.get(k); if (!l) grid.set(k, l = []); l.push(p);
  }
  let fresh = X.map((_, i) => i);
  const acc = new Map();
  for (let it = 0; it < 220 && fresh.length && X.length < 9000; it++) {
    // new nodes claim the points they are now nearest to; points they reach within dk are consumed
    for (const n of fresh) {
      const ci = Math.floor(X[n] / cell), cj = Math.floor(Yv[n] / cell), ck = Math.floor(Z[n] / cell);
      for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (let c = -1; c <= 1; c++) {
        const l = grid.get(key(ci + a, cj + b, ck + c)); if (!l) continue;
        for (const p of l) {
          if (!alive[p]) continue;
          const dx = pts[p * 3] - X[n], dy = pts[p * 3 + 1] - Yv[n], dz = pts[p * 3 + 2] - Z[n], d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < dk2) { alive[p] = 0; continue; }
          if (d2 < di2 && d2 < nd[p]) { nd[p] = d2; near[p] = n; }
        }
      }
    }
    acc.clear();
    for (let p = 0; p < np; p++) {
      if (!alive[p] || near[p] < 0) continue;
      const n = near[p], dx = pts[p * 3] - X[n], dy = pts[p * 3 + 1] - Yv[n], dz = pts[p * 3 + 2] - Z[n], l = Math.hypot(dx, dy, dz) || 1;
      let v = acc.get(n); if (!v) acc.set(n, v = [0, 0, 0, 0]);
      v[0] += dx / l; v[1] += dy / l; v[2] += dz / l; v[3]++;
    }
    fresh = [];
    for (const [n, v] of acc) {
      if (kids[n] >= 4) continue;
      let dx = v[0] / v[3] + (rnd() - 0.5) * 0.12, dy = v[1] / v[3] + trop + (rnd() - 0.5) * 0.12, dz = v[2] / v[3] + (rnd() - 0.5) * 0.12;
      const l = Math.hypot(dx, dy, dz); if (l < 0.05) continue;
      dx /= l; dy /= l; dz /= l;
      fresh.push(addNode(X[n] + dx * D, Yv[n] + dy * D, Z[n] + dz * D, n));
    }
  }
  return { X, Y: Yv, Z, par, n: X.length };
}

function growBroad(g) {
  const { P, rnd, H } = g;
  const shrub = P.kind === 'shrub';
  const cb = g.cbH, R = P.R, Dn = P.D;
  // crown envelope: radius by height from the species' profile, lumpy (crowns are a few large masses, not an
  // ellipsoid: each limb carries its own); weight 1 in the outer shell, less inside
  const lump = [rnd() * 6, rnd() * 6, rnd() * 6, rnd() * 6], LK = P.lumps || 0.15;
  const y0 = shrub ? 0.08 : cb, y1 = H;
  const envR = (y, az) => {
    const u = (y - y0) / (y1 - y0);
    if (u < 0 || u > 1) return 0;
    return R * profile(P, u) * (1 + LK * (Math.sin(az * 2 + lump[0] + u * 3) * 0.6 + Math.sin(az * 3 + lump[1] - u * 5) * 0.4) + LK * 0.5 * Math.sin(u * 7 + lump[2]));
  };
  const inside = (x, y, z) => {
    const c = g.centre(y), dx = x - c[0], dz = z - c[1], rr = Math.hypot(dx, dz), er = envR(y, Math.atan2(dz, dx));
    if (rr > er || er <= 0) return 0;
    const rel = rr / er;
    return rel > 1 - P.shell * 0.6 ? 1 : 0.3;
  };
  // seeds: a trunk up to the crown base (trees), or several stems from the ground (shrubs)
  const seeds = [];
  if (shrub) {
    for (let k = 0; k < P.stems; k++) {
      const a = (k / P.stems) * 6.28 + rnd(), r0 = 0.1 * R * rnd(), th = 0.15 + 0.5 * rnd();
      let prev = -1;
      for (let i = 0; i <= 2; i++) {
        const t = i * Dn;
        seeds.push([Math.cos(a) * (r0 + Math.sin(th) * t), -0.05 + Math.cos(th) * t, Math.sin(a) * (r0 + Math.sin(th) * t), prev]);
        prev = seeds.length - 1;
      }
    }
  } else {
    // (the stem runs on into the crown, P.lead of its height, wandering a little more at every fork: the limbs leave it
    // one above another, not all from one point)
    const top = Math.max(1.5, cb * 0.92) + (H - cb) * P.lead;
    let prev = -1, wx = 0, wz = 0;
    for (let y = -0.5; y <= top + 1e-6; y += Dn) {
      if (y > cb) { wx += (rnd() - 0.5) * 0.22; wz += (rnd() - 0.5) * 0.22; }
      const c = g.centre(Math.max(0, y)); seeds.push([c[0] + wx, y, c[1] + wz, prev]); prev = seeds.length - 1;
    }
  }
  // attraction points: per m^3 of crown
  let vol = 0;
  for (let y = y0; y < y1; y += 0.25) vol += Math.PI * envR(y, 0.7) ** 2 * 0.25;
  const nPts = Math.min(6000, Math.round(vol * P.pts));
  const box = [-R * 1.4 - 1, y0, -R * 1.4 - 1, R * 1.4 + 1, y1, R * 1.4 + 1];
  const sk = colonize(g, seeds, inside, box, nPts, Dn, P.trop);
  // smooth the zigzag of the grown nodes (a 1-2-1 filter along each node's parent and main child)
  const N = sk.n, X = sk.X, Yp = sk.Y, Z = sk.Z, par = sk.par;
  const tips = new Float32Array(N), main = new Int32Array(N).fill(-1);
  for (let i = N - 1; i >= 0; i--) { if (tips[i] === 0) tips[i] = 1; const p = par[i]; if (p >= 0) { tips[p] += tips[i]; if (main[p] < 0 || tips[i] > tips[main[p]]) main[p] = i; } }
  for (let pass = 0; pass < 2; pass++) {
    const nx = X.slice(), ny = Yp.slice(), nz = Z.slice();
    for (let i = 0; i < N; i++) {
      const p = par[i], m = main[i];
      if (p < 0 || m < 0 || i < seeds.length) continue;
      nx[i] = (X[p] + 2 * X[i] + X[m]) / 4; ny[i] = (Yp[p] + 2 * Yp[i] + Yp[m]) / 4; nz[i] = (Z[p] + 2 * Z[i] + Z[m]) / 4;
    }
    for (let i = 0; i < N; i++) { X[i] = nx[i]; Yp[i] = ny[i]; Z[i] = nz[i]; }
  }
  // pipe model: radius from the number of tips carried, the trunk base at TR
  let total = 1;
  for (let i = 0; i < N; i++) if (par[i] < 0) total = Math.max(total, tips[i]);
  const rad = new Float32Array(N);
  // (a skeleton tip stands for the many shoots of its leafy end, carried in the cards: its last few nodes taper to
  // the thickness of a shoot a year or two old, about a centimetre)
  const depthToTip = new Int32Array(N).fill(99);
  for (let i = N - 1; i >= 0; i--) { if (main[i] < 0) depthToTip[i] = 0; const p = par[i]; if (p >= 0) depthToTip[p] = Math.min(depthToTip[p], depthToTip[i] + 1); }
  for (let i = 0; i < N; i++) rad[i] = Math.max(0.005, P.TR * Math.pow(tips[i] / total, 1 / 2.5) * Math.min(1, 0.3 + 0.7 * depthToTip[i] / 5));
  // (the stem itself tapers evenly: by the tips alone it would step in at every limb)
  if (!shrub) { const end = Yp[seeds.length - 1]; for (let i = 0; i < seeds.length; i++) rad[i] = P.TR * (1 - 0.8 * Math.max(0, Yp[i] / end) ** 1.25); }
  // crown normal and occlusion for the envelope (an ellipsoid-like crown, not the conifer's cone)
  const cyc = (y0 + y1) / 2, ry = (y1 - y0) / 2;
  g.crownN = (p) => {
    const c = g.centre(p[1]);
    return norm([(p[0] - c[0]) / (R * R), (p[1] - cyc) / (ry * ry) + (P.nUp ?? 0.6) / (R * ry), (p[2] - c[1]) / (R * R)]);
  };
  g.ao = (p) => {
    const c = g.centre(p[1]), az = Math.atan2(p[2] - c[1], p[0] - c[0]);
    const er = Math.max(0.3, envR(Math.min(y1 - 0.01, Math.max(y0 + 0.01, p[1])), az));
    // (as in Grower.ao, the nearer of the crown's side and its top: the middle of a dome's top is open to the sky)
    const rel = Math.min(1, Math.max(Math.hypot(p[0] - c[0], p[2] - c[1]) / er, 1 - (y1 - p[1]) / er)), u = Math.min(1, Math.max(0, (p[1] - y0) / (y1 - y0)));
    return Math.min(1, (0.2 + 0.8 * Math.pow(rel, 1.1)) * (0.55 + 0.45 * u) + 0.08);
  };
  // chains: from each branching node along its main child to a tip; one tube each
  const chainPhase = new Float32Array(N);
  const starts = [];
  for (let i = 0; i < N; i++) if (par[i] < 0 || main[par[i]] !== i) starts.push(i);
  const minR0 = shrub ? 0.004 : 0.009;
  for (const s of starts) {
    const ids = [];
    if (par[s] >= 0) ids.push(par[s]);
    for (let i = s; i >= 0; i = main[i]) ids.push(i);
    const phase = par[s] >= 0 ? (chainPhase[par[s]] + 0.13 + 0.3 * rnd()) % 1 : rnd();
    for (const i of ids) chainPhase[i] = phase;
    // drop the thinnest end (twigs below a centimetre live in the leaf cards)
    let n = ids.length;
    while (n > 2 && rad[ids[n - 1]] < minR0) n--;
    if (n < 2 || rad[ids[0]] < minR0 * 0.8) continue;
    const pts = [], rs = [];
    for (let k = 0; k < n; k++) { const i = ids[k]; pts.push([X[i], Yp[i], Z[i]]); rs.push(k === 0 && par[s] >= 0 ? rad[ids[1]] : rad[i]); }
    const r0 = rs[0], sides = r0 > 0.14 ? 9 : r0 > 0.06 ? 6 : r0 > 0.025 ? 4 : 3;
    const flex0 = Math.min(1, 1 - Math.pow(r0 / P.TR, 0.5)), flex1 = Math.min(1, 1 - Math.pow(rs[n - 1] / P.TR, 0.5));
    const trunkChain = s === 0 && !shrub;
    g.tube(pts, rs, trunkChain ? 10 : sides, trunkChain ? 0 : flex0, flex1, phase, r0 > 0.06 ? CODE.BARK : CODE.TWIG,
      { lod1: r0 > (shrub ? 0.012 : 0.045), sides1: Math.max(3, Math.round(sides * 0.6)), aoK: 1, flare: trunkChain ? P.flare : 0 });
  }
  // leaf clusters on the outer shoots: each leafy node (the last few of every terminal chain) carries cards whose
  // planes face outward and up (phototropism: shoots and blades turn to the light, Niinemets & Fleck 2002)
  const card0 = CARD_M[P.layer] * P.spray;
  for (let i = seeds.length; i < N; i++) {
    if (depthToTip[i] > 4 || tips[i] > 12) continue;
    const p = [X[i], Yp[i], Z[i]], q = par[i] >= 0 ? [X[par[i]], Yp[par[i]], Z[par[i]]] : [0, 0, 0];
    const gdir = norm([p[0] - q[0], p[1] - q[1], p[2] - q[2]]);
    const out = g.crownN(p);
    const k = Math.floor(P.cpn * (depthToTip[i] === 0 ? 1.3 : 0.85) + rnd());
    for (let j = 0; j < k; j++) {
      // Fan the thin twigs away from the leader. A crown has clusters of
      // leaves with individual edges, including on the sky-facing tips.
      const d = norm(add(add(gdir, out, 0.48), [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5], 1.86));
      // card plane toward the light: its normal between the crown's outward normal and the sky, rolled at random
      const nPref = norm(add(add(out, Y, 0.9), [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5], 0.8));
      let s = cross(d, nPref); const sl = Math.hypot(s[0], s[1], s[2]);
      s = sl > 1e-3 ? [s[0] / sl, s[1] / sl, s[2] / sl] : norm(cross(d, [1, 0, 0]));
      const l = card0 * (0.75 + 0.53 * rnd());
      const fl = Math.min(1, 1 - Math.pow(rad[i] / P.TR, 0.5));
      g.card(add(p, d, -l * 0.12), d, s, l, P.layer, fl, 1, chainPhase[i], 0.06 + 0.08 * rnd(), 0.5, nPref, false);
    }
  }
}

function growFern(g) {
  const { P, rnd } = g;
  for (let k = 0; k < P.fronds; k++) {
    const a = (k / P.fronds) * 6.28 + rnd() * 0.5, el = 0.55 + 0.6 * rnd();
    const d = norm([Math.cos(a) * Math.cos(el), Math.sin(el), Math.sin(a) * Math.cos(el)]);
    const s = norm(cross(Y, d));
    g.card([Math.cos(a) * 0.05, 0.02, Math.sin(a) * 0.05], d, norm(add(s, Y, (rnd() - 0.5) * 0.3)), P.H * (0.9 + 0.5 * rnd()), P.layer, 0.2, 1, rnd(), 0.55 + 0.25 * rnd(), 0.62, Y, true);
  }
}
// Fallen trunk along x with sawn or broken ends; the stump and rock are similar small solids (both levels: the same
// solid with fewer sides).
function growLog(g) {
  const { P, rnd } = g;
  const L = P.R * 2, r0 = P.TR;
  const pts = [], rads = [];
  for (let i = 0; i <= 4; i++) { const t = i / 4; pts.push([(t - 0.5) * L, r0 * 0.82 + 0.05 * Math.sin(t * 3 + rnd()), (rnd() - 0.5) * 0.12]); rads.push(r0 * (1 - 0.25 * t)); }
  g.tube(pts, rads, 9, 0, 0, 0, CODE.BARK, { lod1: true, sides1: 6, aoK: 1 });
  for (const [mb, sides] of [[g.mb, 9], [g.mr, 6]]) for (const [i, sg] of [[0, -1], [4, 1]]) {
    capFan(mb, pts[i][0], pts[i][1], pts[i][2], [sg, 0, 0], sides, 0.7, (a) => [pts[i][0], pts[i][1] + Math.cos(a) * rads[i], pts[i][2] + Math.sin(a) * rads[i]]);
  }
}
function growStump(g) {
  const { P } = g;
  g.cbH = 99;
  g.trunk(P.H, P.TR, { sides: 10, sides1: 6, rings: 4, flat: true });
  const ct = g.centre(P.H);
  for (const [mb, sides] of [[g.mb, 10], [g.mr, 6]]) capFan(mb, ct[0], P.H, ct[1], Y, sides, 0.8, (a) => [ct[0] + Math.cos(a) * P.TR * 0.88, P.H, ct[1] + Math.sin(a) * P.TR * 0.88]);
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

// Light and gravity bend an exposed limb as a unit. Apply the same continuous
// displacement to branches, twigs and leaves in both meshes *before* fitting
// the impostor hull, so that the three levels keep the same outline.
function shapeCrown(g, exposed) {
  const { P, H, cbH } = g;
  const phase = P.seed * 2.39;
  const amp = exposed ? 1 : 0.53;
  const fall = exposed ? 0.18 : 0.071;
  for (const m of [g.mb, g.mr]) {
    const v = m.f32;
    for (let i = 0; i < m.vcount; i++) {
      const j = i * 8, x = v[j], y = v[j + 1], z = v[j + 2];
      if (y < cbH * 0.6) continue;
      const h = Math.min(1, (y - cbH * 0.6) / (H - cbH * 0.6));
      const reach = Math.min(1.2, Math.hypot(x, z) / P.R);
      const lobe = Math.sin(x * 0.91 + z * 0.43 + y * 0.29 + phase);
      const tilt = Math.sin(z * 0.77 - x * 0.36 + y * 0.49 - phase);
      const billow = amp * (0.095 * lobe + 0.068 * tilt);
      v[j] = x * (1 + billow) + amp * P.R * h * h * 0.26;
      v[j + 1] = y + (billow * 0.86 - fall * reach * (1 - h)) * P.R * reach;
      v[j + 2] = z * (1 + billow * 0.85);
      if (m.i16[i * 16 + 9] >= CODE.LEAF * 512) {
        // Shoots at the exposed tips are paler than mature leaves inside.
        const c = i * 32 + 31;
        m.u8[c] = Math.min(255, m.u8[c] * 0.64 + 54 * h + 28 * (1 + lobe));
      }
    }
  }
}

const GROW = { conifer: growConifer, pine: growPine, broad: growBroad, shrub: growBroad, fern: growFern, log: growLog, stump: growStump, rock: growRock };

// Builds both LODs of every type for an environment into one mesh. Returns { mb, types: [{ ranges: [lod0, lod1],
// bounds: { rh, y0, y1, prof }, P, def }] } plus a unit quad (indices 0..3) for impostors at quadFirst and the hull.
// The result depends only on the environment, so the last one is kept (trimmed to size, about 11 MB) for the next
// world; callers only read it.
let cached = null;
function buildVegetation(env) {
  if (cached?.env !== env) cached = { env, veg: growVegetation(env) };
  return cached.veg;
}
function growVegetation(env) {
  const defs = ENV_TYPES[env];
  const mb = new VegBuilder(400000, 1200000);
  // impostor quad first, so its vertex indices are 0..3
  for (let i = 0; i < 4; i++) mb.v(i & 1, i >> 1, 0, Y, 0, 0, 1, 0, 0, 0, 0);
  const quadFirst = mb.icount; mb.tri(0, 1, 3); mb.tri(0, 3, 2);
  const types = defs.map((def) => {
    const P = { ...S[def.sp], ...def.var };
    const g = new Grower(P, P.seed || 1);
    GROW[P.kind](g);
    if (P.kind === 'broad' && P.profile !== 'column') shapeCrown(g, def.role === 'field' || def.role === 'beechEdge');
    let rh = 0, y0 = Infinity, y1 = -Infinity;
    const src = g.mb;
    for (let i = 0; i < src.vcount; i++) {
      const x = src.f32[i * 8], y = src.f32[i * 8 + 1], z = src.f32[i * 8 + 2];
      rh = Math.max(rh, Math.hypot(x, z)); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
    }
    const bounds = { rh: rh * 1.02, y0: Math.max(y0, -0.3), y1: y1 + 0.05 };
    // the crown's outline for the impostor hull (shaders.js vs_imp): at each of its rows in a side view, the widest
    // the mesh reaches within a row's spacing above and below, as a share of the hull's half width (so the straight
    // edges between rows enclose it), plus a margin
    const hx = bounds.rh * 1.03 + 0.05, hy = 0.5 * (bounds.y1 - bounds.y0) * 1.03 + 0.05, cy = (bounds.y0 + bounds.y1) / 2;
    const prof = [];
    for (let r = 0; r <= IMP.ROWS; r++) {
      const yr = cy + (r / IMP.ROWS * 2 - 1) * hy, dy = 2 * hy / IMP.ROWS;
      let w = 0;
      for (let i = 0; i < src.vcount; i++) {
        const y = src.f32[i * 8 + 1];
        if (Math.abs(y - yr) <= dy) w = Math.max(w, Math.hypot(src.f32[i * 8], src.f32[i * 8 + 2]));
      }
      prof.push(Math.min(1, w / hx + 0.06));
    }
    bounds.prof = prof;
    // Linear fit through the lower trunk. The six envelope radii leave
    // two unused floats in the impostor type for this signed slope.
    const h = 0.23 * bounds.y1;
    bounds.stem = def.imp && h > 0 && P.kind !== 'shrub' ? g.centre(h).map(x => x / h) : [0, 0];
    const ranges = [appendInto(mb, g.mb), appendInto(mb, g.mr)];
    return { def, P, ranges, bounds };
  });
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

export { buildVegetation };
