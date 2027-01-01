// Shared 3D geometry, vector math, and static-mesh builder helpers for trackside, grandstands, and vegetation.
import { MeshBuilder } from '../render/common.js';
import { SM } from '../render/static.js';
import { srgbHex } from '../core/math.js';

const UP = [0, 1, 0];
const DOWN = [0, -1, 0];

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const nrm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const hash = (n) => { const x = Math.sin(n * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); };
const lin = srgbHex;

// Unit normal of the face spanned by e1, e2, turned to agree with `hint` (a rough outward direction) if given.
const faceN = (e1, e2, hint) => {
  const n = nrm(cross(e1, e2));
  return hint && n[0] * hint[0] + n[1] * hint[1] + n[2] * hint[2] < 0 ? [-n[0], -n[1], -n[2]] : n;
};
// World point in frame F: a along tangent, l along lateral axis, h above F.y (sheared by F.gy if present).
const pt = (F, a, l, h) => [F.x + F.tx * a + F.lx * l, F.gy ? F.y + h + F.gy * a : F.y + h, F.z + F.tz * a + F.lz * l];

class GeomBuilder {
  // occ: the share of the sky lost by the surfaces built from here on (0 in the open; rooms open on one side set
  // it for their walls, floor and ceiling). The static shader takes it out of their ambient light.
  constructor(vcap = 4096, icap = vcap * 2) { this.mb = new MeshBuilder(Math.max(2, vcap), Math.max(3, icap)); this.occ = 0; }

  // Flat quad a-b-c-d (around the face). hint: rough outward direction.
  // uv: [u0, v0, u1, v1] mapped a=(u0,v0) b=(u1,v0) c=(u1,v1) d=(u0,v1); by default metres along a->b and a->d.
  quad(a, b, c, d, mat, col, hint, uv) {
    const e1 = sub(b, a), e2 = sub(d, a), n = faceN(e1, e2, hint);
    const u = uv || [0, 0, Math.hypot(e1[0], e1[1], e1[2]), Math.hypot(e2[0], e2[1], e2[2])];
    const mb = this.mb, m = mat / 255;
    const vertex = (p, x, y) => mb.vertex(p[0], p[1], p[2], n[0], n[1], n[2], x, y, col[0], col[1], col[2], m);
    const i = vertex(a, u[0], u[1]);
    vertex(b, u[2], u[1]); vertex(c, u[2], u[3]); vertex(d, u[0], u[3]);
    if (this.occ) for (let k = i; k < i + 4; k++) mb.i16[k * 16 + 9] = Math.round(this.occ * 32767);
    mb.tri(i, i + 1, i + 2); mb.tri(i, i + 2, i + 3);
  }

  tri(a, b, c, mat, col, hint) {
    const n = faceN(sub(b, a), sub(c, a), hint), mb = this.mb, i = mb.vcount;
    for (const p of [a, b, c]) {
      const k = mb.vertex(p[0], p[1], p[2], n[0], n[1], n[2], p[0] + p[2], p[1], col[0], col[1], col[2], mat / 255);
      if (this.occ) mb.i16[k * 16 + 9] = Math.round(this.occ * 32767);
    }
    mb.tri(i, i + 1, i + 2);
  }

  // Sweep a profile segment (lateral, height) between two stations.
  strip(F, a0, a1, l0, h0, l1, h1, mat, col, hint, uv, G = F) {
    this.quad(pt(F, a0, l0, h0), pt(G, a1, l0, h0), pt(G, a1, l1, h1), pt(F, a0, l1, h1), mat, col, hint, uv);
  }

  // Upright panel at one station, spanning the lateral axis.
  panel(F, a, l0, l1, h0, h1, mat, col, hint, uv) {
    this.quad(pt(F, a, l0, h0), pt(F, a, l1, h0), pt(F, a, l1, h1), pt(F, a, l0, h1), mat, col, hint, uv);
  }

  // Box in frame F: a along tangent, l along lateral axis, h above F.y.
  // skip: letters to omit — 'b' bottom, 't' top, 'n'/'f' near/far lateral faces (l0/l1), 's'/'e' start/end faces (a0/a1).
  box(F, a0, a1, l0, l1, h0, h1, mat, col, skip = 'b') {
    const ring = h => [pt(F, a0, l0, h), pt(F, a1, l0, h), pt(F, a1, l1, h), pt(F, a0, l1, h)];
    const b = ring(h0), t = ring(h1);
    if (!skip.includes('t')) this.quad(t[0], t[1], t[2], t[3], mat, col, UP);
    if (!skip.includes('b')) this.quad(b[0], b[1], b[2], b[3], mat, col, DOWN);
    if (!skip.includes('n')) this.quad(b[0], b[1], t[1], t[0], mat, col, [-F.lx, 0, -F.lz]);
    if (!skip.includes('f')) this.quad(b[3], b[2], t[2], t[3], mat, col, [F.lx, 0, F.lz]);
    if (!skip.includes('s')) this.quad(b[0], b[3], t[3], t[0], mat, col, [-F.tx, 0, -F.tz]);
    if (!skip.includes('e')) this.quad(b[1], b[2], t[2], t[1], mat, col, [F.tx, 0, F.tz]);
  }

  // Prism between two points: width w (horizontal), height h0 at p0 tapering to h1 at p1.
  beam(p0, p1, w, h0, h1, mat, col) {
    const t = nrm(sub(p1, p0));
    const sv = Math.abs(t[1]) > 0.98 ? [1, 0, 0] : nrm(cross(t, UP));
    const u = nrm(cross(sv, t));
    const c = (q, h, a, b) => [q[0] + sv[0] * a * w / 2 + u[0] * b * h / 2, q[1] + sv[1] * a * w / 2 + u[1] * b * h / 2, q[2] + sv[2] * a * w / 2 + u[2] * b * h / 2];
    const ring = (p, h) => [c(p, h, -1, 1), c(p, h, 1, 1), c(p, h, 1, -1), c(p, h, -1, -1)];
    const a = ring(p0, h0), b = ring(p1, h1);
    this.quad(a[0], a[1], b[1], b[0], mat, col, u);
    this.quad(a[2], a[3], b[3], b[2], mat, col, [-u[0], -u[1], -u[2]]);
    this.quad(a[1], a[2], b[2], b[1], mat, col, sv);
    this.quad(a[3], a[0], b[0], b[3], mat, col, [-sv[0], -sv[1], -sv[2]]);
  }

  // A smooth skin over a grid of points: rows[i][j], every row the same length. Its normals are the grid's own slopes,
  // so a few facets read as one curve. hint: rough outward direction at the middle of the skin (the rest follow it).
  // uv(i, j): [u, v]; by default metres along both ways from the first corner.
  skin(rows, mat, col, hint, uv) {
    const n = rows.length, m = rows[0].length, mb = this.mb, id = mat / 255;
    const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    const normal = (i, j) => {
      const du = sub(rows[Math.min(n - 1, i + 1)][j], rows[Math.max(0, i - 1)][j]), dv = sub(rows[i][Math.min(m - 1, j + 1)], rows[i][Math.max(0, j - 1)]);
      return nrm(cross(du, dv));
    };
    const c = normal(n >> 1, m >> 1), sg = c[0] * hint[0] + c[1] * hint[1] + c[2] * hint[2] < 0 ? -1 : 1, base = mb.vcount;
    const us = [], occ = Math.round(this.occ * 32767);
    for (let i = 0; i < n; i++) us.push(i ? us[i - 1] + dist(rows[i][0], rows[i - 1][0]) : 0);
    for (let i = 0; i < n; i++) for (let j = 0, v = 0; j < m; j++) {
      if (j) v += dist(rows[i][j], rows[i][j - 1]);
      const p = rows[i][j], q = normal(i, j), t = uv ? uv(i, j) : [us[i], v];
      const k = mb.vertex(p[0], p[1], p[2], q[0] * sg, q[1] * sg, q[2] * sg, t[0], t[1], col[0], col[1], col[2], id);
      if (occ) mb.i16[k * 16 + 9] = occ;
    }
    for (let i = 0; i + 1 < n; i++) for (let j = 0; j + 1 < m; j++) {
      const a = base + i * m + j, b = a + m;
      mb.tri(a, b, b + 1); mb.tri(a, b + 1, a + 1);
    }
  }

  // Upright eight-sided pole in frame F at (a, l) from h0 (radius r0) to h1 (radius r1).
  pole(F, a, l, h0, h1, r0, r1, mat, col) {
    for (let i = 0; i < 8; i++) {
      const t0 = i / 8 * Math.PI * 2, t1 = (i + 1) / 8 * Math.PI * 2, tm = (t0 + t1) / 2;
      const P = (t, r, h) => pt(F, a + Math.cos(t) * r, l + Math.sin(t) * r, h);
      this.quad(P(t0, r0, h0), P(t1, r0, h0), P(t1, r1, h1), P(t0, r1, h1), mat, col, [F.tx * Math.cos(tm) + F.lx * Math.sin(tm), 0, F.tz * Math.cos(tm) + F.lz * Math.sin(tm)]);
    }
  }

  // Sign facing the viewer: `right` is the viewer's right, w x h metres, centred at c. rect = atlas uv rectangle.
  sign(c, right, w, h, rect, col = [1, 1, 1], mat = SM.SIGN, hint = cross(right, UP)) {
    const r = [right[0] * w / 2, right[1] * w / 2, right[2] * w / 2];
    const a = [c[0] - r[0], c[1] + h / 2, c[2] - r[2]], b = [c[0] + r[0], c[1] + h / 2, c[2] + r[2]];
    this.quad(a, b, [b[0], b[1] - h, b[2]], [a[0], a[1] - h, a[2]], mat, col, hint, rect);
  }
}

export { UP, DOWN, add, cross, nrm, hash, lin, pt, GeomBuilder };
