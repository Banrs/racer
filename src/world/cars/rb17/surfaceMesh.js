// Triangles for a face cut from a curved sheet. Its inside is covered by cells that follow the sheet's own two directions:
// short across a bend and long beside it, so that rows of triangles run along every crease. A belt of triangles joins the
// cells to the cut edges, whose stations are given. Every vertex lies on the sheet and carries its normal.
import { clamp, vDot, vLen, vSub } from './cad.js';

// Most that a flat triangle may differ from the sheet: distance and longest edge in metres, normal in radians. In a bend of
// small radius a highlight moves by the turn times the radius, so the normal may be off by SHIFT over the radius.
const SAG = .00016, NORMAL = .005, SHIFT = .00012, LONGEST = .16;
const SPECK = 2e-6;              // a cell of less than this area, in square metres, is not halved
const GRID = 1 << 14;            // finest division of either direction
const LOOSE = 2, SHORT = .0015;  // the belt beside a cut may be this many times further off, and its sides are not halved below this length
const CLEAR = .3;                // a cell keeps this share of its size away from the cut edges

// A corner of triangles: its place on the sheet and the frame there. A station of a cut edge has its own frame from before it was made one
// with the panel beside it (`own`), its direction of travel `t`, and what cutPanels knows of the outline there. `id` is its number in the mesh,
// `i` and `j` its place on the grid of the cells, and `k` a number for `sideKey`. All have all fields, because the loops below run much
// faster over objects of one form.
const vertex = (u, v, p, n, { tag, t, own, before, after } = {}) => ({ u, v, p, n, tag, t, own, before, after, id: undefined, i: 0, j: 0, k: 0 });
const MANY = 1 << 24;            // more than the points of any face
const sideKey = (a, b) => a.k * MANY + b.k;
const sidesOf = ([a, b, c]) => [[a, b], [b, c], [c, a]];

const turn = (a, b, c) => (b.u - a.u) * (c.v - a.v) - (b.v - a.v) * (c.u - a.u);

// How far the straight line from the first to the last of a row of points is off the sheet at the worst of those between them, as a
// share of what is allowed. Written out in numbers because it runs hundreds of thousands of times.
function miss(line, coarse) {
  const a = line[0], b = line[line.length - 1], { p, n } = a;
  const dx = b.p[0] - p[0], dy = b.p[1] - p[1], dz = b.p[2] - p[2], ex = b.n[0] - n[0], ey = b.n[1] - n[1], ez = b.n[2] - n[2];
  const length = dx * dx + dy * dy + dz * dz || 1e-24, bend = Math.sqrt((ex * ex + ey * ey + ez * ez) / length);
  const mayTurn = clamp(SHIFT * bend, NORMAL, 10 * NORMAL);
  let worst = Math.sqrt(length) / LONGEST;
  for (let k = 1; k < line.length - 1; k++) {
    const { p: q, n: m } = line[k], x = q[0] - p[0], y = q[1] - p[1], z = q[2] - p[2], t = clamp((x * dx + y * dy + z * dz) / length, 0, 1);
    const nx = n[0] + ex * t, ny = n[1] + ey * t, nz = n[2] + ez * t;
    const away = (x - dx * t) * m[0] + (y - dy * t) * m[1] + (z - dz * t) * m[2];
    const turned = Math.sqrt(Math.max(0, 2 - 2 * (nx * m[0] + ny * m[1] + nz * m[2]) / Math.sqrt(nx * nx + ny * ny + nz * nz)));
    worst = Math.max(worst, Math.abs(away) / SAG, turned / mayTurn);
  }
  return worst / coarse;
}

// Point in face, for loops with the face on their left.
function insideTest(edges, low, high) {
  const rows = Array.from({ length: 200 }, () => []), row = v => clamp(Math.floor((v - low) / (high - low) * rows.length), 0, rows.length - 1);
  for (const e of edges) for (let k = row(Math.min(e[0].v, e[1].v)); k <= row(Math.max(e[0].v, e[1].v)); k++) rows[k].push(e);
  return (u, v) => {
    let inside = false;
    for (const [a, b] of rows[row(v)]) if ((a.v > v) !== (b.v > v) && u < a.u + (v - a.v) * (b.u - a.u) / (b.v - a.v)) inside = !inside;
    return inside;
  };
}

// Does the segment from a to b touch the box?
function touches([a, b], u0, v0, u1, v1) {
  if (Math.max(a.u, b.u) < u0 || Math.min(a.u, b.u) > u1 || Math.max(a.v, b.v) < v0 || Math.min(a.v, b.v) > v1) return false;
  const du = b.u - a.u, dv = b.v - a.v, side = (u, v) => Math.sign(du * (v - a.v) - dv * (u - a.u));
  const s = side(u0, v0);
  return s === 0 || side(u1, v0) !== s || side(u0, v1) !== s || side(u1, v1) !== s;
}

// Distance of a point from a segment, in a plane where w and h are 1.
function apart(q, [a, b], w, h) {
  const x = (b.u - a.u) / w, y = (b.v - a.v) / h, s = (q.u - a.u) / w, r = (q.v - a.v) / h;
  const t = clamp((s * x + r * y) / (x * x + y * y), 0, 1);
  return Math.hypot(s - t * x, r - t * y);
}

// The cells inside a face: halved, across the direction that is worse, until each may be drawn flat. Those that a cut edge touches
// are left out, but for the corners that lie clear of it: `loose`. `sizeAt(u, v)` is the size of the cell there, left out or not.
function cellsOf(edges, box, sample, coarse) {
  const { u0, v0, u1, v1 } = box, du = (u1 - u0) / GRID, dv = (v1 - v0) / GRID;
  const nodes = new Map(), cells = [], loose = new Map(), inside = insideTest(edges, v0, v1);
  const node = (i, j) => {
    const key = i * (GRID + 1) + j;
    let q = nodes.get(key);
    if (!q) {
      q = Object.assign(sample(u0 + i * du, v0 + j * dv), { i, j, k: nodes.size });
      nodes.set(key, q);
    }
    return q;
  };
  // How far a cell is from flat along its two directions, as `miss` counts it, and its corners. A speck passes for flat.
  function measure(i, j, w, h, whole) {
    const at = (x, y) => node(i + x * w / 4, j + y * h / 4), length = (a, b) => vLen(vSub(b.p, a.p));
    const [low, mid, high] = [0, 2, 4].map(y => [at(0, y), at(2, y), at(4, y)]), corners = [low[0], low[2], high[0], high[2]];
    if (length(mid[0], mid[2]) * length(low[1], high[1]) < SPECK) return { along: 0, across: 0, corners };
    const along = Math.max(...[low, mid, high].map((row, k) => miss([row[0], at(1, 2 * k), row[1], at(3, 2 * k), row[2]], coarse)));
    const across = Math.max(...[0, 1, 2].map(k => miss([low[k], at(2 * k, 1), mid[k], at(2 * k, 3), high[k]], coarse)));
    if (whole && along <= 1 && across <= 1) {
      // A twisted cell can be straight along all its sides.
      const twist = Math.min(miss([low[0], mid[1], high[2]], coarse), miss([low[2], mid[1], high[0]], coarse));
      if (twist > 1) return along > across ? { along: twist, across, corners } : { along, across: twist, corners };
    }
    return { along, across, corners };
  }
  // `near` holds the cut edges that may touch the cell.
  function visit(i, j, w, h, near) {
    const a = CLEAR * w, b = CLEAR * h;
    near = near.filter(e => touches(e, u0 + (i - a) * du, v0 + (j - b) * dv, u0 + (i + w + a) * du, v0 + (j + h + b) * dv));
    if (!near.length && !inside(u0 + (i + w / 2) * du, v0 + (j + h / 2) * dv)) return null;
    const { along, across, corners } = measure(i, j, w, h, !near.length), cell = { i, j, w, h, parts: null };
    if (along > 1 && along >= across && w > 4) cell.parts = [visit(i, j, w / 2, h, near), visit(i + w / 2, j, w / 2, h, near)];
    else if (across > 1 && h > 4) cell.parts = [visit(i, j, w, h / 2, near), visit(i, j + h / 2, w, h / 2, near)];
    else if (!near.length) cells.push(cell);
    else for (const q of corners) {
      if (loose.get(q) !== false) loose.set(q, inside(q.u, q.v) && near.every(e => apart(q, e, w * du, h * dv) > CLEAR));
    }
    return cell;
  }
  const root = visit(0, 0, GRID, GRID, edges);
  const sizeAt = (u, v) => {
    const i = (u - u0) / du, j = (v - v0) / dv, holds = c => c && i <= c.i + c.w && j <= c.j + c.h;
    let cell = root;
    for (let next = root; next; next = cell.parts?.find(holds)) cell = next;
    return [cell.w * du, cell.h * dv];
  };
  return { cells, node, sizeAt, loose: [...loose].filter(([, clear]) => clear).map(([q]) => q) };
}

// Triangles between two rows of points that run the same way.
function zip(a, b, along, triangle) {
  if (a.length === 2 && b.length === 2) {
    const [p, q] = a, [r, s] = b, d = vSub(p.n, s.n), e = vSub(q.n, r.n), f = vSub(p.p, s.p), g = vSub(q.p, r.p);
    if (Math.abs(vDot(d, f)) + 1e-9 < Math.abs(vDot(e, g))) { triangle(p, q, s); triangle(p, s, r); } else { triangle(p, q, r); triangle(q, s, r); }
    return;
  }
  for (let i = 0, j = 0; i + 1 < a.length || j + 1 < b.length;) {
    if (j + 1 === b.length || (i + 1 < a.length && a[i][along] + a[i + 1][along] <= b[j][along] + b[j + 1][along])) triangle(a[i], a[++i], b[j]);
    else triangle(a[i], b[j + 1], b[j++]);
  }
}

// Fills the cells, each with the corners of its neighbours and the loose points on its sides, and returns the outer sides of them all,
// turned round.
function fillCells({ cells, node, loose }, sample, triangle) {
  const rows = new Map(), columns = new Map(), sides = new Map();
  const note = (map, line, at) => {
    if (!map.has(line)) map.set(line, new Set());
    map.get(line).add(at);
  };
  const corners = cells.flatMap(({ i, j, w, h }) => [node(i, j), node(i + w, j), node(i, j + h), node(i + w, j + h)]);
  for (const { i, j } of [...corners, ...loose]) { note(rows, j, i); note(columns, i, j); }
  for (const map of [rows, columns]) for (const [line, set] of map) map.set(line, [...set].sort((a, b) => a - b));
  const between = (list, a, b) => list.slice(list.indexOf(a), list.indexOf(b) + 1), next = (rim, k) => rim[(k + 1) % rim.length];
  for (const { i, j, w, h } of cells) {
    const [low, high] = [j, j + h].map(y => between(rows.get(y), i, i + w).map(x => node(x, y)));
    const [left, right] = [i, i + w].map(x => between(columns.get(x), j, j + h).map(y => node(x, y)));
    const rim = [...low, ...right.slice(1), ...high.toReversed().slice(1), ...left.toReversed().slice(1, -1)];
    if (left.length + right.length === 4) zip(low, high, 'u', triangle);
    else if (low.length + high.length === 4) zip(left, right, 'v', (a, b, c) => triangle(a, c, b));
    else {
      const [a, b] = [node(i, j), node(i + w, j + h)], centre = sample((a.u + b.u) / 2, (a.v + b.v) / 2);
      rim.forEach((q, k) => triangle(centre, q, next(rim, k)));
    }
    rim.forEach((q, k) => {
      const r = next(rim, k);
      if (!sides.delete(sideKey(r, q))) sides.set(sideKey(q, r), [r, q]);
    });
  }
  return [...sides.values()];
}

const extent = points => {
  let u0 = Infinity, v0 = Infinity, u1 = -Infinity, v1 = -Infinity;
  for (const { u, v } of points) {
    u0 = Math.min(u0, u); u1 = Math.max(u1, u);
    v0 = Math.min(v0, v); v1 = Math.max(v1, v);
  }
  return { u0, v0, u1, v1 };
};

// Things filed by the squares of a grid over the given points, to find those near a place.
class Files {
  constructor(points) {
    const { u0, v0, u1, v1 } = extent(points), n = Math.ceil(Math.sqrt(points.length));
    Object.assign(this, { u0, v0, n, across: n / (u1 - u0), up: n / (v1 - v0), squares: Array.from({ length: n * n }, () => []) });
  }
  column(u) { return clamp(Math.floor((u - this.u0) * this.across), 0, this.n - 1); }
  row(v) { return clamp(Math.floor((v - this.v0) * this.up), 0, this.n - 1); }
  // The squares that a box touches.
  over(u0, v0, u1, v1) {
    const i1 = this.column(u1), j0 = this.row(v0), j1 = this.row(v1), out = [];
    for (let i = this.column(u0); i <= i1; i++) for (let j = j0; j <= j1; j++) out.push(this.squares[i * this.n + j]);
    return out;
  }
  // An edge is in every square that the box round it touches.
  under([a, b]) { return this.over(Math.min(a.u, b.u), Math.min(a.v, b.v), Math.max(a.u, b.u), Math.max(a.v, b.v)); }
}

const TINY = 1e-14;
// Does the line from a to b cross the edge c d? The boxes round them, tried first, settle nearly all cases.
const crosses = (a, b, [c, d]) => a !== c && a !== d && b !== c && b !== d
  && Math.max(c.u, d.u) >= Math.min(a.u, b.u) && Math.min(c.u, d.u) <= Math.max(a.u, b.u)
  && Math.max(c.v, d.v) >= Math.min(a.v, b.v) && Math.min(c.v, d.v) <= Math.max(a.v, b.v)
  && turn(a, b, c) * turn(a, b, d) <= 0 && turn(c, d, a) * turn(c, d, b) <= 0;
// Does the triangle a b c hold the point q?
const holds = (a, b, c, q) => q !== a && q !== b && q !== c && turn(a, b, q) > -TINY && turn(b, c, q) > -TINY && turn(c, a, q) > -TINY;

// The point that sees the edge a b under the widest angle, of those whose triangle crosses no wall and holds no other point.
function widest(a, b, w, h, near, walls) {
  const seen = [];
  for (const c of near) if (c !== a && c !== b && turn(a, b, c) > TINY) {
    const x = (a.u - c.u) / w, y = (a.v - c.v) / h, z = (b.u - c.u) / w, t = (b.v - c.v) / h;
    seen.push({ c, cosine: (x * z + y * t) / Math.sqrt((x * x + y * y) * (z * z + t * t)) });
  }
  // One of the first few nearly always fits, so sorting them all would be a waste.
  while (seen.length) {
    const best = seen.reduce((x, y) => y.cosine < x.cosine ? y : x), { c } = best;
    if (!walls.some(e => crosses(a, c, e) || crosses(b, c, e)) && !near.some(q => holds(a, b, c, q))) return best;
    seen.splice(seen.indexOf(best), 1);
  }
  return null;
}

// Triangles over what lies to the left of the given edges, in rings of three points. Each edge takes the point that sees it under the
// widest angle (Delaunay's rule), in a plane stretched so that the cells around it are square: the triangles stretch like the cells do.
function fill(front, loose, sizeAt) {
  const points = [...new Set([...front.flat(), ...loose])], places = new Files(points);
  points.forEach((q, k) => { q.k = k; places.over(q.u, q.v, q.u, q.v)[0].push(q); });
  // The edges that still need a triangle. New ones must not cross them.
  const open = new Map(), walls = new Files(points), triangles = [];
  const push = edge => {
    open.set(sideKey(...edge), edge);
    for (const square of walls.under(edge)) square.push(edge);
  };
  const take = (a, b) => {
    const edge = open.get(sideKey(a, b));
    if (!edge) return false;
    for (const square of walls.under(edge)) square.splice(square.indexOf(edge), 1);
    return open.delete(sideKey(a, b));
  };
  front.forEach(push);

  // The apex over an edge, among the points at most a few cells away; if they do not settle it, among more.
  function apex(a, b) {
    const u = (a.u + b.u) / 2, v = (a.v + b.v) / 2, [w, h] = sizeAt(u, v), length = Math.hypot((b.u - a.u) / w, (b.v - a.v) / h);
    for (let cells = 1.5; cells < 1e7; cells *= 2.5) {
      const reach = cells * Math.max(1, length), box = [u - reach * w, v - reach * h, u + reach * w, v + reach * h];
      const near = places.over(...box).flat(), best = widest(a, b, w, h, near, walls.over(...box).flat());
      // Any point that sees the edge better lies in the circle through the three.
      if (best && (near.length === points.length || reach > length / 2 * (1 + Math.abs(best.cosine)) / Math.sqrt(1 - best.cosine ** 2))) return best.c;
    }
    throw new Error(`Cut edges cross beside ${a.tag} at ${a.p.map(x => Math.round(x * 1000))} mm`);
  }
  while (open.size) {
    const [a, b] = open.values().next().value, triangle = [a, b, apex(a, b)];
    triangles.push(triangle);
    for (const [x, y] of sidesOf(triangle)) if (!take(x, y)) push([y, x]);
  }
  return triangles;
}

// Fills the belt beside the cut edges. Where one of its inner sides is too far off the sheet, the triangles there give way to new ones
// round the middle of that side.
function fillBelt(front, loose, sizeAt, sample, coarse) {
  const settled = [];
  let fresh = fill(front, loose, sizeAt);
  for (let round = 0; round < 4; round++) {
    const beside = new Map(), off = [], torn = new Set();
    for (const t of fresh) for (const [a, b] of sidesOf(t)) {
      const other = beside.get(sideKey(b, a));
      if (!other) { beside.set(sideKey(a, b), t); continue; }
      const middle = sample((a.u + b.u) / 2, (a.v + b.v) / 2), by = miss([a.own ?? a, middle, b.own ?? b], coarse);
      if (by > LOOSE && vLen(vSub(a.p, b.p)) > SHORT) {
        off.push({ by, middle });
        torn.add(t).add(other);
      }
    }
    if (!off.length) break;
    // The worst middles first, and no others close to them.
    const middles = [], border = new Map();
    for (const { middle } of off.sort((a, b) => b.by - a.by)) {
      const [w, h] = sizeAt(middle.u, middle.v);
      if (middles.every(q => Math.hypot((q.u - middle.u) / w, (q.v - middle.v) / h) > .5)) middles.push(middle);
    }
    for (const t of torn) for (const [a, b] of sidesOf(t)) if (!border.delete(sideKey(b, a))) border.set(sideKey(a, b), [a, b]);
    settled.push(...fresh.filter(t => !torn.has(t)));
    fresh = fill([...border.values()], [...[...torn].flat(), ...middles], sizeAt);
  }
  return [...settled, ...fresh];
}

// Points at an even pitch inside a face, for sheets that are only defined there.
function evenly(edges, { u0, v0, u1, v1 }, pitch, sample) {
  const inside = insideTest(edges, v0, v1), rows = Math.ceil((v1 - v0) / pitch), out = [];
  for (let i = 0; i < rows; i++) for (let u = u0 + (i % 2) * pitch / 2; u < u1; u += pitch) {
    const v = v0 + (i + .5) / rows * (v1 - v0);
    if (inside(u, v) && edges.every(e => apart({ u, v }, e, pitch, pitch) > .44)) out.push(sample(u, v));
  }
  return out;
}

// `loops`: closed rows of vertices, the outline anticlockwise and its holes clockwise. `sample(u, v)` makes such
// a vertex. `coarse` allows that many times the usual error, and `pitch` asks for even points instead of cells.
function surfaceMesh(loops, sample, triangle, { pitch, coarse = 1 } = {}) {
  const edges = loops.flatMap(loop => loop.map((q, i) => [q, loop[(i + 1) % loop.length]])), box = extent(loops[0]);
  const put = triangles => triangles.forEach(t => triangle(...t));
  if (pitch) return put(fill(edges, evenly(edges, box, pitch, sample), () => [pitch, pitch]));
  const grid = cellsOf(edges, box, sample, coarse), sides = fillCells(grid, sample, triangle);
  put(fillBelt([...edges, ...sides], grid.loose, grid.sizeAt, sample, coarse));
}

export { surfaceMesh, turn, vertex };
