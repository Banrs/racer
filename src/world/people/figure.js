// The whole driver as one mesh in the rest pose: the draped overall, gloves, boots and belt, then what the driver's own
// eyes never see (collar, hood, head restraint, helmet). Two index lists share its vertices: the near mesh, and a far one
// of about a quarter of the triangles. Each starts with the harness, left out until the driver has buckled up.
//
// The overall has two shapes, standing and seated (tools/tailor_driver.mjs). Each vertex says which joints it creases
// with (`flex`: shoulder, elbow, hip, knee) and on which side of the body (`side`: -1 left .. 1 right); the pose gives how
// far each joint is bent (rig.js), and the vertex moves from its standing place toward its seated one by that much.
import { PZONE } from './assets.js';
import { BONE, BONE_NAMES, HELMET_SLOT } from './skeleton.js';
import { ease, Mesh } from './form.js';
import { addBoot, addRestraint, addHarness } from './gear.js';
import { POST, lifted, buildHelmet } from './helmet.js';

const { abs, max, min, hypot } = Math;

function smoothNormals(P, F) {
  const n = new Float32Array(P.length);
  for (let t = 0; t < F.length; t += 3) {
    const a = F[t] * 3, b = F[t + 1] * 3, c = F[t + 2] * 3;
    const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2], vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
    const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
    n[a] += x; n[a + 1] += y; n[a + 2] += z; n[b] += x; n[b + 1] += y; n[b + 2] += z; n[c] += x; n[c + 1] += y; n[c + 2] += z;
  }
  for (let i = 0; i < n.length; i += 3) { const l = hypot(n[i], n[i + 1], n[i + 2]) || 1; n[i] /= l; n[i + 1] /= l; n[i + 2] /= l; }
  return n;
}

// How deep each vertex lies in a fold, 0..1 (0.5: flat): how far its neighbours stand out along its normal, spread over a
// couple of rings so that a fold shades as one.
function hollows(P, N, F) {
  const n = P.length / 3, sum = new Float32Array(n), count = new Float32Array(n);
  let h = new Float32Array(n);
  for (let t = 0; t < F.length; t++) {
    const a = F[t], b = F[t % 3 === 2 ? t - 2 : t + 1], d = [0, 1, 2].map((k) => P[b * 3 + k] - P[a * 3 + k]), l = hypot(d[0], d[1], d[2]) || 1;
    sum[a] += (d[0] * N[a * 3] + d[1] * N[a * 3 + 1] + d[2] * N[a * 3 + 2]) / l; sum[b] -= (d[0] * N[b * 3] + d[1] * N[b * 3 + 1] + d[2] * N[b * 3 + 2]) / l;
    count[a]++; count[b]++;
  }
  for (let i = 0; i < n; i++) h[i] = count[i] ? sum[i] / count[i] : 0;
  for (let it = 0; it < 7; it++) {
    sum.fill(0); count.fill(0);
    for (let t = 0; t < F.length; t++) { const a = F[t], b = F[t % 3 === 2 ? t - 2 : t + 1]; sum[a] += h[b]; sum[b] += h[a]; count[a]++; count[b]++; }
    h = h.map((v, i) => count[i] ? 0.4 * v + 0.6 * sum[i] / count[i] : 0);
  }
  return h.map((v) => min(1, max(0, 0.5 + 2.4 * v)));
}

function buildFigure(body) {
  const { cloth, bones } = body, head = Object.fromEntries(bones.map((b) => [b.name, b.head]));
  // ---- the kit: boots (seen by the driver), then restraint, tethers and helmet
  const boots = new Mesh(), bootSkin = [], worn = new Mesh(), wornSkin = [];
  addBoot(boots, -1, head.footL, bootSkin); addBoot(boots, 1, head.footR, bootSkin);
  addRestraint(worn, wornSkin);
  const helmet = buildHelmet(), hat = worn.z.length;
  tethers(worn, wornSkin);
  const kits = [boots.done(), worn.done(), helmet], skins = [bootSkin, wornSkin, null];
  // the belts, laid over the overall and the restraint's yoke in both shapes
  const beltSkin = [], rides = [], belts = [cloth.standing, cloth.seated].map((P, k) => { const mesh = new Mesh(); addHarness(mesh, { P, F: cloth.corners }, { P: kits[1].positions, F: kits[1].indices }, k ? [] : beltSkin, k ? [] : rides); return mesh.done(); });
  const gloves = refineGloves(body, head);
  gloves.tuck(cloth.standing); gloves.tuck(cloth.seated);

  const neck = neckEdge(cloth), stored = cloth.first, kit = kits.reduce((n, k) => n + k.zones.length, 0);
  const total = stored + cloth.count + kit + neck.length + 1 + belts[0].zones.length + gloves.count;
  const M = {
    count: total, positions: new Float32Array(total * 3), normals: new Float32Array(total * 3), seat: new Float32Array(total * 3), seatNormals: null,
    pattern: new Float32Array(total * 3), build: new Float32Array(total * 3), joints: new Uint8Array(total * 4), weights: new Uint8Array(total * 4),
    zones: new Uint8Array(total), hollow: new Float32Array(total).fill(0.5), seatHollow: new Float32Array(total).fill(0.5), flex: new Uint8Array(total * 4), side: new Int8Array(total),
    bones, anchors: body.anchors,
  };
  // ---- the stored pieces as they are
  M.positions.set(body.positions.subarray(0, stored * 3)); M.normals.set(body.normals.subarray(0, stored * 3)); M.pattern.set(body.positions.subarray(0, stored * 3));
  M.build.set(body.buildDelta.subarray(0, stored * 3)); M.joints.set(body.joints.subarray(0, stored * 4)); M.weights.set(body.weights.subarray(0, stored * 4)); M.zones.set(body.zones.subarray(0, stored));
  for (let i = 0; i < stored; i++) M.hollow[i] = M.seatHollow[i] = 0.5 + body.fold[i] / 510;
  // ---- the overall: its middles carry the mean of their ends
  const at = stored, corners = body.zones.length - stored, { ends, fine } = cloth;
  M.positions.set(cloth.standing, at * 3); M.pattern.set(cloth.pattern, at * 3);
  for (let q = 0; q < cloth.count * 3; q++) M.seat[at * 3 + q] = cloth.seated[q] - cloth.standing[q];
  M.build.set(body.buildDelta.subarray(stored * 3), at * 3);
  for (let i = 0; i < cloth.count; i++) {
    const v = at + i;
    if (i < corners) for (let k = 0; k < 4; k++) { M.joints[v * 4 + k] = body.joints[v * 4 + k]; M.weights[v * 4 + k] = body.weights[v * 4 + k]; }
    else {
      const a = at + ends[(i - corners) * 2], b = at + ends[(i - corners) * 2 + 1];
      for (let k = 0; k < 3; k++) M.build[v * 3 + k] = (M.build[a * 3 + k] + M.build[b * 3 + k]) / 2;
      meanSkin(M, v, a, b);
    }
    creases(M, v, head);
  }
  const N0 = smoothNormals(cloth.standing, fine), N1 = smoothNormals(cloth.seated, fine);
  M.normals.set(N0, at * 3); M.seatNormals = M.normals.slice(); M.seatNormals.set(N1, at * 3);
  M.hollow.set(hollows(cloth.standing, N0, fine), at); M.seatHollow.set(hollows(cloth.seated, N1, fine), at);

  // ---- index lists: [the driver's own view | the rest]
  const own = [Array.from(gloves.fine), []], rest = [[], []], hidden = new Set([PZONE.BALACLAVA, PZONE.SUIT]);
  for (let t = 0; t < cloth.from; t += 3) {
    const v = body.indices[t], list = hidden.has(body.zones[v]) || (body.zones[v] === PZONE.TRIM && body.positions[v * 3 + 1] > 1.4) ? rest : own;
    for (const l of list) if (l !== own[0] || body.zones[v] !== PZONE.GLOVE) for (let k = 0; k < 3; k++) l.push(body.indices[t + k]);
  }
  const lists = [fine, cloth.corners].map((F) => gloves.outside(cloth.standing, F));
  for (let j = 0; j < 2; j++) for (let t = 0, F = lists[j]; t < F.length; t += 3) {
    const l = (atNeck(cloth, F, t) ? rest : own)[j];
    l.push(at + F[t], at + F[t + 1], at + F[t + 2]);
  }
  let base = at + cloth.count;
  kits.forEach((kit, n) => {
    const count = kit.zones.length, onHead = kit === helmet;
    M.positions.set(kit.positions, base * 3); M.normals.set(kit.normals, base * 3); M.seatNormals.set(kit.normals, base * 3); M.zones.set(kit.zones, base);
    for (let i = 0; i < count; i++) {
      const v = base + i, skin = onHead || (n === 1 && i >= hat && wornSkin[i] === null) ? [[HELMET_SLOT, 1]] : skins[n][i];
      M.pattern[v * 3] = kit.uv[i * 2]; M.pattern[v * 3 + 1] = kit.uv[i * 2 + 1];
      let left = 255;
      skin.forEach(([joint, w], k) => { const q = k === skin.length - 1 ? left : Math.round(w * 255); M.joints[v * 4 + k] = joint; M.weights[v * 4 + k] = q; left -= q; });
    }
    const [near, far] = n === 0 ? own : rest;
    for (const v of kit.indices) near.push(base + v);
    for (const v of kit.far) far.push(base + v);
    base += count;
  });
  // the driver's own view has no collar or hood: dark lining closes the neck
  neck.forEach((e, i) => cap(M, base + i, at + e[0]));
  const middle = base + neck.length;
  M.zones[middle] = PZONE.BALACLAVA; M.normals[middle * 3 + 1] = M.seatNormals[middle * 3 + 1] = 1;
  M.joints[middle * 4] = BONE.spine5; M.weights[middle * 4] = 255;
  for (const e of neck) for (let k = 0; k < 3; k++) M.positions[middle * 3 + k] += cloth.standing[e[0] * 3 + k] / neck.length;
  M.positions[middle * 3 + 1] -= 0.012;
  const next = new Map(neck.map((e, i) => [e[0], i]));
  neck.forEach((e, i) => own[0].push(base + i, base + next.get(e[1]), middle));
  // the gloves' new vertices, and the belts
  const cuffs = middle + 1, web = cuffs + gloves.count;
  gloves.write(M, cuffs);
  for (let i = 0; i < own[0].length && i < gloves.fine.length; i++) if (own[0][i] >= GLOVE_NEW) own[0][i] += cuffs - GLOVE_NEW;
  layBelts(M, belts, beltSkin, rides, web, at);
  // what the pattern of the kit means: x, y as kit.uv; z the height in the rest pose (the boots' panels)
  for (let v = at + cloth.count; v < cuffs; v++) M.pattern[v * 3 + 2] = M.positions[v * 3 + 1];
  const list = (belt, a, b) => ({ indices: Uint32Array.from([...Array.from(belt, (v) => web + v), ...a, ...b]), belts: belt.length, own: belt.length + a.length });
  M.near = list(belts[0].indices, own[0], rest[0]); M.far = list(belts[0].far, own[1], rest[1]);
  return M;
}

// The belts ride with the trunk: each row as the cloth beneath it does (the legs' share given to the hips), with the
// overall's own build and creases there; over the shoulders with the restraint. What a row takes is blended along its belt.
function layBelts(M, [standing, seated], skin, rides, base, at) {
  M.positions.set(standing.positions, base * 3); M.normals.set(standing.normals, base * 3); M.seatNormals.set(seated.normals, base * 3); M.zones.set(standing.zones, base);
  // a row: the weights of the trunk's joints (hips .. spine5, the first in the palette), four creases, the build's morph, the side
  const top = BONE.spine5, n = top + 1;
  const belts = rides.map((rows) => {
    let out = rows.map(({ at: touch, high }) => {
      const v = new Float64Array(n + 8), from = at + touch;
      if (touch === null) { v[top] = 1; return v; }
      for (let k = 0; k < 4; k++) { const j = M.joints[from * 4 + k], w = M.weights[from * 4 + k] / 255; v[LEG[j] ? 0 : min(j, top)] += w * (1 - high); v[n + k] = M.flex[from * 4 + k]; }
      for (let k = 0; k < 3; k++) v[n + 4 + k] = M.build[from * 3 + k];
      v[top] += high; v[n + 7] = M.side[from];
      return v;
    });
    for (let it = 0; it < 24; it++) out = out.map((v, i) => v.map((x, k) => x * 0.5 + (out[max(0, i - 1)][k] + out[min(out.length - 1, i + 1)][k]) * 0.25));
    return out;
  });
  skin.forEach(([belt, row], i) => {
    const v = base + i, r = belts[belt][row];
    strongest(M, v, Array.from(r.subarray(0, n), (w, j) => [j, w]));
    for (let k = 0; k < 4; k++) M.flex[v * 4 + k] = Math.round(r[n + k]);
    for (let k = 0; k < 3; k++) { M.seat[v * 3 + k] = seated.positions[i * 3 + k] - standing.positions[i * 3 + k]; M.build[v * 3 + k] = r[n + 4 + k]; }
    M.side[v] = Math.round(r[n + 7]);
    M.pattern[v * 3] = standing.uv[i * 2]; M.pattern[v * 3 + 2] = standing.uv[i * 2 + 1];
  });
}

// ---------------------------------------------------------------- the gloves
// Stored coarse (a cuff has 20 sides). Near by, every triangle is cut in four, the new vertices lifted onto the curve that
// the corners' normals describe, and each cuff gets a rolled hem with the lining turned in behind it.
const GLOVE_NEW = 1 << 20;             // (new vertices count from here until their place in the figure is known)
const HEM = [[0.0003, -0.0016], [0.0017, -0.0006], [0.0022, 0.0010], [0.0014, 0.0025], [0, 0.0030], [-0.0015, 0.0024], [-0.0022, 0.0008], [-0.0021, -0.0050], [-0.0024, -0.0240]];
function refineGloves(body, head) {
  const P = body.positions, N = body.normals, corners = [], V = [];
  for (let t = 0; t < body.cloth.from; t += 3) if (body.zones[body.indices[t]] === PZONE.GLOVE) corners.push(body.indices[t], body.indices[t + 1], body.indices[t + 2]);
  // seams have a vertex for each side: both sides share one normal here, so that they stay closed
  const key = (i) => `${Math.round(P[i * 3] * 2e4)},${Math.round(P[i * 3 + 1] * 2e4)},${Math.round(P[i * 3 + 2] * 2e4)}`, shared = new Map(), middles = new Map(), half = new Map();
  for (const i of new Set(corners)) { const k = key(i), n = shared.get(k) || [0, 0, 0]; for (let j = 0; j < 3; j++) n[j] += N[i * 3 + j]; shared.set(k, n); }
  for (const n of shared.values()) { const l = hypot(...n) || 1; for (let j = 0; j < 3; j++) n[j] /= l; }
  const middle = (a, b) => {
    const id = min(a, b) * 65536 + max(a, b);
    if (!middles.has(id)) {
      const na = shared.get(key(a)), nb = shared.get(key(b)), d = [0, 1, 2].map((k) => P[b * 3 + k] - P[a * 3 + k]);
      const ra = d[0] * na[0] + d[1] * na[1] + d[2] * na[2], rb = d[0] * nb[0] + d[1] * nb[1] + d[2] * nb[2];
      const p = [0, 1, 2].map((k) => P[a * 3 + k] + d[k] / 2 + (rb * nb[k] - ra * na[k]) / 8), n = [0, 1, 2].map((k) => N[a * 3 + k] + N[b * 3 + k]), l = hypot(...n) || 1;
      middles.set(id, V.push({ p, n: n.map((x) => x / l), a, b }) - 1 + GLOVE_NEW);
    }
    return middles.get(id);
  };
  const fine = [];
  for (let t = 0; t < corners.length; t += 3) {
    const [a, b, c] = corners.slice(t, t + 3), x = middle(a, b), y = middle(b, c), z = middle(c, a);
    fine.push(a, x, z, x, b, y, z, y, c, x, y, z);
    for (const [u, v] of [[a, b], [b, c], [c, a]]) half.set(key(u) + '|' + key(v), [u, v]);
  }
  // each open edge, followed round the cuff
  const open = new Map([...half].filter(([k]) => !half.has(k.split('|').reverse().join('|'))).map(([k, e]) => [k.split('|')[0], e]));
  const mouths = [];
  while (open.size) {
    const ring = [];
    for (let k = open.keys().next().value; open.has(k);) { const [a, b] = open.get(k); open.delete(k); ring.push({ p: [0, 1, 2].map((j) => P[a * 3 + j]), n: shared.get(k), a, b: a }, { ...V[middle(a, b) - GLOVE_NEW] }); k = key(b); }
    const s = ring[0].p[0] < 0 ? 'L' : 'R', arm = [0, 1, 2].map((k) => head['forearm' + s][k] - head['hand' + s][k]), first = V.length, w = HEM.length, rows = ring.length;
    const al = hypot(...arm), mean = [0, 1, 2].map((k) => ring.reduce((m, q) => m + q.p[k], 0) / rows);
    mouths.push({ mean, arm: arm.map((v) => v / al), ring: ring.map((q) => q.p) });
    ring.forEach(({ p, n, a, b }, r) => {
      const before = ring[(r + rows - 1) % rows].p, after = ring[(r + 1) % rows].p, t = after.map((v, k) => v - before[k]), tl = hypot(...t);
      let away = [n[1] * t[2] - n[2] * t[1], n[2] * t[0] - n[0] * t[2], n[0] * t[1] - n[1] * t[0]].map((v) => v / tl);
      if (away[0] * arm[0] + away[1] * arm[1] + away[2] * arm[2] < 0) away = away.map((v) => -v);
      HEM.forEach(([out, on], c) => {
        const q = HEM[max(0, c - 1)], e = HEM[min(w - 1, c + 1)], du = e[0] - q[0], dv = e[1] - q[1], l = hypot(du, dv);
        V.push({ p: p.map((v, k) => v + n[k] * out + away[k] * on), n: n.map((v, k) => (v * dv - away[k] * du) / l), a, b });
      });
    });
    for (let r = 0; r < rows; r++) for (let c = 0; c < w - 1; c++) {
      const a = GLOVE_NEW + first + r * w + c, b = GLOVE_NEW + first + ((r + 1) % rows) * w + c;
      fine.push(a, a + 1, b + 1, a, b + 1, b);
    }
  }
  // how far a point of the overall lies up its glove, and the way out from the arm there
  const inside = (P, i) => {
    const m = mouths.find((q) => q.mean[0] * P[i * 3] > 0), d = [0, 1, 2].map((k) => P[i * 3 + k] - m.mean[k]), up = -(d[0] * m.arm[0] + d[1] * m.arm[1] + d[2] * m.arm[2]);
    return { m, up, out: d.map((v, k) => v + up * m.arm[k]) };
  };
  return {
    fine, count: V.length,
    // the sleeve goes into the glove: drawn in to pass the hem, and left out beyond that
    tuck(P) {
      for (let i = 0; i < P.length / 3; i++) {
        if (abs(P[i * 3]) < 0.38 || P[i * 3 + 1] > 1.25) continue;
        const { m, up, out } = inside(P, i), r = hypot(...out), w = ease(-0.030, -0.004, up);
        if (!w || r < 1e-4) continue;
        let near = -2, limit = r;
        for (const p of m.ring) { const d = p.map((v, k) => v - m.mean[k]), l = hypot(...d), c = (d[0] * out[0] + d[1] * out[1] + d[2] * out[2]) / (l * r); if (c > near) { near = c; limit = l * 0.78 - 0.002; } }
        if (r > limit) for (let k = 0; k < 3; k++) P[i * 3 + k] -= out[k] * (1 - limit / r) * w;
      }
    },
    outside(P, F) {
      const deep = (v) => abs(P[v * 3]) > 0.38 && P[v * 3 + 1] < 1.25 && inside(P, v).up > 0.018, keep = [];
      for (let t = 0; t < F.length; t += 3) if (!(deep(F[t]) && deep(F[t + 1]) && deep(F[t + 2]))) keep.push(F[t], F[t + 1], F[t + 2]);
      return keep;
    },
    write(M, base) {
      V.forEach(({ p, n, a, b }, i) => {
        const v = base + i;
        for (let k = 0; k < 3; k++) { M.positions[v * 3 + k] = M.pattern[v * 3 + k] = p[k]; M.normals[v * 3 + k] = M.seatNormals[v * 3 + k] = n[k]; M.build[v * 3 + k] = (M.build[a * 3 + k] + M.build[b * 3 + k]) / 2; }
        meanSkin(M, v, a, b);
        M.zones[v] = PZONE.GLOVE; M.hollow[v] = M.seatHollow[v] = (M.hollow[a] + M.hollow[b]) / 2;
      });
    },
  };
}

// The near mesh's triangles that go with the collar rather than the shoulders, and the edge between the two: [from, to] each,
// as the shoulders' triangles run.
const atNeck = (cloth, F, t) => max(cloth.pattern[F[t] * 3 + 1], cloth.pattern[F[t + 1] * 3 + 1], cloth.pattern[F[t + 2] * 3 + 1]) > 1.49;
function neckEdge(cloth) {
  const F = cloth.fine, half = new Map();
  for (let t = 0; t < F.length; t += 3) if (atNeck(cloth, F, t)) for (let k = 0; k < 3; k++) half.set(F[t + k] * 65536 + F[t + (k + 1) % 3], 1);
  const edge = [];
  for (let t = 0; t < F.length; t += 3) if (!atNeck(cloth, F, t)) for (let k = 0; k < 3; k++) { const a = F[t + k], b = F[t + (k + 1) % 3]; if (half.has(b * 65536 + a)) edge.push([b, a]); }
  return edge;
}
function cap(M, v, from) {
  for (const list of [M.positions, M.seat, M.build]) for (let k = 0; k < 3; k++) list[v * 3 + k] = list[from * 3 + k];
  for (let k = 0; k < 4; k++) { M.joints[v * 4 + k] = M.joints[from * 4 + k]; M.weights[v * 4 + k] = M.weights[from * 4 + k]; M.flex[v * 4 + k] = M.flex[from * 4 + k]; }
  M.side[v] = M.side[from]; M.zones[v] = PZONE.BALACLAVA; M.normals[v * 3 + 1] = M.seatNormals[v * 3 + 1] = 1;
}

// A vertex hung on the four strongest of [joint, weight].
function strongest(M, v, list) {
  const best = list.sort((x, y) => y[1] - x[1]).slice(0, 4), scale = 255 / best.reduce((s, x) => s + x[1], 0);
  let left = 255;
  best.forEach(([joint, w], k) => { const q = k === best.length - 1 ? left : min(left, Math.round(w * scale)); M.joints[v * 4 + k] = joint; M.weights[v * 4 + k] = q; left -= q; });
}
function meanSkin(M, v, a, b) {
  const sum = new Map();
  for (const s of [a, b]) for (let k = 0; k < 4; k++) { const w = M.weights[s * 4 + k]; if (w) sum.set(M.joints[s * 4 + k], (sum.get(M.joints[s * 4 + k]) || 0) + w); }
  strongest(M, v, [...sum]);
}

// Which joints a vertex of the overall creases with.
const LEG = BONE_NAMES.map((n) => /^(thigh|shin|foot|toe)/.test(n)), ARM = BONE_NAMES.map((n, j) => !LEG[j] && j >= BONE.upperArmL);
function creases(M, v, head) {
  let arm = 0, leg = 0;
  for (let k = 0; k < 4; k++) {
    const j = M.joints[v * 4 + k], w = M.weights[v * 4 + k] / 255;
    if (ARM[j]) arm += w; else if (LEG[j]) leg += w;
  }
  const x = M.pattern[v * 3], y = M.pattern[v * 3 + 1], z = M.pattern[v * 3 + 2], s = x < 0 ? 'L' : 'R', trunk = max(0, 1 - arm - leg);
  const along = (a, b) => { const p = head[a + s], q = head[b + s], d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]]; return ((x - p[0]) * d[0] + (y - p[1]) * d[1] + (z - p[2]) * d[2]) / (d[0] ** 2 + d[1] ** 2 + d[2] ** 2); };
  const elbow = ease(0.28, 0.62, along('upperArm', 'forearm')), knee = ease(0.34, 0.70, along('thigh', 'shin')), low = ease(1.32, 1.18, y);
  const f = [arm * (1 - elbow) + trunk * (1 - low), arm * elbow, leg * (1 - knee) + trunk * low, leg * knee], sum = f[0] + f[1] + f[2] + f[3];
  for (let k = 0; k < 4; k++) M.flex[v * 4 + k] = Math.round(f[k] / sum * 255);
  const across = max(-1, min(1, (x - 0.002) / 0.11));
  M.side[v] = Math.round(127 * (trunk * across * (1.5 - 0.5 * across * across) + (1 - trunk) * (x < 0 ? -1 : 1)));
}

// The restraint's tethers: a strap each side from the collar to the helmet's post. One end rides on the chest, the other on
// the helmet (its place given in the head's frame).
function tethers(M, skin) {
  for (const s of [1, -1]) {
    const post = lifted(s * POST.t, POST.y, 0.0085), slot = [s * 0.0860, 1.5800, 0.1230], base = M.z.length;
    const ring = [[0.0008, 0.0085], [0.0008, -0.0085], [-0.0008, -0.0085], [-0.0008, 0.0085]];
    for (const [end, p] of [[0, slot], [1, post]]) for (const [out, up] of ring) {
      const n = out > 0 ? 1 : -1, q = [p[0] + s * out + (end ? 0 : 0.0019), p[1] + up * 0.8, p[2] + up * 0.45];
      M.vertex(q, [s * n * 0.8, 0, n * 0.6], PZONE.STRAP, end, up); skin.push(end ? null : [[BONE.spine5, 1]]);
    }
    for (let k = 0; k < 4; k++) { const a = base + k, b = base + (k + 1) % 4, c = a + 4, d = b + 4, F = s > 0 ? [a, b, d, a, d, c] : [a, d, b, a, c, d]; M.i.push(...F); M.far.push(...F); }
  }
}

export { buildFigure };
