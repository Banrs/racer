import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { CIRCUITS } from '../src/world/circuits/index.js';
import { prepareCircuit } from '../src/world/track/surveyedroad.js';
import { getTrack, BARRIER } from '../src/world/track/track.js';
import { buildBarriers, barrierLinks } from '../src/world/trackside/trackside.js';

// The hand-annotated barrier lines (tools/survey/anchors/<layout>_barriers.json: runs { type, pts [[s, e]] } in
// planform stations, gaps { L, R: [[s0, s1]] }) and the planform station of lap station 0 (tools/survey/shipped_lap.py):
// lap station = (s - s0) mod n, as circuit_export.barrier_runs reads them.
const S0 = { spa: 6625.80, sarthe: 13623.9026, nordschleife: 20734.0554, nurburgring24h: 25119.4663 };
const mod = (x, m) => ((x % m) + m) % m;

// Per lap station of one side: the anchor run the cars meet there (the nearer where two share a station; -1: none
// reaches) and its e.
function anchorRuns(runs, s0, n) {
  const rid = new Int32Array(n).fill(-1), e = new Float64Array(n).fill(NaN);
  runs.forEach((r, j) => {
    const sl = [mod(r.pts[0][0] - s0, n)];
    for (let k = 1; k < r.pts.length; k++) sl.push(sl[k - 1] + mod(r.pts[k][0] - r.pts[k - 1][0] + n / 2, n) - n / 2);
    for (let st = Math.ceil(Math.min(...sl)), k = 0; st <= Math.floor(Math.max(...sl)); st++) {
      while (k + 2 < sl.length && sl[k + 1] < st) k++;
      const u = sl[k + 1] > sl[k] ? Math.min(1, Math.max(0, (st - sl[k]) / (sl[k + 1] - sl[k]))) : 0;
      const v = r.pts[k][1] + (r.pts[k + 1][1] - r.pts[k][1]) * u, i = mod(st, n);
      if (rid[i] < 0 || v < e[i]) { rid[i] = j; e[i] = v; }
    }
  });
  return rid;
}

test('surveyed barriers: nothing drawn over no-barrier stretches and gaps, no connector across a step', async () => {
  for (const def of CIRCUITS) {
    await prepareCircuit(def);
    const track = getTrack(def.id), n = track.n;
    const links = [barrierLinks(track, 0), barrierLinks(track, 1)];
    if (!S0[def.id]) {
      // hand-laid circuits (Val d'Arvenne): the barrier is drawn all round, as before
      assert.ok(links.every((L) => L.every((v) => v === 1)), `${def.id}: barrier drawn all round`);
      continue;
    }
    const A = JSON.parse(readFileSync(new URL(`../tools/survey/anchors/${def.id}_barriers.json`, import.meta.url), 'utf8'));
    for (let side = 0; side < 2; side++) {
      const tag = `${def.id} ${'LR'[side]}`, runs = A['LR'[side]], L = links[side], W = track.wall[side];
      const rid = anchorRuns(runs, S0[def.id], n), touched = (i) => L[i] || L[mod(i - 1, n)];
      const bad = [];
      // (1) no drawn barrier at a station the anchors give to a 'none' run, or inside an opening (gap)
      for (let i = 0; i < n; i++) if (rid[i] >= 0 && runs[rid[i]].type === 'none' && touched(i)) bad.push(`none run, station ${i}`);
      for (const [g0, g1] of A.gaps[side ? 'R' : 'L']) {
        const i0 = Math.round(g0 - S0[def.id]), i1 = Math.round(g1 - S0[def.id]) + (g1 < g0 ? n : 0);
        for (let i = i0 + 1; i < i1; i++) if (touched(mod(i, n))) bad.push(`gap ${g0}-${g1}, station ${mod(i, n)}`);
      }
      // (2) a drawn segment that steps more than 1.5 m across the track between adjacent stations follows the anchors'
      // line: both stations on one run, or on two runs that meet end to start (a steep taper, not a step between runs)
      for (let k = 0; k < n; k++) {
        const b = (k + 1) % n;
        if (!L[k] || Math.abs(W[b] - W[k]) <= 1.5) continue;
        const ra = runs[rid[k]], rb = runs[rid[b]];
        const meet = ra && rb && (ra === rb || (Math.abs(mod(rb.pts[0][0] - ra.pts.at(-1)[0] + n / 2, n) - n / 2) <= 1.5
          && Math.abs(rb.pts[0][1] - ra.pts.at(-1)[1]) <= 1.5));
        if (!meet) bad.push(`step of ${(W[b] - W[k]).toFixed(2)} m drawn at station ${k}`);
      }
      assert.deepEqual(bad.slice(0, 6), [], `${tag}: ${bad.length} problems`);
      // (3) and nothing else is left out, judged on the anchors (not the track's own flags): an undrawn link has a
      // 'none' run or no run at an end, an end inside an opening, or lies between two runs that do not meet
      const inGap = new Uint8Array(n);
      for (const [g0, g1] of A.gaps[side ? 'R' : 'L']) {
        const i1 = Math.round(g1 - S0[def.id]) + (g1 < g0 ? n : 0);
        for (let i = Math.round(g0 - S0[def.id]); i <= i1; i++) inGap[mod(i, n)] = 1;
      }
      const meets = (ra, rb) => Math.abs(mod(rb.pts[0][0] - ra.pts.at(-1)[0] + n / 2, n) - n / 2) <= 1.5 && Math.abs(rb.pts[0][1] - ra.pts.at(-1)[1]) <= 1.5;
      const left = [];
      for (let k = 0; k < n; k++) {
        const b = (k + 1) % n;
        if (L[k] || rid[k] < 0 || rid[b] < 0 || inGap[k] || inGap[b]) continue;
        const ra = runs[rid[k]], rb = runs[rid[b]];
        if (ra.type === 'none' || rb.type === 'none' || (ra !== rb && !meets(ra, rb))) continue;
        left.push(k);
      }
      assert.deepEqual(left.slice(0, 6), [], `${tag}: ${left.length} links left out`);
    }
    // (4) the built meshes keep to it: every barrier or fence quad spans only drawn links on its side (vertex u: the
    // station; the side from where the quad stands)
    const chunks = [], o = {};
    buildBarriers(track, { add(mb, shadow, label) { if (label !== 'boards') chunks.push(mb); } });
    let quads = 0;
    for (const mb of chunks) {
      for (let t = 0; t < mb.icount; t += 3) {
        const v = [0, 1, 2].map((j) => mb.idx[t + j] * 8), u = v.map((i) => mb.f32[i + 5]), u0 = Math.min(...u), u1 = Math.max(...u);
        if (u1 - u0 < 0.5) continue;               // posts, caps and fold-clipped slivers
        quads++;
        let open = false;
        for (let k = Math.floor(u0); k < Math.ceil(u1); k++) open ||= !links[0][mod(k, n)] || !links[1][mod(k, n)];
        if (!open) continue;
        track.locate(mb.f32[v[0]], mb.f32[v[0] + 2], mod(Math.round(u0), n), o);
        const L = links[o.d >= 0 ? 0 : 1];
        for (let k = Math.floor(u0); k < Math.ceil(u1); k++) if (!L[mod(k, n)]) assert.fail(`${def.id}: barrier drawn over link ${mod(k, n)} (${o.d >= 0 ? 'L' : 'R'})`);
      }
    }
    assert.ok(quads > n, `${def.id}: barrier quads built (${quads})`);
  }
});
