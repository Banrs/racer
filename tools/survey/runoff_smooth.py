"""Smooth the band boundaries of a run-off inventory (anchors/<layout>_runoff_inventory.json, runoff_inventory.py
format): take out the one-pixel (0.25 m) jitter and stair steps the boundaries picked up from the photos (anti-aliasing,
classifier cells), keep what is real.

The rule (the owner's): a band boundary on the ground (a painted strip, a gravel bed's edging, the edge of asphalt
run-off) is straight or smoothly curved. A 1-pixel step or zig-zag in one is reading noise, never a real change of
width. So every boundary polyline ("out") is replaced by the straightest line that
  - stays within TOL (0.25 m less 5 mm for the 1 cm rounding) of the original everywhere (every original vertex and
    every 0.5 m between);
  - follows the original within TOL_FEAT where it bends for real (a corner, a bump, a taper: a sagitta over FEATURE,
    0.3 m, on a chord of up to 6 m), and keeps every change of more than STEP (0.4 m) over up to STEP_SPAN (3 m)
    that the line would not make (strip ends, gravel-trap corners, steps); a zone end where the boundary stops at
    an angle keeps its end point within TOL_END;
  - continues across a zone junction where the boundary continues into the next zone (within LINK): the two zones'
    boundaries are smoothed as one line, so they still meet; every zone keeps its first and last vertex station;
  - keeps the bands in order (a band at least MIN_W wide stays about that wide, a narrower one keeps some width, one
    with no width gets none), never crosses the barrier (the shipped run width) and never goes inside the kerb: where
    the line would, it is held to the original there (TOL_FIX) and fitted again.
The line: a stiff smoothing spline (LAMBDA: straight over ~200 m unless the data bend) on the original sampled every
0.5 m, its weights raised (and its stiffness lowered) wherever it breaks one of the rules until it breaks none, so
it runs straight through jitter, sits in the middle of it (least squares), curves gently where the boundary curves and
turns sharply only where the original does; then thinned to vertices (within THIN).

    python runoff_smooth.py <layout> [--check]     layouts: spa sarthe nordschleife nurburgring24h
    --check   only report (per zone: vertices before/after, largest shift, every shift over 0.25 m); nothing written
"""
import argparse
import json
import sys

import numpy as np
from scipy.linalg import solve_banded

import runoff_inventory as INV
from common import write_anchor

TOL = 0.245         # m: largest distance from the original boundary (1 px = 0.25 m; 5 mm left for rounding)
TOL_FEAT = 0.1      # m: where the original bends by more than FEATURE (a corner, a bump, a taper): follow it
FEATURE = 0.3       # m: sagitta over a chord of up to 2 * STEP_SPAN that marks a bend as real
TOL_END = 0.08      # m: at a zone end where the boundary stops at an angle (does not continue into the next zone)
TOL_FIX = 0.02      # m: where a band-order / barrier constraint needed the original
STEP = 0.4          # m: a change this much larger/smaller than the line's over STEP_SPAN is a real feature
STEP_SPAN = 3.0     # m
LINK = 0.3          # m: a boundary continues into the next zone if they meet within this
MIN_W = 0.25        # m: a band this wide keeps (about) this width
GRID = 0.5          # m: sample spacing along the lap
LAMBDA = 30.0 ** 4  # m^4: stiffness of the smoother (it bends only for wavelengths over 2 pi 30 m ~ 190 m)
THIN = 0.03         # m: the smoothed line is thinned to vertices within this


def evaluate(knots, c, s):
    return np.interp(s, knots, c)


def violations(s, y, z, tol):
    """Per sample: how badly the fit z breaks the tolerance (> 0) or a real feature's shape (> 0)."""
    r = z - y
    v = np.abs(r) / tol - 1.0
    n = len(s)
    for h in range(1, 64):
        if h >= n:
            break
        near = (s[h:] - s[:-h]) <= STEP_SPAN + 1e-9
        if not near.any():
            break
        d = np.abs(r[h:] - r[:-h]) - STEP
        bad = near & (d > 0)
        if bad.any():
            i = np.flatnonzero(bad)
            # the knot goes on the end of the pair the line misses most
            j = np.where(np.abs(r[i]) >= np.abs(r[i + h]), i, i + h)
            np.maximum.at(v, j, d[i] / STEP + 1e-3)
    return v


def whittaker(s, y, w, lam):
    """argmin sum w r^2 h + lam sum (z'')^2 h over the samples s (any spacing): a pentadiagonal solve."""
    n = len(s)
    h = np.diff(s)
    hs = np.r_[h[0], 0.5 * (h[:-1] + h[1:]), h[-1]] if n > 1 else np.ones(1)
    if n < 3:
        return y.copy()
    # second divided differences: rows i = 1..n-2 over z[i-1], z[i], z[i+1]
    a = 2.0 / (h[:-1] * (h[:-1] + h[1:]))
    c = 2.0 / (h[1:] * (h[:-1] + h[1:]))
    b = -(a + c)
    g = (lam * hs)[1:-1]
    D = np.zeros((3, n - 2))
    D[0], D[1], D[2] = a, b, c
    ab = np.zeros((5, n))
    # A = diag(w h) + D' diag(g) D, banded storage ab[2 + i - j, j] = A[i, j]
    ab[2] += w * hs
    for p in range(3):
        for q in range(3):
            v = g * D[p] * D[q]
            i = np.arange(n - 2) + p
            j = np.arange(n - 2) + q
            np.add.at(ab, (2 + i - j, j), v)
    return solve_banded((2, 2), ab, w * hs * y)


def thin(s, z, tol):
    """Douglas-Peucker: indices of the vertices that keep the polyline within tol (per sample) of z."""
    keep = np.zeros(len(s), bool); keep[[0, -1]] = True
    stack = [(0, len(s) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        line = z[a] + (z[b] - z[a]) * (s[a + 1:b] - s[a]) / (s[b] - s[a])
        d = np.abs(z[a + 1:b] - line) - tol[a + 1:b]
        i = int(np.argmax(d))
        if d[i] > 0:
            m = a + 1 + i
            keep[m] = True
            stack += [(a, m), (m, b)]
    return np.flatnonzero(keep)


def fit_chain(s, y, tol):
    """The straightest line within the tolerances: a stiff smoother whose weights are raised wherever it leaves the
    tolerance or misses a real feature, until it does neither; then thinned to vertices (THIN)."""
    n = len(s)
    if n <= 2:
        return s.copy(), y.copy()
    # the smoothed line keeps within `inner`, the rest of each tolerance is for thinning it (and the 1 cm rounding)
    inner = tol - np.minimum(THIN, 0.3 * tol) - 0.005
    w = np.ones(n)
    # stiff, except where the original bends for real (a feature: tol tightened there), so the line can turn there
    # without bulging the other way beside it
    lam = np.where(tol < TOL, LAMBDA * 1e-4, LAMBDA)
    for _ in range(200):
        z = whittaker(s, y, w, lam)
        v = violations(s, y, z, inner)
        if v.max() <= 0:
            break
        bad = v > 0
        w[bad] *= 4.0
        soft = np.convolve(bad, np.ones(5), 'same') > 0
        lam[soft] *= 0.25
    else:
        z = y.copy()
    k = thin(s, z, np.clip(tol - 0.005 - np.abs(z - y), 0.002, THIN))
    out = z[k]
    # the thinned line must hold the (full) tolerances too
    if violations(s, y, np.interp(s, s[k], out), tol - 0.005).max() > 0:
        k = np.arange(n); out = z
    return s[k], out


def features(s, pts):
    """Samples where the original bends by more than a pixel or so (corners, bumps, the ends of tapers): its sagitta
    over a chord of up to 2 * STEP_SPAN is over FEATURE. There the line follows it within TOL_FEAT, so a rounded
    corner stays rounded rather than becoming a sharp one somewhere within the tolerance."""
    sag = np.zeros(len(s))
    for h in np.arange(GRID, STEP_SPAN + 1e-9, GRID):
        a, b = s - h, s + h
        ok = (a >= pts[0, 0] - 1e-9) & (b <= pts[-1, 0] + 1e-9)
        mid = np.interp(s, pts[:, 0], pts[:, 1])
        chord = 0.5 * (np.interp(a, pts[:, 0], pts[:, 1]) + np.interp(b, pts[:, 0], pts[:, 1]))
        sag = np.maximum(sag, np.where(ok, np.abs(mid - chord), 0))
    f = sag > FEATURE
    # (and a metre either side)
    if f.any():
        fs = s[f]
        j = np.searchsorted(fs, s)
        near = np.minimum(np.abs(s - fs[np.clip(j - 1, 0, len(fs) - 1)]), np.abs(s - fs[np.clip(j, 0, len(fs) - 1)]))
        f = near <= 1.0 + 1e-9
    return f


class Boundary:
    def __init__(self, z, zi, j):
        self.zone, self.zi, self.j = z, zi, j
        P = np.asarray(z['bands'][j]['out'], float)
        self.P = P
        self.prev = self.next = None
        self.off = 0.0          # lap offset of this member in its chain


def chains_for_side(zones, n):
    """Boundaries of one side's zones (sorted by s0) linked into chains across zone junctions."""
    B = [[Boundary(z, zi, j) for j, b in enumerate(z['bands']) if b['out'] != 'wall'] for zi, z in enumerate(zones)]
    pairs = list(zip(range(len(zones) - 1), range(1, len(zones))))
    if len(zones) > 1:
        pairs.append((len(zones) - 1, 0))       # round the lap
    for a, b in pairs:
        za, zb = zones[a], zones[b]
        wrap = b == 0
        cand = []
        for p in B[a]:
            if p.P[-1, 0] < za['s1'] - 1.5:
                continue
            for q in B[b]:
                if q.P[0, 0] > zb['s0'] + 0.5:
                    continue
                d = abs(p.P[-1, 1] - q.P[0, 1])
                if d <= LINK:
                    cand.append((d, p, q))
        for d, p, q in sorted(cand, key=lambda x: x[0]):
            if p.next is not None or q.prev is not None:
                continue
            if wrap:
                # no cycles round the lap
                h = p
                while h.prev is not None:
                    h = h.prev
                if h is q:
                    continue
            p.next, q.prev = q, p
    chains = []
    for row in B:
        for p in row:
            if p.prev is None:
                ch, off, q = [], 0.0, p
                while q is not None:
                    if ch and q.zone['s0'] < ch[-1].zone['s0']:
                        off += n
                    q.off = off
                    ch.append(q)
                    q = q.next
                chains.append(ch)
    return chains


class Chain:
    def __init__(self, members):
        self.members = members
        pts = np.vstack([m.P + [m.off, 0] for m in members])
        self.pts = pts
        grid = np.arange(np.ceil(pts[0, 0] / GRID) * GRID, pts[-1, 0] + 1e-9, GRID)
        s = np.unique(np.round(np.concatenate([grid, pts[:, 0]]), 6))
        self.s = s
        self.y = np.interp(s, pts[:, 0], pts[:, 1])
        self.tol = np.where(features(s, pts), TOL_FEAT, TOL)
        # an end where the boundary stops at an angle (a taper into the zone end) keeps its end point
        for i, sgn in ((0, 1), (-1, -1)):
            back = np.interp(s[i] + sgn * np.arange(GRID, STEP_SPAN + 1e-9, GRID), pts[:, 0], pts[:, 1])
            if np.abs(back - self.y[i]).max() > FEATURE:
                self.tol[i] = TOL_END
        self.fit()

    def fit(self):
        self.knots, self.vals = fit_chain(self.s, self.y, self.tol)

    def hold(self, s_lo, s_hi):
        m = (self.s >= s_lo - 1e-9) & (self.s <= s_hi + 1e-9)
        self.tol[m] = np.minimum(self.tol[m], TOL_FIX)

    def member_out(self, m):
        """The new vertices of a member (its first and last station kept)."""
        a, b = m.P[0, 0] + m.off, m.P[-1, 0] + m.off
        inner = [(k, v) for k, v in zip(self.knots, self.vals) if a + 1e-6 < k < b - 1e-6]
        pts = [(a, evaluate(self.knots, self.vals, a))] + inner + [(b, evaluate(self.knots, self.vals, b))]
        if a == b:
            pts = pts[:1]
        return [[round(float(s - m.off), 2), round(float(e), 2)] for s, e in pts]


def rows_of(z):
    return np.arange(int(z['s0']), int(z['s1']))


def interp_out(out, rows):
    P = np.asarray(out, float)
    return np.interp(rows, P[:, 0], P[:, 1])


def smooth(layout):
    doc = INV.load(layout)
    secs = INV._sections(layout)
    n = len(secs)
    INV.check(doc, layout, n)
    run = np.array([[r[0], r[1]] for r in secs], float)
    kerb = INV._kerb_out(n, layout)
    old = json.loads(json.dumps(doc))
    report = []
    for k, side in enumerate('LR'):
        zones = sorted([z for z in doc['zones'] if z['side'] == side], key=lambda z: z['s0'])
        chains = [Chain(ch) for ch in chains_for_side(zones, n)]
        owner = {(m.zi, m.j): c for c in chains for m in c.members}
        member = {(m.zi, m.j): m for c in chains for m in c.members}
        for it in range(6):
            new = {key: c.member_out(member[key]) for key, c in owner.items()}
            held = set()
            for zi, z in enumerate(zones):
                rows = rows_of(z)
                runw = run[rows % n, k]
                prev_o, prev_n, prev_key = kerb[rows % n, k], kerb[rows % n, k], None
                for j, b in enumerate(z['bands']):
                    if b['out'] == 'wall':
                        break
                    o = interp_out(b['out'], rows)
                    nw = interp_out(new[(zi, j)], rows)
                    w0, wn = o - prev_o, nw - prev_n
                    # a band at least MIN_W wide stays about that wide, a narrower one keeps some width, one with no
                    # width (2 cm or less) gets none
                    bad = ((w0 >= MIN_W) & (wn < MIN_W - 0.05)) | ((w0 > 0.05) & (w0 < MIN_W) & (wn <= 0.02)) \
                        | ((w0 <= 0.02) & (wn > 0.05) & (prev_key is not None))
                    bad |= (o < runw - 0.03) & (nw >= runw)
                    if bad.any():
                        for i in rows[bad]:
                            for key in ((zi, j), prev_key):
                                if key is None:
                                    continue
                                mm = member[key]
                                owner[key].hold(i - 1 + mm.off, i + 1 + mm.off)
                                held.add(key)
                    prev_o, prev_n, prev_key = o, nw, (zi, j)
            if not held:
                break
            for c in {id(owner[key]): owner[key] for key in held}.values():
                c.fit()
        else:
            print(f'{layout} {side}: constraints still broken after 6 rounds', file=sys.stderr)
        for key, c in owner.items():
            zones[key[0]]['bands'][key[1]]['out'] = c.member_out(member[key])
        # report per zone
        oldz = {z['id']: z for z in old['zones']}
        for z in zones:
            o = oldz[z['id']]
            vb = sum(len(b['out']) for b in o['bands'] if b['out'] != 'wall')
            va = sum(len(b['out']) for b in z['bands'] if b['out'] != 'wall')
            big, mx = [], 0.0
            for j, (bo, bn) in enumerate(zip(o['bands'], z['bands'])):
                if bo['out'] == 'wall':
                    continue
                P = np.asarray(bo['out'], float)
                ss = np.unique(np.r_[np.arange(P[0, 0], P[-1, 0] + 1e-9, GRID), P[:, 0], np.asarray(bn['out'], float)[:, 0]])
                d = interp_out(bn['out'], ss) - interp_out(bo['out'], ss)
                mx = max(mx, float(np.abs(d).max()))
                over = np.abs(d) > 0.25 + 1e-9
                if over.any():
                    i = int(np.argmax(np.abs(d)))
                    big.append((j, bo['surface'], bo['paint'], float(ss[over][0]), float(ss[over][-1]), float(d[i]),
                                float(ss[i])))
            report.append(dict(id=z['id'], before=vb, after=va, max=mx, big=big))
    return doc, old, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('layout')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()
    doc, old, rep = smooth(a.layout)
    vb = sum(r['before'] for r in rep); va = sum(r['after'] for r in rep)
    for r in rep:
        if r['before'] == 0:
            continue
        if not a.quiet or r['big']:
            print(f"  {r['id']:>8}: vertices {r['before']:4d} -> {r['after']:4d}, largest shift {r['max']:.3f} m")
        for j, surf, paint, s_a, s_b, d, s_at in r['big']:
            print(f"      band {j} ({surf}{'/' + paint if paint else ''}): shift over 0.25 m at {s_a:g}..{s_b:g}"
                  f" (largest {d:+.3f} m at {s_at:g})")
    nbig = sum(len(r['big']) for r in rep)
    print(f'{a.layout}: vertices {vb} -> {va}; largest shift {max(r["max"] for r in rep):.3f} m; '
          f'boundaries with a shift over 0.25 m: {nbig}')
    INV.check(doc, a.layout, len(INV._sections(a.layout)))
    if not a.check:
        write_anchor(INV.path(a.layout), doc)
        print(f'wrote {INV.path(a.layout)}')


if __name__ == '__main__':
    main()
