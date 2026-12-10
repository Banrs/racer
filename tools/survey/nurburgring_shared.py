"""Nürburgring phase 2 check: the 24h layout's lap, surface and strips on the Nordschleife part it shares must equal the
Nordschleife ones (same edges, planform_24h.npz vs planform_nordschleife.npz). Compared in world position: every 24h
station is projected onto the Nordschleife centreline (fractional NS station j); the Nordschleife surface lanes / strip rows
are interpolated linearly in j.

    python nurburgring_shared.py [--margin=100]     (needs both layouts' lap.npz, surface.npz and strips_lap.npz)
"""
import sys

import numpy as np
from scipy.spatial import cKDTree

import nurburgring_ground as NG

NS, N24 = 'nordschleife', 'nurburgring24h'


def project(c_ref, p):
    """Fractional index along the closed polyline c_ref of the nearest point to each p, and the distance."""
    n = len(c_ref)
    t = cKDTree(c_ref)
    _, k = t.query(p)
    best_j = np.zeros(len(p)); best_d = np.full(len(p), np.inf)
    for off in (-1, 0):
        a = c_ref[(k + off) % n]; b = c_ref[(k + off + 1) % n]
        ab = b - a
        u = np.clip(((p - a) * ab).sum(1) / np.maximum((ab ** 2).sum(1), 1e-12), 0, 1)
        d = np.hypot(*(a + u[:, None] * ab - p).T)
        j = (k + off + u) % n
        m = d < best_d
        best_j[m], best_d[m] = j[m], d[m]
    return best_j, best_d


def interp_rows(A, j, step, n):
    """Rows of A (rows every `step` stations, closed over n stations) at fractional stations j."""
    r = (j / step)
    r0 = np.floor(r).astype(int); u = (r - r0).reshape((-1,) + (1,) * (A.ndim - 1))
    m = len(A)
    return A[r0 % m].astype(np.float32) * (1 - u) + A[(r0 + 1) % m].astype(np.float32) * u


def run(margin=100.0):
    a = np.load(NG.out_dir(NS) / 'lap.npz'); b = np.load(NG.out_dir(N24) / 'lap.npz')
    cN, cB = a['centre'], b['centre']
    n = len(cB)
    j, d = project(cN, cB)
    shared = d < 0.25
    # the longest run of shared stations (wrapping), trimmed by the margin at both ends
    idx = np.flatnonzero(shared)
    print('24h stations within 0.25 m of the NS centreline: %d of %d (L24 %.2f, LNS %.2f)' % (len(idx), n, b['L'], a['L']))
    # find the run
    sh = np.r_[shared, shared]
    best = (0, 0); st = None
    for i, v in enumerate(sh):
        if v and st is None:
            st = i
        if (not v or i == len(sh) - 1) and st is not None:
            if i - st > best[1] - best[0]:
                best = (st, i)
            st = None
    s0, s1 = best[0], min(best[1], best[0] + n)
    ii = np.arange(s0, s1) % n
    ok = np.zeros(n, bool); ok[ii] = True
    # trim the margin
    lo, hi = int(margin / b['ds']), int(margin / b['ds'])
    inner = np.zeros(n, bool); inner[ii[lo:len(ii) - hi]] = True
    print('shared run: 24h stations %d..%d (%d m); inside the %.0f m margin: %d stations; NS stations %.1f..%.1f'
          % (ii[0], ii[-1], len(ii), margin, inner.sum(), j[ii[lo]], j[ii[-hi - 1]]))
    print('centre-line distance 24h to NS (inner): median %.4f p95 %.4f max %.4f m' % (
        np.median(d[inner]), np.percentile(d[inner], 95), d[inner].max()))

    # edges: 24h white-line points to the NS white-line polylines
    from common import tangents_closed
    _, nvN = tangents_closed(cN); _, nvB = tangents_closed(cB)
    for side, key, sg in (('L', 'wl', 1), ('R', 'wr', -1)):
        eN = cN + sg * nvN * a[key][:, None]
        eB = cB + sg * nvB * b[key][:, None]
        jj, dd = project(eN, eB[inner])
        print('white line %s: 24h to NS polyline: median %.4f p95 %.4f max %.4f m' % (side, np.median(dd), np.percentile(dd, 95), dd.max()))

    # surface
    FN = np.load(NG.out_dir(NS) / 'surface.npz')['F']; FB = np.load(NG.out_dir(N24) / 'surface.npz')['F']
    Fi = interp_rows(FN, j[inner], 1.0, len(cN))
    df = np.abs(FB[inner] - Fi)
    print('surface F (17 lanes) 24h - NS: median %.4f p95 %.4f p99.9 %.4f max %.4f m (at 24h s %d)' % (
        np.median(df), np.percentile(df, 95), np.percentile(df, 99.9), df.max(), np.flatnonzero(inner)[np.argmax(df.max(1))]))
    print('  centre lane only: median %.4f max %.4f m; signed mean %.4f' % (
        np.median(df[:, 8]), df[:, 8].max(), (FB[inner] - Fi).mean()))

    # strips
    XN = np.load(NG.out_dir(NS) / 'strips_lap.npz'); XB = np.load(NG.out_dir(N24) / 'strips_lap.npz')
    sB = XB['s']; rin = inner[np.floor(sB).astype(int) % n] & (np.floor(sB) + 1 < n)
    jr, dr_ = project(cN, np.array([np.interp(sB[rin], np.arange(n + 1), np.r_[cB[:, k], cB[0, k]]) for k in (0, 1)]).T)
    print('strip rows compared: %d (24h s %.1f..%.1f); row centre distance max %.4f m' % (rin.sum(), sB[rin][0], sB[rin][-1], dr_.max()))
    for key in [k for k in XB.files if k[-1] in 'LR' and k not in ('flights',)]:
        A = XN[key]; B = XB[key][rin]
        Ai = interp_rows(A, jr, 0.5, len(cN))
        diff = np.abs(B.astype(np.float32) - Ai)
        if A.dtype == np.uint8:
            m = diff.mean(-1)
            print('  %-11s mean |diff| %.2f/255, p95 %.1f, p99.9 %.1f, max %.0f; pixels > 32/255: %.3f %%' % (
                key, m.mean(), np.percentile(m, 95), np.percentile(m, 99.9), m.max(), 100 * (m > 32).mean()))
        else:
            ok2 = np.isfinite(diff)
            print('  %-11s |diff| median %.4f p95 %.4f p99.9 %.4f max %.4f m (NaN pairs %d)' % (
                key, np.median(diff[ok2]), np.percentile(diff[ok2], 95), np.percentile(diff[ok2], 99.9), diff[ok2].max(), (~ok2).sum()))


if __name__ == '__main__':
    mg = 100.0
    for a in sys.argv[1:]:
        if a.startswith('--margin='):
            mg = float(a.split('=')[1])
    run(mg)
