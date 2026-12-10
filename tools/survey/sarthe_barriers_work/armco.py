"""Armco along the public roads from the photos (the LiDAR HD has almost no returns from W-beam rails seen from
above): per STEP m the darkest line (rail + its shadow) within a hand-set window, in 2025 and 2022 separately,
then a robust smooth line through both flights. A drafting aid: the run limits and the window are read by hand.

    python sarthe_barriers_work/armco.py <L|R> <s0> <s1> <e_lo> <e_hi> [--wave 40] [--step 2.5] [--every 10] [--mode dark|bright]

Prints the per-flight detection rate, the median |2025 - 2022|, the RMS of the detections about the fit, the
stretches where the fit has no support within 15 m or the flights disagree (look at those), and the vertices
(s, e) every --every m as a Python list for a runs file.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA  # noqa: E402
from fitspline import lam_for_wavelength  # noqa: E402

_Z = np.load(DATA / 'sarthe' / 'strips_lap.npz')
S, E = _Z['s'], _Z['e']
_C = {}


class _Lazy:
    def __getitem__(self, k):  # each npz access decompresses the whole array: cache the luminance once
        if k not in _C:
            _C[k] = _Z[k].astype(np.float32).mean(-1)
        return _C[k]


X = _Lazy()


def detect(side, st, lo, hi, mode='dark', avg=5):
    i = int(np.argmin(np.abs(S - st)))
    rows = np.arange(i - avg // 2, i + avg // 2 + 1) % len(S)
    c = np.flatnonzero((E >= lo - 1e-6) & (E <= hi + 1e-6))
    out = {}
    for f in ('2025', '2022'):
        lum = X[f + side][rows][:, c].astype(float).mean(0)
        x = np.arange(len(lum))
        y = lum - np.polyval(np.polyfit(x, lum, 1), x)
        y = -y if mode == 'dark' else y
        j = int(np.argmax(y))
        if 0 < j < len(y) - 1 and y[j] > 8:
            a, b, cc = y[j - 1], y[j], y[j + 1]
            den = a - 2 * b + cc
            out[f] = float(E[c[0]] + (j + (np.clip(0.5 * (a - cc) / den, -1, 1) if den else 0)) * (E[1] - E[0]))
    return out


def whittaker_robust(st, v, w, wave, scale=0.12, iters=6):
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    n = len(v)
    D = sp.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n))
    lam = lam_for_wavelength(np.full(n - 2, wave / (st[1] - st[0])))
    P = D.T @ sp.diags(lam) @ D
    W0 = w.copy(); W = w.copy()
    vv = np.nan_to_num(v)
    for _ in range(iters):
        z = spsolve((sp.diags(W) + P).tocsc(), W * vv)
        u = (vv - z) / (4.685 * scale)
        W = W0 * np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0)
    return z, W


def run(side, s0, s1, lo, hi, wave=40.0, step=2.5, every=10.0, mode='dark'):
    st = np.arange(s0, s1 + 1e-9, step)
    d = [detect(side, x, lo, hi, mode) for x in st]
    e25 = np.array([r.get('2025', np.nan) for r in d]); e22 = np.array([r.get('2022', np.nan) for r in d])
    both = np.isfinite(e25) & np.isfinite(e22)
    v = np.concatenate([e25, e22]); ss = np.concatenate([st, st])
    # fit both flights jointly: stack as two observations per station
    obs = np.where(np.isfinite(e25), e25, 0); w = np.isfinite(e25).astype(float)
    obs2 = np.where(np.isfinite(e22), e22, 0); w2 = np.isfinite(e22).astype(float) * 0.8
    vv = np.where(w + w2 > 0, (obs * w + obs2 * w2) / np.maximum(w + w2, 1e-9), np.nan)
    ww = np.minimum(w + w2, 1.8)
    z, W = whittaker_robust(st, vv, ww, wave)
    r25 = e25 - z; r22 = e22 - z
    print(f'{side} {s0:.0f}-{s1:.0f} window {lo}-{hi} ({mode}): found 2025 {np.isfinite(e25).mean():.0%}, '
          f'2022 {np.isfinite(e22).mean():.0%}, both {both.mean():.0%}; median |2025-2022| '
          f'{np.nanmedian(np.abs(e25 - e22)[both]) if both.any() else np.nan:.2f} m')
    ok25 = np.abs(r25) < 0.5; ok22 = np.abs(r22) < 0.5
    print(f'   about the fit: 2025 within 0.25 m {np.mean(np.abs(r25[np.isfinite(r25)]) < 0.25):.0%} (median {np.nanmedian(r25):+.2f}), '
          f'2022 within 0.25 m {np.mean(np.abs(r22[np.isfinite(r22)]) < 0.25):.0%} (median {np.nanmedian(r22):+.2f}); '
          f'fit e {z.min():.2f}..{z.max():.2f}')
    sup = (W > 0).astype(float)
    from scipy.ndimage import uniform_filter1d
    near = uniform_filter1d(sup, max(1, int(30 / step)), mode='nearest') > 0
    bad = ~near
    if bad.any():
        idx = np.flatnonzero(bad)
        for r in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            print(f'   no support near s {st[r[0]]:.0f}-{st[r[-1]]:.0f}')
    dis = both & (np.abs(e25 - e22) > 0.6)
    if dis.sum():
        idx = np.flatnonzero(dis)
        print('   flights disagree > 0.6 m at s', ' '.join(f'{st[k]:.0f}' for k in idx[:30]), '...' if len(idx) > 30 else '')
    vs = np.arange(s0, s1 + 1e-9, every)
    if vs[-1] < s1:
        vs = np.r_[vs, s1]
    ve = np.interp(vs, st, z)
    print('   PTS = [' + ', '.join(f'({a:g}, {b:.2f})' for a, b in zip(vs, ve)) + ']')
    return vs, ve


if __name__ == '__main__':
    a = sys.argv[1:]
    opt = lambda k, d, f=float: f(a[a.index(k) + 1]) if k in a else d
    pos = [x for i, x in enumerate(a) if not x.startswith('--') and (i == 0 or not a[i - 1].startswith('--'))]
    run(pos[0], float(pos[1]), float(pos[2]), float(pos[3]), float(pos[4]), opt('--wave', 40.0), opt('--step', 2.5),
        opt('--every', 10.0), opt('--mode', 'dark', str))
