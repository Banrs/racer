"""Guided barrier tracer on the Sarthe lap strips: the barrier line in each source near a hand-read guide.

    python sarthe_barriers_work/trace.py <L|R> <mode> <half-window m> <step m> s,e s,e ... [--avg rows] [--h thr]

The guide polyline (s, e) is read by hand off view.py / strip_grid.py; the trace looks within +-half-window of it.
modes (per source, on rows averaged over --avg rows (default 5 = 2.5 m) along the track):
  dark    centre of the darkest line (luminance minimum after removing the window's linear trend; parabolic peak)
  bright  centre of the brightest line (rail top, wall top)
  edge    half-rise of luminance going outward (a wall's or tyre wall's bright face after dark asphalt), or with
          --fall the half-fall
  h       LiDAR: first e where the object height reaches --h (default 0.35 m), going outward (the face)
Sources: 2025, 2022 photos (co-registered) for dark/bright/edge; LiDAR (top - ground) for h, and also reported in
the photo modes as the e of the highest object in the window (lidar column). Prints, per step: s, guide e, e per
source, their mean and spread; at the end the median |2025 - 2022| and the fraction of steps found in both.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA  # noqa: E402

X = np.load(DATA / 'sarthe' / 'strips_lap.npz')
S, E = X['s'], X['e']


def _peak(y, j):
    j = int(np.clip(j, 1, len(y) - 2))
    a, b, c = y[j - 1], y[j], y[j + 1]
    den = a - 2 * b + c
    return j + (float(np.clip(0.5 * (a - c) / den, -1, 1)) if den != 0 else 0.0)


def measure(side, mode, half, step, guide, avg=5, hthr=0.35, fall=False):
    G = np.asarray(guide, float)
    out = []
    for st in np.arange(G[0, 0], G[-1, 0] + 1e-9, step):
        g = float(np.interp(st, G[:, 0], G[:, 1]))
        i = int(np.argmin(np.abs(S - st)))
        rows = np.arange(i - avg // 2, i + avg // 2 + 1) % len(S)
        c = np.flatnonzero((E >= g - half - 1e-6) & (E <= g + half + 1e-6))
        res = {'s': st, 'g': g}
        h = np.nan_to_num(X['s' + side][rows][:, c] - X['t' + side][rows][:, c]).max(0)
        if mode == 'h':
            k = np.flatnonzero(h >= hthr)
            if len(k) and k[0] > 0:
                a, b = h[k[0] - 1], h[k[0]]
                res['lidar'] = E[c[k[0] - 1]] + (hthr - a) / max(b - a, 1e-6) * (E[1] - E[0])
            res['hmax'] = float(h.max())
        else:
            res['lidar'] = float(E[c[np.argmax(h)]]) if h.max() > 0.3 else np.nan
            for f in ('2025', '2022'):
                lum = X[f + side][rows][:, c].astype(float).mean(-1).mean(0)
                x = np.arange(len(lum))
                if mode in ('dark', 'bright'):
                    y = lum - np.polyval(np.polyfit(x, lum, 1), x)
                    y = -y if mode == 'dark' else y
                    j = int(np.argmax(y))
                    if 0 < j < len(y) - 1 and y[j] > 6:
                        res[f] = float(E[c[0]] + _peak(y, j) * (E[1] - E[0]))
                else:
                    lo, hi = np.percentile(lum, 10), np.percentile(lum, 90)
                    if hi - lo > 15:
                        mid = (lo + hi) / 2
                        cond = lum < mid if fall else lum > mid
                        k = np.flatnonzero(cond & (x > 0))
                        k = [q for q in k if (lum[q - 1] >= mid if fall else lum[q - 1] <= mid)]
                        if k:
                            q = k[0]
                            res[f] = float(E[c[q - 1]] + (mid - lum[q - 1]) / (lum[q] - lum[q - 1]) * (E[1] - E[0]))
        out.append(res)
    return out


def report(out, mode):
    keys = ['lidar'] if mode == 'h' else ['2025', '2022', 'lidar']
    print('     s      g  ' + '  '.join(f'{k:>6}' for k in keys) + '    mean  spread')
    d = []
    both = 0
    for r in out:
        v = [r.get(k, np.nan) for k in keys]
        ph = [x for x in v[:2] if np.isfinite(x)] if mode != 'h' else [v[0]] if np.isfinite(v[0]) else []
        mean = np.mean(ph) if ph else np.nan
        sp = (max(ph) - min(ph)) if len(ph) > 1 else np.nan
        if mode != 'h' and len(ph) == 2:
            both += 1; d.append(abs(v[0] - v[1]))
        print(f'{r["s"]:7.1f} {r["g"]:6.2f}  ' + '  '.join(f'{x:6.2f}' for x in v) + f'  {mean:6.2f}  {sp:6.2f}'
              + (f'  hmax {r["hmax"]:.2f}' if 'hmax' in r else ''))
    if d:
        print(f'found in both flights {both}/{len(out)}; median |2025-2022| {np.median(d):.2f} m, p90 {np.percentile(d, 90):.2f}')


if __name__ == '__main__':
    a = sys.argv[1:]
    opt = lambda k, dflt, f=float: f(a[a.index(k) + 1]) if k in a else dflt
    side, mode, half, step = a[0], a[1], float(a[2]), float(a[3])
    G = [tuple(map(float, p.split(','))) for p in a[4:] if ',' in p]
    out = measure(side, mode, half, step, G, avg=opt('--avg', 5, int), hthr=opt('--h', 0.35), fall='--fall' in a)
    report(out, mode)
