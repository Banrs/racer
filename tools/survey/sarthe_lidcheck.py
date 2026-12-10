"""Independent sensor check of the planform edges against the LiDAR HD intensity raster (Jan 2024, sarthe_lidar.py).
For every edge station: intensity profile along the edge's outward normal; the paint line nearest the edge (a ridge
of intensity, prominence > PROM) within +-WIN m. Prints the offset distribution per section type and in 500 m bins
(the shape check: an offset that stays put along the lap means the shapes agree; LiDAR HD's absolute planimetric
accuracy is specified at 0.5 m, so a constant offset is not an error of the planform).
    python sarthe_lidcheck.py [npz]"""
import sys

import numpy as np
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from common import tangents_closed, circular_smooth
from sarthe_sources import frame, SDATA
from sarthe_lidar import mosaic

WIN, PROM = 0.6, 0.025


def main(argv):
    f = np.load(SDATA / (argv[1] if len(argv) > 1 else 'planform.npz'))
    fr = frame(); m = mosaic(fr)
    CT = cKDTree(f['centre'])
    u = np.arange(-1.5, 1.5 + 1e-9, 0.05)
    res = {}
    for tag in 'LR':
        E = f[f'E{tag}']
        t, nv = tangents_closed(circular_smooth(E, 2.0)); o = nv if tag == 'L' else -nv
        off = np.full(len(E), np.nan)
        for a in range(0, len(E), 400):
            b = min(len(E), a + 400)
            P = E[a:b, None, :] + o[a:b, None, :] * u[None, :, None]
            v = m.sample(P[..., 0], P[..., 1])[..., 0]
            for k in range(b - a):
                p = v[k]
                if not np.isfinite(p).all():
                    continue
                pk, pr = find_peaks(p, prominence=PROM, width=(1, 12))
                pk = pk[np.abs(u[pk]) <= WIN]
                if len(pk):
                    j = pk[np.argmin(np.abs(u[pk]))]
                    y0, y1, y2 = p[j - 1], p[j], p[j + 1]
                    den = y0 - 2 * y1 + y2
                    off[a + k] = u[j] + (0.5 * (y0 - y2) / den * 0.05 if den < 0 else 0.0)
        res[tag] = off
        road = f[f'road{tag}'] if f'road{tag}' in f else np.zeros(len(E), bool)
        for nm, msk in (('all', np.ones(len(E), bool)), ('road', road), ('circuit', ~road)):
            x = off[msk]; x = x[np.isfinite(x)]
            if len(x):
                print(f'{tag} {nm:8s}: line found at {len(x) / msk.sum() * 100:4.1f} % of stations; offset median {np.median(x):+.3f} '
                      f'| median-removed: within 0.25 m {np.mean(np.abs(x - np.median(x)) <= 0.25) * 100:.1f} %, '
                      f'p95 {np.percentile(np.abs(x - np.median(x)), 95):.3f} m')
        cs = CT.query(E)[1]
        row = []
        for s0 in range(0, len(f['centre']), 500):
            x = off[(cs >= s0) & (cs < s0 + 500)]; x = x[np.isfinite(x)]
            row.append(f'{s0 // 100:3d}:{np.median(x):+.2f}' if len(x) >= 30 else f'{s0 // 100:3d}:  -  ')
        print(f'{tag} 500 m bins (hm:median): ' + ' '.join(row))
    np.savez(SDATA / 'lidcheck.npz', **{f'off{k}': v for k, v in res.items()})


if __name__ == '__main__':
    main(sys.argv)
