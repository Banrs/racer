"""Verification numbers of a Sarthe planform: per flight and edge, line and step checks against a fit without that
flight; 100 m bins where a flight is systematically off (paint moved, or a wrong feature); smoothness.
    python sarthe_stats.py [npz] [--bins]"""
import sys
import numpy as np
from scipy.spatial import cKDTree
from common import circular_smooth, resample_closed, tangents_closed
from sarthe_sources import SDATA

FL = ('2025', '2022', '2019')
f = np.load(SDATA / (sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else 'planform.npz'))
CT = cKDTree(f['centre'])
cs = {tag: CT.query(f[f'E{tag}'])[1] for tag in 'LR'}     # centre station of each edge vertex (edge indices differ)


def q(v):
    v = v[np.isfinite(v)]
    if not len(v):
        return 'n 0'
    a = np.abs(v)
    return f'n {len(v):5d}  within 1px {np.mean(a <= 0.25) * 100:5.1f} %  median {np.median(a):.3f}  p95 {np.percentile(a, 95):.3f}  bias {np.median(v):+.3f}'


for tag in 'LR':
    for fl in FL:
        print(f'{tag} {fl} line: {q(f[f"indep_{fl}{tag}"])}')
        if f'indepstep_{fl}{tag}' in f:
            print(f'{tag} {fl} step: {q(f[f"indepstep_{fl}{tag}"])}')
    # smoothness: deviation of the edge from a 30 m-smoothed copy (Gaussian sigma = 30/(2 pi)... use 5 m sigma)
    E = f[f'E{tag}']
    Es = circular_smooth(E, 30 / 2.355)          # ~30 m FWHM
    t, nv = tangents_closed(Es)
    dev = ((E - Es) * nv).sum(1)
    # remove the genuine curvature part: compare with a lightly smoothed copy too
    E2 = circular_smooth(E, 2.0)
    d2 = ((E - E2) * nv).sum(1)
    print(f'{tag} smoothness: |E - 2m-smoothed| p95 {np.percentile(np.abs(d2), 95) * 1000:.1f} mm max {np.abs(d2).max() * 1000:.1f} mm; '
          f'|E - 30m-smoothed| p95 {np.percentile(np.abs(dev), 95):.3f} m')
    # roughness free of curvature: offset of E from a 20 m (FWHM) smoothed copy, minus its own 2 m smoothing
    # (a smooth curve's offset from its smoothed copy varies slowly, so only wiggles shorter than ~10 m remain)
    Er = circular_smooth(E, 20 / 2.355); t, nr = tangents_closed(Er)
    z = ((E - Er) * nr).sum(1); rough = z - circular_smooth(z, 2.0)
    msk = f[f'road{tag}'] if f'road{tag}' in f else np.zeros(len(E), bool)
    txt = f'{tag} roughness |z - 2m-smoothed z|: all p95 {np.percentile(np.abs(rough), 95) * 1000:.1f} mm max {np.abs(rough).max() * 1000:.1f} mm'
    if msk.any():
        txt += (f'; road p95 {np.percentile(np.abs(rough[msk]), 95) * 1000:.1f} mm, circuit p95 '
                f'{np.percentile(np.abs(rough[~msk]), 95) * 1000:.1f} mm')
    k = np.argsort(-np.abs(rough))[:8]
    print(txt + '; worst (centre stations) ' + ' '.join(f'{cs[tag][i]}({rough[i] * 1000:+.0f})' for i in sorted(k, key=lambda i: cs[tag][i])))
w = f['wl'] + f['wr']
print(f'lap (centre) {len(f["centre"])} m; width median {np.nanmedian(w):.2f}')
if '--bins' in sys.argv:
    for tag in 'LR':
        n = len(f['centre'])
        for fl in FL:
            v = f[f'indep_{fl}{tag}']
            for a in range(0, n, 100):
                m = (cs[tag] >= a) & (cs[tag] < a + 100)
                s = v[m]; s = s[np.isfinite(s)]
                if len(s) >= 15 and (abs(np.median(s)) > 0.1 or np.mean(np.abs(s) > 0.25) > 0.3):
                    print(f'  {tag} {fl} centre stations {a}-{a + 99}: n {len(s)} median {np.median(s):+.2f}  >1px {np.mean(np.abs(s) > 0.25) * 100:.0f} %')
