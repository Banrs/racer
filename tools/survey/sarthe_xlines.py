"""Painted lines across the track relative to the planform centre (left +), per co-registered flight, in groups of
stations: offset of each luminance peak and its continuity (share of stations showing it: ~1 continuous, <0.6 dashed).
Also the current edges (wl, -wr). python sarthe_xlines.py <s0> <s1> [step] [D] [npz]"""
import sys
import numpy as np
from scipy.signal import find_peaks
from common import tangents_closed
from sarthe_sources import frame, SDATA
from sarthe_register import shifted_sampler

s0, s1 = int(sys.argv[1]), int(sys.argv[2]); step = int(sys.argv[3]) if len(sys.argv) > 3 else 10
D = float(sys.argv[4]) if len(sys.argv) > 4 else 12
f = np.load(SDATA / (sys.argv[5] if len(sys.argv) > 5 else 'planform.npz'))
fr = frame(); c = f['centre']; n = len(c); t, nv = tangents_closed(c)
d = np.arange(-D, D, 0.05)
smp = {fl: shifted_sampler(fr, fl) for fl in ('2025', '2022', '2019')}
for a in range(s0, s1, step):
    idx = np.arange(a, a + step) % n
    P = c[idx, None, :] + nv[idx, None, :] * d[None, :, None]
    out = [f's {a:5d} edges {np.median(f["wl"][idx]):+5.2f} {-np.median(f["wr"][idx]):+6.2f} |']
    for fl, sm in smp.items():
        A = sm(P[..., 0], P[..., 1]).mean(-1)
        v = np.nanpercentile(A, 90, axis=0)
        pk, pr = find_peaks(v, prominence=0.08, width=(1, 10))
        items = []
        for k in pk:
            # continuity: share of stations with a local ridge within +-0.15 m of this offset
            w = (np.abs(d - d[k]) < 0.15)
            ridge = (A[:, w].max(1) - np.nanmedian(A, axis=1)) > 0.08
            items.append(f'{d[k]:+.2f}{"c" if ridge.mean() > 0.85 else "d" if ridge.mean() > 0.2 else "?"}')
        out.append(f'{fl} ' + ' '.join(items))
    print(' | '.join(out))
