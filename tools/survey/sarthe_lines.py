"""Painted lines across an edge: luminance peaks along the outward normals of a planform edge, per flight, in 10 m
groups (90th percentile over the group, so dashed lines show). Offsets u > 0 are outside the current edge.
    python sarthe_lines.py <L|R> <s0> <s1> [u0 u1] [npz]   -> prints offsets and L93 points of the peaks"""
import sys
import numpy as np
from scipy.signal import find_peaks
from scipy.spatial import cKDTree
from common import tangents_closed, circular_smooth
from sarthe_sources import frame, SDATA, EPSG
from sarthe_register import shifted_sampler

tag = sys.argv[1]; s0, s1 = int(sys.argv[2]), int(sys.argv[3])
u0 = float(sys.argv[4]) if len(sys.argv) > 4 else -3; u1 = float(sys.argv[5]) if len(sys.argv) > 5 else 8
f = np.load(SDATA / (sys.argv[6] if len(sys.argv) > 6 else 'planform.npz'))
fr = frame()
c = f['centre']; E = f[f'E{tag}']
t, nv = tangents_closed(circular_smooth(E, 2))
o = nv if tag == 'L' else -nv
jc = cKDTree(E).query(c)[1]
u = np.arange(u0, u1, 0.05)
smp = {fl: shifted_sampler(fr, fl) for fl in ('2025', '2022', '2019')}
for a in range(s0, s1, 10):
    idx = jc[np.arange(a, a + 10) % len(c)]
    P = E[idx, None, :] + o[idx, None, :] * u[None, :, None]
    line = [f's {a:5d}:']
    for fl, sm in smp.items():
        v = np.nanpercentile(sm(P[..., 0], P[..., 1]).mean(-1), 90, axis=0)
        pk, pr = find_peaks(v, prominence=0.08, width=(1, 10))
        line.append(f'{fl} ' + ','.join(f'{u[k]:+.2f}' for k in pk))
    Pm = E[idx[5]]
    print(' | '.join(line), f'  (edge pt L93 {fr.native(EPSG, *Pm)[0]:.2f},{fr.native(EPSG, *Pm)[1]:.2f}; o {o[idx[5]][0]:+.3f},{o[idx[5]][1]:+.3f})')
