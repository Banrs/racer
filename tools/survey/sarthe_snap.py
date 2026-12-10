"""Guide drafting aid: snap hand-read L93 points to the nearest painted line (luminance ridge) or step across the
polyline they form, in each co-registered flight, and print the refined points.
    python sarthe_snap.py <R> <mode: line|step|kerb> E,N E,N ...   (R: search half-width in m)
Offsets are along the polyline's left normal (+ = left of travel). 'line' = nearest ridge centre (prominence > 0.06),
'step' = half-maximum point of the nearest brightening, 'kerb' = same as step but either sign of contrast.
Each row: input point, offset per flight (blank = nothing found), refined point (median over flights)."""
import sys
import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import uniform_filter1d
from sarthe_sources import frame, EPSG
from sarthe_register import shifted_sampler


def normals(P):
    t = np.gradient(P, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    return np.c_[-t[:, 1], t[:, 0]]


def snap(fr, pts, R=1.0, mode='line', along=0.6):
    P = np.array([fr.local(EPSG, e, n) for e, n in pts])
    nv = normals(P)
    t = np.c_[nv[:, 1], -nv[:, 0]]
    u = np.arange(-R, R + 1e-9, 0.02)
    a = np.linspace(-along / 2, along / 2, 7)
    out = []
    smp = {fl: shifted_sampler(fr, fl) for fl in ('2025', '2022', '2019')}
    for i in range(len(P)):
        Q = P[i][None, None, :] + nv[i][None, None, :] * u[None, :, None] + t[i][None, None, :] * a[:, None, None]
        res = {}
        for fl, s in smp.items():
            v = s(Q[..., 0], Q[..., 1])
            if not np.isfinite(v).all():
                continue
            lum = v[..., :3].mean(-1).mean(0)
            lum = uniform_filter1d(lum, 3)
            if mode == 'line':
                pk, pr = find_peaks(lum, prominence=0.06, width=(2, 30))
                if len(pk):
                    k = pk[np.argmin(np.abs(u[pk]))]
                    res[fl] = u[k]
            else:
                g = np.gradient(lum)
                if mode == 'kerb':
                    g = np.abs(g)
                pk, _ = find_peaks(np.abs(g) if mode == 'kerb' else g, height=0.004)
                if len(pk):
                    k = pk[np.argmin(np.abs(u[pk]))]
                    res[fl] = u[k]
        off = np.median(list(res.values())) if res else 0.0
        q = P[i] + nv[i] * off
        e, n = fr.native(EPSG, *q)
        out.append((pts[i], res, (round(float(e), 2), round(float(n), 2))))
    return out


if __name__ == '__main__':
    R = float(sys.argv[1]); mode = sys.argv[2]
    pts = [tuple(map(float, s.split(','))) for s in sys.argv[3:]]
    fr = frame()
    for p, res, q in snap(fr, pts, R, mode):
        print(f'{p[0]:.2f},{p[1]:.2f}  ' + ' '.join(f'{fl} {res[fl]:+.2f}' if fl in res else f'{fl}   -  '
                                                for fl in ('2025', '2022', '2019')) + f'   -> [{q[0]}, {q[1]}]')
