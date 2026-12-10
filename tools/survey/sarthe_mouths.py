"""Junction-mouth scan of a Sarthe planform: where does grey asphalt run on far beyond an edge (a side road, a lay-by, a
parking area), and is that stretch bridged (no measurement, anchors/sarthe_guides.json 'bridges')?

For each edge vertex: the profile along the edge's outward normal from 0 to UMAX m in one flight (co-registered); a
sample is 'paving' if it is not vegetation and its colour is within 0.09 of the carriageway's own colour 1-3 m inside
the edge (so tree shadow, sand and red/brown surfaced shoulders are not). The paved reach is the distance to the first
gap of more than GAP m of non-paving. Runs of at least MINRUN m whose reach exceeds REACH m are listed with their
centre stations, whether they are on a 'road' section, how much of them is bridged, and the median reach.
    python sarthe_mouths.py [npz] [flight] [--reach 7]
"""
import sys

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree

from common import tangents_closed, circular_smooth
from sarthe_sources import frame, SDATA
from sarthe_register import shifted_sampler

UMAX, DU, GAP, MINRUN = 25.0, 0.1, 1.0, 4


def reach(sampler, E, o):
    u = np.arange(-3.0, UMAX, DU)
    inner = (u > -3.0) & (u < -1.0)
    out = np.zeros(len(E))
    for a in range(0, len(E), 400):
        b = min(len(E), a + 400)
        P = E[a:b, None, :] + o[a:b, None, :] * u[None, :, None]
        rgb = np.nan_to_num(sampler(P[..., 0], P[..., 1])[..., :3])
        ref = np.median(rgb[:, inner], axis=1)                              # the carriageway's own colour
        ref = uniform_filter1d(ref, 15, axis=0, mode='wrap')
        R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        lum = rgb.mean(-1); chroma = rgb.max(-1) - rgb.min(-1)
        veg = (G > R + 0.03) & (G > B - 0.02) & (lum < 0.5)
        dcol = np.linalg.norm(rgb - ref[:, None, :], axis=-1)
        pave = ~veg & (chroma < 0.12) & (dcol < 0.09)                        # like the carriageway (no shadow, no sand)
        pave = uniform_filter1d(pave.astype(float), 5, axis=1) > 0.5        # 0.5 m majority
        k = int(round(GAP / DU))
        notp = uniform_filter1d((~pave).astype(float), k, axis=1, origin=-(k // 2)) > 0.99   # k samples of non-paving
        notp[:, u < 0.3] = False
        first = np.where(notp.any(1), np.argmax(notp, 1), len(u) - 1)
        out[a:b] = u[first]
    return out


def runs(mask):
    n = len(mask); out = []; i = 0
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((i, j)); i = j + 1
        else:
            i += 1
    return out


def main(argv):
    pos = [a for a in argv[1:] if not a.startswith('--')]
    npz = pos[0] if pos else 'planform.npz'; flight = pos[1] if len(pos) > 1 else '2025'
    R0 = float(argv[argv.index('--reach') + 1]) if '--reach' in argv else 7.0
    f = np.load(SDATA / npz); fr = frame()
    smp = shifted_sampler(fr, flight)
    CT = cKDTree(f['centre'])
    for tag, side in (('L', 0), ('R', 1)):
        E = f[f'E{tag}']
        t, nl = tangents_closed(circular_smooth(E, 2.0)); o = nl if side == 0 else -nl
        r = reach(smp, E, o)
        cs = CT.query(E)[1]
        skip = f[f'skip{tag}'] if f'skip{tag}' in f else np.zeros(len(E), bool)
        road = f[f'road{tag}'] if f'road{tag}' in f else np.zeros(len(E), bool)
        far = uniform_filter1d((r > R0).astype(float), 3, mode='wrap') > 0.5
        for a, b in runs(far):
            if b - a + 1 < MINRUN:
                continue
            idx = np.arange(a, b + 1)
            print(f'{tag} centre s {cs[a]:5d}-{cs[b]:5d} ({b - a + 1:3d} m)  reach median {np.median(r[idx]):5.1f} max {r[idx].max():5.1f} m  '
                  f'{"road   " if road[idx].mean() > 0.5 else "circuit"}  bridged {skip[idx].mean() * 100:3.0f} %', flush=True)
        np.save(SDATA / f'mouths_{tag}_{flight}.npy', np.c_[cs, r])


if __name__ == '__main__':
    main(sys.argv)
