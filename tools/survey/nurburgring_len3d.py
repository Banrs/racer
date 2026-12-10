"""Plan and along-surface lap lengths of a Nürburgring planform (heights: LVermGeoRP DGM1 2025, sampled on the
centreline and smoothed over SIGMA m; the official lengths are along the surface).

    python nurburgring_len3d.py <npz> [...]
"""
import sys

import numpy as np

from common import circular_smooth, closed_length
from nurburgring_sources import ND, RAW, frame, EPSG
from raster import GeoTiffMosaic

SIGMA = 3.0


def dgm_for(fr, P):
    E, N = fr.native(EPSG, P[:, 0], P[:, 1])
    keys = set(zip((np.floor(np.asarray(E) / 1000)).astype(int).tolist(), (np.floor(np.asarray(N) / 1000)).astype(int).tolist()))
    files = [RAW / 'dgm1' / f'dgm1_32_{e}_{n}_1_rp_2025.tif' for e, n in sorted(keys)]
    return GeoTiffMosaic([f for f in files if f.exists()], EPSG, fr)


def lengths(fr, c):
    z = dgm_for(fr, c).sample(c[:, 0], c[:, 1])
    z = np.where(np.isfinite(z), z, np.interp(np.arange(len(z)), np.nonzero(np.isfinite(z))[0], z[np.isfinite(z)]))
    zs = circular_smooth(z, SIGMA)
    d = np.diff(np.vstack([c, c[:1]]), axis=0)
    dz = np.diff(np.r_[zs, zs[0]])
    return closed_length(c), float(np.sqrt((d ** 2).sum(1) + dz ** 2).sum()), zs


if __name__ == '__main__':
    fr = frame()
    for npz in sys.argv[1:]:
        c = np.load(ND / npz)['centre']
        L2, L3, z = lengths(fr, c)
        print(f'{npz}: plan {L2:.1f} m, along the surface {L3:.1f} m (+{L3 - L2:.1f}); heights {z.min():.1f}..{z.max():.1f} m')
