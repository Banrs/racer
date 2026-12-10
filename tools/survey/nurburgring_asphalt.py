"""Asphalt reflectance along a lap (2025 LiDAR): fresh asphalt is darker (about -12 dB against -9.5 dB for asphalt a few
years old), so the sections resurfaced after the 2023 DOP flight show as dark runs. Used to place the stale zones of
nurburgring_register.STALE (matched with the works timeline, never on the reflectance alone).

    python nurburgring_asphalt.py <npz> [--drop=1.2] [--min=40]
npz: a planform (centre, wl, wr) or coarse (ref, EL, ER) file in SURVEY_DATA/nurburgring. Per 1 m station: median
reflectance (dB) over the inner 70 % of the road width. Prints runs at least --min m long whose 5 m mean is darker by
--drop dB than the lap's 600 m running median, with their native end points; writes asphalt_<stem>.npy.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from common import tangents_closed
from nurburgring_sources import ND, frame, EPSG
from nurburgring_raster import LidarMosaic


def main():
    npz = sys.argv[1]
    opt = dict(a[2:].split('=', 1) for a in sys.argv[2:] if a.startswith('--'))
    drop = float(opt.get('drop', 1.2)); mlen = int(opt.get('min', 40))
    f = np.load(ND / npz)
    if 'centre' in f.files:
        c, wl, wr = f['centre'], f['wl'], f['wr']
    else:
        c = f['ref']; t, nl = tangents_closed(c)
        wl = ((f['EL'] - c) * nl).sum(1); wr = -((f['ER'] - c) * nl).sum(1)
    n = len(c)
    t, nl = tangents_closed(c)
    fr = frame()
    L = LidarMosaic(fr, attr='refl', sigma=0.1, minw=0.02)
    q = np.linspace(-0.35, 0.35, 15)
    out = np.full(n, np.nan)
    for a in range(0, n, 500):
        b = min(n, a + 500)
        mid = (wl[a:b] - wr[a:b]) / 2; half = (wl[a:b] + wr[a:b]) / 2
        off = mid[:, None] + 2 * half[:, None] * q[None]
        P = c[a:b, None, :] + nl[a:b, None, :] * off[..., None]
        v = L.value(P[..., 0], P[..., 1])
        with np.errstate(all='ignore'):
            out[a:b] = np.nanmedian(v, axis=1)
    np.save(ND / f'asphalt_{Path(npz).stem}.npy', out)
    ok = np.isfinite(out)
    filled = np.where(ok, out, np.interp(np.arange(n), np.nonzero(ok)[0], out[ok]))
    base = median_filter(filled, 601, mode='wrap')
    sm = uniform_filter1d(filled, 5, mode='wrap')
    dark = sm < base - drop
    print(f'{npz}: asphalt reflectance median {np.nanmedian(out):.2f} dB (p10 {np.nanpercentile(out, 10):.2f}, '
          f'p90 {np.nanpercentile(out, 90):.2f}); no data at {(~ok).sum()} stations')
    i, k0 = 0, int(np.argmin(dark))
    m = np.roll(dark, -k0)
    while i < n:
        if m[i]:
            j = i
            while j + 1 < n and m[j + 1]:
                j += 1
            if j - i + 1 >= mlen:
                a, b = (i + k0) % n, (j + k0) % n
                E, N = fr.native(EPSG, c[[a, b], 0], c[[a, b], 1])
                seg = (np.arange(j - i + 1) + i + k0) % n
                print(f'  dark run {a}-{b} ({j - i + 1} m): {np.nanmedian(out[seg]):.2f} dB vs {np.median(base[seg]):.2f}; '
                      f'native ({E[0]:.1f}, {N[0]:.1f}) -> ({E[1]:.1f}, {N[1]:.1f})')
            i = j + 1
        else:
            i += 1
    for a in range(0, n, 500):
        seg = slice(a, a + 500)
        print(f'   {a:6d}: {np.nanmedian(out[seg]):6.2f} dB  (min 25 m mean {np.nanmin(uniform_filter1d(filled[seg], 25)):.2f})')


if __name__ == '__main__':
    main()
