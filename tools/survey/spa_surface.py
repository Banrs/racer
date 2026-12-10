"""Spa-Francorchamps: road surface heights and camber from the Walloon LiDAR terrain models.

Primary: MNT 2021-22 (0.5 m). Independent check: MNT 2013-14 (1 m, different flight, different processing).
The road is resurfaced from time to time, so the epochs may differ by a few centimetres of asphalt; the check is on
shape (gradient, camber), after removing a smooth along-track offset.

Run:  python spa_surface.py      -> SURVEY_DATA/spa/surface.npz (on the game lap, lap.npz), verification numbers
"""
import numpy as np

import surface
from common import DATA, tangents_closed, curvature_closed, circular_smooth
from spa_sources import frame
from spw import BlockGrid

GRID = DATA / 'spa' / 'grid'


def grid_sampler(fr, name):
    g = BlockGrid(name, GRID, 50)
    tf = fr.from_local(3812)

    def f(x, y):
        X, Y = tf.transform(np.ravel(x), np.ravel(y))
        return g.sample(np.asarray(X), np.asarray(Y)).reshape(np.shape(x))
    return f


def cross_slope(F, off):
    """Per-side cross slope (rise per metre going outward, + = edge higher than centre) from a least-squares line
    through the side's lanes (centre included)."""
    out = []
    for lanes in (slice(8, 17), slice(0, 9)):
        d = np.abs(off[:, lanes]); z = F[:, lanes] - F[:, 8:9]
        out.append((d * z).sum(1) / np.maximum((d * d).sum(1), 1e-9))
    return out[0], out[1]          # left, right


def run():
    fr = frame()
    P = np.load(DATA / 'spa' / 'lap.npz')
    c, wl, wr = P['centre'], P['wl'], P['wr']
    n = len(c)
    s = np.arange(n, dtype=float)

    z21, off = surface.sample_lanes(grid_sampler(fr, 'MNT_2021_2022'), c, wl, wr)
    z13, _ = surface.sample_lanes(grid_sampler(fr, 'MNT_2013_2014'), c, wl, wr)
    zs21, _ = surface.sample_lanes(grid_sampler(fr, 'MNS_2021_2022'), c, wl, wr)
    print('nodata 2021-22 %.2f%%  2013-14 %.2f%%' % (100 * np.isnan(z21).mean(), 100 * np.isnan(z13).mean()))

    zc, use13, offs = surface.consensus(z21, z13)
    print('2013-14 used where the epochs disagree at short wavelengths: %.2f%% of obs' % (100 * use13.mean()))
    F21, W21, wave21 = surface.fit_surface(zc)
    F21only, _, wave21only = surface.fit_surface(z21)
    F13, W13, wave13 = surface.fit_surface(z13)
    print('wavelength shortened, 2021-22 alone: %.1f%%' % (100 * (wave21only < surface.LONG_WAVE - 1e-6).mean()))
    zl, zr = surface.edge_heights(F21, off, wl, wr)

    def stats(name, r):
        r = np.abs(r[np.isfinite(r)])
        print('%-34s median %.3f  p95 %.3f  p99 %.3f  max %.3f' % (name, np.median(r), *np.percentile(r, [95, 99]), r.max()))

    ok = W21 > 0
    stats('consensus residual (kept obs)', np.where(ok, zc - F21, np.nan))
    print('Tukey-rejected obs %.2f%%' % (100 * ((W21 == 0) & np.isfinite(zc)).mean()))
    stats('fit vs raw 2021-22 (where used)', np.where(~use13, z21 - F21, np.nan))
    stats('fit vs raw 2013-14+offset (where used)', np.where(use13, z13 + offs[:, None] - F21, np.nan))
    stats('fit vs raw 2013-14+offset (all)', z13 + offs[:, None] - F21)
    print('wavelength shortened on %.1f%% of stations (min %.1f m)' % (100 * (wave21 < surface.LONG_WAVE - 1e-6).mean(), wave21.min()))

    # Independent epoch. Remove a smooth (200 m) along-track offset of the centre lane, then compare shape.
    dc = F21[:, 8] - F13[:, 8]
    off_s = circular_smooth(dc, 200)
    print('epoch offset 2021-13: median %.3f m, smooth offset range %.3f..%.3f' % (np.median(dc), off_s.min(), off_s.max()))
    stats('centre height vs 2013-14 (detrended)', dc - off_s)
    xl21, xr21 = cross_slope(F21, off); xl13, xr13 = cross_slope(F13, off)
    stats('cross slope L vs 2013-14 (%)', 100 * (xl21 - xl13))
    stats('cross slope R vs 2013-14 (%)', 100 * (xr21 - xr13))
    g21 = np.gradient(F21[:, 8]); g13 = np.gradient(F13[:, 8])
    stats('gradient vs 2013-14 (%)', 100 * (g21 - g13))

    # Smoothness: wiggle of the fitted centre profile against a 30 m smoothed copy.
    zc = F21[:, 8]
    stats('centre wiggle vs 30 m smooth', zc - circular_smooth(zc, 30 / 2.355))
    print('elevation range %.1f..%.1f m (%.1f m)' % (zc.min(), zc.max(), zc.max() - zc.min()))
    g = 100 * np.gradient(zc)
    print('gradient %% min %.1f at s=%d, max %.1f at s=%d' % (g.min(), g.argmin(), g.max(), g.argmax()))

    # Structures over the road (bridges, gantries): MNS well above the fitted surface across the road.
    over = np.nanmedian(zs21 - F21, axis=1)
    k = over > 3
    print('stations with structure overhead: %d' % k.sum())
    if k.any():
        idx = np.flatnonzero(k)
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 2) + 1)
        for r in runs:
            print('  s %d..%d  clearance %.1f m' % (r[0], r[-1], np.nanmedian(over[r])))

    kap = curvature_closed(c)
    np.savez_compressed(DATA / 'spa' / 'surface.npz', centre=c, wl=wl, wr=wr, off=off, z21=z21, F21=F21, W21=W21,
                        wave21=wave21, z13=z13, F13=F13, zs21=zs21, zc=zc, use13=use13, offs=offs, F21only=F21only, zl=zl, zr=zr, xl=xl21, xr=xr21, kappa=kap)
    return dict(F21=F21, F13=F13, off=off, xl=xl21, xr=xr21, kap=kap, c=c)


if __name__ == '__main__':
    run()
