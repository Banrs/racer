"""Nürburgring phase 2 step 2: road surface heights and camber on the game lap (SURVEY_DATA/<name>/surface.npz, key F).

Primary: the 2025 LiDAR ground points (class 2, nurburgring_ground.Ground), sampled on the 17 survey lanes
(surface.sample_lanes) and fitted by surface.fit_surface (robust Tukey, adaptive wavelength). Cross-check: the DGM1 2025
(1 m, the provider's own grid of the same points) sampled and fitted the same way, and camber sanity.
Gaps: stations where lanes have no ground return (bridges and gantries over the track, junction mouths).

    python nurburgring_surface.py <nordschleife|nurburgring24h>  -> SURVEY_DATA/<name>/surface.npz + numbers
"""
import sys

import numpy as np

import surface
import nurburgring_ground as NG
from common import circular_smooth, curvature_closed
from nurburgring_sources import frame


def cross_slope(F, off):
    """Per-side cross slope (rise per metre going outward, + = edge higher than centre), left and right."""
    out = []
    for lanes in (slice(8, 17), slice(0, 9)):
        d = np.abs(off[:, lanes]); z = F[:, lanes] - F[:, 8:9]
        out.append((d * z).sum(1) / np.maximum((d * d).sum(1), 1e-9))
    return out[0], out[1]


def stats(name, r):
    r = r[np.isfinite(r)]
    a = np.abs(r)
    print('  %-42s n %7d  median %+.3f  RMS %.3f  p95 %.3f  p99.9 %.3f  max %.3f'
          % (name, len(r), np.median(r), np.sqrt(np.mean(r ** 2)), np.percentile(a, 95), np.percentile(a, 99.9), a.max()))


def runs(mask):
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    return [(r[0], r[-1]) for r in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)]


def run(name):
    fr = frame()
    P = np.load(NG.out_dir(name) / 'lap.npz')
    c, wl, wr = P['centre'], P['wl'], P['wr']
    n = len(c)
    print(f'{name}: {n} stations')
    z, off = surface.sample_lanes(NG.Ground(fr).value, c, wl, wr)
    zd, _ = surface.sample_lanes(NG.dgm1(fr, c).sample, c, wl, wr)
    nan = np.isnan(z)
    print('LiDAR ground: no data at %.3f %% of lane samples (DGM1: %.3f %%)' % (100 * nan.mean(), 100 * np.isnan(zd).mean()))
    # gaps: stations where a good part of the lanes has no return
    part = nan.mean(1)
    for lo, thr in ((0.5, 'more than half the lanes'), (0.999, 'all lanes')):
        rr = runs(part >= lo)
        print('  stations with %s empty: %d in %d runs; longest %s' % (
            thr, int((part >= lo).sum()), len(rr), 'none' if not rr else '%d m at s %d-%d' % max(
                ((b - a + 1, a, b) for a, b in rr))))
    big = [(a, b) for a, b in runs(part >= 0.5)]
    for a, b in big:
        print('    gap s %5d..%5d (%d m): lane samples empty %.0f %%' % (a, b, b - a + 1, 100 * part[a:b + 1].mean()))
    F, W, wave = surface.fit_surface(z)
    zl, zr = surface.edge_heights(F, off, wl, wr)
    ok = W > 0
    stats('fit residual, kept obs (m)', np.where(ok, z - F, np.nan))
    stats('fit residual, all obs (m)', z - F)
    print('  Tukey-rejected obs %.2f %%; wavelength shortened on %.1f %% of stations (min %.1f m)'
          % (100 * ((W == 0) & np.isfinite(z)).mean(), 100 * (wave < surface.LONG_WAVE - 1e-6).mean(), wave.min()))
    # worst stretches of the fit residual (mean |r| over 10 m)
    rm = np.nanmean(np.abs(np.where(ok, z - F, np.nan)), axis=1)
    rs = circular_smooth(np.nan_to_num(rm), 5)
    bad = rs > 0.03
    print('  stretches where the 10 m mean |residual| > 3 cm: %s' % (
        ', '.join('%d-%d' % r for r in runs(bad)[:20]) or 'none'))

    # cross-check: DGM1 fitted the same way
    Fd, _, _ = surface.fit_surface(zd)
    d = F - Fd
    stats('fit - DGM1 fit, all lanes (m)', d)
    stats('fit - DGM1 fit, centre lane (m)', d[:, 8])
    stats('fit - raw DGM1 samples, all lanes (m)', F - zd)
    xl, xr = cross_slope(F, off); xlm, xrm = cross_slope(Fd, off)
    stats('cross slope L - DGM1 (%)', 100 * (xl - xlm))
    stats('cross slope R - DGM1 (%)', 100 * (xr - xrm))
    stats('gradient - DGM1 (%)', 100 * (np.gradient(F[:, 8]) - np.gradient(Fd[:, 8])))
    dd = np.nanmedian(np.abs(d), axis=1)
    print('  stretches where |fit - DGM1| > 10 cm (median over lanes): %s' % (
        ', '.join('%d-%d' % r for r in runs(dd > 0.10)[:20]) or 'none'))

    # camber sanity
    kap = curvature_closed(c)
    print('  cross slope (+ = edge above centre) median / p5 / p95 (%%): L %+.2f / %+.2f / %+.2f, R %+.2f / %+.2f / %+.2f' % (
        *[100 * np.median(xl)], *100 * np.percentile(xl, [5, 95]), *[100 * np.median(xr)], *100 * np.percentile(xr, [5, 95])))
    bank = np.abs(kap) > 1 / 150
    inside_lower = np.where(kap > 0, xl, xr)[bank]
    print('  corners (R < 150 m): inside edge below centre at %.0f %% of stations; |cross slope| > 8 %% at %d station-sides'
          % (100 * (inside_lower < 0).mean(), (np.abs(np.r_[xl, xr]) > 0.08).sum()))
    zc = F[:, 8]
    stats('centre wiggle vs 30 m smooth (m)', zc - circular_smooth(zc, 30 / 2.355))
    gp = 100 * np.gradient(zc)
    print('  elevation %.1f..%.1f m (range %.1f); gradient %% min %.1f at s %d, max %.1f at s %d; start-end step %.3f m'
          % (zc.min(), zc.max(), zc.max() - zc.min(), gp.min(), gp.argmin(), gp.max(), gp.argmax(), zc[0] - zc[-1] - gp[0] / 100))
    assert np.isfinite(F).all(), 'NaN in F'
    np.savez_compressed(NG.out_dir(name) / 'surface.npz', F=F, off=off, z=z, W=W, wave=wave, zl=zl, zr=zr, xl=xl, xr=xr,
                        zd=zd, Fd=Fd, centre=c, wl=wl, wr=wr)
    print('  written', NG.out_dir(name) / 'surface.npz')


if __name__ == '__main__':
    for a in sys.argv[1:]:
        run(NG.layout_name(a))
