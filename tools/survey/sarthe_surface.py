"""Circuit de la Sarthe: road surface heights and camber on the game lap (SURVEY_DATA/sarthe/surface.npz, key F).

Primary: LiDAR HD ground points (Jan 2024; sarthe_ground.py tiles: class 2 ground, class 17 bridge deck where present),
sampled on the 17 survey lanes (surface.sample_lanes) and fitted by surface.fit_surface (robust, adaptive wavelength).
Cross-checks:
  - IGN's LiDAR HD MNT at 1 m: the same survey, IGN's own ground model (classification + interpolation). Not on the
    Tertre Rouge deck (s ~2080-2110 of the lap), where the MNT is the Chemin aux Boeufs underpass below it.
  - RGE ALTI (5 m), over its "laser topo" part only: an earlier, independent airborne laser survey. Centre heights.
  - Camber sanity: per-side cross slope (least-squares line through the side's lanes), by section type.
Structures over the road: the LiDAR top surface (all real returns) well above the fitted road across the lanes.

    python sarthe_surface.py      -> SURVEY_DATA/sarthe/surface.npz, verification numbers
"""
import json

import numpy as np
from scipy.spatial import cKDTree

import surface
from common import circular_smooth, curvature_closed
from sarthe_sources import frame, SDATA, EPSG
from sarthe_ground import GroundMosaic, mnt_1m, rgealti_5m
from pathlib import Path

GUIDES = Path(__file__).resolve().parent / 'anchors' / 'sarthe_guides.json'
DECK = (2075, 2115)            # lap stations: the track on the Tertre Rouge deck (MNT = underpass)


def cross_slope(F, off):
    """Per-side cross slope (rise per metre going outward, + = edge higher than centre), left and right."""
    out = []
    for lanes in (slice(8, 17), slice(0, 9)):
        d = np.abs(off[:, lanes]); z = F[:, lanes] - F[:, 8:9]
        out.append((d * z).sum(1) / np.maximum((d * d).sum(1), 1e-9))
    return out[0], out[1]


def road_mask(fr, c):
    """Lap stations on the public-road sections (the guides file's 'road' items)."""
    G = json.load(open(GUIDES))
    T = cKDTree(c); n = len(c)
    m = np.zeros(n, bool)
    for it in G['road']:
        a = int(T.query(fr.local(EPSG, *it['from']))[1]); b = int(T.query(fr.local(EPSG, *it['to']))[1])
        m[np.arange(a, a + (b - a) % n + 1) % n] = True
    return m


def stats(name, r):
    r = r[np.isfinite(r)]
    a = np.abs(r)
    print('%-44s n %6d  median %+.3f  |med| %.3f  RMS %.3f  p95 %.3f  max %.3f'
          % (name, len(r), np.median(r), np.median(a), np.sqrt(np.mean(r ** 2)), np.percentile(a, 95), a.max()))


def run():
    fr = frame()
    P = np.load(SDATA / 'lap.npz')
    c, wl, wr = P['centre'], P['wl'], P['wr']
    n = len(c); s = np.arange(n)
    z, off = surface.sample_lanes(GroundMosaic(fr, 'z').sample, c, wl, wr)
    zm, _ = surface.sample_lanes(mnt_1m(fr).sample, c, wl, wr)
    print('LiDAR ground: no data at %.2f %% of lane samples; MNT 1 m: %.2f %%' % (100 * np.isnan(z).mean(), 100 * np.isnan(zm).mean()))
    F, W, wave = surface.fit_surface(z)
    zl, zr = surface.edge_heights(F, off, wl, wr)
    ok = W > 0
    stats('fit residual (kept obs)', np.where(ok, z - F, np.nan))
    print('Tukey-rejected obs %.2f %%; wavelength shortened on %.1f %% of stations (min %.1f m)'
          % (100 * ((W == 0) & np.isfinite(z)).mean(), 100 * (wave < surface.LONG_WAVE - 1e-6).mean(), wave.min()))

    # --- cross-check 1: IGN LiDAR HD MNT 1 m (same survey, IGN's ground model), off the deck
    deck = (s >= DECK[0]) & (s <= DECK[1])
    Fm, Wm, _ = surface.fit_surface(np.where(deck[:, None], np.nan, zm))
    d = np.where(deck[:, None], np.nan, F - Fm)
    stats('fit - MNT 1 m fit, all lanes (m)', d)
    stats('fit - MNT 1 m fit, centre lane (m)', d[:, 8])
    stats('fit - raw MNT 1 m samples, all lanes (m)', np.where(deck[:, None], np.nan, F - zm))
    xl, xr = cross_slope(F, off); xlm, xrm = cross_slope(Fm, off)
    stats('cross slope L - MNT (%)', np.where(deck, np.nan, 100 * (xl - xlm)))
    stats('cross slope R - MNT (%)', np.where(deck, np.nan, 100 * (xr - xrm)))
    g = np.gradient(F[:, 8]); gm = np.gradient(Fm[:, 8])
    stats('gradient - MNT (%)', np.where(deck, np.nan, 100 * (g - gm)))

    # --- cross-check 2: RGE ALTI 5 m, laser-topo part (independent earlier survey), centre heights
    ra = rgealti_5m(fr).sample(c[:, 0], c[:, 1])
    src = None
    try:
        import sarthe_terrain as ST
        E, N = fr.native(EPSG, c[:, 0], c[:, 1])
        src = ST.rgealti_source(E, N)
    except Exception as ex:                       # the source mask is optional
        print('RGE ALTI source mask not available:', ex)
    laser = (src == 0) if src is not None else np.ones(n, bool)
    dr = np.where(laser & ~deck, F[:, 8] - ra, np.nan)
    print('RGE ALTI laser part: %d of %d stations' % (np.isfinite(dr).sum(), n))
    stats('fit - RGE ALTI laser, centre (m)', dr)
    off_s = circular_smooth(np.where(np.isfinite(dr), dr, np.nanmedian(dr)), 200)
    stats('fit - RGE ALTI laser, minus 200 m smooth offset', dr - off_s)
    if src is not None:
        for k, nm in enumerate(('laser', 'winter_correlation', 'bd_alti')):
            m = (src == k) & ~deck
            if m.any():
                print('   RGE ALTI %-19s %5d stations: median fit - RGE ALTI %+.3f m' % (nm, m.sum(), np.nanmedian(F[m, 8] - ra[m])))

    # --- camber sanity
    road = road_mask(fr, c)
    kap = curvature_closed(c)
    print('cross slope (+ = edge above centre), median / p5 / p95 (%):')
    for nm, m in (('public roads', road), ('circuit', ~road)):
        for side, x in (('L', xl), ('R', xr)):
            v = 100 * x[m]
            print('   %-13s %s  %+.2f / %+.2f / %+.2f' % (nm, side, np.median(v), *np.percentile(v, [5, 95])))
    crown = road & (np.abs(kap) < 1 / 1000)
    print('   public-road straights (R > 1 km): crowned (both edges below centre) at %.0f %% of stations'
          % (100 * ((xl < 0) & (xr < 0))[crown].mean()))
    big = np.abs(np.r_[xl, xr]) > 0.08
    print('   |cross slope| > 8 %%: %d station-sides' % big.sum())
    bank = ~road & (np.abs(kap) > 1 / 150)
    inside_lower = np.where(kap > 0, xl, xr)[bank]      # left turn: the left side is the inside
    print('   circuit corners (R < 150 m): inside edge below centre at %.0f %% of stations' % (100 * (inside_lower < 0).mean()))
    zc = F[:, 8]
    stats('centre wiggle vs 30 m smooth (m)', zc - circular_smooth(zc, 30 / 2.355))
    gp = 100 * np.gradient(zc)
    print('elevation %.1f..%.1f m (range %.1f); gradient %% min %.1f at s %d, max %.1f at s %d'
          % (zc.min(), zc.max(), zc.max() - zc.min(), gp.min(), gp.argmin(), gp.max(), gp.argmax()))

    # --- structures over the road: top surface > 3 m above the fitted road at most lanes
    top, _ = surface.sample_lanes(GroundMosaic(fr, 'top').sample, c, wl, wr)
    over = np.nanmedian(top - F, axis=1)
    k = over > 3
    print('stations with something > 3 m over the road (median over the lanes): %d' % k.sum())
    if k.any():
        idx = np.flatnonzero(k)
        for r in np.split(idx, np.flatnonzero(np.diff(idx) > 2) + 1):
            print('   s %5d..%5d  height %.1f m' % (r[0], r[-1], np.nanmedian(over[r])))

    np.savez_compressed(SDATA / 'surface.npz', F=F, off=off, z=z, W=W, wave=wave, zl=zl, zr=zr, xl=xl, xr=xr,
                        zm=zm, Fm=Fm, ra=ra, laser=laser, top=top, road=road, kappa=kap, centre=c, wl=wl, wr=wr)
    print('written', SDATA / 'surface.npz')


if __name__ == '__main__':
    run()
