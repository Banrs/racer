"""DOP20 2023 -> LiDAR 2025 registration along the lap, and the sections where the DOP is out of date.

The DOP's stated accuracy (sigma +-0.5 m, seams up to 1.5 m) is worse than one pixel, so it is measured: a LiDAR-only
fine pass (nurburgring_planform.py <layout> lidaronly) gives the edges; the DOP's white-line centres are measured
along the same normals (indep_dop = DOP line - LiDAR-only fit). Only stations where the LiDAR itself saw the line (a
reflectance ridge within +-2 m) are used, so a LiDAR asphalt step (inside the line) never biases the comparison.
  left edge:  DOP displaced by +d along the centreline's left normal; right edge: by -d.
The lateral shift field s(station) is a robust smoothing spline (REG_WAVE) through both edges' samples; the
half-sum of the two edges' offsets (DOP width - LiDAR width) is kept as a change indicator.
dop_shift() returns the shift as a function of native (EPSG:25832) position for DopMosaic(shift=...).

Out-of-date sections (STALE, stale_mask): resurfaced after the 2023 flight. Found as darker LiDAR asphalt (fresh
asphalt: -12 dB against -9.5 dB) and matched with the works timeline (research notes):
  Fuchsroehre 2023/24, Adenauer Forst 2024/25, Kesselchen/Klostertal right-hander 180 m 2024/25, Pflanzgarten
  1.15 km from Eiskurve 2024/25; plus the GP pit exit 2023/24 (24h only).
The DOP there is measured (for the record of real changes) but neither fitted nor used for the registration.

    python nurburgring_register.py <layout>    -> SURVEY_DATA/nurburgring/register_<layout>.npz + printed statistics
"""
import sys

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree

from common import tangents_closed
from fitspline import robust_whittaker_multi, lam_for_wavelength
from nurburgring_sources import ND, frame, EPSG

REG_WAVE = 80.0
SHARE_D = 3.0             # m: 24h centre stations this close to a Nordschleife one use the Nordschleife shift
# Out-of-date sections: (name, layouts, first point, last point), native EPSG:25832 points on the track in travel order
# (the zones of darker, newer asphalt in the LiDAR, widened by ~25 m; see HANDOFF_nurburgring.md, progress section).
# Station numbers are not used: they change with every coarse run. (The first survey gave, in stations of its coarse
# Nordschleife reference: Fuchsroehre 3990-4960, Adenauer Forst 4995-5175, Kesselchen / Klostertal right-hander
# 11120-11375, Eiskurve - Pflanzgarten 14460-15625.)
BOTH = ('nordschleife', '24h')
STALE = [
    # 2026-12-09 (nurburgring_asphalt.py on the coarse lap, runs < -11.3 dB against ~-9.8 dB): Adenauer Forst NS
    # 5037-5154, Kesselchen 11190-11338, Pflanzgarten 14517-15590 (in pieces); widened to the union with the first
    # survey's zones. Fuchsroehre (resurfaced 2023/24, only -10.5..-11 dB by 2025) kept from the first survey.
    ('Fuchsroehre (2023/24)', BOTH, (352135.1, 5580563.9), (352807.9, 5581204.0)),
    ('Adenauer Forst (2024/25)', BOTH, (352807.2, 5581239.0), (352898.0, 5581386.0)),
    ('Kesselchen / Klostertal right-hander (2024/25)', BOTH, (356592.2, 5582090.6), (356816.6, 5582194.0)),
    ('Eiskurve - Pflanzgarten 1.15 km (2024/25)', BOTH, (358115.8, 5581529.4), (357456.5, 5580809.7)),
]
STALE_TOL = 30.0          # m: a zone end must lie this close to the layout's reference line


def stale_stations(layout, ref=None):
    """[(name, i0, i1)] station ranges of the stale zones on a closed reference line of the layout (default: its coarse
    reference)."""
    fr = frame()
    if ref is None:
        ref = np.load(ND / f'planform_coarse_{layout}.npz')['ref']
    tree = cKDTree(ref)
    out = []
    for name, lays, a, b in STALE:
        if layout not in lays:
            continue
        (da, ia), (db, ib) = tree.query(fr.local(EPSG, *a)), tree.query(fr.local(EPSG, *b))
        if max(da, db) <= STALE_TOL:
            out.append((name, int(ia), int(ib)))
    return out


def build(layout):
    fr = frame()
    f = np.load(ND / f'planform_lidaronly_{layout}.npz')
    c = f['centre']; n = len(c)
    t, nl = tangents_closed(c)
    tree = cKDTree(c)
    stale = np.zeros(n, bool)                       # centre stations in out-of-date sections: not sampled
    for name, i0, i1 in stale_stations(layout, c):
        stale[(np.arange((i1 - i0) % n + 1) + i0) % n] = True
    print(f'{layout}: stale (resurfaced after 2023) centre stations excluded from the samples: {stale.sum()}')
    Y, W = [], []
    raw = {}
    for tag, sgn in (('L', 1.0), ('R', -1.0)):
        E = f[f'E{tag}']
        d = f[f'indep_dop{tag}']
        lid = np.isfinite(f[f'lidar_line{tag}']).astype(float)
        lid_near = uniform_filter1d(lid, 5, mode='wrap') > 0.5      # LiDAR line at most stations within +-2 m
        j = tree.query(E)[1]
        ok = np.isfinite(d) & lid_near & (np.abs(d) < 1.5) & ~stale[j]
        y = np.full(n, np.nan); cnt = np.zeros(n)
        np.add.at(cnt, j[ok], 1)
        s = np.zeros(n); np.add.at(s, j[ok], sgn * d[ok])
        y[cnt > 0] = s[cnt > 0] / cnt[cnt > 0]
        Y.append(y); W.append(np.ones(n))
        raw[tag] = (j, d, ok)
    Y = np.array(Y); W = np.array(W)
    z, Wk = robust_whittaker_multi(Y, W, lam_for_wavelength(REG_WAVE), scale=0.05)
    cover = uniform_filter1d(np.isfinite(Y).any(0).astype(float), 101, mode='wrap')
    # change indicator: DOP width - LiDAR width where both edges were compared
    wd = np.where(np.isfinite(Y[0]) & np.isfinite(Y[1]), Y[0] - Y[1], np.nan)     # = dL + dR
    E0, N0 = fr.native(EPSG, c[:, 0], c[:, 1])
    E1, N1 = fr.native(EPSG, c[:, 0] + nl[:, 0], c[:, 1] + nl[:, 1])
    nE = np.asarray(E1) - np.asarray(E0); nN = np.asarray(N1) - np.asarray(N0)
    np.savez(ND / f'register_{layout}.npz', centre=c, E=np.asarray(E0), N=np.asarray(N0), nE=nE, nN=nN, shift=z,
             samples=Y, weights=Wk, cover=cover, width_diff=wd)
    # statistics
    have = np.isfinite(Y).any(0)
    print(f'{layout}: stations with a DOP-LiDAR line pair: L {np.isfinite(Y[0]).sum()} R {np.isfinite(Y[1]).sum()} '
          f'of {n}')
    zz = z[cover > 0.2]
    print(f'  fitted lateral DOP shift (where compared): median {np.median(zz):+.3f}  |p50| {np.median(np.abs(zz)):.3f} '
          f'p95 {np.percentile(np.abs(zz), 95):.3f} max {np.abs(zz).max():.3f} m')
    r = (Y - z[None])[np.isfinite(Y)]
    print(f'  residual of single stations about the field: |p50| {np.median(np.abs(r)):.3f} p95 '
          f'{np.percentile(np.abs(r), 95):.3f}; within 0.2 m {np.mean(np.abs(r) <= 0.2):.3f}')
    raw_all = Y[np.isfinite(Y)]
    print(f'  raw DOP-LiDAR (unregistered): |p50| {np.median(np.abs(raw_all)):.3f} p95 {np.percentile(np.abs(raw_all), 95):.3f}'
          f' within 0.2 m {np.mean(np.abs(raw_all) <= 0.2):.3f}')
    w = wd[np.isfinite(wd)]
    print(f'  DOP width - LiDAR width: median {np.median(w):+.3f} p5 {np.percentile(w, 5):+.3f} p95 {np.percentile(w, 95):+.3f}')
    for a in range(0, n, 1000):
        sl = slice(a, a + 1000)
        h = np.isfinite(Y[:, sl]).any(0).sum()
        print(f'   {a:6d}: pairs {h:4d}  shift median {np.median(z[sl]):+.3f} range {z[sl].min():+.3f}..{z[sl].max():+.3f}'
              f'  width diff {np.nanmedian(wd[sl]) if np.isfinite(wd[sl]).any() else np.nan:+.3f}')
    return z


def dop_shift(layouts=('nordschleife', '24h')):
    """(dE, dN) of the DOP content relative to the LiDAR at native positions (nearest registered station). Where the
    layouts share the track the Nordschleife table is used (24h stations within SHARE_D of a Nordschleife station are
    dropped)."""
    tabs = {l: np.load(ND / f'register_{l}.npz') for l in layouts if (ND / f'register_{l}.npz').exists()}
    keep = {l: np.ones(len(t['E']), bool) for l, t in tabs.items()}
    if 'nordschleife' in tabs and '24h' in tabs:
        tn = cKDTree(np.column_stack([tabs['nordschleife']['E'], tabs['nordschleife']['N']]))
        keep['24h'] = tn.query(np.column_stack([tabs['24h']['E'], tabs['24h']['N']]))[0] > SHARE_D
    cat = lambda key: np.concatenate([np.asarray(t[key] if key in t.files else t['shift'] * t['n' + key[1]])[keep[l]]
                                      for l, t in tabs.items()])
    E, N, dE, dN = cat('E'), cat('N'), cat('dE'), cat('dN')
    tree = cKDTree(np.column_stack([E, N]))

    def f(X, Y):
        X = np.asarray(X, float); Y = np.asarray(Y, float)
        j = tree.query(np.column_stack([X.ravel(), Y.ravel()]))[1]
        return dE[j].reshape(X.shape), dN[j].reshape(X.shape)
    return f


def stale_zones(fr=None):
    """[(name, local polyline)] of the out-of-date sections (pieces of the layouts' coarse reference lines)."""
    out = []
    for nm in ('nordschleife', '24h'):
        p = ND / f'planform_coarse_{nm}.npz'
        if not p.exists():
            continue
        ref = np.load(p)['ref']; n = len(ref)
        for name, a, b in stale_stations(nm, ref):
            out.append((name, ref[(np.arange((b - a) % n + 1) + a) % n]))
    return out


def stale_mask(fr):
    """Function E (local points) -> bool: inside an out-of-date section (within 30 m of its reference line)."""
    zones = stale_zones(fr)
    if not zones:
        return lambda E: np.zeros(len(E), bool)
    P = np.vstack([z for _, z in zones]); tree = cKDTree(P)
    allref = np.vstack([np.load(ND / f'planform_coarse_{nm}.npz')['ref'] for nm in ('nordschleife', '24h')
                        if (ND / f'planform_coarse_{nm}.npz').exists()])
    tall = cKDTree(allref)

    def f(E):
        d, _ = tree.query(E)
        d_all, _ = tall.query(E)
        return (d < 30) & (d <= d_all + 0.5)
    return f


if __name__ == '__main__':
    build(sys.argv[1])
