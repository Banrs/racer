"""Nürburgring phase 2 sources: LiDAR 2025 ground heights and reflectance over the whole strip width (corridor + ring
blocks), the DGM1 2025 (1 m) as the independent terrain model, and the per-layout names.

LAYOUTS maps the SURVEY_DATA folder / game id to the planform file and the phase-1 layout key.
Ground(fr)            LidarMosaic on attr 'z': class 2 ground points of both the 40 m corridor blocks (lidar/) and the
                      40-150 m ring blocks (lidar_ring/), Gaussian-weighted mean height in 0.5 m cells (sigma 0.35 m),
                      NaN where fewer than ~1 point/m2 support a cell. Sample with .value(x, y) (local frame).
Reflectance(fr)       the same blocks as linear RIEGL reflectance (0.1 m cells): paint is the brightest ground return.
                      reflectance_db() gives dB.
dgm1(fr)              LVermGeoRP DGM1 2025 tiles (1 m) as raster.GeoTiffMosaic (local frame, .sample(x, y)).
Needs SURVEY_DATA and, for the DGM1 and the DOP, SURVEY_ARCHIVE (default D:/..., on this machine
/home/user/survey-archive).
"""
import numpy as np

import nurburgring_raster as NR
from nurburgring_sources import ND, RAW, EPSG, frame
from raster import GeoTiffMosaic
from common import DATA

RING = ND / 'lidar_ring'

# folder / game id -> planform file, phase-1 layout key, old layout dump
LAYOUTS = {
    'nordschleife': dict(planform='planform_nordschleife.npz', layout='nordschleife', old='nordschleife'),
    'nurburgring24h': dict(planform='planform_24h.npz', layout='24h', old='nurburgring24h'),
}
ALIASES = {'ns': 'nordschleife', '24h': 'nurburgring24h', 'n24': 'nurburgring24h'}


def layout_name(a):
    a = ALIASES.get(a, a)
    if a not in LAYOUTS:
        raise SystemExit('layout must be one of %s' % sorted(LAYOUTS))
    return a


def out_dir(name):
    d = DATA / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def planform(name):
    return np.load(ND / LAYOUTS[name]['planform'])


class _Both(NR.LidarMosaic):
    """LidarMosaic whose 250 m blocks hold the corridor and the ring points (the corridor ends 40 m from the OSM
    laps, the strips reach ~80 m from the centreline)."""
    M = 3.0

    def _pts(self, bx, by):
        def make():
            parts = []
            for folder in (ND / 'lidar', RING):
                p = folder / f'{bx}_{by}.npz'
                if p.exists():
                    f = np.load(p)
                    parts.append({k: f[k] for k in f.files})
            if not parts:
                return None
            d = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
            d['x'] = bx + d['dx'] / 100.0; d['y'] = by + d['dy'] / 100.0
            return d
        return self.pts.get_or((bx, by), make)


def Ground(fr, cell=0.5, sigma=0.35, minw=0.3):
    m = _Both(fr, attr='z', cell=cell, sigma=sigma, minw=minw, cache=64)
    m.M = 3.0
    return m


def Reflectance(fr, cell=0.1, sigma=0.12, minw=0.03):
    m = _Both(fr, attr='reflin', cell=cell, sigma=sigma, minw=minw, cache=16)
    m.M = 1.0
    return m


def reflectance_db(v):
    """Linear reflectance -> dB (NaN stays NaN)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return 10.0 * np.log10(v)


def dgm1(fr, c=None, margin=200.0):
    """DGM1 2025 mosaic covering the points c (local frame, default: both planforms' centres) +- margin."""
    if c is None:
        c = np.vstack([planform(n)['centre'] for n in LAYOUTS])
    E, N = fr.native(EPSG, c[:, 0], c[:, 1])
    E = np.asarray(E); N = np.asarray(N)
    e0, e1 = int((E.min() - margin) // 1000), int((E.max() + margin) // 1000)
    n0, n1 = int((N.min() - margin) // 1000), int((N.max() + margin) // 1000)
    files = [RAW / 'dgm1' / f'dgm1_32_{e}_{n}_1_rp_2025.tif' for e in range(e0, e1 + 1) for n in range(n0, n1 + 1)]
    return GeoTiffMosaic([f for f in files if f.exists()], EPSG, fr)
