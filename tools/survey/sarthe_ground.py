"""LiDAR HD ground heights and a top-surface model along the Sarthe lap, as 0.5 m float32 tiles (phase 2: surface
heights, terrain strips, barrier and structure reading).

IGN LiDAR HD (mission 23LHD2HG, flown 19-28 Jan 2024; COPC tiles in ARCHIVE/sarthe/lidar), Lambert-93 / IGN69.
Per 500 m tile of the orthophoto grid, points within CORRIDOR m of the planform centreline:
  z    ground: class 2 points, bilinear splat on a 0.5 m grid normalised by a Gaussian (sigma SIGMA cells; a weighted
       local mean, so the uneven scan-line spacing does not bias it). Where class 17 (bridge deck) points exist the deck
       replaces the ground: the track runs on a deck over the Chemin aux Boeufs underpass at s ~2085-2102, where the
       class 2 points are the underpass road 5 m below. Class 65 (artefacts) and 66 (virtual points) are ignored.
       NaN where no point is within about 1 m.
  top  per-cell maximum of every real return (classes 1-6, 17, 64, 67): barriers, fences, buildings, trees, gantries.
       top - z is the object height.
  n    ground/deck points per cell (uint8, clipped).

    python sarthe_ground.py build [x0_y0 ...]   -> SURVEY_DATA/sarthe/lidar_ground/<x0>_<y0>.npz (existing tiles kept)
GroundMosaic(fr, 'z'|'top', fill=...) samples them in the local frame (bilinear over the finite neighbours).
"""
import sys
from collections import OrderedDict

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from common import resample_closed
from sarthe_sources import frame, SDATA, EPSG, lap_tile_keys
from sarthe_lidar import lidar_tile_for

OUT = SDATA / 'lidar_ground'
CORRIDOR = 95.0           # m from the planform centre: the strips reach 70 m beyond edges up to ~9 m out
CELL = 0.5
SIZE = 500
PX = int(SIZE / CELL)
SIGMA = 0.7               # cells (0.35 m)
WMIN = 0.05               # smoothed weight below which a cell has no data
GROUND, DECK = 2, 17
TOP = (1, 2, 3, 4, 5, 6, 17, 64, 67)


def _splat(acc, wsum, px, py, val):
    c0 = np.floor(px).astype(int); r0 = np.floor(py).astype(int)
    u = px - c0; v = py - r0
    for dc, dr, w in ((0, 0, (1 - u) * (1 - v)), (1, 0, u * (1 - v)), (0, 1, (1 - u) * v), (1, 1, u * v)):
        cc = c0 + dc; rr = r0 + dr
        ok = (cc >= 0) & (cc < PX) & (rr >= 0) & (rr < PX)
        idx = rr[ok] * PX + cc[ok]
        acc += np.bincount(idx, (w * val)[ok], PX * PX)
        wsum += np.bincount(idx, w[ok], PX * PX)


def build(only=None):
    import laspy
    fr = frame()
    c = np.load(SDATA / 'planform.npz')['centre']
    c, _ = resample_closed(c, 2.0)
    X, Y = fr.native(EPSG, c[:, 0], c[:, 1])
    T = cKDTree(np.column_stack([X, Y]))
    OUT.mkdir(parents=True, exist_ok=True)
    keys = lap_tile_keys() if not only else [tuple(map(int, k.split('_'))) for k in only]
    for (x0, y0) in keys:
        out = OUT / f'{x0}_{y0}.npz'
        if out.exists():
            continue
        bc = [(bx, by) for bx in range(x0, x0 + SIZE, 50) for by in range(y0, y0 + SIZE, 50)]
        d, _ = T.query(np.array([(bx + 25.0, by + 25.0) for bx, by in bc]))
        blocks = [b for b, dd in zip(bc, d) if dd < CORRIDOR + 36.0]
        if not blocks:
            continue
        byfile = {}
        for bx, by in blocks:
            f = lidar_tile_for(bx + 25, by + 25)
            if f is not None:
                byfile.setdefault(f, []).append((bx, by))
        acc = {k: np.zeros(PX * PX) for k in (GROUND, DECK)}
        wsum = {k: np.zeros(PX * PX) for k in (GROUND, DECK)}
        top = np.full(PX * PX, -np.inf)
        cnt = np.zeros(PX * PX)
        npts = {GROUND: 0, DECK: 0}
        for f, bl in byfile.items():
            with laspy.CopcReader.open(f) as r:
                for bx, by in bl:
                    b = laspy.copc.Bounds(mins=np.array([bx, by], float), maxs=np.array([bx + 50.0, by + 50.0]))
                    p = r.query(b)
                    if len(p) == 0:
                        continue
                    cl = np.asarray(p.classification)
                    x = np.asarray(p.x); y = np.asarray(p.y); z = np.asarray(p.z)
                    px = (x - x0) / CELL - 0.5
                    py = (y0 + SIZE - y) / CELL - 0.5
                    for k in (GROUND, DECK):
                        g = cl == k
                        if g.any():
                            _splat(acc[k], wsum[k], px[g], py[g], z[g])
                            npts[k] += int(g.sum())
                    g = np.isin(cl, TOP)
                    ci = np.floor((x[g] - x0) / CELL).astype(int); ri = np.floor((y0 + SIZE - y[g]) / CELL).astype(int)
                    ok = (ci >= 0) & (ci < PX) & (ri >= 0) & (ri < PX)
                    np.maximum.at(top, ri[ok] * PX + ci[ok], z[g][ok])
                    g = (cl == GROUND) | (cl == DECK)
                    ci = np.floor((x[g] - x0) / CELL).astype(int); ri = np.floor((y0 + SIZE - y[g]) / CELL).astype(int)
                    ok = (ci >= 0) & (ci < PX) & (ri >= 0) & (ri < PX)
                    cnt += np.bincount(ri[ok] * PX + ci[ok], minlength=PX * PX)
        zz = {}
        for k in (GROUND, DECK):
            ga = gaussian_filter(acc[k].reshape(PX, PX), SIGMA); gw = gaussian_filter(wsum[k].reshape(PX, PX), SIGMA)
            zz[k] = np.where(gw > WMIN, ga / np.maximum(gw, 1e-9), np.nan)
        zt = np.where(np.isfinite(zz[DECK]), zz[DECK], zz[GROUND]).astype(np.float32)
        tp = np.where(np.isfinite(top), top, np.nan).reshape(PX, PX).astype(np.float32)
        np.savez_compressed(out, z=zt, top=tp, n=np.clip(cnt, 0, 255).astype(np.uint8).reshape(PX, PX))
        print(f'{out.name}: blocks {len(blocks)}, ground {npts[GROUND]}, deck {npts[DECK]}, '
              f'cells with z {np.isfinite(zt).mean() * 100:.0f} %', flush=True)


class GroundMosaic:
    """Bilinear sampler of the tiles (key 'z' or 'top') in the local frame; neighbours that are NaN are left out and
    the weights renormalised (NaN only where all four are). fill: optional sampler(x, y) used where the result is NaN."""

    def __init__(self, fr, key='z', fill=None, cache=16):
        self.fr, self.key, self.fill, self.cache, self.max = fr, key, fill, OrderedDict(), cache

    def _tile(self, x0, y0):
        k = (x0, y0)
        if k in self.cache:
            self.cache.move_to_end(k)
            return self.cache[k]
        p = OUT / f'{x0}_{y0}.npz'
        a = np.load(p)[self.key] if p.exists() else None
        self.cache[k] = a
        while len(self.cache) > self.max:
            self.cache.popitem(last=False)
        return a

    def sample_native(self, X, Y):
        X = np.asarray(X, float); Y = np.asarray(Y, float)
        shp = X.shape; X = X.ravel(); Y = Y.ravel()
        out = np.full(X.size, np.nan)
        fx = X / CELL - 0.5; fy = -Y / CELL - 0.5                  # global cell coordinates (row grows southward)
        c0 = np.floor(fx).astype(np.int64); r0 = np.floor(fy).astype(np.int64)
        u = fx - c0; v = fy - r0
        num = np.zeros(X.size); den = np.zeros(X.size)
        for dc, dr, w in ((0, 0, (1 - u) * (1 - v)), (1, 0, u * (1 - v)), (0, 1, (1 - u) * v), (1, 1, u * v)):
            cc = c0 + dc; rr = r0 + dr
            ex = (np.floor((cc + 0.5) * CELL / SIZE) * SIZE).astype(np.int64)     # tile of the cell centre
            ey = (np.floor(-(rr + 0.5) * CELL / SIZE) * SIZE).astype(np.int64)
            col = cc - ex * int(1 / CELL)                                        # tile column / row (row 0 = north)
            row = rr + (ey + SIZE) * int(1 / CELL)
            val = np.full(X.size, np.nan)
            for key in set(zip(ex.tolist(), ey.tolist())):
                a = self._tile(*key)
                if a is None:
                    continue
                sel = np.where((ex == key[0]) & (ey == key[1]))[0]
                val[sel] = a[row[sel], col[sel]]
            ok = np.isfinite(val)
            num[ok] += w[ok] * val[ok]; den[ok] += w[ok]
        good = den > 1e-9
        out[good] = num[good] / den[good]
        return out.reshape(shp)

    def sample(self, x, y):
        X, Y = self.fr.native(EPSG, np.asarray(x, float), np.asarray(y, float))
        out = self.sample_native(X, Y)
        if self.fill is not None and np.isnan(out).any():
            m = np.isnan(out)
            out[m] = self.fill(np.asarray(x, float)[m], np.asarray(y, float)[m])
        return out


def mnt_1m(fr):
    """The IGN LiDAR HD MNT at 1 m (same survey, IGN's own ground model; the terrain agent's download)."""
    from raster import GeoTiffMosaic
    from sarthe_sources import ARCHIVE
    files = sorted((ARCHIVE / 'sarthe' / 'terrain' / 'mnt').glob('mnt_1m_*.tif'))
    return GeoTiffMosaic(files, EPSG, fr)


def rgealti_5m(fr):
    """RGE ALTI 1 m served at 5 m (an earlier airborne laser survey over most of the lap; the terrain agent's download)."""
    from raster import GeoTiffMosaic
    from sarthe_sources import ARCHIVE
    files = sorted((ARCHIVE / 'sarthe' / 'terrain' / 'rgealti').glob('rgealti_5m_*.tif'))
    return GeoTiffMosaic(files, EPSG, fr)


if __name__ == '__main__':
    if sys.argv[1] == 'build':
        build(sys.argv[2:])
