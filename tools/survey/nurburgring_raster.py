"""Samplers for the Nürburgring sources, in the local frame (x, y) like raster.TileMosaic.sample.

DopMosaic     LVermGeoRP DOP20 2023 JP2 tiles (2 km, EPSG:25832), read in 250 m windows on demand (LRU cache, uint8).
              Optional registration shift field: shift(x, y) -> (dE, dN) added to the query point before sampling, so
              a measured DOP misregistration can be removed (see nurburgring_register.py).
LidarMosaic   2025 LiDAR ground points cut by nurburgring_lidar.py, rasterised per 250 m block on demand: cells of
              CELL m hold the Gaussian-weighted (SIGMA) mean of the chosen point attribute; the weight raster tells how
              many points support a cell. The value is mapped to 0..1 "luminance" (lo..hi dB) and returned in three
              equal bands, so the RGB edge code sees paint as a bright ridge and asphalt as a dark surface.
              Point subsets (e.g. one set of flight strips) are chosen with `select(points) -> bool mask`.
"""
import os
os.environ.setdefault('GDAL_NUM_THREADS', '4')
from collections import OrderedDict

import numpy as np
from scipy.ndimage import gaussian_filter

from nurburgring_sources import ND, RAW, EPSG

BLOCK = 250


class _LRU(OrderedDict):
    def __init__(self, cap):
        super().__init__(); self.cap = cap

    def get_or(self, key, make):
        if key in self:
            self.move_to_end(key)
            return self[key]
        v = make()
        self[key] = v
        if len(self) > self.cap:
            self.popitem(last=False)
        return v


def _bilinear(im, fx, fy):
    """im (H, W[, b]); fx, fy pixel-centre coordinates. NaN outside."""
    h, w = im.shape[:2]
    ok = (fx >= 0) & (fy >= 0) & (fx <= w - 1) & (fy <= h - 1)
    c0 = np.clip(np.floor(fx).astype(int), 0, w - 2); r0 = np.clip(np.floor(fy).astype(int), 0, h - 2)
    u = np.clip(fx - c0, 0, 1); v = np.clip(fy - r0, 0, 1)
    if im.ndim == 3:
        u = u[:, None]; v = v[:, None]
    out = (im[r0, c0] * (1 - u) * (1 - v) + im[r0, c0 + 1] * u * (1 - v)
           + im[r0 + 1, c0] * (1 - u) * v + im[r0 + 1, c0 + 1] * u * v)
    out = out.astype(np.float32)
    out[~ok] = np.nan
    return out


class DopMosaic:
    MPP = 0.2

    def __init__(self, frame, shift=None, cache=24):
        import rasterio
        self.rasterio = rasterio
        self.frame = frame
        self.shift = shift
        self.files = {}
        for f in sorted((RAW / 'dop20').glob('dop20rgb_32_*_2_rp_*.jp2')):
            e, n = map(int, f.stem.split('_')[2:4])
            self.files[(e * 1000, n * 1000)] = f
        self.cache = _LRU(cache)
        self.ds = {}

    def _block(self, bx, by):
        def make():
            tx, ty = (bx // 2000) * 2000, (by // 2000) * 2000
            f = self.files.get((tx, ty))
            if f is None:
                return None
            if f not in self.ds:
                self.ds[f] = self.rasterio.open(f)
            ds = self.ds[f]
            from rasterio.windows import Window
            # 1 px margin all round so bilinear sampling across block borders needs one block only
            c0 = int(round((bx - tx) / self.MPP)) - 1; r0 = int(round((ty + 2000 - (by + BLOCK)) / self.MPP)) - 1
            n = int(round(BLOCK / self.MPP)) + 2
            a = ds.read(window=Window(c0, r0, n, n), boundless=True, fill_value=0)
            a = np.moveaxis(a, 0, -1)
            if not a.any():
                return None
            return a
        return self.cache.get_or((bx, by), make)

    def sample_native(self, X, Y):
        X = np.asarray(X, float); Y = np.asarray(Y, float)
        shp = X.shape
        X = X.ravel(); Y = Y.ravel()
        out = np.full((X.size, 3), np.nan, np.float32)
        bx = (np.floor(X / BLOCK) * BLOCK).astype(np.int64); by = (np.floor(Y / BLOCK) * BLOCK).astype(np.int64)
        for key in set(zip(bx.tolist(), by.tolist())):
            im = self._block(*key)
            if im is None:
                continue
            sel = np.nonzero((bx == key[0]) & (by == key[1]))[0]
            fx = (X[sel] - key[0]) / self.MPP - 0.5 + 1
            fy = (key[1] + BLOCK - Y[sel]) / self.MPP - 0.5 + 1
            v = _bilinear(im, fx, fy) / 255.0
            v[(im[np.clip(fy.astype(int), 0, im.shape[0] - 1), np.clip(fx.astype(int), 0, im.shape[1] - 1)] == 0).all(-1)] = np.nan
            out[sel] = v
        return out.reshape(shp + (3,))

    def sample(self, x, y):
        X, Y = self.frame.native(EPSG, np.asarray(x, float), np.asarray(y, float))
        X = np.asarray(X); Y = np.asarray(Y)
        if self.shift is not None:
            dE, dN = self.shift(X, Y)
            X = X + dE; Y = Y + dN
        return self.sample_native(X, Y)

    def render(self, x0, y0, x1, y1, mpp):
        xs = np.arange(x0 + mpp / 2, x1, mpp); ys = np.arange(y1 - mpp / 2, y0, -mpp)
        X, Y = np.meshgrid(xs, ys)
        return self.sample(X, Y)

    __call__ = sample


def load_points(bx, by):
    p = ND / 'lidar' / f'{bx}_{by}.npz'
    if not p.exists():
        return None
    f = np.load(p)
    d = {k: f[k] for k in f.files}
    d['x'] = bx + d['dx'] / 100.0; d['y'] = by + d['dy'] / 100.0
    return d


class LidarMosaic:
    """attr: 'refl' (dB), 'reflin' (linear reflectance 10^(dB/10): a footprint half on paint and half on asphalt
    returns about the mean of the two in linear units, not in dB, so edges are measured in linear units),
    'pw' (pulse width, ns) or 'inten'. lo, hi: value range mapped to 0..1. select: point subset (mask function).
    CELL / SIGMA: raster cell and Gaussian kernel (m). minw: least support (Gaussian-weighted points per cell; the
    2025 flight gives ~13 ground pts/m2 per strip, i.e. ~0.13 per 0.1 m cell) for a value."""

    def __init__(self, frame, attr='refl', lo=-14.0, hi=0.0, select=None, cell=0.1, sigma=0.1, cache=12, minw=0.03):
        self.frame, self.attr, self.lo, self.hi, self.select = frame, attr, lo, hi, select
        self.cell, self.sigma, self.minw = cell, sigma, minw
        self.pts = _LRU(40)
        self.cache = _LRU(cache)
        self.M = 1.0                    # margin (m) of neighbour-block points rasterised with each block

    def _pts(self, bx, by):
        return self.pts.get_or((bx, by), lambda: load_points(bx, by))

    def _block(self, bx, by):
        def make():
            if self._pts(bx, by) is None:
                return None
            M, c = self.M, self.cell
            n = int(round((BLOCK + 2 * M) / c))
            S = np.zeros((n, n), np.float64); W = np.zeros((n, n), np.float64)
            for dx in (-BLOCK, 0, BLOCK):
                for dy in (-BLOCK, 0, BLOCK):
                    P = self._pts(bx + dx, by + dy)
                    if P is None:
                        continue
                    k = ((P['x'] >= bx - M) & (P['x'] < bx + BLOCK + M) & (P['y'] >= by - M) & (P['y'] < by + BLOCK + M))
                    if self.select is not None:
                        k &= self.select(P)
                    if self.attr == 'pw':
                        k &= P['pw'] > 0                    # pulse width not available
                    if not k.any():
                        continue
                    v = P['refl' if self.attr == 'reflin' else self.attr][k].astype(np.float64)
                    if self.attr == 'refl':
                        v = v / 100.0
                    elif self.attr == 'reflin':                # linear reflectance: mixes like the light does
                        v = 10.0 ** (P['refl'][k] / 1000.0)
                    elif self.attr == 'pw':
                        v = v / 10.0
                    ci = np.clip(((P['x'][k] - (bx - M)) / c).astype(int), 0, n - 1)
                    ri = np.clip((((by + BLOCK + M) - P['y'][k]) / c).astype(int), 0, n - 1)
                    idx = ri * n + ci
                    S += np.bincount(idx, v, n * n).reshape(n, n)
                    W += np.bincount(idx, None, n * n).reshape(n, n)
            s = self.sigma / c
            S = gaussian_filter(S, s, mode='constant', truncate=3.0)
            W = gaussian_filter(W, s, mode='constant', truncate=3.0)
            V = np.where(W > 1e-9, S / np.maximum(W, 1e-9), np.nan).astype(np.float32)
            return V, W.astype(np.float32)
        return self.cache.get_or((bx, by), make)

    def sample_native(self, X, Y, weight=False):
        X = np.asarray(X, float); Y = np.asarray(Y, float)
        shp = X.shape
        X = X.ravel(); Y = Y.ravel()
        out = np.full(X.size, np.nan, np.float32); wout = np.zeros(X.size, np.float32)
        bx = (np.floor(X / BLOCK) * BLOCK).astype(np.int64); by = (np.floor(Y / BLOCK) * BLOCK).astype(np.int64)
        for key in set(zip(bx.tolist(), by.tolist())):
            b = self._block(*key)
            if b is None:
                continue
            V, W = b
            sel = np.nonzero((bx == key[0]) & (by == key[1]))[0]
            fx = (X[sel] - (key[0] - self.M)) / self.cell - 0.5
            fy = ((key[1] + BLOCK + self.M) - Y[sel]) / self.cell - 0.5
            w = _bilinear(W, fx, fy)
            # value: weight-consistent bilinear of S = V*W, divided by bilinear W (cells with no support carry no say)
            sv = _bilinear(np.nan_to_num(V) * W, fx, fy)
            v = sv / np.maximum(w, 1e-9)
            v[~(w >= self.minw)] = np.nan
            out[sel] = v; wout[sel] = np.nan_to_num(w)
        out = out.reshape(shp); wout = wout.reshape(shp)
        return (out, wout) if weight else out

    def value(self, x, y, weight=False):
        X, Y = self.frame.native(EPSG, np.asarray(x, float), np.asarray(y, float))
        return self.sample_native(X, Y, weight)

    def sample(self, x, y):
        v = self.value(x, y)
        g = np.clip((v - self.lo) / (self.hi - self.lo), 0, 1)
        g = np.where(np.isfinite(v), g, np.nan).astype(np.float32)
        return np.repeat(g[..., None], 3, axis=-1)

    def render(self, x0, y0, x1, y1, mpp):
        xs = np.arange(x0 + mpp / 2, x1, mpp); ys = np.arange(y1 - mpp / 2, y0, -mpp)
        X, Y = np.meshgrid(xs, ys)
        return self.sample(X, Y)
